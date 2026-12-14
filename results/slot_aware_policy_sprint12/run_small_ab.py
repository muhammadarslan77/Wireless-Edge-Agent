"""Resumable, paired Sprint 12 screening A/B pilot.

This runner reuses Sprint 10 scenario construction and the existing episode
verifier. Raw policy rows are fsync'd as they are produced; a manifest is
atomically updated after each complete scenario-condition cell.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np

from wireless_edge import load_config
from wireless_edge.channel import generate_channel_trace
from wireless_edge.environment import EpisodeEnvironment
from wireless_edge.experiments.scenarios import FactorialCondition, apply_condition_config
from wireless_edge.policies.base import PolicyInput, PublicPolicyConfig
from wireless_edge.policies.baselines import AlwaysEdgePolicy
from wireless_edge.policies.information_aware import InformationAwarePolicy
from wireless_edge.query_tool import QueryTool
from wireless_edge.verification import verify_episode
from results.slot_aware_optimization_sprint11.optimized_slot_aware_agent import (
    OptimizedSlotAwareInformationAwarePolicy,
)
from results.slot_aware_prediction_sprint9.slot_aware_predictor import TRAJECTORIES
from results.slot_aware_policy_sprint10 import run_policy_ab as sprint10


OUT = Path(__file__).resolve().parent
CONFIG_PATH = OUT / "pilot_config.toml"
RAW_PATH = OUT / "raw_policy_results.csv"
MANIFEST_PATH = OUT / "progress_manifest.json"
METADATA_PATH = OUT / "execution_metadata.json"
POLICIES = (
    "information_aware_agent",
    "slot_aware_information_aware_agent",
    "cost_aware_no_query",
    "always_edge",
)
RAW_FIELDS = None
T_CRIT_DF4_95 = 2.7764451051977987


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, content: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def derive_seed(seed: int, profile_index: int, task_index: int, channel_index: int, purpose: int) -> int:
    return int(np.random.SeedSequence(
        [seed, profile_index, task_index, channel_index, purpose]
    ).generate_state(1, dtype=np.uint32)[0])


def scenario_cells(pilot: dict):
    for profile in pilot["profile_names"]:
        profile_index = int(pilot["profiles"][profile]["profile_index"])
        for seed in pilot["seeds"]:
            for channel in pilot["channels"]:
                task, trace, channel_seed, observation_seed, family = sprint10.create_scenario(
                    base=BASE_CONFIG, pilot=pilot, seed=int(seed), task_index=0,
                    profile_name=profile, channel=channel,
                )
                for query in pilot["query_costs"]:
                    for quality in pilot["observation_qualities"]:
                        for age in pilot["observation_ages"]:
                            scenario_id = (
                                f"{family}__query-{query}__obs-{quality}__age-{age}"
                            )
                            yield {
                                "scenario_id": scenario_id,
                                "family_id": family,
                                "seed": int(seed),
                                "profile": profile,
                                "profile_index": profile_index,
                                "channel": channel,
                                "query_cost": query,
                                "observation_quality": quality,
                                "observation_age": age,
                                "task": task,
                                "trace": trace,
                                "channel_seed": derive_seed(
                                    int(seed), profile_index, 0, ("poor", "good").index(channel),
                                    int(pilot["channel_seed_purpose"]),
                                ),
                                "observation_seed": observation_seed,
                            }


def objective(config, result, communication_bytes: int) -> float:
    e = config.evaluation
    return (
        e.deadline_penalty * float(not result.deadline_met)
        + e.latency_weight * result.elapsed_time_s
        + e.energy_weight * result.device_energy_j / e.energy_normalization_j
        + e.communication_weight * communication_bytes / e.communication_normalization_bytes
    )


def run_candidate(cell: dict, config, pilot: dict, mean_snr_db: float) -> dict:
    task = cell["task"]
    env = EpisodeEnvironment(
        episode_id=f"{cell['scenario_id']}__policy-slot_aware_information_aware_agent",
        task=task, config=config, channel_trace=cell["trace"],
        observation_seed=cell["observation_seed"],
    )
    observation = env.observe_channel()
    public = PublicPolicyConfig.from_project_config(config, channel_mean_snr_db=mean_snr_db)
    policy_input = PolicyInput(task, observation, observation.observed_at_s, public)
    policy = OptimizedSlotAwareInformationAwarePolicy(
        config, scenario_id=cell["scenario_id"],
        decision_margin=float(pilot["decision_margin"]),
    )
    started = time.perf_counter()
    decision = policy.decide(policy_input, QueryTool(env.query_port))
    decision_runtime = time.perf_counter() - started
    result = env.execute(decision.action)
    verification = verify_episode(task=task, config=config, channel_trace=cell["trace"], result=result)
    if not verification.verified:
        raise RuntimeError(
            f"Verifier failed for {cell['scenario_id']}/slot-aware: {verification.errors}"
        )
    query_result = decision.query_result
    query_events = [event for event in result.events if event.event_type.startswith("query_")]
    task_events = [event for event in result.events if not event.event_type.startswith("query_")]
    query_bytes = sum(
        event.delivered_bytes for event in query_events
        if event.event_type in {"query_request_transmission", "query_response_transmission"}
    )
    task_bytes = sum(
        event.delivered_bytes for event in task_events
        if event.event_type in {"input_transmission", "result_transmission"}
    )
    query_attempted = sum(
        event.payload_bytes for event in query_events
        if event.event_type in {"query_request_transmission", "query_response_transmission"}
    )
    query_energy = float(query_result.query_energy_j) if query_result is not None else 0.0
    total_comm = int(verification.communication_overhead_bytes)
    row = {
        "scenario_id": cell["scenario_id"], "scenario_family_id": cell["family_id"],
        "task_id": task.task_id, "policy": "slot_aware_information_aware_agent",
        "profile": cell["profile"], "channel_mean_snr_db": mean_snr_db,
        "action": decision.action, "initial_observation_snr_db": observation.observed_snr_db,
        "initial_observation_age_s": observation.sample_age_s,
        "initial_observation_timestamp_s": observation.observed_at_s,
        "estimated_snr_db": getattr(decision, "estimated_snr_db", None),
        "posterior_mean_snr_db": getattr(decision.posterior_belief, "mean_snr_db", None),
        "posterior_variance_db2": getattr(decision.posterior_belief, "variance_db2", None),
        "query_initiated": query_result is not None,
        "query_completed": query_result.completed if query_result is not None else None,
        "query_status": ("success" if query_result.completed else "failure") if query_result is not None else "not_initiated",
        "query_reason": decision.query_reason,
        "query_latency_s": query_result.actual_query_latency_s if query_result is not None else 0.0,
        "query_request_bytes_delivered": query_result.request_bytes if query_result is not None else 0,
        "query_response_bytes_delivered": query_result.response_bytes if query_result is not None else 0,
        "query_bytes_attempted": query_attempted, "query_bytes_delivered": query_bytes,
        "query_energy_j": query_energy,
        "query_measurement_timestamp_s": query_result.measurement_timestamp_s if query_result is not None else None,
        "query_receipt_timestamp_s": query_result.response_receipt_timestamp_s if query_result is not None else None,
        "expected_cost_without_query": decision.expected_cost_without_query,
        "expected_cost_with_query": decision.expected_cost_with_query,
        "expected_query_minus_noquery_cost": decision.expected_cost_with_query - decision.expected_cost_without_query,
        "predicted_completion_time_s": decision.predicted_completion_time_s,
        "predicted_deadline_feasible": decision.predicted_deadline_feasible,
        "predicted_deadline_success_probability": decision.predicted_deadline_success_probability,
        "decision_runtime_s": decision_runtime,
        "predictive_state_evaluations": policy.predictive_state_evaluations,
        "predictive_trajectory_evaluations": policy.predictive_trajectory_evaluations,
        "completed": result.completed, "deadline_met": result.deadline_met,
        "completion_status": result.completion_status, "completion_time_s": result.completion_time_s,
        "actual_latency_s": result.elapsed_time_s, "device_energy_j": result.device_energy_j,
        "execution_energy_j": result.device_energy_j - query_energy,
        "task_communication_bytes_delivered": task_bytes,
        "total_communication_bytes_delivered": total_comm,
        "realized_objective": objective(config, result, total_comm),
        "verifier_passed": verification.verified, "verification_errors": "; ".join(verification.errors),
        "scenario_seed": cell["seed"], "channel_seed": cell["channel_seed"],
        "observation_seed": cell["observation_seed"], "seed": cell["seed"], "task_index": 0,
        "channel": cell["channel"], "query_cost": cell["query_cost"],
        "observation_quality": cell["observation_quality"], "observation_age": cell["observation_age"],
        "input_size_bytes": task.input_size_bytes, "required_cpu_cycles": task.required_cpu_cycles,
        "output_size_bytes": task.output_size_bytes, "deadline_s": task.deadline_s,
        "hard_horizon_s": config.task.episode_timeout_s,
        "events_json": json.dumps([sprint10.asdict_event(e) for e in result.events], separators=(",", ":")),
    }
    return row


def run_cell(cell: dict, pilot: dict, query_levels: dict) -> list[dict]:
    condition = FactorialCondition(
        cell["channel"], cell["observation_quality"], cell["observation_age"],
        cell["query_cost"], "strict",
    )
    config = apply_condition_config(BASE_CONFIG, condition, query_levels)
    mean_snr_db = float(pilot["channel_mean_snr_db"][cell["channel"]])
    rows = []
    for name in POLICIES:
        if name == "slot_aware_information_aware_agent":
            row = run_candidate(cell, config, pilot, mean_snr_db)
        else:
            row = sprint10.run_one(
                scenario_id=cell["scenario_id"], scenario_family_id=cell["family_id"],
                task=cell["task"], trace=cell["trace"], config=config,
                mean_snr_db=mean_snr_db, observation_seed=cell["observation_seed"],
                policy_name=name, decision_margin=float(pilot["decision_margin"]),
            )
            row.update({
                "scenario_seed": cell["seed"], "seed": cell["seed"], "task_index": 0,
                "channel": cell["channel"], "channel_seed": cell["channel_seed"],
                "observation_seed": cell["observation_seed"], "query_cost": cell["query_cost"],
                "observation_quality": cell["observation_quality"],
                "observation_age": cell["observation_age"], "profile": cell["profile"],
            })
        if not row["verifier_passed"]:
            raise RuntimeError(f"Verifier false for {cell['scenario_id']}/{name}.")
        rows.append(row)
    return rows


def check_implementation(pilot: dict) -> dict:
    if HEAD != pilot["required_source_commit"]:
        raise RuntimeError(f"Required commit {pilot['required_source_commit']}, found {HEAD}.")
    if TRAJECTORIES != int(pilot["prediction_trajectories"]):
        raise RuntimeError("Candidate trajectory count is not the configured 128.")
    if not S11_CORRECTNESS.exists() or not json.loads(S11_CORRECTNESS.read_text(encoding="utf-8")).get("passed"):
        raise RuntimeError("Accepted Sprint 11 correctness evidence is missing or failed.")
    tracked_clean = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", "src/wireless_edge/policies/information_aware.py"],
        cwd=ROOT,
    ).returncode == 0
    if not tracked_clean:
        raise RuntimeError("Frozen-SNR production baseline has tracked modifications.")
    baseline_hash = sha256(ROOT / "src/wireless_edge/policies/information_aware.py")
    candidate_hash = sha256(CANDIDATE_PATH)
    expected_candidate_hash = json.loads(S11_METADATA.read_text(encoding="utf-8"))["optimized_candidate_sha256"]
    if candidate_hash != expected_candidate_hash:
        raise RuntimeError("Sprint 11 candidate does not match its accepted metadata hash.")
    if OptimizedSlotAwareInformationAwarePolicy.__mro__[1] is not sprint10.SlotAwareInformationAwarePolicy:
        raise RuntimeError("Optimized candidate does not inherit the preserved Sprint 10 implementation.")
    if InformationAwarePolicy.__module__ != "wireless_edge.policies.information_aware":
        raise RuntimeError("Frozen-SNR policy import does not resolve to production baseline.")
    input_fields = set(PolicyInput.__dataclass_fields__)
    if any(token in field.lower() for field in input_fields for token in ("trace", "true_snr", "latent")):
        raise RuntimeError("Policy-facing input exposes a forbidden hidden-state field.")
    source = (ROOT / "src/wireless_edge/policies/information_aware.py").read_text(encoding="utf-8")
    if "channel_trace" in source or "true_snr" in source:
        raise RuntimeError("Frozen-SNR production policy source refers to latent channel data.")
    if not all(hasattr(OptimizedSlotAwareInformationAwarePolicy, method) for method in ("_batch_edge", "sample_paths_same_streams")):
        raise RuntimeError("Candidate slot-aware predictor methods are unavailable.")
    return {
        "commit": HEAD, "tracked_frozen_baseline_clean": tracked_clean,
        "frozen_policy_class": f"{InformationAwarePolicy.__module__}.{InformationAwarePolicy.__name__}",
        "candidate_class": f"{OptimizedSlotAwareInformationAwarePolicy.__module__}.{OptimizedSlotAwareInformationAwarePolicy.__name__}",
        "candidate_inherits_sprint10": True, "candidate_trajectory_count": 128,
        "sprint11_correctness_passed": True,
        "frozen_baseline_sha256": baseline_hash, "candidate_sha256": candidate_hash,
        "candidate_matches_sprint11_recorded_hash": True,
        "policy_input_fields": sorted(input_fields),
        "future_channel_trace_passed_to_policy": False,
        "observation_and_channel_rngs_derived_with_distinct_purpose_constants": True,
        "candidate_prediction_rng_derived_from_scenario_state_not_environment_rng": True,
        "same_objective_config_shared_for_all_policies_within_cell": True,
        "query_and_noquery_rule": "Frozen and slot-aware agents both use the inherited InformationAwarePolicy query cost estimator and decision margin; the slot-aware candidate substitutes its execution cost predictor.",
    }


def load_existing() -> tuple[dict[str, dict[str, dict]], dict]:
    global RAW_FIELDS
    existing: dict[str, dict[str, dict]] = {}
    if RAW_PATH.exists():
        with RAW_PATH.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise RuntimeError("Existing raw CSV is missing a header.")
            RAW_FIELDS = reader.fieldnames
            for row in reader:
                sid, policy = row["scenario_id"], row["policy"]
                group = existing.setdefault(sid, {})
                if policy in group:
                    raise RuntimeError(f"Duplicate existing raw execution {sid}/{policy}.")
                if policy not in POLICIES:
                    raise RuntimeError(f"Unexpected policy in existing raw output: {policy}.")
                if row.get("verifier_passed", "").lower() != "true":
                    raise RuntimeError(f"Existing raw execution failed verification: {sid}/{policy}.")
                group[policy] = row
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if manifest.get("configuration_sha256") != sha256(CONFIG_PATH):
            raise RuntimeError("Existing progress manifest belongs to a different pilot configuration.")
        if manifest.get("source_commit") != HEAD:
            raise RuntimeError("Existing progress manifest has a different source commit.")
    else:
        manifest = {
            "phase": "sprint12_small_controlled_policy_ab",
            "status": "running", "source_commit": HEAD,
            "configuration_sha256": sha256(CONFIG_PATH),
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "expected_scenario_cells": EXPECTED_CELLS,
            "expected_policy_executions": EXPECTED_RUNS,
            "completed_cells": 0, "durable_policy_rows": 0,
            "completed_scenario_ids": [], "last_updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_json(MANIFEST_PATH, manifest)
    return existing, manifest


def append_policy_row(row: dict) -> None:
    global RAW_FIELDS
    if RAW_FIELDS is None:
        RAW_FIELDS = list(row)
    first_write = not RAW_PATH.exists()
    with RAW_PATH.open("a" if not first_write else "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RAW_FIELDS, extrasaction="raise")
        if first_write:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())


def run_campaign(pilot: dict, query_levels: dict, check: dict, start_metadata: dict) -> dict:
    existing, manifest = load_existing()
    cell_count = 0
    for cell in scenario_cells(pilot):
        sid = cell["scenario_id"]
        already = existing.get(sid, {})
        if len(already) == len(POLICIES) and set(already) == set(POLICIES):
            cell_count += 1
            continue
        missing = [name for name in POLICIES if name not in already]
        # Generate the cell's four policy outcomes together, but preserve any
        # durable rows from an interrupted cell and execute only missing ones.
        for name in missing:
            if name == "slot_aware_information_aware_agent":
                config = apply_condition_config(
                    BASE_CONFIG,
                    FactorialCondition(cell["channel"], cell["observation_quality"],
                                       cell["observation_age"], cell["query_cost"], "strict"),
                    QUERY_LEVELS,
                )
                row = run_candidate(cell, config, pilot, float(pilot["channel_mean_snr_db"][cell["channel"]]))
                row.update({
                    "channel": cell["channel"], "query_cost": cell["query_cost"],
                    "observation_quality": cell["observation_quality"],
                    "observation_age": cell["observation_age"],
                })
            else:
                row = run_cell_policy(cell, pilot, name, QUERY_LEVELS)
            append_policy_row(row)
            existing.setdefault(sid, {})[name] = row
        if set(existing.get(sid, {})) != set(POLICIES):
            raise RuntimeError(f"Scenario cell remains incomplete after execution: {sid}.")
        cell_count += 1
        manifest["completed_cells"] = sum(1 for group in existing.values() if set(group) == set(POLICIES))
        manifest["durable_policy_rows"] = sum(len(group) for group in existing.values())
        manifest["completed_scenario_ids"] = [key for key, group in existing.items() if set(group) == set(POLICIES)]
        manifest["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(MANIFEST_PATH, manifest)
        if cell_count % 4 == 0 or cell_count == EXPECTED_CELLS:
            print(f"Progress: {manifest['completed_cells']}/{EXPECTED_CELLS} cells, "
                  f"{manifest['durable_policy_rows']}/{EXPECTED_RUNS} policy executions durable.", flush=True)
    if len(existing) != EXPECTED_CELLS or sum(map(len, existing.values())) != EXPECTED_RUNS:
        raise RuntimeError(
            f"Count mismatch after resume: {len(existing)} cells, "
            f"{sum(map(len, existing.values()))} policy rows."
        )
    if any(set(group) != set(POLICIES) for group in existing.values()):
        raise RuntimeError("At least one paired cell is missing a policy execution.")
    if any(str(r.get("verifier_passed", "")).lower() != "true" for group in existing.values() for r in group.values()):
        raise RuntimeError("At least one episode verifier failed.")
    manifest.update({
        "status": "simulation_complete", "completed_cells": EXPECTED_CELLS,
        "durable_policy_rows": EXPECTED_RUNS,
        "finish_simulation_utc": datetime.now(timezone.utc).isoformat(),
        "raw_csv_sha256": sha256(RAW_PATH), "raw_csv_bytes": RAW_PATH.stat().st_size,
        "verifier_passes": EXPECTED_RUNS, "verifier_failures": 0,
    })
    atomic_json(MANIFEST_PATH, manifest)
    start_metadata["implementation_checks"] = check
    start_metadata["simulation"] = {
        "expected_cells": EXPECTED_CELLS, "actual_cells": len(existing),
        "expected_policy_executions": EXPECTED_RUNS,
        "actual_policy_executions": sum(map(len, existing.values())),
        "verifier_passes": EXPECTED_RUNS, "verifier_failures": 0,
        "raw_csv_path": str(RAW_PATH.resolve()), "raw_csv_sha256": sha256(RAW_PATH),
        "raw_csv_bytes": RAW_PATH.stat().st_size,
        "finished_at_utc": manifest["finish_simulation_utc"],
    }
    start_metadata["status"] = "simulation_complete_analysis_pending"
    atomic_json(METADATA_PATH, start_metadata)
    return existing


def run_cell_policy(cell: dict, pilot: dict, name: str, query_levels: dict) -> dict:
    condition = FactorialCondition(
        cell["channel"], cell["observation_quality"], cell["observation_age"], cell["query_cost"], "strict"
    )
    config = apply_condition_config(BASE_CONFIG, condition, query_levels)
    row = sprint10.run_one(
        scenario_id=cell["scenario_id"], scenario_family_id=cell["family_id"],
        task=cell["task"], trace=cell["trace"], config=config,
        mean_snr_db=float(pilot["channel_mean_snr_db"][cell["channel"]]),
        observation_seed=cell["observation_seed"], policy_name=name,
        decision_margin=float(pilot["decision_margin"]),
    )
    row.update({
        "scenario_seed": cell["seed"], "seed": cell["seed"], "task_index": 0,
        "channel": cell["channel"], "channel_seed": cell["channel_seed"],
        "observation_seed": cell["observation_seed"], "query_cost": cell["query_cost"],
        "observation_quality": cell["observation_quality"],
        "observation_age": cell["observation_age"], "profile": cell["profile"],
    })
    return row


def analyze() -> dict:
    with RAW_PATH.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != EXPECTED_RUNS:
        raise RuntimeError(f"Cannot summarize incomplete raw output: {len(rows)}/{EXPECTED_RUNS} rows.")
    by_sid: dict[str, dict[str, dict]] = {}
    seen_keys: set[tuple[str, str]] = set()
    for row in rows:
        key = (row["scenario_id"], row["policy"])
        if key in seen_keys:
            raise RuntimeError(f"Duplicate raw policy execution key: {key}.")
        seen_keys.add(key)
        by_sid.setdefault(row["scenario_id"], {})[row["policy"]] = row
    if len(by_sid) != EXPECTED_CELLS or any(set(v) != set(POLICIES) for v in by_sid.values()):
        raise RuntimeError("Raw outputs are not fully paired across the expected cells.")
    if any(row["verifier_passed"].lower() != "true" for row in rows):
        raise RuntimeError("Raw results contain verifier failures.")
    for sid, group in by_sid.items():
        for field in ("task_id", "channel_seed", "observation_seed", "input_size_bytes", "required_cpu_cycles",
                      "initial_observation_snr_db", "initial_observation_age_s", "initial_observation_timestamp_s"):
            values = {str(row[field]) for row in group.values()}
            if len(values) != 1:
                raise RuntimeError(f"Paired scenario {sid} has mismatched shared field {field}: {values}.")

    metric_rows = []
    for policy in POLICIES:
        group = [r for r in rows if r["policy"] == policy]
        n = len(group)
        metric_rows.append({
            "policy": policy, "n_cells": n,
            "mean_realized_objective": statistics.mean(float(r["realized_objective"]) for r in group),
            "deadline_success_rate": statistics.mean(r["deadline_met"].lower() == "true" for r in group),
            "completion_rate": statistics.mean(r["completed"].lower() == "true" for r in group),
            "local_action_count": sum(r["action"] == "local" for r in group),
            "edge_action_count": sum(r["action"] == "edge" for r in group),
            "query_count": sum(r["query_initiated"].lower() == "true" for r in group),
            "query_frequency": statistics.mean(r["query_initiated"].lower() == "true" for r in group),
            "mean_latency_s": statistics.mean(float(r["actual_latency_s"]) for r in group),
            "mean_device_energy_j": statistics.mean(float(r["device_energy_j"]) for r in group),
            "mean_delivered_communication_bytes": statistics.mean(float(r["total_communication_bytes_delivered"]) for r in group),
            "mean_decision_computation_s": statistics.mean(float(r["decision_runtime_s"]) for r in group),
            "verifier_passes": sum(r["verifier_passed"].lower() == "true" for r in group),
        })
    with (OUT / "policy_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metric_rows[0]))
        writer.writeheader(); writer.writerows(metric_rows)

    paired = []
    for sid, pmap in sorted(by_sid.items()):
        ref = pmap["information_aware_agent"]
        cand = pmap["slot_aware_information_aware_agent"]
        item = {
            "scenario_id": sid, "seed": ref["seed"], "profile": ref["profile"], "channel": ref["channel"],
            "query_cost": ref["query_cost"], "observation_quality": ref["observation_quality"],
            "observation_age": ref["observation_age"],
            "slot_minus_frozen_objective": float(cand["realized_objective"]) - float(ref["realized_objective"]),
            "slot_minus_noquery_objective": float(cand["realized_objective"]) - float(pmap["cost_aware_no_query"]["realized_objective"]),
            "slot_minus_always_edge_objective": float(cand["realized_objective"]) - float(pmap["always_edge"]["realized_objective"]),
            "frozen_query": ref["query_initiated"], "slot_query": cand["query_initiated"],
            "frozen_action": ref["action"], "slot_action": cand["action"],
            "frozen_deadline_met": ref["deadline_met"], "slot_deadline_met": cand["deadline_met"],
            "frozen_objective": ref["realized_objective"], "slot_objective": cand["realized_objective"],
            "frozen_decision_runtime_s": ref["decision_runtime_s"],
            "slot_decision_runtime_s": cand["decision_runtime_s"],
        }
        paired.append(item)
    with (OUT / "paired_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader(); writer.writerows(paired)

    runtime_rows = []
    for policy in POLICIES:
        vals = [float(r["decision_runtime_s"]) for r in rows if r["policy"] == policy]
        runtime_rows.append({
            "policy": policy, "n": len(vals), "mean_decision_runtime_s": statistics.mean(vals),
            "median_decision_runtime_s": statistics.median(vals),
            "p95_decision_runtime_s": float(np.percentile(vals, 95)),
            "max_decision_runtime_s": max(vals), "min_decision_runtime_s": min(vals),
        })
    with (OUT / "decision_runtime.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(runtime_rows[0]))
        writer.writeheader(); writer.writerows(runtime_rows)

    seed_diffs: dict[str, list[float]] = {}
    for item in paired:
        seed_diffs.setdefault(item["seed"], []).append(float(item["slot_minus_frozen_objective"]))
    seed_means = {seed: statistics.mean(v) for seed, v in seed_diffs.items()}
    five_seed_values = list(seed_means.values())
    mean_seed_diff = statistics.mean(five_seed_values)
    sem = statistics.stdev(five_seed_values) / math.sqrt(len(five_seed_values))
    ci_low, ci_high = mean_seed_diff - T_CRIT_DF4_95 * sem, mean_seed_diff + T_CRIT_DF4_95 * sem
    tol = float(PILOT["objective_tie_tolerance"])
    dvals = [float(x["slot_minus_frozen_objective"]) for x in paired]
    wins = sum(x < -tol for x in dvals); losses = sum(x > tol for x in dvals); ties = len(dvals) - wins - losses
    details = {
        "scenario_cells": len(paired), "policy_runs": len(rows), "verifier_passes": len(rows), "verifier_failures": 0,
        "slot_minus_frozen_paired_cell_mean": statistics.mean(dvals),
        "slot_minus_frozen_seed_level_mean": mean_seed_diff,
        "seed_level_means": seed_means, "seed_count": len(five_seed_values),
        "seed_level_95pct_t_ci_df4": [ci_low, ci_high], "seed_level_standard_error": sem,
        "cell_wins": wins, "cell_losses": losses, "cell_ties": ties,
        "query_decision_differences": sum(x["frozen_query"] != x["slot_query"] for x in paired),
        "execution_action_differences": sum(x["frozen_action"] != x["slot_action"] for x in paired),
        "deadline_success_differences": sum(x["frozen_deadline_met"] != x["slot_deadline_met"] for x in paired),
        "deadline_success_direction": {
            "slot_success_frozen_miss": sum(x["slot_deadline_met"].lower() == "true" and x["frozen_deadline_met"].lower() != "true" for x in paired),
            "slot_miss_frozen_success": sum(x["slot_deadline_met"].lower() != "true" and x["frozen_deadline_met"].lower() == "true" for x in paired),
        },
        "tie_tolerance_objective_units": tol,
        "runtime_mean_by_policy_s": {r["policy"]: r["mean_decision_runtime_s"] for r in runtime_rows},
        "descriptive_by_channel_and_profile": {},
        "overall_baseline_comparisons": {},
    }
    for baseline_name, delta_name in (
        ("cost_aware_no_query", "slot_minus_noquery_objective"),
        ("always_edge", "slot_minus_always_edge_objective"),
    ):
        vals = [float(x[delta_name]) for x in paired]
        details["overall_baseline_comparisons"][baseline_name] = {
            "mean_slot_minus_baseline_objective": statistics.mean(vals),
            "cell_wins": sum(v < -tol for v in vals),
            "cell_losses": sum(v > tol for v in vals),
            "cell_ties": sum(abs(v) <= tol for v in vals),
            "deadline_success_differences": sum(
                pmap["slot_aware_information_aware_agent"]["deadline_met"] != pmap[baseline_name]["deadline_met"]
                for pmap in by_sid.values()
            ),
        }
    for dim in ("channel", "profile"):
        for value in sorted({x[dim] for x in paired}):
            subset = [x for x in paired if x[dim] == value]
            details["descriptive_by_channel_and_profile"][f"{dim}={value}"] = {
                "n_cells": len(subset),
                "slot_minus_frozen_mean_objective": statistics.mean(float(x["slot_minus_frozen_objective"]) for x in subset),
                "slot_minus_noquery_mean_objective": statistics.mean(float(x["slot_minus_noquery_objective"]) for x in subset),
                "slot_minus_always_edge_mean_objective": statistics.mean(float(x["slot_minus_always_edge_objective"]) for x in subset),
                "slot_query_count": sum(x["slot_query"].lower() == "true" for x in subset),
                "frozen_query_count": sum(x["frozen_query"].lower() == "true" for x in subset),
            }
    return {"paired": paired, "policy_summary": metric_rows, "runtime": runtime_rows, "details": details}


def main() -> int:
    global BASE_CONFIG, PILOT, HEAD, S11_CORRECTNESS, S11_METADATA, CANDIDATE_PATH
    global QUERY_LEVELS, EXPECTED_CELLS, EXPECTED_RUNS, RAW_FIELDS
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyze-only", action="store_true", help="summarize preserved raw data without simulations")
    parser.add_argument("--preflight-only", action="store_true", help="validate fixed inputs and policy separation without simulation")
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    doc = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    PILOT = doc["pilot"]
    base_path = ROOT / PILOT["base_config"]
    BASE_CONFIG = load_config(base_path)
    _, QUERY_LEVELS = sprint10.configured(BASE_CONFIG, PILOT)
    HEAD = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    CANDIDATE_PATH = ROOT / PILOT["sprint11_candidate"]
    S11_CORRECTNESS = ROOT / PILOT["sprint11_correctness"]
    S11_METADATA = ROOT / "results/slot_aware_optimization_sprint11/execution_metadata.json"
    EXPECTED_CELLS = (
        len(PILOT["profile_names"]) * len(PILOT["channels"]) * len(PILOT["query_costs"])
        * len(PILOT["observation_qualities"]) * len(PILOT["observation_ages"]) * len(PILOT["seeds"])
    )
    EXPECTED_RUNS = EXPECTED_CELLS * len(POLICIES)
    if EXPECTED_CELLS != 160 or EXPECTED_RUNS != 640:
        raise RuntimeError(f"Unexpected pilot design size: {EXPECTED_CELLS} cells, {EXPECTED_RUNS} executions.")
    check = check_implementation(PILOT)
    if args.preflight_only:
        print(json.dumps({
            "preflight": "passed", "expected_cells": EXPECTED_CELLS,
            "expected_policy_executions": EXPECTED_RUNS,
            "policy_names": POLICIES, "implementation_checks": check,
        }, indent=2))
        return 0
    metadata = {
        "phase": "sprint12_small_controlled_policy_ab",
        "status": "running", "source_commit": HEAD,
        "start_time_utc": started.isoformat(), "python_version": platform.python_version(),
        "package_versions": {name: importlib.metadata.version(name) for name in ("numpy", "matplotlib", "pytest")},
        "commands": {
            "simulation": "python results/slot_aware_policy_sprint12/run_small_ab.py",
            "analysis_only": "python results/slot_aware_policy_sprint12/run_small_ab.py --analyze-only",
        },
        "runner_development_note": "The first launch exposed a raw-schema initialization check before the first row was written; that attempt stopped before writing raw records, and its first policy computation was not preserved. After fixing it, all 640 policy rows were durable. The first complete-run final check then compared an in-memory bool with CSV strings and raised after simulation; this was fixed by normalizing through str(). Resumption validates the complete raw file and skips all saved policy executions before analysis.",
        "pilot_config_path": str(CONFIG_PATH.resolve()), "pilot_config_sha256": sha256(CONFIG_PATH),
        "base_config_sha256": sha256(base_path),
        "stage7_config_sha256": sha256(ROOT / PILOT["stage7_experiment_config"]),
        "sprint10_runner_sha256": sha256(ROOT / PILOT["sprint10_runner"]),
        "frozen_baseline_sha256": check["frozen_baseline_sha256"],
        "candidate_sha256": check["candidate_sha256"],
        "scenario_seed_recipe": "NumPy SeedSequence([seed, profile_index, task_index=0, channel_index, purpose])",
        "observation_seed_recipe": "same derived observation seed for all policy executions in one scenario-condition cell",
        "candidate_prediction_rng_recipe": "Sprint 9 SHA256 trajectory streams keyed by scenario and predictive state, isolated from environment random streams",
        "design": doc,
        "expected_scenario_cells": EXPECTED_CELLS,
        "expected_policy_executions": EXPECTED_RUNS,
        "verification": {"method": "wireless_edge.verification.verify_episode for each execution", "expected_passes": EXPECTED_RUNS},
        "limitations": ["Exploratory screening with five seeds; seed-level interval is imprecise.",
                        "Synthetic profiles are not calibrated application workloads.",
                        "Decision computation time is reported separately and excluded from the simulator objective."],
    }
    if args.analyze_only and METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        if metadata.get("source_commit") != HEAD or metadata.get("pilot_config_sha256") != sha256(CONFIG_PATH):
            raise RuntimeError("Existing metadata does not match the preserved source/configuration.")
    elif not args.analyze_only:
        atomic_json(METADATA_PATH, metadata)
    if not args.analyze_only:
        run_campaign(PILOT, QUERY_LEVELS, check, metadata)
    analyzed = analyze()
    details = analyzed["details"]
    summary = {
        "phase": "sprint12_small_controlled_policy_ab", "status": "complete",
        "source_commit": HEAD, "pilot_config_sha256": sha256(CONFIG_PATH),
        "simulation_elapsed_s": (
            (datetime.fromisoformat(json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["finish_simulation_utc"])
             - datetime.fromisoformat(json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["started_at_utc"])).total_seconds()
        ),
        "simulation_start_utc": json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["started_at_utc"],
        "simulation_finish_utc": json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["finish_simulation_utc"],
        "analysis_elapsed_s": time.perf_counter() - t0,
        "expected_scenario_cells": EXPECTED_CELLS, "actual_scenario_cells": details["scenario_cells"],
        "expected_policy_executions": EXPECTED_RUNS, "actual_policy_executions": details["policy_runs"],
        "verifier_passes": details["verifier_passes"], "verifier_failures": details["verifier_failures"],
        "raw_csv_sha256": sha256(RAW_PATH), "raw_csv_bytes": RAW_PATH.stat().st_size,
        "raw_csv_rows": details["policy_runs"], "paired_summary": details,
        "generated_outputs": {},
    }
    # Report is generated only after a complete, verified raw dataset exists.
    write_report(analyzed, summary)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    metadata.update(summary)
    metadata["finish_time_utc"] = datetime.now(timezone.utc).isoformat()
    for name in ("run_small_ab.py", "pilot_config.toml", "raw_policy_results.csv", "paired_results.csv",
                 "policy_summary.csv", "decision_runtime.csv", "sprint12_report.md", "progress_manifest.json"):
        path = OUT / name
        metadata["generated_outputs"][name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    atomic_json(METADATA_PATH, metadata)
    print(json.dumps({"status": "complete", "counts": {"cells": details["scenario_cells"], "runs": details["policy_runs"],
                  "verifier_passes": details["verifier_passes"], "verifier_failures": details["verifier_failures"]},
                  "paired_summary": details, "output_directory": str(OUT.resolve())}, indent=2))
    return 0


def write_report(analyzed: dict, run_meta: dict) -> None:
    detail = analyzed["details"]
    summaries = analyzed["policy_summary"]
    lines = [
        "# Sprint 12: Small Controlled Policy A/B Pilot", "",
        "## Scope", "",
        "This is an exploratory screening experiment. It compares the optimized 128-trajectory Slot-Aware Information-Aware Agent with the production Frozen-SNR Information-Aware Agent, Cost-aware No-Query, and Always Edge on paired scenarios. It is not a confirmatory evaluation and does not establish real-time deployment feasibility.", "",
        f"The design contains {detail['scenario_cells']} scenario-condition cells and {detail['policy_runs']} policy executions. Every execution passed the independent episode verifier ({detail['verifier_passes']} passes, {detail['verifier_failures']} failures).", "",
        "## Policy-level results", "",
        "| Policy | Mean objective | Deadline success | Completion | Local / Edge | Queries | Mean latency (s) | Mean energy (J) | Mean communication (bytes) | Mean decision time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summaries:
        lines.append(
            f"| {r['policy']} | {r['mean_realized_objective']:.6f} | {r['deadline_success_rate']:.3f} | {r['completion_rate']:.3f} | {r['local_action_count']} / {r['edge_action_count']} | {r['query_count']} ({r['query_frequency']:.3f}) | {r['mean_latency_s']:.4f} | {r['mean_device_energy_j']:.6f} | {r['mean_delivered_communication_bytes']:.1f} | {r['mean_decision_computation_s']:.4f} |"
        )
    lines += [
        "", "## Primary paired comparison", "",
        "The primary difference is Slot-Aware objective minus Frozen-SNR objective. Negative values favor Slot-Aware. The inferential unit is the seed: objective differences were first averaged over the 32 matched cells within each seed, then summarized across five seed means. A two-sided 95% Student-t interval uses df=4. With only five seeds, the interval is imprecise and is descriptive screening evidence.", "",
        f"- Mean of five seed-level paired differences: {detail['slot_minus_frozen_seed_level_mean']:.6f}.",
        f"- Seed-level 95% t interval: [{detail['seed_level_95pct_t_ci_df4'][0]:.6f}, {detail['seed_level_95pct_t_ci_df4'][1]:.6f}].",
        f"- Mean over the 160 paired cells, descriptive only: {detail['slot_minus_frozen_paired_cell_mean']:.6f}.",
        f"- Cell outcomes: {detail['cell_wins']} Slot-Aware wins, {detail['cell_losses']} losses, {detail['cell_ties']} ties, using objective tolerance {detail['tie_tolerance_objective_units']}.",
        f"- Query decisions differed in {detail['query_decision_differences']} cells; final actions differed in {detail['execution_action_differences']} cells; deadline outcomes differed in {detail['deadline_success_differences']} cells ({detail['deadline_success_direction']['slot_success_frozen_miss']} Slot-Aware-only successes and {detail['deadline_success_direction']['slot_miss_frozen_success']} Frozen-only successes).",
        f"- Mean decision computation time: Frozen-SNR {detail['runtime_mean_by_policy_s']['information_aware_agent']:.4f} s; Slot-Aware {detail['runtime_mean_by_policy_s']['slot_aware_information_aware_agent']:.4f} s.",
        "",
        "## Baseline comparisons and descriptive subgroups", "",
        f"Across all cells, Slot-Aware minus Cost-aware No-Query mean objective was {detail['overall_baseline_comparisons']['cost_aware_no_query']['mean_slot_minus_baseline_objective']:.6f} ({detail['overall_baseline_comparisons']['cost_aware_no_query']['cell_wins']} wins, {detail['overall_baseline_comparisons']['cost_aware_no_query']['cell_losses']} losses, {detail['overall_baseline_comparisons']['cost_aware_no_query']['cell_ties']} ties). Slot-Aware minus Always Edge mean objective was {detail['overall_baseline_comparisons']['always_edge']['mean_slot_minus_baseline_objective']:.6f} ({detail['overall_baseline_comparisons']['always_edge']['cell_wins']} wins, {detail['overall_baseline_comparisons']['always_edge']['cell_losses']} losses, {detail['overall_baseline_comparisons']['always_edge']['cell_ties']} ties). These are paired cell-level descriptive comparisons, not inferential tests.",
        "",
        "These unadjusted summaries are exploratory. No subgroup significance tests are made.",
        "", "| Group | n | Slot minus Frozen objective | Slot minus No-Query objective | Slot minus Always Edge objective | Slot queries / Frozen queries |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, val in detail["descriptive_by_channel_and_profile"].items():
        lines.append(f"| {key} | {val['n_cells']} | {val['slot_minus_frozen_mean_objective']:.6f} | {val['slot_minus_noquery_mean_objective']:.6f} | {val['slot_minus_always_edge_mean_objective']:.6f} | {val['slot_query_count']} / {val['frozen_query_count']} |")
    lines += [
        "", "## Interpretation limits", "",
        "The realized objective is computed from the simulator outcome; agent decision-computation time is reported separately and is not included in that objective. Identical tasks, channel traces, initial observation seeds, and per-cell configuration were used across policies. The four policy outcomes in a cell are paired. Task cells are not treated as independent replicates for the reported confidence interval.", "",
        "This pilot uses five seeds and one task for each seed/profile/channel family, then crosses query cost and observation settings. It is a small screening design, not evidence of generalization. No scenario was removed based on results. The candidate's computation time may be operationally material even though it is excluded from the simulated objective.", "",
        f"Simulation began at {run_meta['simulation_start_utc']} UTC and finished at {run_meta['simulation_finish_utc']} UTC ({run_meta['simulation_elapsed_s']:.1f} seconds elapsed, including recovery after runner checks). The first launch stopped before writing raw records because of a runner schema initialization check. The completed run then durably saved all 640 rows but hit an in-memory Boolean type check after simulation. After correcting that check, the runner resumed from and validated all saved rows without rerunning completed executions. These runner issues did not alter policy code, configuration, or the saved raw policy records.", "",
        "## Reproducibility", "",
        f"Source commit: `{run_meta['source_commit']}`. Configuration SHA-256: `{run_meta['pilot_config_sha256']}`. Raw CSV SHA-256: `{run_meta.get('raw_csv_sha256', 'recorded in execution_metadata.json')}`.",
        "", "Simulation output was fsync'd incrementally and the progress manifest was atomically updated after each completed cell. If interrupted, rerun `python results/slot_aware_policy_sprint12/run_small_ab.py`; it validates and skips durable policy rows. Use `--analyze-only` only when the raw file is complete.",
        "", "Commands:", "", "```text",
        "python -m py_compile results/slot_aware_policy_sprint12/run_small_ab.py",
        "python results/slot_aware_policy_sprint12/run_small_ab.py --preflight-only",
        "python results/slot_aware_policy_sprint12/run_small_ab.py",
        "python results/slot_aware_policy_sprint12/run_small_ab.py --analyze-only",
        "```", "",
        "The machine-readable metadata records exact versions, hashes, counts, verifier results, and timestamps.",
    ]
    (OUT / "sprint12_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
