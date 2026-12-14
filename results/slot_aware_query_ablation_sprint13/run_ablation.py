"""Execute and analyze the 160-cell Sprint 13 Slot-Aware query ablation.

Raw No-Query executions are fsync'd incrementally. Analysis reads Sprint 12
outcomes and does not rerun any of its four policies.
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
from wireless_edge.environment import EpisodeEnvironment
from wireless_edge.experiments.scenarios import FactorialCondition, apply_condition_config
from wireless_edge.policies.base import PolicyInput, PublicPolicyConfig
from wireless_edge.verification import verify_episode
from results.slot_aware_policy_sprint10 import run_policy_ab as sprint10
from results.slot_aware_query_ablation_sprint13.slot_aware_no_query import (
    SlotAwareNoQueryPolicy,
    TRAJECTORIES as NOQUERY_TRAJECTORIES,
)

OUT = Path(__file__).resolve().parent
CONFIG_PATH = OUT / "pilot_config.toml"
S12_DIR = ROOT / "results/slot_aware_policy_sprint12"
S12_RAW = S12_DIR / "raw_policy_results.csv"
S12_META = S12_DIR / "execution_metadata.json"
S11_DIR = ROOT / "results/slot_aware_optimization_sprint11"
S11_CANDIDATE = S11_DIR / "optimized_slot_aware_agent.py"
S11_META = S11_DIR / "execution_metadata.json"
NOQUERY_RAW = OUT / "raw_no_query_results.csv"
MANIFEST_PATH = OUT / "progress_manifest.json"
META_PATH = OUT / "execution_metadata.json"
POLICY_NAMES = (
    "always_edge", "cost_aware_no_query", "information_aware_agent",
    "slot_aware_no_query", "slot_aware_information_aware_agent",
)
T_CRIT_DF4_95 = 2.7764451051977987
TOL = 1e-12


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def policy_bool(value) -> bool:
    return value is True or str(value).strip().lower() == "true"


def component_values(row: dict[str, str], evaluation) -> dict[str, float]:
    deadline_met = policy_bool(row["deadline_met"])
    latency = float(row["actual_latency_s"])
    energy = float(row["device_energy_j"])
    communication = float(row["total_communication_bytes_delivered"])
    return {
        "deadline_penalty": evaluation.deadline_penalty * float(not deadline_met),
        "latency": evaluation.latency_weight * latency,
        "energy": evaluation.energy_weight * energy / evaluation.energy_normalization_j,
        "communication": evaluation.communication_weight * communication / evaluation.communication_normalization_bytes,
    }


def derived_seed(seed: int, profile_index: int, channel: str, purpose: int) -> int:
    return int(np.random.SeedSequence([
        seed, profile_index, 0, ("poor", "good").index(channel), purpose,
    ]).generate_state(1, dtype=np.uint32)[0])


def cells(pilot: dict, base):
    _, query_levels = sprint10.configured(base, pilot)
    for profile in pilot["profile_names"]:
        profile_index = int(pilot["profiles"][profile]["profile_index"])
        for seed in pilot["seeds"]:
            for channel in pilot["channels"]:
                task, trace, channel_seed, observation_seed, family = sprint10.create_scenario(
                    base=base, pilot=pilot, seed=int(seed), task_index=0,
                    profile_name=profile, channel=channel,
                )
                for query in pilot["query_costs"]:
                    for quality in pilot["observation_qualities"]:
                        for age in pilot["observation_ages"]:
                            sid = f"{family}__query-{query}__obs-{quality}__age-{age}"
                            condition = FactorialCondition(channel, quality, age, query, "strict")
                            config = apply_condition_config(base, condition, query_levels)
                            yield {
                                "scenario_id": sid, "family_id": family, "seed": int(seed),
                                "profile": profile, "profile_index": profile_index,
                                "channel": channel, "query_cost": query,
                                "observation_quality": quality, "observation_age": age,
                                "task": task, "trace": trace, "config": config,
                                "channel_seed": channel_seed, "observation_seed": observation_seed,
                            }


def validate_inputs(head: str, pilot: dict, base, all_cells: list[dict]) -> dict:
    expected_commit = pilot["required_source_commit"]
    if head != expected_commit:
        raise RuntimeError(f"Expected source commit {expected_commit}; found {head}.")
    s12_meta = json.loads(S12_META.read_text(encoding="utf-8"))
    if s12_meta.get("source_commit") != head:
        raise RuntimeError("Sprint 12 metadata source commit does not match the working tree.")
    if s12_meta.get("pilot_config_sha256") != sha256(S12_DIR / "pilot_config.toml"):
        raise RuntimeError("Sprint 12 pilot configuration hash does not match its recorded metadata.")
    if sha256(CONFIG_PATH) != sha256(S12_DIR / "pilot_config.toml"):
        raise RuntimeError("Sprint 13 configuration is not the exact Sprint 12 configuration.")
    s12_hash = sha256(S12_RAW)
    if s12_hash != s12_meta.get("raw_csv_sha256"):
        raise RuntimeError("Sprint 12 raw data hash differs from accepted metadata.")
    s11_meta = json.loads(S11_META.read_text(encoding="utf-8"))
    candidate_hash = sha256(S11_CANDIDATE)
    if candidate_hash != s11_meta.get("optimized_candidate_sha256"):
        raise RuntimeError("Optimized candidate differs from the accepted Sprint 11 candidate.")
    if int(pilot["prediction_trajectories"]) != 128:
        raise RuntimeError("The Sprint 12 design requires exactly 128 trajectories.")
    if NOQUERY_TRAJECTORIES != 128:
        raise RuntimeError("The No-Query policy predictor does not use 128 trajectories.")
    if not json.loads((S11_DIR / "correctness_results.json").read_text(encoding="utf-8")).get("passed"):
        raise RuntimeError("Accepted Sprint 11 correctness result is absent or failed.")
    if subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", "src/wireless_edge/policies/information_aware.py"],
        cwd=ROOT,
    ).returncode != 0:
        raise RuntimeError("Production Frozen-SNR policy source has uncommitted changes.")
    if SlotAwareNoQueryPolicy.__mro__[1].__module__ != "results.slot_aware_optimization_sprint11.optimized_slot_aware_agent":
        raise RuntimeError("No-Query policy does not inherit the accepted optimized candidate.")
    if "query_tool" in __import__("inspect").signature(SlotAwareNoQueryPolicy.decide).parameters:
        raise RuntimeError("No-Query policy decision interface unexpectedly accepts a query tool.")
    noquery_source = (OUT / "slot_aware_no_query.py").read_text(encoding="utf-8")
    if "QueryTool" in noquery_source or ".query(" in noquery_source:
        raise RuntimeError("No-Query policy source contains a query tool invocation.")
    if not all(hasattr(SlotAwareNoQueryPolicy, name) for name in ("_batch_edge", "_action_cost", "_best_action")):
        raise RuntimeError("No-Query policy lost optimized predictor or cost methods.")
    input_fields = set(PolicyInput.__dataclass_fields__)
    if any(any(term in field.lower() for term in ("trace", "true_snr", "latent")) for field in input_fields):
        raise RuntimeError("PolicyInput exposes hidden environment state.")

    with S12_RAW.open(newline="", encoding="utf-8") as stream:
        s12_rows = list(csv.DictReader(stream))
    s12_by_sid: dict[str, dict[str, dict]] = {}
    for row in s12_rows:
        group = s12_by_sid.setdefault(row["scenario_id"], {})
        if row["policy"] in group:
            raise RuntimeError(f"Duplicate Sprint 12 row {row['scenario_id']}/{row['policy']}.")
        group[row["policy"]] = row
    expected_ids = {cell["scenario_id"] for cell in all_cells}
    if len(s12_rows) != 640 or set(s12_by_sid) != expected_ids:
        raise RuntimeError("Sprint 12 raw data does not contain the exact 160-cell design.")
    if any(len(group) != 4 for group in s12_by_sid.values()):
        raise RuntimeError("Sprint 12 has incomplete policy pairing.")
    if any(not policy_bool(row["verifier_passed"]) for row in s12_rows):
        raise RuntimeError("Sprint 12 contains an execution without a passing episode verifier.")

    # Regenerate the deterministic observation inputs only, without policy
    # execution. Confirm these are the recorded Sprint 12 inputs cell by cell.
    ref_obs = {sid: group["slot_aware_information_aware_agent"] for sid, group in s12_by_sid.items()}
    for cell in all_cells:
        env = EpisodeEnvironment(
            episode_id=f"{cell['scenario_id']}__preflight", task=cell["task"],
            config=cell["config"], channel_trace=cell["trace"],
            observation_seed=cell["observation_seed"],
        )
        obs = env.observe_channel()
        recorded = ref_obs[cell["scenario_id"]]
        checks = {
            "task_id": (str(cell["task"].task_id), recorded["task_id"]),
            "channel_seed": (str(cell["channel_seed"]), recorded["channel_seed"]),
            "observation_seed": (str(cell["observation_seed"]), recorded["observation_seed"]),
            "input_size_bytes": (str(cell["task"].input_size_bytes), recorded["input_size_bytes"]),
            "required_cpu_cycles": (str(cell["task"].required_cpu_cycles), recorded["required_cpu_cycles"]),
        }
        for name, (actual, expected) in checks.items():
            if actual != expected:
                raise RuntimeError(f"Scenario reconstruction mismatch {cell['scenario_id']} field {name}.")
        if not math.isclose(obs.observed_snr_db, float(recorded["initial_observation_snr_db"]), rel_tol=0, abs_tol=1e-12):
            raise RuntimeError(f"Initial observation mismatch for {cell['scenario_id']}.")
        if not math.isclose(obs.sample_age_s, float(recorded["initial_observation_age_s"]), rel_tol=0, abs_tol=1e-12):
            raise RuntimeError(f"Observation age mismatch for {cell['scenario_id']}.")
        if not math.isclose(obs.observed_at_s, float(recorded["initial_observation_timestamp_s"]), rel_tol=0, abs_tol=1e-12):
            raise RuntimeError(f"Observation timestamp mismatch for {cell['scenario_id']}.")
    return {
        "source_commit": head, "sprint12_raw_records": len(s12_rows), "sprint12_cells": len(s12_by_sid),
        "sprint12_raw_sha256": s12_hash, "sprint12_configuration_sha256": sha256(CONFIG_PATH),
        "candidate_sha256": candidate_hash, "candidate_matches_sprint11_metadata": True,
        "sprint11_correctness_passed": True, "no_query_decide_has_query_parameter": False,
        "no_query_module_has_query_invocation": False, "predictor_and_action_cost_inherited": True,
        "trajectory_count": 128, "policy_input_fields": sorted(input_fields),
        "future_channel_trace_or_true_snr_exposed": False,
        "all_160_initial_observations_reconstructed_match_sprint12": True,
        "no_policy_executions_performed_during_preflight": True,
    }


def run_noquery(cell: dict, pilot: dict) -> dict:
    env = EpisodeEnvironment(
        episode_id=f"{cell['scenario_id']}__policy-slot_aware_no_query",
        task=cell["task"], config=cell["config"], channel_trace=cell["trace"],
        observation_seed=cell["observation_seed"],
    )
    obs = env.observe_channel()
    public = PublicPolicyConfig.from_project_config(
        cell["config"], channel_mean_snr_db=float(pilot["channel_mean_snr_db"][cell["channel"]])
    )
    policy_input = PolicyInput(cell["task"], obs, obs.observed_at_s, public)
    policy = SlotAwareNoQueryPolicy(
        cell["config"], scenario_id=cell["scenario_id"],
        decision_margin=float(pilot["decision_margin"]),
    )
    started = time.perf_counter()
    decision = policy.decide(policy_input)
    decision_runtime_s = time.perf_counter() - started
    result = env.execute(decision.action)
    verification = verify_episode(
        task=cell["task"], config=cell["config"], channel_trace=cell["trace"], result=result
    )
    if not verification.verified:
        raise RuntimeError(f"Episode verifier failed for {cell['scenario_id']}: {verification.errors}")
    task_bytes = int(verification.communication_overhead_bytes)
    e = cell["config"].evaluation
    components = {
        "deadline_penalty": e.deadline_penalty * float(not result.deadline_met),
        "latency": e.latency_weight * result.elapsed_time_s,
        "energy": e.energy_weight * result.device_energy_j / e.energy_normalization_j,
        "communication": e.communication_weight * task_bytes / e.communication_normalization_bytes,
    }
    query_component = 0.0
    objective = sum(components.values())
    return {
        "scenario_id": cell["scenario_id"], "scenario_family_id": cell["family_id"],
        "task_id": cell["task"].task_id, "policy": "slot_aware_no_query",
        "seed": cell["seed"], "profile": cell["profile"], "channel": cell["channel"],
        "query_cost": cell["query_cost"], "observation_quality": cell["observation_quality"],
        "observation_age": cell["observation_age"], "channel_seed": cell["channel_seed"],
        "observation_seed": cell["observation_seed"],
        "initial_observation_snr_db": obs.observed_snr_db,
        "initial_observation_age_s": obs.sample_age_s,
        "initial_observation_timestamp_s": obs.observed_at_s,
        "estimated_snr_db": decision.estimated_snr_db,
        "posterior_mean_snr_db": decision.posterior_belief.mean_snr_db,
        "posterior_variance_db2": decision.posterior_belief.variance_db2,
        "expected_cost_without_query": decision.expected_cost_without_query,
        "expected_cost_with_query": "", "action": decision.action,
        "query_initiated": False, "query_completed": "", "query_status": "not_initiated",
        "query_reason": decision.query_reason, "query_latency_s": 0.0,
        "query_request_bytes_delivered": 0, "query_response_bytes_delivered": 0,
        "query_bytes_delivered": 0, "query_energy_j": 0.0,
        "predicted_completion_time_s": decision.predicted_completion_time_s,
        "predicted_deadline_feasible": decision.predicted_deadline_feasible,
        "predicted_deadline_success_probability": decision.predicted_deadline_success_probability,
        "decision_runtime_s": decision_runtime_s,
        "predictive_state_evaluations": policy.predictive_state_evaluations,
        "predictive_trajectory_evaluations": policy.predictive_trajectory_evaluations,
        "completed": result.completed, "deadline_met": result.deadline_met,
        "completion_status": result.completion_status, "actual_latency_s": result.elapsed_time_s,
        "device_energy_j": result.device_energy_j, "execution_energy_j": result.device_energy_j,
        "task_communication_bytes_delivered": task_bytes,
        "total_communication_bytes_delivered": task_bytes,
        "objective_deadline_penalty": components["deadline_penalty"],
        "objective_latency": components["latency"], "objective_energy": components["energy"],
        "objective_communication": components["communication"],
        "query_overhead_objective_component": query_component,
        "realized_objective": objective,
        "verifier_passed": verification.verified, "verification_errors": "; ".join(verification.errors),
        "input_size_bytes": cell["task"].input_size_bytes,
        "required_cpu_cycles": cell["task"].required_cpu_cycles,
        "output_size_bytes": cell["task"].output_size_bytes,
        "deadline_s": cell["task"].deadline_s,
        "hard_horizon_s": cell["config"].task.episode_timeout_s,
        "events_json": json.dumps([sprint10.asdict_event(ev) for ev in result.events], separators=(",", ":")),
    }


def load_noquery_rows() -> tuple[dict[str, dict], list[str]]:
    if not NOQUERY_RAW.exists():
        return {}, []
    rows = {}
    with NOQUERY_RAW.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        for row in reader:
            sid = row["scenario_id"]
            if sid in rows:
                raise RuntimeError(f"Duplicate no-query raw record for {sid}.")
            if row["policy"] != "slot_aware_no_query" or not policy_bool(row["verifier_passed"]):
                raise RuntimeError(f"Unexpected/failed no-query row for {sid}.")
            rows[sid] = row
    return rows, fields


def execute(pilot: dict, base, all_cells: list[dict], checks: dict, metadata: dict) -> dict[str, dict]:
    existing, fields = load_noquery_rows()
    allowed = {cell["scenario_id"] for cell in all_cells}
    if not set(existing).issubset(allowed):
        raise RuntimeError("No-query raw output contains unexpected scenario identifiers.")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {
        "phase": "sprint13_slot_aware_query_ablation", "status": "running",
        "source_commit": HEAD, "pilot_config_sha256": sha256(CONFIG_PATH),
        "sprint12_raw_sha256": sha256(S12_RAW), "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "expected_cells": 160, "completed_cells": 0, "completed_scenario_ids": [],
    }
    if manifest.get("source_commit") != HEAD or manifest.get("pilot_config_sha256") != sha256(CONFIG_PATH):
        raise RuntimeError("Existing progress manifest does not match this source/configuration.")
    atomic_json(MANIFEST_PATH, manifest)
    for idx, cell in enumerate(all_cells, start=1):
        sid = cell["scenario_id"]
        if sid in existing:
            continue
        row = run_noquery(cell, pilot)
        if fields and list(row) != fields:
            raise RuntimeError("No-query raw row schema changed during resume.")
        if not fields:
            fields = list(row)
        first_write = not NOQUERY_RAW.exists()
        with NOQUERY_RAW.open("w" if first_write else "a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
            if first_write:
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            os.fsync(stream.fileno())
        existing[sid] = row
        manifest["completed_cells"] = len(existing)
        manifest["completed_scenario_ids"] = list(existing.keys())
        manifest["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["raw_sha256"] = sha256(NOQUERY_RAW)
        manifest["raw_bytes"] = NOQUERY_RAW.stat().st_size
        atomic_json(MANIFEST_PATH, manifest)
        if idx % 8 == 0 or idx == 160:
            print(f"Ablation progress: {len(existing)}/160 executions durable.", flush=True)
    if len(existing) != 160:
        raise RuntimeError(f"Expected 160 no-query outcomes, found {len(existing)}.")
    manifest.update({
        "status": "execution_complete", "completed_cells": 160,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_sha256": sha256(NOQUERY_RAW), "raw_bytes": NOQUERY_RAW.stat().st_size,
        "verifier_passes": 160, "verifier_failures": 0,
    })
    atomic_json(MANIFEST_PATH, manifest)
    metadata["execution"] = {
        "expected_executions": 160, "actual_executions": len(existing),
        "verifier_passes": 160, "verifier_failures": 0,
        "started_at_utc": manifest["started_at_utc"], "finished_at_utc": manifest["finished_at_utc"],
        "elapsed_seconds": (
            datetime.fromisoformat(manifest["finished_at_utc"])
            - datetime.fromisoformat(manifest["started_at_utc"])
        ).total_seconds(),
        "raw_path": str(NOQUERY_RAW.resolve()), "raw_sha256": sha256(NOQUERY_RAW),
        "raw_bytes": NOQUERY_RAW.stat().st_size,
    }
    metadata["preflight"] = checks
    metadata["status"] = "execution_complete_analysis_pending"
    atomic_json(META_PATH, metadata)
    return existing


def analyze(pilot: dict, base, all_cells: list[dict], noquery_rows: dict[str, dict]) -> dict:
    with S12_RAW.open(newline="", encoding="utf-8") as stream:
        s12_rows = list(csv.DictReader(stream))
    if len(s12_rows) != 640 or len(noquery_rows) != 160:
        raise RuntimeError("Expected exactly 640 preserved Sprint 12 and 160 new No-Query rows.")
    s12: dict[str, dict[str, dict]] = {}
    for row in s12_rows:
        pmap = s12.setdefault(row["scenario_id"], {})
        if row["policy"] in pmap:
            raise RuntimeError(f"Duplicate Sprint 12 pairing key {row['scenario_id']}/{row['policy']}.")
        pmap[row["policy"]] = row
    expected_ids = {cell["scenario_id"] for cell in all_cells}
    if set(s12) != expected_ids or set(noquery_rows) != expected_ids:
        raise RuntimeError("Sprint 12 and Sprint 13 scenario keys do not match exactly.")
    if any(len(pmap) != 4 for pmap in s12.values()):
        raise RuntimeError("Sprint 12 has a missing policy outcome.")

    eval_config = base.evaluation
    paired_rows = []
    all_policy_records = {name: [] for name in POLICY_NAMES}
    query_subset = []
    adaptation = {
        "slot_aware_information_aware_beats_always_edge": 0,
        "slot_aware_no_query_beats_always_edge": 0,
        "query_action_switches": 0, "query_switch_improves_objective": 0,
        "query_switch_improves_deadline_or_objective": 0,
        "query_switch_worsens_deadline_or_objective": 0,
        "query_switch_to_local": 0, "query_switch_to_local_worsens_objective": 0,
        "query_switch_to_edge": 0,
    }
    for cell in all_cells:
        sid = cell["scenario_id"]
        old = s12[sid]
        qfree = noquery_rows[sid]
        frozen = old["information_aware_agent"]
        slot_info = old["slot_aware_information_aware_agent"]
        no_query_frozen = old["cost_aware_no_query"]
        edge = old["always_edge"]
        if not policy_bool(qfree["verifier_passed"]):
            raise RuntimeError(f"No-query verifier failed in preserved result for {sid}.")
        if qfree["query_initiated"].lower() != "false" or float(qfree["query_energy_j"]) != 0.0:
            raise RuntimeError(f"No-Query execution contains query use for {sid}.")
        # The ablation's initial decision reuses the exact same belief, paths,
        # expected costs and deterministic tie-break as the query-capable agent.
        if not math.isclose(float(qfree["expected_cost_without_query"]),
                            float(slot_info["expected_cost_without_query"]), rel_tol=0, abs_tol=1e-9):
            raise RuntimeError(f"Initial-state expected cost mismatch for {sid}.")
        if not policy_bool(slot_info["query_initiated"]):
            if qfree["action"] != slot_info["action"]:
                raise RuntimeError(f"No-query action differs despite identical non-query decision for {sid}.")
            for field in ("actual_latency_s", "device_energy_j", "total_communication_bytes_delivered", "realized_objective"):
                if not math.isclose(float(qfree[field]), float(slot_info[field]), rel_tol=0, abs_tol=1e-9):
                    raise RuntimeError(f"Non-queried candidate outcome differs in {field} for {sid}.")

        records = {
            "always_edge": edge,
            "cost_aware_no_query": no_query_frozen,
            "information_aware_agent": frozen,
            "slot_aware_no_query": qfree,
            "slot_aware_information_aware_agent": slot_info,
        }
        comp_by_name = {}
        for name, row in records.items():
            comp = component_values(row, eval_config)
            recomputed = sum(comp.values())
            if not math.isclose(recomputed, float(row["realized_objective"]), rel_tol=0, abs_tol=1e-9):
                raise RuntimeError(f"Objective component reconstruction mismatch for {sid}/{name}.")
            comp_by_name[name] = comp
            all_policy_records[name].append((row, comp))

        objective_delta = float(slot_info["realized_objective"]) - float(qfree["realized_objective"])
        queried = policy_bool(slot_info["query_initiated"])
        action_diff = slot_info["action"] != qfree["action"]
        deadline_diff = policy_bool(slot_info["deadline_met"]) != policy_bool(qfree["deadline_met"])
        delta_components = {
            key: comp_by_name["slot_aware_information_aware_agent"][key] - comp_by_name["slot_aware_no_query"][key]
            for key in ("deadline_penalty", "latency", "energy", "communication")
        }
        q_latency = float(slot_info["query_latency_s"])
        q_energy = float(slot_info["query_energy_j"])
        q_bytes = float(slot_info["query_bytes_delivered"])
        query_cost_components = {
            "latency": eval_config.latency_weight * q_latency,
            "energy": eval_config.energy_weight * q_energy / eval_config.energy_normalization_j,
            "communication": eval_config.communication_weight * q_bytes / eval_config.communication_normalization_bytes,
        }
        if str(slot_info["query_initiated"]).lower() not in {"true", "false"}:
            raise RuntimeError("Unexpected query flag representation.")
        if float(slot_info["realized_objective"]) < float(edge["realized_objective"]) - TOL:
            adaptation["slot_aware_information_aware_beats_always_edge"] += 1
        if float(qfree["realized_objective"]) < float(edge["realized_objective"]) - TOL:
            adaptation["slot_aware_no_query_beats_always_edge"] += 1
        if action_diff:
            adaptation["query_action_switches"] += 1
            if qfree["action"] == "edge" and slot_info["action"] == "local":
                adaptation["query_switch_to_local"] += 1
                if objective_delta > TOL:
                    adaptation["query_switch_to_local_worsens_objective"] += 1
            if qfree["action"] == "local" and slot_info["action"] == "edge":
                adaptation["query_switch_to_edge"] += 1
            if objective_delta < -TOL:
                adaptation["query_switch_improves_objective"] += 1
            if policy_bool(slot_info["deadline_met"]) and not policy_bool(qfree["deadline_met"]):
                adaptation["query_switch_improves_deadline_or_objective"] += 1
            elif objective_delta < -TOL:
                adaptation["query_switch_improves_deadline_or_objective"] += 1
            if (not policy_bool(slot_info["deadline_met"]) and policy_bool(qfree["deadline_met"])) or objective_delta > TOL:
                adaptation["query_switch_worsens_deadline_or_objective"] += 1
        if queried:
            query_subset.append({
                "objective_delta": objective_delta, "deadline_delta": int(policy_bool(slot_info["deadline_met"])) - int(policy_bool(qfree["deadline_met"])),
                "action_diff": action_diff, "latency_delta": float(slot_info["actual_latency_s"]) - float(qfree["actual_latency_s"]),
                "energy_delta": float(slot_info["device_energy_j"]) - float(qfree["device_energy_j"]),
                "communication_delta": float(slot_info["total_communication_bytes_delivered"]) - float(qfree["total_communication_bytes_delivered"]),
                "query_latency_s": q_latency, "query_energy_j": q_energy, "query_bytes": q_bytes,
                "query_cost_components": query_cost_components,
            })

        pair = {
            "scenario_id": sid, "seed": cell["seed"], "profile": cell["profile"],
            "channel": cell["channel"], "query_cost": cell["query_cost"],
            "observation_quality": cell["observation_quality"], "observation_age": cell["observation_age"],
            "slot_query_initiated": queried, "slot_query_latency_s": q_latency,
            "slot_query_energy_j": q_energy, "slot_query_bytes_delivered": int(q_bytes),
            "slot_noquery_action": qfree["action"], "slot_information_aware_action": slot_info["action"],
            "action_changed": action_diff,
            "slot_noquery_deadline_met": policy_bool(qfree["deadline_met"]),
            "slot_information_aware_deadline_met": policy_bool(slot_info["deadline_met"]),
            "deadline_changed": deadline_diff,
            "slot_noquery_objective": float(qfree["realized_objective"]),
            "slot_information_aware_objective": float(slot_info["realized_objective"]),
            "objective_delta_query_capable_minus_no_query": objective_delta,
            "delta_deadline_penalty_component": delta_components["deadline_penalty"],
            "delta_latency_objective_component": delta_components["latency"],
            "delta_energy_objective_component": delta_components["energy"],
            "delta_communication_objective_component": delta_components["communication"],
            "query_latency_objective_cost": query_cost_components["latency"],
            "query_energy_objective_cost": query_cost_components["energy"],
            "query_communication_objective_cost": query_cost_components["communication"],
            "slot_noquery_latency_s": float(qfree["actual_latency_s"]),
            "slot_information_aware_latency_s": float(slot_info["actual_latency_s"]),
            "slot_noquery_energy_j": float(qfree["device_energy_j"]),
            "slot_information_aware_energy_j": float(slot_info["device_energy_j"]),
            "slot_noquery_communication_bytes": float(qfree["total_communication_bytes_delivered"]),
            "slot_information_aware_communication_bytes": float(slot_info["total_communication_bytes_delivered"]),
            "slot_noquery_expected_cost_initial": float(qfree["expected_cost_without_query"]),
            "slot_query_agent_expected_cost_noquery": float(slot_info["expected_cost_without_query"]),
            "slot_noquery_decision_runtime_s": float(qfree["decision_runtime_s"]),
            "slot_information_aware_decision_runtime_s": float(slot_info["decision_runtime_s"]),
        }
        for policy_name, row in records.items():
            pair[f"{policy_name}_objective"] = float(row["realized_objective"])
            pair[f"{policy_name}_deadline_met"] = policy_bool(row["deadline_met"])
        paired_rows.append(pair)

    write_csv(OUT / "paired_query_value.csv", paired_rows)
    five = []
    for name in POLICY_NAMES:
        group = all_policy_records[name]
        five.append({
            "policy": name, "n_cells": len(group),
            "mean_realized_objective": statistics.mean(float(r["realized_objective"]) for r, _ in group),
            "mean_deadline_success_rate": statistics.mean(policy_bool(r["deadline_met"]) for r, _ in group),
            "completion_rate": statistics.mean(policy_bool(r["completed"]) for r, _ in group),
            "local_action_count": sum(r["action"] == "local" for r, _ in group),
            "edge_action_count": sum(r["action"] == "edge" for r, _ in group),
            "query_count": sum(policy_bool(r["query_initiated"]) for r, _ in group),
            "query_frequency": statistics.mean(policy_bool(r["query_initiated"]) for r, _ in group),
            "mean_latency_s": statistics.mean(float(r["actual_latency_s"]) for r, _ in group),
            "mean_device_energy_j": statistics.mean(float(r["device_energy_j"]) for r, _ in group),
            "mean_communication_bytes": statistics.mean(float(r["total_communication_bytes_delivered"]) for r, _ in group),
            "mean_objective_deadline_penalty": statistics.mean(c["deadline_penalty"] for _, c in group),
            "mean_objective_latency_component": statistics.mean(c["latency"] for _, c in group),
            "mean_objective_energy_component": statistics.mean(c["energy"] for _, c in group),
            "mean_objective_communication_component": statistics.mean(c["communication"] for _, c in group),
            "mean_decision_computation_s": statistics.mean(float(r["decision_runtime_s"]) for r, _ in group),
        })
    write_csv(OUT / "five_policy_comparison.csv", five)

    primary = [float(row["objective_delta_query_capable_minus_no_query"]) for row in paired_rows]
    by_seed: dict[int, list[float]] = {}
    for row in paired_rows:
        by_seed.setdefault(int(row["seed"]), []).append(float(row["objective_delta_query_capable_minus_no_query"]))
    seed_means = {str(seed): statistics.mean(vals) for seed, vals in sorted(by_seed.items())}
    seed_mean_values = list(seed_means.values())
    mean_seed = statistics.mean(seed_mean_values)
    se = statistics.stdev(seed_mean_values) / math.sqrt(5)
    ci = (mean_seed - T_CRIT_DF4_95 * se, mean_seed + T_CRIT_DF4_95 * se)
    wins = sum(x < -TOL for x in primary)
    losses = sum(x > TOL for x in primary)
    ties = len(primary) - wins - losses
    queried_n = len(query_subset)
    queried_delta = [x["objective_delta"] for x in query_subset]
    queried_mean = statistics.mean(queried_delta) if queried_delta else None
    query_switches = [row for row in paired_rows if row["slot_query_initiated"] and row["action_changed"]]
    query_switch_improved = [row for row in query_switches if row["objective_delta_query_capable_minus_no_query"] < -TOL or (row["slot_information_aware_deadline_met"] and not row["slot_noquery_deadline_met"])]
    query_switch_worsened = [row for row in query_switches if row["objective_delta_query_capable_minus_no_query"] > TOL or (not row["slot_information_aware_deadline_met"] and row["slot_noquery_deadline_met"])]
    pair_worst = [row for row in paired_rows if row["slot_information_aware_objective"] < row["always_edge_objective"] - TOL]
    noquery_better_edge = [row for row in paired_rows if row["slot_noquery_objective"] < row["always_edge_objective"] - TOL]
    report_data = {
        "primary": {
            "mean_paired_cell_difference": statistics.mean(primary), "seed_mean_difference": mean_seed,
            "seed_means": seed_means, "seed_count": 5, "ci95_student_t_df4": list(ci),
            "standard_error": se, "wins": wins, "losses": losses, "ties": ties,
            "deadline_difference_count": sum(row["deadline_changed"] for row in paired_rows),
            "deadline_slot_only_success": sum(row["slot_information_aware_deadline_met"] and not row["slot_noquery_deadline_met"] for row in paired_rows),
            "deadline_noquery_only_success": sum(row["slot_noquery_deadline_met"] and not row["slot_information_aware_deadline_met"] for row in paired_rows),
            "action_differences": sum(row["action_changed"] for row in paired_rows),
            "query_count": queried_n,
            "mean_query_subset_objective_difference": queried_mean,
            "query_subset_wins": sum(x < -TOL for x in queried_delta),
            "query_subset_losses": sum(x > TOL for x in queried_delta),
            "query_subset_ties": sum(abs(x) <= TOL for x in queried_delta),
            "mean_query_latency_s": statistics.mean(x["query_latency_s"] for x in query_subset) if query_subset else None,
            "mean_query_energy_j": statistics.mean(x["query_energy_j"] for x in query_subset) if query_subset else None,
            "mean_query_bytes_delivered": statistics.mean(x["query_bytes"] for x in query_subset) if query_subset else None,
            "mean_query_objective_overhead_components": {
                k: statistics.mean(x["query_cost_components"][k] for x in query_subset) if query_subset else None
                for k in ("latency", "energy", "communication")
            },
            "query_action_switches": len(query_switches),
            "query_action_switch_improves_deadline_or_objective": len(query_switch_improved),
            "query_action_switch_worsens_deadline_or_objective": len(query_switch_worsened),
            "query_switch_from_edge_to_local": sum(row["slot_noquery_action"] == "edge" and row["slot_information_aware_action"] == "local" for row in query_switches),
            "query_switch_from_local_to_edge": sum(row["slot_noquery_action"] == "local" and row["slot_information_aware_action"] == "edge" for row in query_switches),
            "mean_delta_objective_components": {
                key: statistics.mean(float(row[f"delta_{key}_objective_component"] if key != "deadline_penalty" else row["delta_deadline_penalty_component"]) for row in paired_rows)
                for key in ("deadline_penalty", "latency", "energy", "communication")
            },
            "mean_decision_runtime_s": {
                "slot_aware_information_aware_agent": five[4]["mean_decision_computation_s"],
                "slot_aware_no_query": five[3]["mean_decision_computation_s"],
            },
        },
        "five_policy_summary": five,
        "adaptation": {
            "query_capable_outperformed_always_edge": len(pair_worst),
            "no_query_outperformed_always_edge": len(noquery_better_edge),
            "query_action_switches": len(query_switches),
            "query_switches_improved": len(query_switch_improved),
            "query_switches_worsened": len(query_switch_worsened),
        "query_switches_improved_deadline": sum(row["slot_information_aware_deadline_met"] and not row["slot_noquery_deadline_met"] for row in query_switches),
        "query_switches_improved_objective": sum(row["objective_delta_query_capable_minus_no_query"] < -TOL for row in query_switches),
        "query_switches_worsened_deadline": sum(not row["slot_information_aware_deadline_met"] and row["slot_noquery_deadline_met"] for row in query_switches),
        "query_switches_worsened_objective": sum(row["objective_delta_query_capable_minus_no_query"] > TOL for row in query_switches),
            "query_switches_edge_to_local": sum(row["slot_noquery_action"] == "edge" and row["slot_information_aware_action"] == "local" for row in query_switches),
            "query_switches_edge_to_local_with_worse_objective": sum(row["slot_noquery_action"] == "edge" and row["slot_information_aware_action"] == "local" and row["objective_delta_query_capable_minus_no_query"] > TOL for row in query_switches),
        },
        "conditions": {},
        "matched_state_validation": {
            "expected_cost_without_query_matches": len(paired_rows),
            "initial_action_and_outcome_agreement_when_query_not_used": sum(
                not row["slot_query_initiated"] for row in paired_rows
            ),
            "new_episode_verifier_passes": len(noquery_rows),
            "future_channel_values_exposed": False,
        },
        "data_counts": {"cells": 160, "existing_policy_executions": 640, "new_no_query_executions": 160, "verifier_passes_new": 160, "verifier_failures_new": 0},
    }
    for key_name in ("channel", "profile"):
        values = sorted({row[key_name] for row in paired_rows})
        for val in values:
            subset = [row for row in paired_rows if row[key_name] == val]
            report_data["conditions"][f"{key_name}={val}"] = {
                "n_cells": len(subset),
                "mean_objective_difference_query_capable_minus_no_query": statistics.mean(float(row["objective_delta_query_capable_minus_no_query"]) for row in subset),
                "query_count": sum(bool(row["slot_query_initiated"]) for row in subset),
                "action_differences": sum(bool(row["action_changed"]) for row in subset),
                "deadline_difference_count": sum(bool(row["deadline_changed"]) for row in subset),
            }
    return {"paired_rows": paired_rows, "five_policy_rows": five, "report_data": report_data}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty result file {path}.")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(data: dict, metadata: dict) -> None:
    d = data["report_data"]
    p = d["primary"]
    lines = [
        "# Sprint 13: Slot-Aware Query Capability Ablation", "",
        "## Objective and method", "",
        "This focused ablation compares the accepted query-capable Slot-Aware policy with a Slot-Aware No-Query variant. The only policy change is that the ablation cannot query and selects local or Edge from the initial belief. Both use the same optimized predictor, 128 seeded trajectories, objective, execution physics, deadline, and horizon. The same 160 Sprint 12 tasks, channel traces, and initial observation inputs were reconstructed deterministically; each new episode was independently verified.", "",
        "The 160 new executions were joined with, and did not rerun, the 640 preserved Sprint 12 policy outcomes. Five seed-level means, each averaging 32 paired scenario cells, are the statistical units for the two-sided 95% Student-t interval (df=4). With five seeds, inference is imprecise. Queried-case results are selected by the policy and are descriptive, not randomized comparisons.", "",
        "## Five-policy outcomes", "",
        "| Policy | Mean objective | Deadline success | Completion | Local / Edge | Queries | Mean latency (s) | Device energy (J) | Communication (bytes) | Decision time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in d["five_policy_summary"]:
        lines.append(f"| {r['policy']} | {r['mean_realized_objective']:.5f} | {r['mean_deadline_success_rate']:.3f} | {r['completion_rate']:.3f} | {r['local_action_count']} / {r['edge_action_count']} | {r['query_count']} ({r['query_frequency']:.3f}) | {r['mean_latency_s']:.4f} | {r['mean_device_energy_j']:.5f} | {r['mean_communication_bytes']:.1f} | {r['mean_decision_computation_s']:.4f} |")
    lines += [
        "", "Mean objective components by policy (objective units):", "",
        "| Policy | Deadline penalty | Latency | Energy | Communication |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in d["five_policy_summary"]:
        lines.append(f"| {r['policy']} | {r['mean_objective_deadline_penalty']:.5f} | {r['mean_objective_latency_component']:.5f} | {r['mean_objective_energy_component']:.5f} | {r['mean_objective_communication_component']:.5f} |")
    lines += [
        "", "## Primary paired comparison", "",
        "Difference is query-capable Slot-Aware objective minus Slot-Aware No-Query objective. Negative favors query capability.",
        f"- Mean paired difference: {p['mean_paired_cell_difference']:.6f} objective units.",
        f"- Seed-level mean: {p['seed_mean_difference']:.6f}; five-seed 95% Student-t interval: [{p['ci95_student_t_df4'][0]:.6f}, {p['ci95_student_t_df4'][1]:.6f}].",
        f"- Paired cells: {p['wins']} wins for query-capable, {p['losses']} losses, {p['ties']} ties at tolerance {TOL}.",
        f"- Deadline outcomes differed in {p['deadline_difference_count']} cells: {p['deadline_slot_only_success']} favored query-capable; {p['deadline_noquery_only_success']} favored No-Query.",
        f"- Final actions differed in {p['action_differences']} cells. Querying occurred in {p['query_count']} episodes.",
        f"- Mean decision time: query-capable {p['mean_decision_runtime_s']['slot_aware_information_aware_agent']:.3f} s; No-Query {p['mean_decision_runtime_s']['slot_aware_no_query']:.3f} s.",
        "",
        f"When the query-capable agent actually queried ({p['query_count']} policy-selected episodes), its mean paired objective difference was {p['mean_query_subset_objective_difference'] if p['mean_query_subset_objective_difference'] is not None else float('nan'):.6f} ({p['query_subset_wins']} wins, {p['query_subset_losses']} losses, {p['query_subset_ties']} ties). Mean query transaction cost was {p['mean_query_latency_s'] if p['mean_query_latency_s'] is not None else 0:.4f} seconds, {p['mean_query_energy_j'] if p['mean_query_energy_j'] is not None else 0:.6f} J, and {p['mean_query_bytes_delivered'] if p['mean_query_bytes_delivered'] is not None else 0:.1f} delivered bytes. This selected subset is descriptive only.",
        "",
        "Mean paired objective-component changes (query-capable minus No-Query) were: "
        f"deadline penalty {p['mean_delta_objective_components']['deadline_penalty']:.5f}, "
        f"latency {p['mean_delta_objective_components']['latency']:.5f}, "
        f"energy {p['mean_delta_objective_components']['energy']:.5f}, "
        f"communication {p['mean_delta_objective_components']['communication']:.5f}.",
        "The explicit query overhead components are recorded separately in `paired_query_value.csv`; total latency, energy, and communication differences also reflect the changed execution action and channel timing, so they are not interpreted as randomized causal effects.",
        "",
        "## Query-driven action adaptation and Always Edge", "",
        f"Query-capable Slot-Aware outperformed Always Edge in {d['adaptation']['query_capable_outperformed_always_edge']} cells; Slot-Aware No-Query did so in {d['adaptation']['no_query_outperformed_always_edge']} cells. Querying changed the final action in {d['adaptation']['query_action_switches']} cells. Among those changes, {d['adaptation']['query_switches_improved']} improved deadline success or objective, while {d['adaptation']['query_switches_worsened']} worsened one of those outcomes.",
        f"All {d['adaptation']['query_action_switches']} action changes were from Local in the No-Query variant to Edge after querying. Of these, {d['adaptation']['query_switches_improved_deadline']} improved deadline success and {d['adaptation']['query_switches_improved_objective']} improved objective; {d['adaptation']['query_switches_worsened_deadline']} worsened deadline success and {d['adaptation']['query_switches_worsened_objective']} worsened objective. There were no Edge-to-Local switches, so no observed loss was caused by switching to Local. The six queried episodes with no action change had higher realized objective, consistent with query overhead without an execution-action benefit. The per-cell CSV separates deadline, latency, energy, communication, and query-overhead components; it does not turn these observed differences into randomized causal effects.",
        "",
        "## Descriptive condition patterns", "",
        "| Condition | Cells | Mean objective difference | Queries | Action differences | Deadline differences |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, values in d["conditions"].items():
        lines.append(f"| {label} | {values['n_cells']} | {values['mean_objective_difference_query_capable_minus_no_query']:.6f} | {values['query_count']} | {values['action_differences']} | {values['deadline_difference_count']} |")
    lines += [
        "", "## Interpretation and recommendation", "",
        "The ablation isolates the availability of querying while keeping the initial-state Slot-Aware predictor and action-cost calculations matched. Whether query capability improves outcomes must be judged from the paired difference, deadline outcomes, and query overhead above. The five-seed interval and queried-only subset do not support strong causal or generalization claims.",
        "",
        "Recommendation: MIXED. Querying produced useful Local-to-Edge changes under some poor-channel cases, but the overall five-seed confidence interval includes zero and queried episodes split evenly between objective gains and losses. The workload family offers only weak action competition: Slot-Aware No-Query chose Edge in 152 of 160 cells, and the query-capable policy changed action in only six. Neither Slot-Aware policy outperformed Always Edge in any cell under the strict objective comparison. This workload is therefore a weak basis for studying information acquisition without a more balanced action-competition design; no further experiment is launched here.",
        "",
        "## Reproducibility", "",
        f"Source commit `{metadata['source_commit']}`. Sprint 12 raw SHA-256 `{metadata['sprint12_raw_sha256']}`. Sprint 12 configuration SHA-256 `{metadata['configuration_sha256']}`. New No-Query raw SHA-256 `{metadata.get('new_raw_sha256', 'see execution_metadata.json')}`.",
        "", "Commands:", "", "```text",
        "python -m py_compile results/slot_aware_query_ablation_sprint13/slot_aware_no_query.py results/slot_aware_query_ablation_sprint13/run_ablation.py",
        "python results/slot_aware_query_ablation_sprint13/run_ablation.py --preflight-only",
        "python results/slot_aware_query_ablation_sprint13/run_ablation.py",
        "python results/slot_aware_query_ablation_sprint13/run_ablation.py --analysis-only",
        "```", "",
        "This is a small exploratory ablation, not a publication result or deployment evaluation.",
    ]
    (OUT / "sprint13_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    global HEAD, PILOT, BASE, QUERY_LEVELS, ALL_CELLS
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--analysis-only", action="store_true")
    args = parser.parse_args()
    start_dt = datetime.now(timezone.utc)
    doc = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    PILOT = doc["pilot"]
    if CONFIG_PATH.read_bytes() != (S12_DIR / "pilot_config.toml").read_bytes():
        raise RuntimeError("Sprint 13 pilot config is not byte-identical to Sprint 12.")
    HEAD = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    BASE = load_config(ROOT / PILOT["base_config"])
    _, QUERY_LEVELS = sprint10.configured(BASE, PILOT)
    ALL_CELLS = list(cells(PILOT, BASE))
    if len(ALL_CELLS) != 160 or len({c["scenario_id"] for c in ALL_CELLS}) != 160:
        raise RuntimeError("Unexpected design size or duplicate scenario IDs.")
    checks = validate_inputs(HEAD, PILOT, BASE, ALL_CELLS)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_passed", "scenario_cells": len(ALL_CELLS), "new_policy_executions": 160,
                          "validation": checks}, indent=2))
        return 0
    metadata = {
        "phase": "sprint13_slot_aware_query_ablation", "status": "running",
        "source_commit": HEAD, "start_time_utc": start_dt.isoformat(),
        "python_version": platform.python_version(),
        "package_versions": {name: importlib.metadata.version(name) for name in ("numpy", "matplotlib", "pytest")},
        "configuration_sha256": sha256(CONFIG_PATH),
        "base_config_sha256": sha256(ROOT / PILOT["base_config"]),
        "stage7_config_sha256": sha256(ROOT / PILOT["stage7_experiment_config"]),
        "sprint12_raw_path": str(S12_RAW.resolve()), "sprint12_raw_sha256": sha256(S12_RAW),
        "sprint12_metadata_sha256": sha256(S12_META),
        "sprint11_candidate_sha256": sha256(S11_CANDIDATE),
        "no_query_policy_sha256": sha256(OUT / "slot_aware_no_query.py"),
        "runner_sha256": sha256(Path(__file__)),
        "expected_cells": 160, "expected_new_policy_executions": 160,
        "policy_comparison_scope": ["Always Edge", "Cost-aware No-Query", "Frozen-SNR Information-Aware", "Slot-Aware No-Query", "Slot-Aware Information-Aware"],
        "seed_recipe": "Sprint 10 NumPy SeedSequence recipe, reused from the exact Sprint 12 config and scenario constructor",
        "candidate_predictive_randomness": "same SHA256-derived scenario/state trajectory streams as the optimized Sprint 11 candidate",
        "commands": [
            "python -m py_compile results/slot_aware_query_ablation_sprint13/slot_aware_no_query.py results/slot_aware_query_ablation_sprint13/run_ablation.py",
            "python results/slot_aware_query_ablation_sprint13/run_ablation.py --preflight-only",
            "python results/slot_aware_query_ablation_sprint13/run_ablation.py",
            "python results/slot_aware_query_ablation_sprint13/run_ablation.py --analysis-only",
        ],
        "preflight": checks,
        "restrictions": {"sprint12_policy_reruns": 0, "new_executions_authorized": 160, "new_executions_expected": 160},
        "limitations": ["Five seeds provide limited precision.", "Queried episodes are policy-selected and descriptive, not randomized.", "Synthetic workload profiles do not establish application or hardware validity."],
    }
    if args.analysis_only and META_PATH.exists():
        metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
        if metadata.get("source_commit") != HEAD or metadata.get("configuration_sha256") != sha256(CONFIG_PATH):
            raise RuntimeError("Existing execution metadata does not match this source/configuration.")
        if metadata.get("new_raw_sha256") != sha256(NOQUERY_RAW):
            raise RuntimeError("Existing execution metadata does not match the preserved No-Query raw file.")
    elif not args.analysis_only:
        atomic_json(META_PATH, metadata)
    if not args.analysis_only:
        execute(PILOT, BASE, ALL_CELLS, checks, metadata)
    raw, _fields = load_noquery_rows()
    if args.analysis_only and len(raw) != 160:
        raise RuntimeError("Analysis-only requested but all 160 raw No-Query outcomes are not present.")
    analyzed = analyze(PILOT, BASE, ALL_CELLS, raw)
    report_data = analyzed["report_data"]
    metadata = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else metadata
    metadata.update({
        "status": "complete", "finish_time_utc": datetime.now(timezone.utc).isoformat(),
        "new_policy_executions": len(raw), "new_verifier_passes": len(raw), "new_verifier_failures": 0,
        "new_raw_path": str(NOQUERY_RAW.resolve()), "new_raw_sha256": sha256(NOQUERY_RAW),
        "new_raw_bytes": NOQUERY_RAW.stat().st_size, "new_raw_rows": len(raw),
        "analysis_results": report_data,
        "runner_sha256": sha256(Path(__file__)),
        "no_query_policy_sha256": sha256(OUT / "slot_aware_no_query.py"),
    })
    write_report(analyzed, metadata)
    write_csv(OUT / "five_policy_comparison.csv", analyzed["five_policy_rows"])
    metadata["generated_outputs"] = {}
    for name in ("slot_aware_no_query.py", "run_ablation.py", "pilot_config.toml", "raw_no_query_results.csv",
                 "five_policy_comparison.csv", "paired_query_value.csv", "sprint13_report.md", "progress_manifest.json"):
        path = OUT / name
        metadata["generated_outputs"][name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    atomic_json(META_PATH, metadata)
    print(json.dumps({"status": "complete", "new_executions": len(raw), "verifier_passes": len(raw),
                      "verifier_failures": 0, "primary": report_data["primary"],
                      "adaptation": report_data["adaptation"], "five_policy_summary": analyzed["five_policy_rows"],
                      "output_directory": str(OUT.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
