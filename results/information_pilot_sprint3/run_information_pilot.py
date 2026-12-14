"""Run the authorized, paired Sprint 3 five-policy information pilot."""

from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import tomllib


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from wireless_edge import load_config
from wireless_edge.channel import generate_channel_trace
from wireless_edge.environment import EpisodeEnvironment
from wireless_edge.experiments.scenarios import (
    CHANNEL_MEAN_SNR_DB,
    OBSERVATION_AGE_S,
    OBSERVATION_NOISE_DB,
    FactorialCondition,
    QueryCostLevel,
    apply_condition_config,
)
from wireless_edge.models import Task
from wireless_edge.policies.base import PolicyInput, PublicPolicyConfig
from wireless_edge.policies.baselines import (
    AlwaysEdgePolicy,
    AlwaysLocalPolicy,
    EstimatedCompletionTimePolicy,
)
from wireless_edge.policies.information_aware import InformationAwarePolicy
from wireless_edge.query_tool import QueryTool
from wireless_edge.verification import verify_episode


POLICY_NAMES = (
    "always_local", "always_edge", "estimated_completion_time",
    "cost_aware_no_query", "information_aware_agent",
)
T_CRIT_DF9_95 = 2.2621571627409915


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def derive_seed(seed: int, profile_index: int, task_index: int, purpose: int) -> int:
    return int(np.random.SeedSequence(
        [seed, profile_index, task_index, purpose]
    ).generate_state(1, dtype=np.uint32)[0])


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bool_value(value) -> bool:
    return bool(value)


def objective(config, result, total_delivered_bytes: int) -> float:
    e = config.evaluation
    return (
        e.deadline_penalty * float(not result.deadline_met)
        + e.latency_weight * result.elapsed_time_s
        + e.energy_weight * result.device_energy_j / e.energy_normalization_j
        + e.communication_weight * total_delivered_bytes / e.communication_normalization_bytes
    )


def event_records(result) -> list[dict[str, object]]:
    records = []
    for event in result.events:
        item = asdict(event)
        item["channel_slot_references"] = list(event.channel_slot_references)
        records.append(item)
    return records


def verify_sprint2_reuse(pilot, base_config_path: Path) -> tuple[dict, dict[tuple, dict[str, int]]]:
    pilot_settings = pilot["pilot"]
    sprint2_raw = ROOT / pilot_settings["sprint2_raw"]
    sprint2_meta_path = ROOT / pilot_settings["sprint2_metadata"]
    sprint2_meta = json.loads(sprint2_meta_path.read_text(encoding="utf-8"))
    if sprint2_meta.get("source_commit") != "51312105a350894a51c723aa2955798ba58910aa":
        raise ValueError("Sprint 2 metadata source commit does not match accepted source.")
    if sprint2_meta.get("base_config_sha256") != sha256_file(base_config_path):
        raise ValueError("Sprint 2 and Sprint 3 base configurations differ.")
    expected: dict[tuple, dict[str, int]] = {}
    with sprint2_raw.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "profile_index", "seed", "task_index", "input_size_bytes",
            "required_cpu_cycles", "deadline_s", "average_channel", "channel_seed",
            "observation_seed",
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Sprint 2 raw data lacks fields needed for reuse: {sorted(missing)}")
        target_profiles = {int(w["sprint2_profile_index"]): w for w in pilot["workloads"]}
        for row in reader:
            profile_index = int(row["profile_index"])
            if profile_index not in target_profiles or float(row["deadline_s"]) != float(pilot_settings["deadline_s"]):
                continue
            profile = target_profiles[profile_index]
            if (
                int(row["input_size_bytes"]) != int(profile["input_size_bytes"])
                or int(float(row["required_cpu_cycles"])) != int(profile["required_cpu_cycles"])
            ):
                raise ValueError("Sprint 2 task dimensions do not match the authorized profiles.")
            key = (profile_index, int(row["seed"]), int(row["task_index"]), row["average_channel"])
            if key in expected:
                raise ValueError(f"Duplicate Sprint 2 source scenario {key}")
            expected[key] = {
                "channel_seed": int(row["channel_seed"]),
                "observation_seed": int(row["observation_seed"]),
                "task_id": int(row["seed"]) * 10_000_000 + profile_index * 1000 + int(row["task_index"]),
            }
    expected_count = (
        len(pilot["workloads"]) * 2 * len(pilot_settings["seeds"])
        * int(pilot_settings["tasks_per_seed_profile_channel"])
    )
    if len(expected) != expected_count:
        raise ValueError(f"Expected {expected_count} reusable Sprint 2 seeds, found {len(expected)}.")
    # Verify the archived seed manifest follows Sprint 2's deterministic recipe.
    for (profile_index, seed, task_index, _channel), entry in expected.items():
        if entry["channel_seed"] != derive_seed(seed, profile_index, task_index, 23003):
            raise ValueError("A Sprint 2 channel seed does not match its deterministic derivation.")
        if entry["observation_seed"] != derive_seed(seed, profile_index, task_index, 37009):
            raise ValueError("A Sprint 2 observation seed does not match its deterministic derivation.")
    return sprint2_meta, expected


def make_decision(policy_name: str, policy_input, config, environment, decision_margin):
    if policy_name == "always_local":
        return AlwaysLocalPolicy().decide(policy_input)
    if policy_name == "always_edge":
        return AlwaysEdgePolicy().decide(policy_input)
    if policy_name == "estimated_completion_time":
        return EstimatedCompletionTimePolicy().decide(policy_input)
    if policy_name == "cost_aware_no_query":
        return InformationAwarePolicy(config, decision_margin=decision_margin).decide(policy_input)
    if policy_name == "information_aware_agent":
        return InformationAwarePolicy(config, decision_margin=decision_margin).decide(
            policy_input, QueryTool(environment.query_port)
        )
    raise ValueError(f"Unsupported policy: {policy_name}")


def run_policy(*, scenario_id, task, trace, config, mean_snr_db,
               observation_seed, policy_name, decision_margin):
    environment = EpisodeEnvironment(
        episode_id=f"{scenario_id}__policy-{policy_name}",
        task=task,
        config=config,
        channel_trace=trace,
        observation_seed=observation_seed,
    )
    observation = environment.observe_channel()
    policy_input = PolicyInput(
        task_info=task,
        observation=observation,
        observation_timestamp_s=observation.observed_at_s,
        public_config=PublicPolicyConfig.from_project_config(
            config, channel_mean_snr_db=mean_snr_db
        ),
    )
    decision = make_decision(policy_name, policy_input, config, environment, decision_margin)
    result = environment.execute(decision.action)
    verification = verify_episode(task=task, config=config, channel_trace=trace, result=result)
    if not verification.verified:
        raise RuntimeError(
            f"Verifier failed for {scenario_id}/{policy_name}: "
            + "; ".join(verification.errors)
        )
    query_result = getattr(decision, "query_result", None)
    query_events = [e for e in result.events if e.event_type.startswith("query_")]
    task_events = [e for e in result.events if not e.event_type.startswith("query_")]
    query_delivered = sum(
        e.delivered_bytes for e in query_events
        if e.event_type in {"query_request_transmission", "query_response_transmission"}
    )
    task_delivered = sum(
        e.delivered_bytes for e in task_events
        if e.event_type in {"input_transmission", "result_transmission"}
    )
    query_attempted = sum(
        e.payload_bytes for e in query_events
        if e.event_type in {"query_request_transmission", "query_response_transmission"}
    )
    query_energy = float(query_result.query_energy_j) if query_result is not None else 0.0
    returned_observation = query_result.observation if query_result is not None else None
    posterior = getattr(decision, "posterior_belief", None)
    row = {
        "scenario_id": scenario_id,
        "task_id": task.task_id,
        "policy": policy_name,
        "action": decision.action,
        "initial_observation_snr_db": observation.observed_snr_db,
        "initial_observation_timestamp_s": observation.observed_at_s,
        "initial_observation_age_s": observation.sample_age_s,
        "estimated_current_snr_db": getattr(decision, "estimated_current_snr_db", getattr(decision, "estimated_snr_db", None)),
        "belief_uncertainty_std_db": getattr(decision, "uncertainty_std_dev_db", None),
        "query_initiated": query_result is not None,
        "query_initiation_count": int(query_result is not None),
        "query_completed": query_result.completed if query_result is not None else None,
        "query_status": ("success" if query_result.completed else "failure") if query_result is not None else "not_initiated",
        "query_reason": getattr(decision, "query_reason", "not_applicable"),
        "query_latency_s": query_result.actual_query_latency_s if query_result is not None else 0.0,
        "query_request_bytes_delivered": query_result.request_bytes if query_result is not None else 0,
        "query_response_bytes_delivered": query_result.response_bytes if query_result is not None else 0,
        "query_bytes_attempted": query_attempted,
        "query_bytes_delivered": query_delivered,
        "query_energy_j": query_energy,
        "query_measurement_timestamp_s": query_result.measurement_timestamp_s if query_result is not None else None,
        "query_receipt_timestamp_s": query_result.response_receipt_timestamp_s if query_result is not None else None,
        "returned_query_observation_snr_db": returned_observation.observed_snr_db if returned_observation is not None else None,
        "returned_query_observation_age_s": returned_observation.sample_age_s if returned_observation is not None else None,
        "returned_query_observation_timestamp_s": returned_observation.observed_at_s if returned_observation is not None else None,
        "posterior_mean_snr_db": posterior.mean_snr_db if posterior is not None else None,
        "posterior_variance_db2": posterior.variance_db2 if posterior is not None else None,
        "expected_cost_without_query": getattr(decision, "expected_cost_without_query", None),
        "expected_cost_with_query": getattr(decision, "expected_cost_with_query", None),
        "expected_query_minus_noquery_cost": (
            decision.expected_cost_with_query - decision.expected_cost_without_query
            if hasattr(decision, "expected_cost_with_query") else None
        ),
        "predicted_completion_time_s": getattr(decision, "predicted_completion_time_s", None),
        "predicted_deadline_feasible": getattr(decision, "predicted_deadline_feasible", None),
        "estimated_local_completion_time_s": getattr(decision, "estimated_local_completion_time_s", None),
        "estimated_edge_completion_time_s": getattr(decision, "estimated_edge_completion_time_s", None),
        "completed": result.completed,
        "deadline_met": result.deadline_met,
        "completion_status": result.completion_status,
        "completion_time_s": result.completion_time_s,
        "actual_latency_s": result.elapsed_time_s,
        "device_energy_j": result.device_energy_j,
        "execution_energy_j": result.device_energy_j - query_energy,
        "task_communication_bytes_delivered": task_delivered,
        "query_communication_bytes_delivered": query_delivered,
        "total_communication_bytes_delivered": verification.communication_overhead_bytes,
        "realized_objective": objective(config, result, verification.communication_overhead_bytes),
        "verifier_passed": verification.verified,
        "verification_errors": "; ".join(verification.errors),
        "events_json": json.dumps(event_records(result), separators=(",", ":")),
    }
    return row, decision, query_result


def mean(values):
    return math.fsum(float(v) for v in values) / len(values) if values else float("nan")


def t_interval(seed_means: list[float]) -> tuple[float, float, float, float, float]:
    n = len(seed_means)
    avg = mean(seed_means)
    sd = statistics.stdev(seed_means) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    half = T_CRIT_DF9_95 * se
    return avg, sd, se, avg - half, avg + half


def main() -> int:
    start_dt = datetime.now(timezone.utc)
    start_clock = time.perf_counter()
    out_dir = Path(__file__).resolve().parent
    pilot_path = out_dir / "pilot_config.toml"
    pilot_doc = tomllib.loads(pilot_path.read_text(encoding="utf-8"))
    pilot = pilot_doc["pilot"]

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    if not commit.startswith(pilot["source_commit"]):
        raise RuntimeError(f"Required source commit {pilot['source_commit']} but HEAD is {commit}.")

    base_path = ROOT / pilot["base_config"]
    stage7_path = ROOT / pilot["stage7_experiment_config"]
    base_config = load_config(base_path)
    stage7 = tomllib.loads(stage7_path.read_text(encoding="utf-8"))
    if int(base_config.task.output_size_bytes) != int(pilot["output_size_bytes"]):
        raise ValueError("Output payload differs from the existing default.")
    if float(base_config.task.episode_timeout_s) != float(pilot["hard_horizon_s"]):
        raise ValueError("Hard horizon differs from the existing default.")
    if float(stage7["experiment"]["decision_margin"]) != float(pilot["decision_margin"]):
        raise ValueError("Decision margin must match Stage 7.")
    if tuple(stage7["experiment"]["policies"]) != POLICY_NAMES:
        raise ValueError("The existing five-policy definition has changed.")
    if set(stage7["factors"]["observation_quality"]) != set(OBSERVATION_NOISE_DB):
        raise ValueError("Configured observation quality levels are unsupported.")
    if set(stage7["factors"]["observation_age"]) != set(OBSERVATION_AGE_S):
        raise ValueError("Configured observation age levels are unsupported.")

    sprint2_meta, reuse_manifest = verify_sprint2_reuse(pilot_doc, base_path)
    query_levels = {
        name: QueryCostLevel(
            request_size_bytes=int(values["request_size_bytes"]),
            response_size_bytes=int(values["response_size_bytes"]),
            server_processing_delay_s=float(values["server_processing_delay_s"]),
        )
        for name, values in stage7["query_cost"].items()
    }
    if set(query_levels) != set(stage7["factors"]["query_cost"]):
        raise ValueError("Every configured query-cost factor must have a supported transaction configuration.")
    observation_settings = tuple(
        (quality, age)
        for quality in stage7["factors"]["observation_quality"]
        for age in stage7["factors"]["observation_age"]
    )
    if len(observation_settings) != 4:
        raise ValueError("Expected all four Stage 7 observation quality/age combinations.")

    profiles = tuple(pilot_doc["workloads"])
    seeds = tuple(int(s) for s in pilot["seeds"])
    repetitions = int(pilot["tasks_per_seed_profile_channel"])
    channel_map = {
        "poor": float(pilot_doc["channels"]["poor_mean_snr_db"]),
        "good": float(pilot_doc["channels"]["good_mean_snr_db"]),
    }
    if channel_map != CHANNEL_MEAN_SNR_DB:
        raise ValueError("Pilot channel means must match existing poor/good channel conditions.")
    deadline_s = float(pilot["deadline_s"])
    expected_cells = len(profiles) * 2 * len(query_levels) * len(observation_settings) * len(seeds) * repetitions
    expected_runs = expected_cells * len(POLICY_NAMES)

    # Reconstruct exact Sprint 2 traces from its saved seed manifest. The trace
    # arrays themselves were not saved in Sprint 2; deterministic generator,
    # unchanged source/config, and matching saved seeds establish replay input.
    traces = {}
    for profile in profiles:
        profile_index = int(profile["sprint2_profile_index"])
        for seed in seeds:
            for task_index in range(repetitions):
                for channel_name, mean_snr_db in channel_map.items():
                    old = reuse_manifest[(profile_index, seed, task_index, channel_name)]
                    trace = generate_channel_trace(
                        seed=old["channel_seed"],
                        horizon_s=base_config.task.episode_timeout_s,
                        mean_snr_db=mean_snr_db,
                        sigma_db=base_config.wireless.channel_std_dev_db,
                        temporal_correlation=base_config.wireless.temporal_correlation,
                        slot_duration_s=base_config.wireless.channel_slot_duration_s,
                        prehistory_s=float(pilot["channel_pre_history_s"]),
                    )
                    traces[(profile_index, seed, task_index, channel_name)] = trace

    raw_rows: list[dict[str, object]] = []
    run_count = verifier_passes = verifier_failures = 0
    for profile in profiles:
        profile_index = int(profile["sprint2_profile_index"])
        for seed in seeds:
            for task_index in range(repetitions):
                reused = reuse_manifest[(profile_index, seed, task_index, "poor")]
                task_id = reused["task_id"]
                for channel_name, mean_snr_db in channel_map.items():
                    trace = traces[(profile_index, seed, task_index, channel_name)]
                    for query_name, query_values in stage7["query_cost"].items():
                        for quality, age in observation_settings:
                            condition = FactorialCondition(
                                average_channel=channel_name,
                                observation_quality=quality,
                                observation_age=age,
                                query_cost=query_name,
                                deadline="strict",
                            )
                            config = apply_condition_config(base_config, condition, query_levels)
                            # Public combinations are explicitly checked before execution.
                            if config.observation.initial_observation_age_s != OBSERVATION_AGE_S[age]:
                                raise RuntimeError("Observation age configuration was not applied.")
                            if config.observation.observation_noise_std_dev_db != OBSERVATION_NOISE_DB[quality]:
                                raise RuntimeError("Observation quality configuration was not applied.")
                            task = Task(
                                task_id=task_id,
                                input_size_bytes=int(profile["input_size_bytes"]),
                                required_cpu_cycles=float(profile["required_cpu_cycles"]),
                                deadline_s=deadline_s,
                                output_size_bytes=int(pilot["output_size_bytes"]),
                                arrival_time_s=0.0,
                            )
                            scenario_id = (
                                f"sprint3__profile-{profile['name']}__seed-{seed:02d}"
                                f"__task-{task_index:02d}__channel-{channel_name}"
                                f"__query-{query_name}__obs-{quality}__age-{age}"
                            )
                            old = reuse_manifest[(profile_index, seed, task_index, channel_name)]
                            policy_rows = {}
                            for policy_name in POLICY_NAMES:
                                row, decision, query_result = run_policy(
                                    scenario_id=scenario_id,
                                    task=task,
                                    trace=trace,
                                    config=config,
                                    mean_snr_db=mean_snr_db,
                                    observation_seed=old["observation_seed"],
                                    policy_name=policy_name,
                                    decision_margin=float(pilot["decision_margin"]),
                                )
                                row.update({
                                    "profile": profile["name"],
                                    "sprint2_profile_index": profile_index,
                                    "input_size_bytes": int(profile["input_size_bytes"]),
                                    "required_cpu_cycles": int(profile["required_cpu_cycles"]),
                                    "output_size_bytes": int(pilot["output_size_bytes"]),
                                    "seed": seed,
                                    "task_index": task_index,
                                    "channel_seed": old["channel_seed"],
                                    "observation_seed": old["observation_seed"],
                                    "channel": channel_name,
                                    "channel_mean_snr_db": mean_snr_db,
                                    "query_cost": query_name,
                                    "query_request_size_bytes": config.query.request_size_bytes,
                                    "query_response_size_bytes": config.query.response_size_bytes,
                                    "query_server_processing_delay_s": config.query.server_processing_delay_s,
                                    "observation_quality": quality,
                                    "observation_noise_std_dev_db": config.observation.observation_noise_std_dev_db,
                                    "observation_age": age,
                                    "deadline_s": deadline_s,
                                    "hard_horizon_s": config.task.episode_timeout_s,
                                    "decision_margin": float(pilot["decision_margin"]),
                                })
                                raw_rows.append(row)
                                policy_rows[policy_name] = (row, decision)
                                run_count += 1
                                verifier_passes += int(bool(row["verifier_passed"]))
                                verifier_failures += int(not bool(row["verifier_passed"]))

    if len(raw_rows) != expected_runs or run_count != expected_runs:
        raise RuntimeError(f"Policy run count mismatch: expected {expected_runs}, found {run_count}.")
    if verifier_failures or verifier_passes != expected_runs:
        raise RuntimeError(f"Verifier mismatch: {verifier_passes} pass, {verifier_failures} fail.")
    expected_scenario_ids = expected_cells
    actual_scenario_ids = len({str(r["scenario_id"]) for r in raw_rows})
    if actual_scenario_ids != expected_scenario_ids:
        raise RuntimeError(f"Scenario cell count mismatch: expected {expected_scenario_ids}, got {actual_scenario_ids}.")

    raw_path = out_dir / "raw_policy_results.csv"
    write_csv(raw_path, raw_rows)

    # Aggregate by workload/channel; query and observation conditions are equally represented.
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in raw_rows:
        grouped.setdefault((str(row["profile"]), str(row["channel"]), str(row["policy"])), []).append(row)
    policy_summary = []
    for (profile_name, channel, policy_name), group in sorted(grouped.items()):
        n = len(group)
        policy_summary.append({
            "profile": profile_name,
            "input_size_bytes": group[0]["input_size_bytes"],
            "required_cpu_cycles": group[0]["required_cpu_cycles"],
            "channel": channel,
            "channel_mean_snr_db": group[0]["channel_mean_snr_db"],
            "policy": policy_name,
            "scenario_count": n,
            "deadline_success_rate": mean([bool_value(r["deadline_met"]) for r in group]),
            "completion_rate": mean([bool_value(r["completed"]) for r in group]),
            "mean_latency_s": mean([float(r["actual_latency_s"]) for r in group]),
            "mean_device_energy_j": mean([float(r["device_energy_j"]) for r in group]),
            "mean_communication_bytes": mean([float(r["total_communication_bytes_delivered"]) for r in group]),
            "mean_realized_objective": mean([float(r["realized_objective"]) for r in group]),
            "local_action_count": sum(r["action"] == "local" for r in group),
            "edge_action_count": sum(r["action"] == "edge" for r in group),
            "query_count": sum(bool_value(r["query_initiated"]) for r in group),
            "query_frequency": mean([bool_value(r["query_initiated"]) for r in group]),
        })
    policy_summary_path = out_dir / "policy_summary.csv"
    write_csv(policy_summary_path, policy_summary)

    # Matched IA - Cost-aware No-Query comparisons with seed as statistical unit.
    cell_index: dict[tuple, dict[str, dict[str, object]]] = {}
    for row in raw_rows:
        key = (row["profile"], row["channel"], row["query_cost"], row["observation_quality"], row["observation_age"], row["seed"], row["task_index"])
        cell_index.setdefault(key, {})[str(row["policy"])] = row
    paired_groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for key, policy_rows in cell_index.items():
        if set(policy_rows) != set(POLICY_NAMES):
            raise RuntimeError(f"Incomplete policy pairing for {key}.")
        paired_groups.setdefault((str(key[0]), str(key[1])), []).append(policy_rows)
    paired_summary = []
    opportunity_summary = []
    for (profile_name, channel), scenario_policy_rows in sorted(paired_groups.items()):
        objective_deltas = []
        action_diffs = deadline_diffs = 0
        seed_deltas: dict[int, list[float]] = {s: [] for s in seeds}
        oracle_local = oracle_edge = oracle_tie = 0
        ia_matches_oracle = noquery_matches_oracle = 0
        for policy_rows in scenario_policy_rows:
            ia = policy_rows["information_aware_agent"]
            noquery = policy_rows["cost_aware_no_query"]
            delta = float(ia["realized_objective"]) - float(noquery["realized_objective"])
            objective_deltas.append(delta)
            seed_deltas[int(ia["seed"])].append(delta)
            action_diffs += int(ia["action"] != noquery["action"])
            deadline_diffs += int(bool_value(ia["deadline_met"]) != bool_value(noquery["deadline_met"]))
            local_obj = float(policy_rows["always_local"]["realized_objective"])
            edge_obj = float(policy_rows["always_edge"]["realized_objective"])
            if local_obj < edge_obj - float(pilot["tie_tolerance_objective_units"]):
                oracle_local += 1
                ia_matches_oracle += int(ia["action"] == "local")
                noquery_matches_oracle += int(noquery["action"] == "local")
            elif edge_obj < local_obj - float(pilot["tie_tolerance_objective_units"]):
                oracle_edge += 1
                ia_matches_oracle += int(ia["action"] == "edge")
                noquery_matches_oracle += int(noquery["action"] == "edge")
            else:
                oracle_tie += 1
        seed_means = [mean(seed_deltas[s]) for s in seeds]
        avg, sd, se, ci_low, ci_high = t_interval(seed_means)
        paired_summary.append({
            "profile": profile_name,
            "channel": channel,
            "comparison": "information_aware_agent_minus_cost_aware_no_query",
            "difference_direction": "Information-Aware Agent minus Cost-aware No-Query",
            "matched_scenarios": len(scenario_policy_rows),
            "different_action_n": action_diffs,
            "different_action_pct": 100.0 * action_diffs / len(scenario_policy_rows),
            "different_deadline_outcome_n": deadline_diffs,
            "different_deadline_outcome_pct": 100.0 * deadline_diffs / len(scenario_policy_rows),
            "mean_paired_objective_difference": avg,
            "seed_level_sd": sd,
            "seed_level_se": se,
            "seed_count": len(seed_means),
            "student_t_df": len(seed_means) - 1,
            "student_t_critical_95_two_sided": T_CRIT_DF9_95,
            "ci95_lower": ci_low,
            "ci95_upper": ci_high,
            "seed_level_mean_differences_json": json.dumps(seed_means, separators=(",", ":")),
        })
        opportunity_summary.append({
            "profile": profile_name,
            "channel": channel,
            "matched_scenarios": len(scenario_policy_rows),
            "realized_oracle_local_lower_n": oracle_local,
            "realized_oracle_edge_lower_n": oracle_edge,
            "realized_oracle_ties_n": oracle_tie,
            "information_aware_matches_realized_oracle_n": ia_matches_oracle,
            "cost_aware_no_query_matches_realized_oracle_n": noquery_matches_oracle,
            "note": "Hindsight comparison only; realized counterfactual is unavailable before action.",
        })
    paired_path = out_dir / "paired_comparison.csv"
    write_csv(paired_path, paired_summary)

    # Query behavior by every requested factor and policy, retaining IA margins.
    query_groups: dict[tuple, list[dict[str, object]]] = {}
    for row in raw_rows:
        key = (
            row["profile"], row["channel"], row["query_cost"],
            row["observation_quality"], row["observation_age"], row["policy"],
        )
        query_groups.setdefault(key, []).append(row)
    query_rows = []
    for key, group in sorted(query_groups.items()):
        margins = [float(r["expected_query_minus_noquery_cost"]) for r in group if r["expected_query_minus_noquery_cost"] not in (None, "")]
        latencies = [float(r["query_latency_s"]) for r in group if bool_value(r["query_initiated"])]
        query_rows.append({
            "profile": key[0], "channel": key[1], "query_cost": key[2],
            "observation_quality": key[3], "observation_age": key[4], "policy": key[5],
            "scenario_count": len(group),
            "query_initiated_n": sum(bool_value(r["query_initiated"]) for r in group),
            "query_success_n": sum(r["query_status"] == "success" for r in group),
            "query_failure_n": sum(r["query_status"] == "failure" for r in group),
            "query_frequency": mean([bool_value(r["query_initiated"]) for r in group]),
            "mean_query_latency_s_when_initiated": mean(latencies) if latencies else "",
            "mean_expected_query_minus_noquery_cost": mean(margins) if margins else "",
            "median_expected_query_minus_noquery_cost": statistics.median(margins) if margins else "",
            "minimum_expected_query_minus_noquery_cost": min(margins) if margins else "",
            "maximum_expected_query_minus_noquery_cost": max(margins) if margins else "",
            "negative_expected_margin_n": sum(m < 0 for m in margins),
            "query_returned_observation_n": sum(r["returned_query_observation_snr_db"] not in (None, "") for r in group),
            "mean_posterior_variance_db2": mean([float(r["posterior_variance_db2"]) for r in group if r["posterior_variance_db2"] not in (None, "")]) if any(r["posterior_variance_db2"] not in (None, "") for r in group) else "",
        })
    query_path = out_dir / "query_behavior.csv"
    write_csv(query_path, query_rows)
    opportunity_path = out_dir / "environmental_opportunity.csv"
    write_csv(opportunity_path, opportunity_summary)

    finish_dt = datetime.now(timezone.utc)
    elapsed = time.perf_counter() - start_clock
    metadata = {
        "command": "python results/information_pilot_sprint3/run_information_pilot.py",
        "exit_status": 0,
        "start_time_utc": start_dt.isoformat(),
        "finish_time_utc": finish_dt.isoformat(),
        "elapsed_seconds": elapsed,
        "source_commit": commit,
        "python_version": platform.python_version(),
        "package_versions": {name: importlib.metadata.version(name) for name in ("numpy", "matplotlib", "pytest")},
        "config_paths": {
            "pilot": pilot_path.relative_to(ROOT).as_posix(),
            "base": base_path.relative_to(ROOT).as_posix(),
            "stage7_experiment": stage7_path.relative_to(ROOT).as_posix(),
        },
        "config_sha256": {
            "pilot": sha256_file(pilot_path),
            "base": sha256_file(base_path),
            "stage7_experiment": sha256_file(stage7_path),
        },
        "effective_base_config": asdict(base_config),
        "fixed_objective": asdict(base_config.evaluation),
        "query_cost_levels": {k: asdict(v) for k, v in query_levels.items()},
        "observation_settings": [
            {"quality": quality, "noise_std_dev_db": OBSERVATION_NOISE_DB[quality],
             "age": age, "age_s": OBSERVATION_AGE_S[age]}
            for quality, age in observation_settings
        ],
        "workloads": profiles,
        "channel_mean_snr_db": channel_map,
        "deadline_s": deadline_s,
        "hard_horizon_s": base_config.task.episode_timeout_s,
        "decision_margin": float(pilot["decision_margin"]),
        "seeds": seeds,
        "tasks_per_seed_profile_channel": repetitions,
        "seed_derivation": "uint32(SeedSequence([seed, Sprint2 profile index, task index, purpose]))",
        "channel_seed_purpose": 23003,
        "observation_seed_purpose": 37009,
        "sprint2_exact_reuse": {
            "source_commit": sprint2_meta.get("source_commit"),
            "raw_sha256": sprint2_meta.get("raw_paired_results_sha256"),
            "matched_seed_manifest_rows": len(reuse_manifest),
            "trace_arrays_saved_in_sprint2": False,
            "method": "Reconstructed traces with Sprint 2 saved seeds using the same deterministic generator and unchanged wireless configuration.",
        },
        "expected_scenario_condition_cells": expected_cells,
        "actual_scenario_condition_cells": actual_scenario_ids,
        "expected_policy_executions": expected_runs,
        "actual_policy_executions": run_count,
        "verifier_passes": verifier_passes,
        "verifier_failures": verifier_failures,
        "t_interval": {"level": 0.95, "two_sided": True, "unit": "seed-level paired mean difference", "df": 9, "critical_value": T_CRIT_DF9_95},
        "files": {},
        "limitations": [
            "Sprint 2 did not persist channel arrays; deterministic traces were reconstructed from its saved seeds and unchanged generator/configuration.",
            "Profiles are fixed synthetic workloads, not calibrated applications.",
            "Hindsight local/edge oracle comparisons are not available to a deployed policy.",
            "Policy-internal quadrature-node outcomes and counterfactual query posteriors are not exposed by existing decision records; only supported decision fields and actual returned observations are saved.",
        ],
    }
    for path in (raw_path, policy_summary_path, paired_path, query_path, opportunity_path):
        metadata["files"][path.name] = {
            "path": path.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    metadata_path = out_dir / "execution_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Summary report built only from the recorded pilot rows.
    report = [
        "# Sprint 3: Targeted Five-Policy Information-Acquisition Pilot",
        "",
        "## Execution and provenance",
        "",
        f"Command: `python results/information_pilot_sprint3/run_information_pilot.py` (exit status 0). Started {start_dt.isoformat()} and finished {finish_dt.isoformat()}; runtime {elapsed:.2f} seconds.",
        f"Source commit: `{commit}`. Scenario-condition cells: {actual_scenario_ids:,}/{expected_cells:,}; policy executions: {run_count:,}/{expected_runs:,}; independent verification: {verifier_passes:,} passed, {verifier_failures:,} failed.",
        "",
        "Sprint 2 paired task/channel seeds were matched for both workload profiles and both channels. Sprint 2 raw records stored the seeds, not channel arrays; this pilot regenerated the traces with the unchanged deterministic generator, commit, and default wireless configuration. Observation and query settings were expanded using the existing Stage 7 definitions. All runs use 65,536 input bytes, 10,000 output bytes, a 1 s deadline, and a 10 s hard horizon.",
        "",
        "## Five-policy comparison",
        "",
        "Each row aggregates 1,600 episodes across the 2 query costs and 4 observation settings for the indicated workload/channel. Latency is seconds/task, energy is modeled device joules/task, communication is delivered bytes/task, and objective uses the unchanged fixed coefficients.",
        "",
        "| Profile | Channel | Policy | Deadline success | Mean latency (s) | Mean energy (J) | Mean communication (bytes) | Mean objective | Local / edge actions | Queries |",
        "|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in policy_summary:
        report.append(
            f"| {r['profile']} | {r['channel']} | {r['policy']} | {r['deadline_success_rate']:.3f} | "
            f"{r['mean_latency_s']:.3f} | {r['mean_device_energy_j']:.3f} | "
            f"{r['mean_communication_bytes']:.1f} | {r['mean_realized_objective']:.3f} | "
            f"{r['local_action_count']} / {r['edge_action_count']} | {r['query_count']} |"
        )
    report += [
        "",
        "## Information-Aware versus Cost-aware No-Query",
        "",
        "Objective difference direction is Information-Aware Agent minus Cost-aware No-Query. Confidence intervals use ten seed-level mean paired differences (not individual episodes) and a two-sided 95% Student-t interval with 9 degrees of freedom.",
        "",
        "| Profile | Channel | Matched episodes | Different actions | Different deadline outcomes | Mean paired objective difference | Seed-level 95% CI |",
        "|:---|:---|---:|---:|---:|---:|:---|",
    ]
    for r in paired_summary:
        report.append(
            f"| {r['profile']} | {r['channel']} | {r['matched_scenarios']} | "
            f"{r['different_action_n']} ({r['different_action_pct']:.3f}%) | "
            f"{r['different_deadline_outcome_n']} ({r['different_deadline_outcome_pct']:.3f}%) | "
            f"{r['mean_paired_objective_difference']:.6f} | [{r['ci95_lower']:.6f}, {r['ci95_upper']:.6f}] |"
        )
    ia_rows = [r for r in raw_rows if r["policy"] == "information_aware_agent"]
    initiated = [r for r in ia_rows if bool_value(r["query_initiated"])]
    margins = [float(r["expected_query_minus_noquery_cost"]) for r in ia_rows]
    report += [
        "",
        "## Query behavior",
        "",
        f"Information-Aware Agent queries initiated: {len(initiated):,}/{len(ia_rows):,} ({100*len(initiated)/len(ia_rows):.3f}%). Successful: {sum(r['query_status']=='success' for r in initiated)}; failed: {sum(r['query_status']=='failure' for r in initiated)}.",
        f"Across its {len(ia_rows):,} decisions, expected query-minus-no-query cost margin had mean {mean(margins):.6f}, median {statistics.median(margins):.6f}, minimum {min(margins):.6f}, maximum {max(margins):.6f}; negative margins: {sum(m < 0 for m in margins)}.",
        "Frequency and margins broken down by workload, channel, query cost, observation accuracy, age, and policy are saved in `query_behavior.csv`. Query success details, receipt/measurement timestamps, returned noisy observations, posterior mean/variance, bytes, energy, and events are in the raw records where available.",
        "",
        "## Environmental opportunity versus selected actions",
        "",
        "`environmental_opportunity.csv` compares realized Always Local and Always Edge outcomes retrospectively, then reports how often the two decision policies selected that hindsight-lower-cost action. This is an oracle diagnostic only; it is not information available at decision time.",
        "",
        "## Limitations",
        "",
        "The two profiles are synthetic, fixed workloads and are not calibrated application tasks. No query is required to occur; actual query counts and expected-cost margins are reported as observed. The current decision objects do not expose per-quadrature hypothetical query outcomes, so those internal counterfactuals are unavailable. This is a small exploratory pilot, not a confirmatory or real-world evaluation.",
        "",
        "## Artifacts",
        "",
        "See `execution_metadata.json` for versions, exact settings, hashes, timing, and counts. No production source, tests, or prior campaign artifacts were modified.",
    ]
    report_path = out_dir / "sprint3_report.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    metadata["files"][report_path.name] = {
        "path": report_path.relative_to(ROOT).as_posix(),
        "sha256": sha256_file(report_path),
        "bytes": report_path.stat().st_size,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"scenario_cells={actual_scenario_ids} expected={expected_cells}")
    print(f"policy_executions={run_count} expected={expected_runs}")
    print(f"verifier_passes={verifier_passes} verifier_failures={verifier_failures}")
    print(f"queries={len(initiated)} success={sum(r['query_status']=='success' for r in initiated)} failure={sum(r['query_status']=='failure' for r in initiated)}")
    print(f"source_commit={commit}")
    print(f"elapsed_seconds={elapsed:.3f}")
    for name in ("raw_policy_results.csv", "policy_summary.csv", "paired_comparison.csv", "query_behavior.csv", "environmental_opportunity.csv", "sprint3_report.md", "execution_metadata.json"):
        print(f"output={out_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
