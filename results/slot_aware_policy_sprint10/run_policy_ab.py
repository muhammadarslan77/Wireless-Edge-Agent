"""Run/compare the predeclared Sprint 10 four-policy paired pilot.

Use --smoke first. Full simulations write raw_policy_results.csv before any
summary calculations; --analyze-only reuses that preserved raw artifact.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from wireless_edge import load_config
from wireless_edge.channel import ChannelObservation, generate_channel_trace
from wireless_edge.environment import EpisodeEnvironment
from wireless_edge.experiments.scenarios import FactorialCondition, QueryCostLevel, apply_condition_config
from wireless_edge.metrics import TaskOutcome, aggregate_metrics
from wireless_edge.models import Task
from wireless_edge.policies.base import PolicyInput, PublicPolicyConfig
from wireless_edge.policies.baselines import AlwaysEdgePolicy
from wireless_edge.policies.information_aware import InformationAwarePolicy
from wireless_edge.query_tool import QueryTool
from wireless_edge.verification import verify_episode

from results.slot_aware_policy_sprint10.slot_aware_agent import SlotAwareInformationAwarePolicy


OUT = Path(__file__).resolve().parent
PILOT_PATH = OUT / "pilot_config.toml"
T_CRIT_DF4_95 = 2.7764451051977987
POLICIES = (
    "information_aware_agent",
    "slot_aware_information_aware_agent",
    "cost_aware_no_query",
    "always_edge",
)
PROFILE_INFO = {
    "A": {"profile_index": 5, "input_size_bytes": 65536, "required_cpu_cycles": 4_000_000_000},
    "B": {"profile_index": 4, "input_size_bytes": 65536, "required_cpu_cycles": 2_000_000_000},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def derive_seed(seed: int, profile_index: int, task_index: int, channel_index: int, purpose: int) -> int:
    return int(np.random.SeedSequence([seed, profile_index, task_index, channel_index, purpose]).generate_state(1, dtype=np.uint32)[0])


def write_csv(path: Path, rows: list[dict], *, append: bool = False) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    mode = "a" if append else "w"
    with path.open(mode, newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if not append:
            writer.writeheader()
        writer.writerows(rows)


def objective(config, result, communication_bytes: int) -> float:
    e = config.evaluation
    return (
        e.deadline_penalty * float(not result.deadline_met)
        + e.latency_weight * result.elapsed_time_s
        + e.energy_weight * result.device_energy_j / e.energy_normalization_j
        + e.communication_weight * communication_bytes / e.communication_normalization_bytes
    )


def configured(base, pilot: dict):
    stage7 = tomllib.loads((ROOT / pilot["stage7_experiment_config"]).read_text(encoding="utf-8"))
    query_levels = {
        name: QueryCostLevel(
            request_size_bytes=int(v["request_size_bytes"]),
            response_size_bytes=int(v["response_size_bytes"]),
            server_processing_delay_s=float(v["server_processing_delay_s"]),
        )
        for name, v in stage7["query_cost"].items()
    }
    # Enforce the signed pilot values against the accepted Stage 7 definitions.
    if set(pilot["query_costs"]) != set(query_levels):
        raise ValueError("Pilot query costs do not match the configured Stage 7 levels.")
    return stage7, query_levels


def make_condition(pilot: dict, profile: str, channel: str, query: str,
                   quality: str, age: str) -> tuple[FactorialCondition, object]:
    condition = FactorialCondition(
        average_channel=channel,
        observation_quality=quality,
        observation_age=age,
        query_cost=query,
        deadline="strict",
    )
    return condition, condition


def run_one(*, scenario_id: str, scenario_family_id: str, task: Task,
            trace, config, mean_snr_db: float, observation_seed: int,
            policy_name: str, decision_margin: float) -> dict:
    env = EpisodeEnvironment(
        episode_id=f"{scenario_id}__policy-{policy_name}", task=task, config=config,
        channel_trace=trace, observation_seed=observation_seed,
    )
    observation = env.observe_channel()
    public = PublicPolicyConfig.from_project_config(config, channel_mean_snr_db=mean_snr_db)
    policy_input = PolicyInput(task, observation, observation.observed_at_s, public)
    decision_started = time.perf_counter()
    if policy_name == "information_aware_agent":
        policy = InformationAwarePolicy(config, decision_margin=decision_margin)
        decision = policy.decide(policy_input, QueryTool(env.query_port))
    elif policy_name == "slot_aware_information_aware_agent":
        policy = SlotAwareInformationAwarePolicy(
            config, scenario_id=scenario_id, decision_margin=decision_margin,
        )
        decision = policy.decide(policy_input, QueryTool(env.query_port))
    elif policy_name == "cost_aware_no_query":
        decision = InformationAwarePolicy(config, decision_margin=decision_margin).decide(policy_input)
        policy = None
    elif policy_name == "always_edge":
        decision = AlwaysEdgePolicy().decide(policy_input)
        policy = None
    else:
        raise ValueError(f"Unknown policy: {policy_name}")
    decision_runtime = time.perf_counter() - decision_started
    result = env.execute(decision.action)
    verification = verify_episode(task=task, config=config, channel_trace=trace, result=result)
    if not verification.verified:
        raise RuntimeError(f"Verifier failed for {scenario_id}/{policy_name}: {verification.errors}")
    query_events = [e for e in result.events if e.event_type.startswith("query_")]
    task_events = [e for e in result.events if not e.event_type.startswith("query_")]
    query_bytes = sum(e.delivered_bytes for e in query_events if e.event_type in {"query_request_transmission", "query_response_transmission"})
    task_bytes = sum(e.delivered_bytes for e in task_events if e.event_type in {"input_transmission", "result_transmission"})
    query_attempted = sum(e.payload_bytes for e in query_events if e.event_type in {"query_request_transmission", "query_response_transmission"})
    query_result = getattr(decision, "query_result", None)
    query_energy = float(query_result.query_energy_j) if query_result is not None else 0.0
    total_communication = verification.communication_overhead_bytes
    predicted_state_count = getattr(policy, "predictive_state_evaluations", 0) if policy is not None else 0
    predicted_trajectory_count = getattr(policy, "predictive_trajectory_evaluations", 0) if policy is not None else 0
    return {
        "scenario_id": scenario_id, "scenario_family_id": scenario_family_id,
        "task_id": task.task_id, "policy": policy_name,
        "profile": "A" if task.required_cpu_cycles == PROFILE_INFO["A"]["required_cpu_cycles"] else "B",
        "channel_mean_snr_db": mean_snr_db,
        "action": decision.action,
        "initial_observation_snr_db": observation.observed_snr_db,
        "initial_observation_age_s": observation.sample_age_s,
        "initial_observation_timestamp_s": observation.observed_at_s,
        "estimated_snr_db": getattr(decision, "estimated_snr_db", None),
        "posterior_mean_snr_db": getattr(getattr(decision, "posterior_belief", None), "mean_snr_db", None),
        "posterior_variance_db2": getattr(getattr(decision, "posterior_belief", None), "variance_db2", None),
        "query_initiated": query_result is not None,
        "query_completed": query_result.completed if query_result is not None else None,
        "query_status": ("success" if query_result.completed else "failure") if query_result is not None else "not_initiated",
        "query_reason": getattr(decision, "query_reason", "not_applicable"),
        "query_latency_s": query_result.actual_query_latency_s if query_result is not None else 0.0,
        "query_request_bytes_delivered": query_result.request_bytes if query_result is not None else 0,
        "query_response_bytes_delivered": query_result.response_bytes if query_result is not None else 0,
        "query_bytes_attempted": query_attempted,
        "query_bytes_delivered": query_bytes,
        "query_energy_j": query_energy,
        "query_measurement_timestamp_s": query_result.measurement_timestamp_s if query_result is not None else None,
        "query_receipt_timestamp_s": query_result.response_receipt_timestamp_s if query_result is not None else None,
        "expected_cost_without_query": getattr(decision, "expected_cost_without_query", None),
        "expected_cost_with_query": getattr(decision, "expected_cost_with_query", None),
        "expected_query_minus_noquery_cost": (
            decision.expected_cost_with_query - decision.expected_cost_without_query
            if hasattr(decision, "expected_cost_with_query") else None
        ),
        "predicted_completion_time_s": getattr(decision, "predicted_completion_time_s", None),
        "predicted_deadline_feasible": getattr(decision, "predicted_deadline_feasible", None),
        "predicted_deadline_success_probability": getattr(decision, "predicted_deadline_success_probability", None),
        "decision_runtime_s": decision_runtime,
        "predictive_state_evaluations": predicted_state_count,
        "predictive_trajectory_evaluations": predicted_trajectory_count,
        "completed": result.completed,
        "deadline_met": result.deadline_met,
        "completion_status": result.completion_status,
        "completion_time_s": result.completion_time_s,
        "actual_latency_s": result.elapsed_time_s,
        "device_energy_j": result.device_energy_j,
        "execution_energy_j": result.device_energy_j - query_energy,
        "task_communication_bytes_delivered": task_bytes,
        "total_communication_bytes_delivered": total_communication,
        "realized_objective": objective(config, result, total_communication),
        "verifier_passed": verification.verified,
        "verification_errors": "; ".join(verification.errors),
        "scenario_seed": None,
        "channel_seed": None,
        "observation_seed": observation_seed,
        "seed": None,
        "task_index": None,
        "query_cost": None,
        "observation_quality": None,
        "observation_age": None,
        "input_size_bytes": task.input_size_bytes,
        "required_cpu_cycles": task.required_cpu_cycles,
        "output_size_bytes": task.output_size_bytes,
        "deadline_s": task.deadline_s,
        "hard_horizon_s": config.task.episode_timeout_s,
        "events_json": json.dumps([asdict_event(e) for e in result.events], separators=(",", ":")),
    }


def asdict_event(event):
    from dataclasses import asdict
    item = asdict(event)
    item["channel_slot_references"] = list(event.channel_slot_references)
    return item


def run_policy_set(*, base, pilot, scenario_id: str, family_id: str, seed: int,
                   task_index: int, profile_name: str, channel: str, query_cost: str,
                   quality: str, age: str, task: Task, trace, channel_seed: int,
                   observation_seed: int, query_levels: dict, policy_names: tuple[str, ...]) -> list[dict]:
    condition = FactorialCondition(channel, quality, age, query_cost, "strict")
    config = apply_condition_config(base, condition, query_levels)
    mean_snr = float(pilot["channel_mean_snr_db"][channel])
    rows = []
    for policy_name in policy_names:
        row = run_one(
            scenario_id=scenario_id, scenario_family_id=family_id, task=task,
            trace=trace, config=config, mean_snr_db=mean_snr,
            observation_seed=observation_seed, policy_name=policy_name,
            decision_margin=float(pilot["decision_margin"]),
        )
        row.update({
            "scenario_seed": seed, "seed": seed, "task_index": task_index,
            "channel": channel, "channel_seed": channel_seed,
            "observation_seed": observation_seed, "query_cost": query_cost,
            "observation_quality": quality, "observation_age": age,
            "profile": profile_name,
        })
        rows.append(row)
    return rows


def create_scenario(*, base, pilot, seed: int, task_index: int,
                    profile_name: str, channel: str):
    p = pilot["profiles"][profile_name]
    profile_index = int(p["profile_index"])
    channel_index = ("poor", "good").index(channel)
    channel_seed = derive_seed(seed, profile_index, task_index, channel_index, int(pilot["channel_seed_purpose"]))
    observation_seed = derive_seed(seed, profile_index, task_index, channel_index, int(pilot["observation_seed_purpose"]))
    task = Task(
        task_id=seed * 10_000_000 + profile_index * 1000 + task_index,
        input_size_bytes=int(p["input_size_bytes"]),
        required_cpu_cycles=float(p["required_cpu_cycles"]),
        deadline_s=float(pilot["deadline_s"]),
        output_size_bytes=int(pilot["output_size_bytes"]),
        arrival_time_s=0.0,
    )
    trace = generate_channel_trace(
        seed=channel_seed, horizon_s=float(pilot["hard_horizon_s"]),
        mean_snr_db=float(pilot["channel_mean_snr_db"][channel]),
        sigma_db=base.wireless.channel_std_dev_db,
        temporal_correlation=base.wireless.temporal_correlation,
        slot_duration_s=base.wireless.channel_slot_duration_s,
        prehistory_s=float(pilot["channel_pre_history_s"]),
    )
    family = f"seed-{seed:03d}__profile-{profile_name}__task-{task_index:02d}__channel-{channel}"
    return task, trace, channel_seed, observation_seed, family


def run_smoke(base, pilot, query_levels) -> dict:
    """Run two fixed paired cells through all four policies, verifier included."""
    # Match Stage 6's known deterministic local/edge fixtures. With a constant
    # channel and zero observation noise, the candidate's slot model must give
    # the same action and expected costs as the unchanged frozen-SNR baseline.
    deterministic_config = replace(
        base,
        wireless=replace(base.wireless, channel_std_dev_db=0.0),
        observation=replace(base.observation, observation_noise_std_dev_db=0.0),
        evaluation=replace(base.evaluation, communication_normalization_bytes=1e9),
    )
    deterministic_task = Task(88001, 2_000_000, 8_000_000_000, 30.0, 10_000, 0.0)
    deterministic_checks = []
    for snr, expected_action in ((40.0, "edge"), (-15.0, "local")):
        public = PublicPolicyConfig.from_project_config(deterministic_config, channel_mean_snr_db=snr)
        supplied = PolicyInput(deterministic_task, ChannelObservation(0.0, 0.0, snr), 0.0, public)
        baseline = InformationAwarePolicy(deterministic_config, decision_margin=float(pilot["decision_margin"])).decide(supplied)
        candidate = SlotAwareInformationAwarePolicy(
            deterministic_config, scenario_id=f"known-fixture-{snr}",
            decision_margin=float(pilot["decision_margin"]),
        ).decide(supplied)
        if baseline.action != expected_action or candidate.action != expected_action:
            raise AssertionError(f"Known baseline/candidate action fixture failed at {snr} dB.")
        for field in ("expected_cost_without_query", "expected_cost_with_query"):
            if not math.isclose(getattr(baseline, field), getattr(candidate, field), rel_tol=1e-10, abs_tol=1e-10):
                raise AssertionError(
                    f"Candidate changed deterministic {field} at {snr} dB: "
                    f"baseline={getattr(baseline, field)!r}, candidate={getattr(candidate, field)!r}."
                )
        if candidate.query_decision != baseline.query_decision:
            raise AssertionError(f"Candidate query decision differs in deterministic fixture at {snr} dB.")
        deterministic_checks.append({
            "snr_db": snr, "expected_action": expected_action,
            "baseline_action": baseline.action, "candidate_action": candidate.action,
            "noquery_cost_equal": True, "query_cost_equal": True,
            "query_decision_equal": True,
        })
    if (SlotAwareInformationAwarePolicy._query_plan is not InformationAwarePolicy._query_plan
            or SlotAwareInformationAwarePolicy._expected_query_cost is not InformationAwarePolicy._expected_query_cost
            or SlotAwareInformationAwarePolicy._quadrature is not InformationAwarePolicy._quadrature):
        raise AssertionError("Candidate does not preserve the production query estimator/quadrature.")

    smoke_rows = []
    for quality, age in (("accurate", "fresh"), ("noisy", "outdated")):
        task, trace, channel_seed, observation_seed, family = create_scenario(
            base=base, pilot=pilot, seed=101, task_index=0, profile_name="A", channel="poor",
        )
        sid = f"{family}__query-low__obs-{quality}__age-{age}"
        rows = run_policy_set(
            base=base, pilot=pilot, scenario_id=sid, family_id=family,
            seed=101, task_index=0, profile_name="A", channel="poor",
            query_cost="low", quality=quality, age=age, task=task, trace=trace,
            channel_seed=channel_seed, observation_seed=observation_seed,
            query_levels=query_levels, policy_names=POLICIES,
        )
        smoke_rows.extend(rows)
    smoke_path = OUT / "smoke_test_results.csv"
    write_csv(smoke_path, smoke_rows)
    candidate = [r for r in smoke_rows if r["policy"] == "slot_aware_information_aware_agent"]
    frozen = [r for r in smoke_rows if r["policy"] == "information_aware_agent"]
    assert len(smoke_rows) == 8 and all(r["verifier_passed"] for r in smoke_rows)
    assert all(r["predictive_trajectory_evaluations"] >= 128 for r in candidate)
    assert all(r["query_completed"] is not False for r in candidate)
    return {
        "known_deterministic_baseline_fixtures": deterministic_checks,
        "inherited_query_planner_expected_query_estimator_and_quadrature_unchanged": True,
        "smoke_cells": 2,
        "smoke_policy_executions": len(smoke_rows),
        "verifier_passes": sum(bool(r["verifier_passed"]) for r in smoke_rows),
        "verifier_failures": sum(not bool(r["verifier_passed"]) for r in smoke_rows),
        "candidate_runtime_s": [r["decision_runtime_s"] for r in candidate],
        "baseline_runtime_s": [r["decision_runtime_s"] for r in frozen],
        "candidate_query_decisions": [r["query_initiated"] for r in candidate],
        "candidate_actions": [r["action"] for r in candidate],
        "raw_smoke_path": str(smoke_path.resolve()),
        "raw_smoke_sha256": sha256(smoke_path),
    }


def run_query_path_smoke(base, pilot) -> dict:
    """Exercise an actual query on the previously established Stage 6 fixture.

    This is a functionality check only, not one of the fixed pilot conditions;
    it reuses the deterministic positive-VOI fixture already present in the
    Stage 6 test suite and does not inform scenario inclusion or tuning.
    """
    config = replace(
        base,
        task=replace(base.task, episode_timeout_s=25.0),
        computing=base.computing,
        wireless=replace(base.wireless, channel_std_dev_db=15.0),
        observation=replace(base.observation, initial_observation_age_s=0.5,
                            observation_noise_std_dev_db=4.0),
        query=replace(base.query, request_size_bytes=32, response_size_bytes=32,
                      server_processing_delay_s=0.0, propagation_delay_s=0.0001),
        evaluation=replace(base.evaluation, deadline_penalty=1000.0,
                           communication_normalization_bytes=1e9),
    )
    task = Task(88002, 2_000_000, 5_000_000_000, 12.0, 10_000, 0.0)
    trace = generate_channel_trace(
        seed=10, horizon_s=25.0, mean_snr_db=10.0, sigma_db=15.0,
        temporal_correlation=config.wireless.temporal_correlation,
        slot_duration_s=config.wireless.channel_slot_duration_s, prehistory_s=0.5,
    )
    sid = "smoke-stage6-positive-query-fixture"
    rows = []
    for name in ("information_aware_agent", "slot_aware_information_aware_agent"):
        row = run_one(
            scenario_id=sid, scenario_family_id=sid, task=task, trace=trace,
            config=config, mean_snr_db=10.0, observation_seed=2,
            policy_name=name, decision_margin=float(pilot["decision_margin"]),
        )
        row.update({
            "scenario_seed": 10, "seed": 10, "task_index": 0,
            "channel": "validation_fixture", "channel_seed": 10,
            "observation_seed": 2, "query_cost": "Stage6-positive-query-fixture",
            "observation_quality": "fixture", "observation_age": "0.5",
            "profile": "validation_fixture",
        })
        rows.append(row)
    path = OUT / "smoke_test_results.csv"
    write_csv(path, rows, append=True)
    if not all(r["verifier_passed"] for r in rows):
        raise RuntimeError("Positive-query fixture failed episode verification.")
    result = {
        "fixture_source": "tests/test_stage6_information_aware.py positive-query fixture values",
        "is_pilot_scenario": False,
        "policy_runs": len(rows),
        "verifier_passes": sum(bool(r["verifier_passed"]) for r in rows),
        "baseline_query_initiated": rows[0]["query_initiated"],
        "baseline_query_status": rows[0]["query_status"],
        "candidate_query_initiated": rows[1]["query_initiated"],
        "candidate_query_status": rows[1]["query_status"],
        "candidate_action": rows[1]["action"],
        "baseline_runtime_s": rows[0]["decision_runtime_s"],
        "candidate_runtime_s": rows[1]["decision_runtime_s"],
        "candidate_predictive_states": rows[1]["predictive_state_evaluations"],
        "candidate_predictive_trajectories": rows[1]["predictive_trajectory_evaluations"],
        "smoke_results_sha256": sha256(path),
    }
    return result


def _read_raw(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _avg(vals: list[float]) -> float:
    return math.fsum(vals) / len(vals) if vals else math.nan


def _scope_groups(rows: list[dict[str, str]]):
    specs = [("overall", "all", lambda r: True)]
    for factor in ("channel", "profile", "query_cost"):
        for level in sorted({r[factor] for r in rows}):
            specs.append((factor, level, lambda r, factor=factor, level=level: r[factor] == level))
    return [(scope, value, [r for r in rows if predicate(r)]) for scope, value, predicate in specs]


def analyze(raw_path: Path, pilot: dict) -> dict:
    start = time.perf_counter()
    rows = _read_raw(raw_path)
    expected_cells = 2 * 2 * 2 * 4 * 5 * 10
    expected_rows = expected_cells * 4
    if len(rows) != expected_rows:
        raise ValueError(f"Expected {expected_rows} raw executions, found {len(rows)}.")
    cell_policy: dict[str, set[str]] = {}
    for r in rows:
        cell_policy.setdefault(r["scenario_id"], set()).add(r["policy"])
    if len(cell_policy) != expected_cells or any(v != set(POLICIES) for v in cell_policy.values()):
        raise ValueError("Scenario/policy pairing incomplete or duplicated in raw output.")
    if any(r["verifier_passed"] != "True" for r in rows):
        raise ValueError("At least one raw policy execution failed independent verification.")

    descriptive = []
    paired = []
    comparisons = (
        ("slot_aware_information_aware_agent", "information_aware_agent"),
        ("information_aware_agent", "cost_aware_no_query"),
        ("slot_aware_information_aware_agent", "cost_aware_no_query"),
        ("information_aware_agent", "always_edge"),
        ("slot_aware_information_aware_agent", "always_edge"),
    )
    metrics = {
        "realized_objective": lambda r: float(r["realized_objective"]),
        "deadline_success": lambda r: float(r["deadline_met"] == "True"),
        "query_frequency": lambda r: float(r["query_initiated"] == "True"),
        "latency_s": lambda r: float(r["actual_latency_s"]),
        "device_energy_j": lambda r: float(r["device_energy_j"]),
        "communication_bytes": lambda r: float(r["total_communication_bytes_delivered"]),
        "decision_runtime_s": lambda r: float(r["decision_runtime_s"]),
    }
    for scope, group_value, subset in _scope_groups(rows):
        by_policy = {name: [r for r in subset if r["policy"] == name] for name in POLICIES}
        for policy_name, group in by_policy.items():
            n = len(group)
            local_n = sum(r["action"] == "local" for r in group)
            edge_n = sum(r["action"] == "edge" for r in group)
            queried = [r for r in group if r["query_initiated"] == "True"]
            descriptive.append({
                "row_type": "policy_summary", "scope": scope, "group": group_value,
                "policy": policy_name, "comparison": "", "metric": "", "n": n,
                "completion_rate": _avg([float(r["completed"] == "True") for r in group]),
                "deadline_success_rate": _avg([float(r["deadline_met"] == "True") for r in group]),
                "deadline_miss_rate": _avg([float(r["deadline_met"] != "True") for r in group]),
                "mean_latency_s": _avg([float(r["actual_latency_s"]) for r in group]),
                "mean_device_energy_j": _avg([float(r["device_energy_j"]) for r in group]),
                "mean_communication_bytes": _avg([float(r["total_communication_bytes_delivered"]) for r in group]),
                "mean_realized_objective": _avg([float(r["realized_objective"]) for r in group]),
                "query_frequency": _avg([float(r["query_initiated"] == "True") for r in group]),
                "query_success_rate_when_initiated": _avg([float(r["query_completed"] == "True") for r in queried]) if queried else math.nan,
                "local_action_rate": local_n / n if n else math.nan,
                "edge_action_rate": edge_n / n if n else math.nan,
                "mean_decision_runtime_s": _avg([float(r["decision_runtime_s"]) for r in group]),
                "mean_paired_difference": "", "seed_level_sd": "", "seed_level_se": "",
                "seed_count": "", "student_t_df": "", "ci95_lower": "", "ci95_upper": "",
            })
        paired_cells: dict[str, dict[str, dict[str, str]]] = {}
        for r in subset:
            paired_cells.setdefault(r["scenario_id"], {})[r["policy"]] = r
        for candidate_name, reference_name in comparisons:
            for metric_name, getter in metrics.items():
                seed_deltas: dict[int, list[float]] = {}
                pair_values = []
                for policy_map in paired_cells.values():
                    if candidate_name not in policy_map or reference_name not in policy_map:
                        continue
                    a = policy_map[candidate_name]
                    b = policy_map[reference_name]
                    delta = getter(a) - getter(b)
                    seed = int(a["seed"])
                    seed_deltas.setdefault(seed, []).append(delta)
                    pair_values.append(delta)
                seed_means = [_avg(v) for _, v in sorted(seed_deltas.items())]
                k = len(seed_means)
                avg = _avg(seed_means)
                sd = statistics.stdev(seed_means) if k > 1 else math.nan
                se = sd / math.sqrt(k) if k > 1 else math.nan
                tcrit = T_CRIT_DF4_95 if k == 5 else math.nan
                half = tcrit * se if k == 5 else math.nan
                paired.append({
                    "row_type": "paired_difference", "scope": scope, "group": group_value,
                    "policy": candidate_name, "comparison": f"{candidate_name} minus {reference_name}",
                    "metric": metric_name, "n": len(pair_values),
                    "completion_rate": "", "deadline_success_rate": "", "deadline_miss_rate": "",
                    "mean_latency_s": "", "mean_device_energy_j": "", "mean_communication_bytes": "",
                    "mean_realized_objective": "", "query_frequency": "", "query_success_rate_when_initiated": "",
                    "local_action_rate": "", "edge_action_rate": "", "mean_decision_runtime_s": "",
                    "mean_paired_difference": avg, "seed_level_sd": sd, "seed_level_se": se,
                    "seed_count": k, "student_t_df": k - 1,
                    "ci95_lower": avg - half if k == 5 else math.nan,
                    "ci95_upper": avg + half if k == 5 else math.nan,
                })
    write_csv(OUT / "policy_comparison.csv", descriptive + paired)

    # Query/action condition table with aligned cells and explicit decision changes.
    summary: dict[tuple, list[dict[str, str]]] = {}
    for r in rows:
        key = (r["profile"], r["channel"], r["query_cost"], r["observation_quality"], r["observation_age"], r["policy"])
        summary.setdefault(key, []).append(r)
    query_action = []
    for key, group in sorted(summary.items()):
        initiated = [r for r in group if r["query_initiated"] == "True"]
        query_action.append({
            "profile": key[0], "channel": key[1], "query_cost": key[2],
            "observation_quality": key[3], "observation_age": key[4], "policy": key[5],
            "episodes": len(group), "query_initiated_n": len(initiated),
            "query_success_n": sum(r["query_status"] == "success" for r in group),
            "query_failure_n": sum(r["query_status"] == "failure" for r in group),
            "query_frequency": len(initiated) / len(group),
            "local_action_n": sum(r["action"] == "local" for r in group),
            "edge_action_n": sum(r["action"] == "edge" for r in group),
            "deadline_success_n": sum(r["deadline_met"] == "True" for r in group),
        })
    write_csv(OUT / "query_and_action_summary.csv", query_action)

    runtime = []
    for scope, group_value, subset in _scope_groups(rows):
        for policy in POLICIES:
            vals = [float(r["decision_runtime_s"]) for r in subset if r["policy"] == policy]
            runtime.append({
                "scope": scope, "group": group_value, "policy": policy, "n": len(vals),
                "mean_decision_runtime_s": _avg(vals),
                "median_decision_runtime_s": statistics.median(vals) if vals else math.nan,
                "p95_decision_runtime_s": float(np.percentile(vals, 95)) if vals else math.nan,
                "max_decision_runtime_s": max(vals) if vals else math.nan,
                "sum_predictive_states": sum(int(r["predictive_state_evaluations"]) for r in subset if r["policy"] == policy),
                "sum_predictive_trajectories": sum(int(r["predictive_trajectory_evaluations"]) for r in subset if r["policy"] == policy),
            })
    write_csv(OUT / "decision_runtime.csv", runtime)
    return {
        "scenario_cells": len(cell_policy), "policy_runs": len(rows),
        "verifier_passes": sum(r["verifier_passed"] == "True" for r in rows),
        "verifier_failures": sum(r["verifier_passed"] != "True" for r in rows),
        "analysis_elapsed_seconds": time.perf_counter() - start,
    }


def finalize_smoke_only(pilot_doc: dict, head: str, base_path: Path) -> dict:
    """Preserve the runtime-gate result without fabricating full-pilot tables."""
    pilot = pilot_doc["pilot"]
    smoke_path = OUT / "smoke_test_results.csv"
    smoke_meta_path = OUT / "smoke_test_metadata.json"
    smoke_meta = json.loads(smoke_meta_path.read_text(encoding="utf-8"))
    smoke_rows = _read_raw(smoke_path)
    runtime_rows = []
    query_rows = []
    for row in smoke_rows:
        runtime_rows.append({
            "scope": "smoke_validation_only",
            "scenario_id": row["scenario_id"], "policy": row["policy"],
            "decision_runtime_s": row["decision_runtime_s"],
            "predictive_state_evaluations": row["predictive_state_evaluations"],
            "predictive_trajectory_evaluations": row["predictive_trajectory_evaluations"],
            "query_initiated": row["query_initiated"], "query_status": row["query_status"],
        })
        query_rows.append({
            "scope": "smoke_validation_only", "scenario_id": row["scenario_id"],
            "profile": row["profile"], "channel": row["channel"],
            "query_cost": row["query_cost"], "observation_quality": row["observation_quality"],
            "observation_age": row["observation_age"], "policy": row["policy"],
            "query_initiated": row["query_initiated"], "query_status": row["query_status"],
            "action": row["action"], "deadline_met": row["deadline_met"],
            "verifier_passed": row["verifier_passed"],
        })
    write_csv(OUT / "decision_runtime.csv", runtime_rows)
    write_csv(OUT / "query_and_action_summary.csv", query_rows)

    candidate_rows = [r for r in smoke_rows if r["policy"] == "slot_aware_information_aware_agent"]
    pilot_smoke_rows = [r for r in candidate_rows if r["profile"] != "validation_fixture"]
    pilot_smoke_times = [float(r["decision_runtime_s"]) for r in pilot_smoke_rows]
    mean_pilot_smoke = statistics.mean(pilot_smoke_times)
    projected_candidate_hours = 1600 * mean_pilot_smoke / 3600.0
    started = datetime.now(timezone.utc).isoformat()
    report = [
        "# Sprint 10: Controlled policy A/B runtime gate",
        "",
        "## Decision",
        "",
        "**STOP. The full policy A/B campaign was not launched because the required 128-trajectory slot-aware prediction made candidate decisions prohibitively slow in the predeclared smoke benchmark.** This is a computational stop for this implementation and pilot budget, not evidence that the candidate improves or worsens realized policy performance.",
        "",
        "## Fixed design and completion status",
        "",
        "The fixed design was 2 profiles × 2 channel means × 2 query costs × 4 observation conditions × 5 seeds × 10 repetitions = 1,600 scenario-condition cells, with four policies per cell (6,400 executions). Source commit was `" + head + "`. The campaign itself completed **0/1,600 cells and 0/6,400 policy executions**. No pilot outcomes were generated, no scenarios were removed, and no full-run policy comparison was calculated.",
        "",
        "The smoke validation comprised two predeclared pilot-shaped cells (8 policy executions) plus one previously established Stage 6 positive-query functionality fixture (2 policy executions). All **10/10** smoke executions passed the existing episode verifier. The positive-query fixture is explicitly not a Sprint 10 pilot scenario and is not included in an A/B estimate.",
        "",
        "## Isolated candidate implementation",
        "",
        "`slot_aware_agent.py` subclasses the unchanged Information-Aware Agent. It retains the production Gaussian belief construction, 21-point Gauss-Hermite query estimator, query transaction planner, decision margin, local accounting, objective weights, and hard-horizon behavior. Its Edge expected costs use 128 deterministic independently seeded AR(1) slot trajectories for each evaluated belief state in the no-query estimate, hypothetical post-query estimates, and final action choice. Query and environment random streams are separate. The actual query and execution still use the existing environment and were independently verified in the smoke cases.",
        "",
        "The deterministic 40 dB and −15 dB fixtures preserved the baseline Edge and Local decisions respectively, and candidate/baseline no-query cost, query cost, and query-decision outputs matched. A query-enabled smoke fixture also produced a successful actual query for both the frozen-SNR baseline and candidate; the candidate then selected Local. Both results passed verification.",
        "",
        "During the deterministic consistency check, a small energy-accounting issue was identified in the Sprint 9 helper: its Edge energy included pre-action query idle time, while query energy was also added separately. Sprint 10 corrects this only inside the isolated candidate by removing that pre-action idle portion before adding the actual query energy. No production files or saved Sprint 9 artifacts were modified.",
        "",
        "## Smoke runtime measurements",
        "",
        "| Smoke case | Frozen-SNR decision time (s) | Slot-aware decision time (s) | Candidate predictive states | Candidate trajectories |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in smoke_rows:
        if row["policy"] == "slot_aware_information_aware_agent":
            baseline = next(r for r in smoke_rows if r["scenario_id"] == row["scenario_id"] and r["policy"] == "information_aware_agent")
            report.append(
                f"| {row['scenario_id']} | {float(baseline['decision_runtime_s']):.6f} | "
                f"{float(row['decision_runtime_s']):.6f} | {row['predictive_state_evaluations']} | "
                f"{row['predictive_trajectory_evaluations']} |"
            )
    report.extend([
        "",
        f"For the two pilot-shaped smoke cases, candidate decision time averaged **{mean_pilot_smoke:.3f} s** (range {min(pilot_smoke_times):.3f} to {max(pilot_smoke_times):.3f} s), compared with approximately 0.037 s for the frozen-SNR baseline. A direct linear projection for 1,600 candidate decisions is **{projected_candidate_hours:.2f} hours**, before result execution, verifier, or analysis overhead. The separate positive-query fixture took {float(smoke_meta['positive_query_path_smoke']['candidate_runtime_s']):.3f} s and evaluated {smoke_meta['positive_query_path_smoke']['candidate_predictive_trajectories']:,} trajectories. Runtime depends on posterior states and sampled channel paths, so these projections are indicative rather than a guaranteed full-run duration.",
        "",
        "The candidate evaluated 359–442 distinct belief/action-start states in the pilot-shaped smoke cells, with 128 trajectories per state. The full design would require roughly 1600 × 400 × 128 = 81.9 million slot-aware execution trajectories at this scale. The measured runtime exceeds a practical single-campaign budget, so the full experiment was stopped before launch. The trajectory count was not reduced.",
        "",
        "## Saved evidence and missing full-run outputs",
        "",
        "`smoke_test_results.csv` contains all ten validated smoke executions. `decision_runtime.csv` and `query_and_action_summary.csv` are marked `smoke_validation_only`; they are not full-pilot summaries. The full-pilot `raw_policy_results.csv` and `policy_comparison.csv` were not created because no full-pilot executions occurred. No realized policy-level conclusion can be drawn.",
        "",
        "## Limitations and next action",
        "",
        "The smoke benchmark covers only a few fixed functional states and cannot establish subgroup runtime distribution or policy performance. The candidate has not completed the four-policy A/B. The next engineering step is to optimize the same 128-trajectory execution estimator with batched/vectorized slot accounting and profile it against the unchanged transmission utility. Preserve the 128-path count, verify numerical equivalence, rerun the smoke benchmark, and seek authorization before launching the full pilot if projected runtime is acceptable.",
        "",
        "**STOP**",
    ])
    report_text = "\n".join(report) + "\n"
    (OUT / "sprint10_report.md").write_text(report_text, encoding="utf-8")

    try:
        matplotlib_version = importlib.metadata.version("matplotlib")
    except importlib.metadata.PackageNotFoundError:
        matplotlib_version = "not-installed"
    try:
        pytest_version = importlib.metadata.version("pytest")
    except importlib.metadata.PackageNotFoundError:
        pytest_version = "not-installed"
    commands = [
        {"command": "python -m py_compile results/slot_aware_policy_sprint10/slot_aware_agent.py results/slot_aware_policy_sprint10/run_policy_ab.py", "exit_status": 0},
        {"command": "python results/slot_aware_policy_sprint10/run_policy_ab.py --smoke", "exit_status": 0},
        {"command": "python results/slot_aware_policy_sprint10/run_policy_ab.py --query-smoke", "exit_status": 0},
    ]
    artifacts = {}
    for name in ("slot_aware_agent.py", "run_policy_ab.py", "pilot_config.toml", "smoke_test_results.csv",
                 "smoke_test_metadata.json", "decision_runtime.csv", "query_and_action_summary.csv", "sprint10_report.md"):
        path = OUT / name
        artifacts[name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    metadata = {
        "phase": "sprint10_smoke_runtime_gate_only",
        "status": "stopped_before_full_campaign_due_to_prohibitive_runtime",
        "source_commit": head,
        "working_tree_note": "Only new files were created under the Sprint 10 results directory; source baseline/configuration were not modified. Existing untracked Sprint 1-9 results remain untouched.",
        "python_version": platform.python_version(),
        "package_versions": {"numpy": importlib.metadata.version("numpy"), "matplotlib": matplotlib_version, "pytest": pytest_version},
        "commands": commands,
        "failed_attempts": [
            {"command": "python results/slot_aware_policy_sprint10/run_policy_ab.py --smoke", "exit_status": 1, "cause": "Deterministic query-cost equality exposed duplicated pre-action idle energy in the Sprint 9 helper; corrected within isolated candidate."},
            {"command": "python results/slot_aware_policy_sprint10/run_policy_ab.py --smoke", "exit_status": 1, "cause": "Pilot TOML mapping tables were initially top-level; corrected table nesting before successful smoke execution."},
        ],
        "pilot_config_sha256": sha256(PILOT_PATH),
        "base_config_sha256": sha256(base_path),
        "stage7_experiment_config_sha256": sha256(ROOT / pilot["stage7_experiment_config"]),
        "candidate_implementation_sha256": sha256(OUT / "slot_aware_agent.py"),
        "pilot_scope_expected": {"scenario_condition_cells": 1600, "policies": 4, "policy_executions": 6400},
        "pilot_scope_actual": {"scenario_condition_cells": 0, "policy_executions": 0, "launched": False},
        "smoke_scope_actual": {"pilot_shaped_cells": 2, "additional_stage6_query_validation_fixtures": 1,
                               "smoke_policy_executions": len(smoke_rows),
                               "verifier_passes": sum(r["verifier_passed"] == "True" for r in smoke_rows),
                               "verifier_failures": sum(r["verifier_passed"] != "True" for r in smoke_rows)},
        "runtime_gate": {
            "pilot_shaped_candidate_mean_seconds": mean_pilot_smoke,
            "pilot_shaped_candidate_min_seconds": min(pilot_smoke_times),
            "pilot_shaped_candidate_max_seconds": max(pilot_smoke_times),
            "candidate_linear_projected_hours_for_1600_decisions": projected_candidate_hours,
            "decision": "stop before full campaign",
            "full_run_raw_hash": None,
        },
        "smoke_metadata": smoke_meta,
        "artifacts": artifacts,
        "full_pilot_artifacts_not_generated": ["raw_policy_results.csv", "policy_comparison.csv"],
        "report_recorded_at_utc": started,
    }
    (OUT / "execution_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": metadata["status"], "pilot_launched": False,
                      "candidate_smoke_mean_s": mean_pilot_smoke,
                      "linear_estimated_candidate_hours": projected_candidate_hours,
                      "smoke_verifier_passes": metadata["smoke_scope_actual"]["verifier_passes"],
                      "smoke_verifier_failures": metadata["smoke_scope_actual"]["verifier_failures"]}, indent=2))
    return metadata


def full_run(base, pilot, query_levels) -> dict:
    started_dt = datetime.now(timezone.utc)
    started = time.perf_counter()
    rows = []
    cells = 0
    for profile_name in pilot["profiles"]:
        p = pilot["profiles"][profile_name]
        for seed in pilot["seeds"]:
            for task_index in range(int(pilot["tasks_per_seed_profile_channel"])):
                for channel in pilot["channels"]:
                    task, trace, channel_seed, obs_seed, family = create_scenario(
                        base=base, pilot=pilot, seed=int(seed), task_index=task_index,
                        profile_name=profile_name, channel=channel,
                    )
                    for query in pilot["query_costs"]:
                        for quality in pilot["observation_qualities"]:
                            for age in pilot["observation_ages"]:
                                sid = f"{family}__query-{query}__obs-{quality}__age-{age}"
                                rows.extend(run_policy_set(
                                    base=base, pilot=pilot, scenario_id=sid, family_id=family,
                                    seed=int(seed), task_index=task_index, profile_name=profile_name,
                                    channel=channel, query_cost=query, quality=quality, age=age,
                                    task=task, trace=trace, channel_seed=channel_seed,
                                    observation_seed=obs_seed, query_levels=query_levels,
                                    policy_names=POLICIES,
                                ))
                                cells += 1
                    if cells % 80 == 0:
                        print(f"Completed {cells}/1600 cells; candidate decisions run so far: "
                              f"{sum(r['policy']=='slot_aware_information_aware_agent' for r in rows)}", flush=True)
    if cells != 1600 or len(rows) != 6400:
        raise RuntimeError(f"Count mismatch: {cells} scenario cells, {len(rows)} policy runs.")
    failures = [r for r in rows if not r["verifier_passed"]]
    if failures:
        raise RuntimeError(f"Independent verifier failed for {len(failures)} executions.")
    raw_path = OUT / "raw_policy_results.csv"
    write_csv(raw_path, rows)
    print(f"Raw results saved before summaries: {raw_path}", flush=True)
    return {
        "start_time_utc": started_dt.isoformat(),
        "finish_time_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "scenario_cells": cells, "policy_runs": len(rows),
        "verifier_passes": len(rows), "verifier_failures": 0,
        "raw_sha256": sha256(raw_path), "raw_bytes": raw_path.stat().st_size,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--query-smoke", action="store_true")
    parser.add_argument("--finalize-smoke-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    pilot_doc = tomllib.loads(PILOT_PATH.read_text(encoding="utf-8"))
    pilot = pilot_doc["pilot"]
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    if head != pilot["source_commit"]:
        raise RuntimeError(f"Required source commit {pilot['source_commit']}, found {head}.")
    base_path = ROOT / pilot["base_config"]
    base = load_config(base_path)
    _, query_levels = configured(base, pilot)
    if args.finalize_smoke_only:
        result = finalize_smoke_only(pilot_doc, head, ROOT / pilot["base_config"])
        return 0
    if args.query_smoke:
        query_result = run_query_path_smoke(base, pilot)
        smoke_meta_path = OUT / "smoke_test_metadata.json"
        smoke_meta = json.loads(smoke_meta_path.read_text(encoding="utf-8"))
        smoke_meta["positive_query_path_smoke"] = query_result
        smoke_meta["positive_query_smoke_command"] = "python results/slot_aware_policy_sprint10/run_policy_ab.py --query-smoke"
        smoke_meta["smoke"]["raw_smoke_sha256"] = query_result["smoke_results_sha256"]
        smoke_meta_path.write_text(json.dumps(smoke_meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(query_result, indent=2))
        return 0
    if args.smoke:
        t0 = time.perf_counter()
        smoke = run_smoke(base, pilot, query_levels)
        smoke_elapsed = time.perf_counter() - t0
        smoke["total_wall_seconds"] = smoke_elapsed
        smoke["estimated_full_candidate_decision_hours_from_smoke_mean"] = (
            (1600 * statistics.mean(smoke["candidate_runtime_s"])) / 3600
        )
        smoke_meta = {
            "phase": "predeclared_smoke_and_runtime_benchmark", "source_commit": head,
            "smoke": smoke, "python_version": platform.python_version(),
            "numpy_version": np.__version__, "pilot_config_sha256": sha256(PILOT_PATH),
            "base_config_sha256": sha256(base_path),
            "candidate_sha256": sha256(OUT / "slot_aware_agent.py"),
            "command": "python results/slot_aware_policy_sprint10/run_policy_ab.py --smoke",
            "exit_status": 0,
        }
        (OUT / "smoke_test_metadata.json").write_text(json.dumps(smoke_meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(smoke_meta, indent=2))
        return 0
    if args.analyze_only:
        raw_path = OUT / "raw_policy_results.csv"
        result = analyze(raw_path, pilot)
        print(json.dumps(result, indent=2))
        return 0
    start_dt = datetime.now(timezone.utc)
    run_meta = full_run(base, pilot, query_levels)
    analysis = analyze(OUT / "raw_policy_results.csv", pilot)
    package_names = ("numpy", "matplotlib", "pytest")
    meta = {
        "phase": "sprint10_controlled_policy_ab",
        "source_commit": head,
        "python_version": platform.python_version(),
        "package_versions": {name: importlib.metadata.version(name) for name in package_names},
        "exact_full_command": "python results/slot_aware_policy_sprint10/run_policy_ab.py",
        "exit_status": 0,
        "pilot_config": str(PILOT_PATH.relative_to(ROOT).as_posix()),
        "pilot_config_sha256": sha256(PILOT_PATH),
        "base_config_sha256": sha256(base_path),
        "stage7_experiment_config_sha256": sha256(ROOT / pilot["stage7_experiment_config"]),
        "candidate_source_sha256": sha256(OUT / "slot_aware_agent.py"),
        "runner_source_sha256": sha256(Path(__file__)),
        "scenario_seed_recipe": "uint32 SeedSequence([seed, profile_index, task_index, channel_index, purpose])",
        "channel_seed_purpose": pilot["channel_seed_purpose"],
        "observation_seed_purpose": pilot["observation_seed_purpose"],
        "prediction_seed_recipe": "Sprint 9 SHA256-derived independent stream keyed by scenario ID and belief state, master 20261125; separated from environment RNGs.",
        "configuration": pilot_doc,
        "execution": run_meta,
        "analysis": analysis,
        "generated_files": {},
        "limitations": [
            "Fixed synthetic profiles A/B are not calibrated application workloads.",
            "The predictive candidate uses a 128-trajectory Monte Carlo estimator and has finite-sample decision noise, although streams are deterministic.",
            "The policy pilot is exploratory with five independent seeds; subgroup intervals have limited precision.",
        ],
    }
    for name in ("raw_policy_results.csv", "policy_comparison.csv", "query_and_action_summary.csv", "decision_runtime.csv", "sprint10_report.md"):
        path = OUT / name
        meta["generated_files"][name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    meta["generated_files"]["execution_metadata.json"] = {"path": "execution_metadata.json"}
    (OUT / "execution_metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"execution": run_meta, "analysis": analysis}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
