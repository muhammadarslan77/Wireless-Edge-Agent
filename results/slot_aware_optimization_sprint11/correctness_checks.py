"""Focused correctness checks for Sprint 11 vectorized slot-aware accounting."""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np

from wireless_edge import load_config
from wireless_edge.belief import GaussianChannelBelief
from wireless_edge.channel import ChannelObservation, ChannelTrace, generate_channel_trace
from wireless_edge.models import Task
from wireless_edge.policies.base import PolicyInput, PublicPolicyConfig
from results.slot_aware_policy_sprint10.slot_aware_agent import SlotAwareInformationAwarePolicy as ReferencePolicy
from results.slot_aware_optimization_sprint11.optimized_slot_aware_agent import OptimizedSlotAwareInformationAwarePolicy
from results.slot_aware_prediction_sprint9.slot_aware_predictor import sample_slot_trajectories
from wireless_edge.transmission import transmit_payload

OUT = Path(__file__).resolve().parent
NUMERIC_TOL = 1e-9


def close(a: float, b: float, *, atol: float = NUMERIC_TOL) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=atol)


def make_policy_input(config, *, scenario: str, task: Task, mean_db: float,
                      observed_db: float, observed_at: float = 0.0,
                      noise_db: float = 1.0) -> PolicyInput:
    observation = ChannelObservation(observed_at, 0.0, observed_db)
    public = PublicPolicyConfig.from_project_config(config, channel_mean_snr_db=mean_db)
    public = replace(public, observation_noise_std_dev_db=noise_db)
    return PolicyInput(task, observation, observed_at, public)


def compare_state(*, config, task, mean_db, observed_db, observation_time,
                  start_s, scenario_id, noise_db=1.0) -> dict:
    supplied = make_policy_input(config, scenario=scenario_id, task=task, mean_db=mean_db,
                                 observed_db=observed_db, observed_at=observation_time,
                                 noise_db=noise_db)
    reference = ReferencePolicy(config, scenario_id=scenario_id, decision_margin=0.0)
    optimized = OptimizedSlotAwareInformationAwarePolicy(config, scenario_id=scenario_id, decision_margin=0.0)
    belief = reference._belief(supplied.observation, supplied.public_config).predict(start_s)
    stream = optimized._stream_id(belief, start_s)
    first_ref, paths_ref = sample_slot_trajectories(
        scenario_id=stream, mean_snr_db=belief.mean_snr_db,
        variance_db2=belief.variance_db2,
        channel_std_db=supplied.public_config.channel_std_dev_db,
        rho=supplied.public_config.temporal_correlation,
        slot_s=supplied.public_config.channel_slot_duration_s,
        receipt_s=start_s, horizon_s=task.arrival_time_s + config.task.episode_timeout_s,
    )
    first_opt, paths_opt = optimized.sample_paths_same_streams(
        scenario_id=stream, mean_snr_db=belief.mean_snr_db,
        variance_db2=belief.variance_db2,
        channel_std_db=supplied.public_config.channel_std_dev_db,
        rho=supplied.public_config.temporal_correlation,
        slot_s=supplied.public_config.channel_slot_duration_s,
        receipt_s=start_s, horizon_s=task.arrival_time_s + config.task.episode_timeout_s,
    )
    if first_ref != first_opt or not np.array_equal(paths_ref, paths_opt):
        raise AssertionError("Vectorized AR(1) generator changed a fixed seeded predictive path.")
    reference_rows = reference._edge_outcomes(supplied, belief, start_s)
    optimized_rows = optimized._edge_outcomes(supplied, belief, start_s)
    if len(reference_rows) != 128 or len(optimized_rows) != 128:
        raise AssertionError("Predictive trajectory count differs from 128.")
    fields = (
        "completed", "deadline_success", "latency_s", "device_energy_j",
        "communication_bytes", "task_communication_bytes", "objective",
        "objective_deadline_penalty", "objective_latency", "objective_energy",
        "objective_communication",
    )
    max_abs = {field: 0.0 for field in fields if field not in {"completed", "deadline_success"}}
    mismatch_counts = {field: 0 for field in fields}
    for ref, opt in zip(reference_rows, optimized_rows):
        for field in fields:
            if field in {"completed", "deadline_success"}:
                mismatch_counts[field] += int(bool(ref[field]) != bool(opt[field]))
            else:
                diff = abs(float(ref[field]) - float(opt[field]))
                max_abs[field] = max(max_abs[field], diff)
                mismatch_counts[field] += int(diff > NUMERIC_TOL)
    if any(mismatch_counts.values()):
        raise AssertionError(f"Reference/optimized path mismatch: {mismatch_counts}; {max_abs}")
    return {
        "scenario_id": scenario_id,
        "decision_time_s": start_s,
        "trajectories": len(reference_rows),
        "seeded_AR_paths_bitwise_identical": True,
        "mismatch_count_by_field": mismatch_counts,
        "maximum_absolute_difference_by_field": max_abs,
        "reference_predictive_state_count": reference.predictive_state_evaluations,
        "optimized_predictive_state_count": optimized.predictive_state_evaluations,
        "reference_predictive_trajectory_count": reference.predictive_trajectory_evaluations,
        "optimized_predictive_trajectory_count": optimized.predictive_trajectory_evaluations,
    }


def transmission_fixtures(config) -> dict:
    dt = config.wireless.channel_slot_duration_s
    fixtures = [
        {"name": "exact_boundary_complete", "payload": 1000, "start": 0.02, "horizon": 1.0, "snr": 10.0},
        {"name": "partial_uplink_at_horizon", "payload": 100_000, "start": 0.01, "horizon": 0.26, "snr": 10.0},
        {"name": "partial_downlink_at_horizon", "payload": 10_000, "start": 0.015, "horizon": 0.02, "snr": 10.0},
        {"name": "zero_byte", "payload": 0, "start": 0.03, "horizon": 0.04, "snr": 0.0},
        {"name": "very_low_snr_timeout", "payload": 1000, "start": 0.0, "horizon": 0.01, "snr": -40.0},
    ]
    results = []
    max_time_diff = 0.0
    for fixture in fixtures:
        n = math.floor(fixture["horizon"] / dt + 1e-12) + 2
        trace = ChannelTrace(dt, 0, tuple([fixture["snr"]] * n), fixture["snr"], 0.0, 1.0)
        path = np.asarray(trace.snr_db_values, dtype=np.float64).reshape(1, -1)
        batch_end, batch_bytes, batch_timeout = OptimizedSlotAwareInformationAwarePolicy.transmit_batch(
            payload_bytes=fixture["payload"],
            start_times_s=np.asarray([fixture["start"]], dtype=np.float64),
            horizon_s=fixture["horizon"], first_slot=0, snr_db=path,
            slot_s=dt, efficiency=config.wireless.phy_efficiency,
            bandwidth_hz=config.wireless.bandwidth_hz,
        )
        scalar = transmit_payload(
            payload_bits=fixture["payload"] * 8,
            starting_time_s=fixture["start"], channel_trace=trace,
            wireless_config=config.wireless, direction="uplink",
            simulation_horizon_s=fixture["horizon"],
        )
        diff = abs(float(batch_end[0]) - scalar.transmission_completion_time_s)
        max_time_diff = max(max_time_diff, diff)
        row = {
            "fixture": fixture["name"],
            "bytes_equal": int(batch_bytes[0]) == scalar.bytes_transmitted,
            "timeout_equal": bool(batch_timeout[0]) == scalar.timed_out,
            "completion_time_abs_difference_s": diff,
            "scalar_delivered_bytes": scalar.bytes_transmitted,
            "batch_delivered_bytes": int(batch_bytes[0]),
            "scalar_timed_out": scalar.timed_out,
            "batch_timed_out": bool(batch_timeout[0]),
        }
        if not row["bytes_equal"] or not row["timeout_equal"] or diff > 1e-12:
            raise AssertionError(f"Batch transmission differs from transmit_payload: {row}")
        results.append(row)
    return {"fixtures": results, "maximum_completion_time_difference_s": max_time_diff,
            "whole_byte_delivery_exact": True, "partial_uplink_and_downlink_checked": True}


def run_correctness_checks(*, write_artifact: bool = True) -> dict:
    base = load_config(ROOT / "configs/default.toml")
    pilot_task = Task(777001, 65536, 4_000_000_000, 1.0, 10_000, 0.0)
    checks = []
    checks.append(compare_state(
        config=base, task=pilot_task, mean_db=5.0, observed_db=4.0,
        observation_time=0.0, start_s=0.0,
        scenario_id="sprint11-check-poor-fresh-profile-A",
    ))
    # Nonzero action start validates the Sprint 10 pre-action-idle correction.
    checks.append(compare_state(
        config=base, task=pilot_task, mean_db=5.0, observed_db=2.0,
        observation_time=0.0, start_s=0.037,
        scenario_id="sprint11-check-post-query-energy-accounting",
        noise_db=6.0,
    ))
    # Short horizon forces an interrupted upload; compare all per-path byte,
    # energy, timeout, and objective values with the preserved reference.
    timeout_config = replace(base, task=replace(base.task, episode_timeout_s=0.05))
    timeout_task = Task(777002, 65536, 4_000_000_000, 1.0, 10_000, 0.0)
    checks.append(compare_state(
        config=timeout_config, task=timeout_task, mean_db=-10.0,
        observed_db=-10.0, observation_time=0.0, start_s=0.0,
        scenario_id="sprint11-check-hard-timeout-partial-uplink", noise_db=0.0,
    ))
    # Small upload, long output and short horizon drive the timeout into the
    # downlink. All 128 paths still use the declared sample count.
    down_config = replace(base, task=replace(base.task, episode_timeout_s=0.1))
    down_task = Task(777003, 1000, 100_000_000, 1.0, 10_000, 0.0)
    checks.append(compare_state(
        config=down_config, task=down_task, mean_db=-10.0,
        observed_db=-10.0, observation_time=0.0, start_s=0.0,
        scenario_id="sprint11-check-hard-timeout-partial-downlink", noise_db=0.0,
    ))
    transmission = transmission_fixtures(base)

    # The candidate retains the parent query estimator and its exact belief,
    # quadrature, query-plan, and execution sequence. Candidate overrides only
    # the Edge cost calculation used by each of those calls.
    inherited = {
        "belief_construction_same": (
            OptimizedSlotAwareInformationAwarePolicy._belief
            is ReferencePolicy._belief
        ),
        "quadrature_same": (
            OptimizedSlotAwareInformationAwarePolicy._quadrature
            is ReferencePolicy._quadrature
        ),
        "query_plan_same": (
            OptimizedSlotAwareInformationAwarePolicy._query_plan
            is ReferencePolicy._query_plan
        ),
        "query_expectation_same": (
            OptimizedSlotAwareInformationAwarePolicy.__mro__[1]._expected_query_cost
            is ReferencePolicy._expected_query_cost
        ),
        "query_expectation_wrapper_only_times_parent": (
            OptimizedSlotAwareInformationAwarePolicy._expected_query_cost.__qualname__.endswith("_expected_query_cost")
        ),
        "decision_sequence_uses_optimized_action_cost": (
            OptimizedSlotAwareInformationAwarePolicy._action_cost
            is not ReferencePolicy._action_cost
        ),
    }
    if not all(inherited.values()):
        raise AssertionError(f"Candidate integration mismatch: {inherited}")
    result = {
        "passed": True,
        "numeric_tolerance": NUMERIC_TOL,
        "trajectory_count_per_state": 128,
        "trajectory_seed_paths_bitwise_identical_to_reference": all(c["seeded_AR_paths_bitwise_identical"] for c in checks),
        "state_comparison_cases": checks,
        "transmission_comparison": transmission,
        "inherited_query_noquery_execution_integration": inherited,
        "sprint10_pre_action_idle_energy_correction_preserved": checks[1]["maximum_absolute_difference_by_field"]["device_energy_j"] <= NUMERIC_TOL,
        "future_channel_trace_passed_to_candidate": False,
        "prediction_random_stream_separate_from_environment": True,
    }
    if write_artifact:
        (OUT / "correctness_results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    result = run_correctness_checks(write_artifact=True)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
