"""Standalone slot-aware predictive Edge model for Sprint 9.

This module predicts outcomes from the post-query Gaussian belief only. It
never accepts or reads the historical latent channel trace or realized Edge
outcome. Its small slot-integrated execution routine mirrors the established
environment and is checked against ``transmit_payload`` on deterministic
examples before predictions are generated.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wireless_edge.channel import ChannelTrace  # noqa: E402
from wireless_edge.config import load_config  # noqa: E402
from wireless_edge.physics import effective_transmission_rate_bps  # noqa: E402
from wireless_edge.transmission import transmit_payload  # noqa: E402
from wireless_edge.models import Task  # noqa: E402
from wireless_edge.environment import execute_episode  # noqa: E402
from wireless_edge.metrics import TaskOutcome, aggregate_metrics  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent
SPRINT8_CSV = ROOT / "results/edge_prediction_validation_sprint8/edge_prediction_comparison.csv"
SPRINT3_CSV = ROOT / "results/information_pilot_sprint3/raw_policy_results.csv"
DEFAULT_CONFIG = ROOT / "configs/default.toml"
MASTER_SEED = 20261125
TRAJECTORIES = 128
NUMERIC_TOL = 1e-9


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def read_inputs() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Read only task/public belief fields needed for prediction.

    Sprint 8 contains realized-outcome columns, but this candidate-generation
    function intentionally does not access them.
    """
    required_s8 = {
        "scenario_id", "query_receipt_action_start_s",
        "postquery_belief_mean_snr_db", "postquery_belief_variance_db2",
    }
    s8: dict[str, dict[str, str]] = {}
    with SPRINT8_CSV.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not required_s8 <= set(reader.fieldnames or []):
            raise ValueError("Sprint 8 comparison table lacks required belief fields.")
        for row in reader:
            sid = row["scenario_id"]
            if sid in s8:
                raise ValueError(f"Duplicate Sprint 8 scenario ID: {sid}")
            s8[sid] = {key: row[key] for key in required_s8}

    required_raw = {
        "scenario_id", "policy", "query_completed", "query_receipt_timestamp_s",
        "posterior_mean_snr_db", "posterior_variance_db2", "input_size_bytes",
        "required_cpu_cycles", "output_size_bytes", "deadline_s", "hard_horizon_s",
        "channel_mean_snr_db", "seed", "task_index", "profile", "channel",
        "action", "query_energy_j", "query_bytes_delivered", "query_latency_s",
    }
    raw: dict[str, dict[str, str]] = {}
    with SPRINT3_CSV.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not required_raw <= set(reader.fieldnames or []):
            raise ValueError("Sprint 3 raw table lacks required task or query fields.")
        for row in reader:
            if row["policy"] != "information_aware_agent" or row["query_completed"] != "True":
                continue
            sid = row["scenario_id"]
            if sid in raw:
                raise ValueError(f"Duplicate queried Sprint 3 scenario ID: {sid}")
            raw[sid] = {key: row[key] for key in required_raw}

    if len(s8) != 2132 or len(raw) != 2132 or set(s8) != set(raw):
        raise ValueError(
            f"Expected identical 2,132-case sets; Sprint 8={len(s8)}, queried Sprint 3={len(raw)}, "
            f"intersection={len(set(s8) & set(raw))}."
        )
    for sid, r in raw.items():
        p = s8[sid]
        checks = (
            (_float(r, "query_receipt_timestamp_s"), _float(p, "query_receipt_action_start_s")),
            (_float(r, "posterior_mean_snr_db"), _float(p, "postquery_belief_mean_snr_db")),
            (_float(r, "posterior_variance_db2"), _float(p, "postquery_belief_variance_db2")),
        )
        if any(abs(a - b) > NUMERIC_TOL for a, b in checks):
            raise ValueError(f"Historical belief/timestamp reconstruction mismatch: {sid}")
    return raw, s8


def _seed_for(scenario_id: str, trajectory_index: int) -> int:
    """Independent deterministic 64-bit seed from master, scenario, trajectory."""
    material = f"{MASTER_SEED}|{scenario_id}|{trajectory_index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big", signed=False)


def sample_slot_trajectories(
    *, scenario_id: str, mean_snr_db: float, variance_db2: float,
    channel_std_db: float, rho: float, slot_s: float,
    receipt_s: float, horizon_s: float, count: int = TRAJECTORIES,
) -> tuple[int, np.ndarray]:
    """Sample posterior current SNR then evolve dependent AR(1) slot values.

    The first generated value is the latent SNR in the slot containing the
    post-query decision timestamp. Each subsequent slot follows the existing
    stationary-variance AR(1) transition. The returned matrix is synthetic.
    """
    first_slot = math.floor(receipt_s / slot_s + 1e-12)
    last_slot = math.floor(horizon_s / slot_s + 1e-12)
    n_slots = last_slot - first_slot + 1
    if n_slots < 1:
        raise ValueError("Decision timestamp must not be after the hard horizon.")
    deviations = np.empty((count, n_slots), dtype=np.float64)
    innovation_scale = channel_std_db * math.sqrt(1.0 - rho * rho)
    for trajectory in range(count):
        rng = np.random.default_rng(_seed_for(scenario_id, trajectory))
        deviations[trajectory, 0] = rng.normal(0.0, math.sqrt(variance_db2))
        if n_slots > 1:
            innovations = rng.standard_normal(n_slots - 1)
            # Recurrence is intentionally sequential: this preserves AR(1)
            # dependence instead of independently resampling each slot.
            for slot in range(1, n_slots):
                deviations[trajectory, slot] = (
                    rho * deviations[trajectory, slot - 1]
                    + innovation_scale * innovations[slot - 1]
                )
    return first_slot, mean_snr_db + deviations


def _manual_transmission(
    *, payload_bytes: int, start_s: float, horizon_s: float,
    first_slot: int, values_db: np.ndarray, slot_s: float,
    efficiency: float, bandwidth_hz: float,
) -> tuple[float, int, bool]:
    """Mirror whole-byte slot-integrated delivery without allocating a trace."""
    if payload_bytes == 0:
        return start_s, 0, False
    requested_bits = payload_bytes * 8
    time_s = start_s
    capacity_bits = 0.0
    completed = False
    while time_s < horizon_s:
        position = time_s / slot_s
        nearest = round(position)
        slot = int(nearest) if math.isclose(position, nearest, rel_tol=0.0, abs_tol=1e-12) else math.floor(position)
        idx = slot - first_slot
        if idx < 0 or idx >= len(values_db):
            raise IndexError(f"Synthetic prediction trace does not cover slot {slot}.")
        interval_end = min((slot + 1) * slot_s, horizon_s)
        interval = interval_end - time_s
        if interval <= 0:
            break
        rate = effective_transmission_rate_bps(efficiency, bandwidth_hz, float(values_db[idx]))
        interval_capacity = rate * interval
        remaining = requested_bits - capacity_bits
        if interval_capacity >= remaining:
            time_s += remaining / rate
            capacity_bits = float(requested_bits)
            completed = True
            break
        capacity_bits += interval_capacity
        time_s = interval_end
    end_s = time_s if completed else horizon_s
    delivered_bytes = payload_bytes if completed else min(payload_bytes, int(capacity_bits // 8))
    return end_s, delivered_bytes, not completed


def predict_edge_trajectory(
    *, row: dict[str, str], first_slot: int, values_db: np.ndarray,
    config: Any,
) -> dict[str, float | int | bool]:
    """Execute the predicted Edge stages in environment order for one sample."""
    arrival = 0.0  # Sprint 3's episode generator constructs each task at t=0.
    receipt = _float(row, "query_receipt_timestamp_s")
    horizon = _float(row, "hard_horizon_s")
    deadline_at = arrival + _float(row, "deadline_s")
    task_input = int(row["input_size_bytes"])
    task_output = int(row["output_size_bytes"])
    cycles = float(row["required_cpu_cycles"])
    now = receipt
    query_bytes = int(row["query_bytes_delivered"])
    query_energy = _float(row, "query_energy_j")
    uplink_energy = 0.0
    uplink_duration = 0.0
    task_bytes = 0
    uplink_end, up_bytes, up_timeout = _manual_transmission(
        payload_bytes=task_input, start_s=now, horizon_s=horizon, first_slot=first_slot,
        values_db=values_db, slot_s=config.wireless.channel_slot_duration_s,
        efficiency=config.wireless.phy_efficiency, bandwidth_hz=config.wireless.bandwidth_hz,
    )
    uplink_duration = uplink_end - now
    uplink_energy = config.wireless.transmit_power_w * uplink_duration
    task_bytes += up_bytes
    now = uplink_end
    completed = False
    if not up_timeout:
        propagation_end = now + config.query.propagation_delay_s
        now = min(propagation_end, horizon)
        if propagation_end <= horizon:
            compute_end = now + cycles / config.computing.edge_cpu_frequency_hz
            now = min(compute_end, horizon)
            if compute_end <= horizon:
                downlink_end, down_bytes, down_timeout = _manual_transmission(
                    payload_bytes=task_output, start_s=now, horizon_s=horizon,
                    first_slot=first_slot, values_db=values_db,
                    slot_s=config.wireless.channel_slot_duration_s,
                    efficiency=config.wireless.phy_efficiency,
                    bandwidth_hz=config.wireless.bandwidth_hz,
                )
                task_bytes += down_bytes
                now = downlink_end
                if not down_timeout:
                    final_end = now + config.query.propagation_delay_s
                    now = min(final_end, horizon)
                    completed = final_end <= horizon
    latency = min(horizon, now) - arrival
    deadline_success = completed and now <= deadline_at
    device_edge_energy = uplink_energy + config.computing.idle_power_w * max(
        0.0, latency - uplink_duration
    )
    total_energy = query_energy + device_edge_energy
    total_bytes = query_bytes + task_bytes
    evaluation = config.evaluation
    miss = not deadline_success
    components = {
        "deadline_penalty": evaluation.deadline_penalty * float(miss),
        "latency": evaluation.latency_weight * latency,
        "energy": evaluation.energy_weight * total_energy / evaluation.energy_normalization_j,
        "communication": evaluation.communication_weight * total_bytes / evaluation.communication_normalization_bytes,
    }
    objective = sum(components.values())
    return {
        "completed": completed,
        "deadline_success": deadline_success,
        "latency_s": latency,
        "device_energy_j": total_energy,
        "communication_bytes": total_bytes,
        "task_communication_bytes": task_bytes,
        "query_bytes": query_bytes,
        "objective": objective,
        **{f"objective_{k}": v for k, v in components.items()},
    }


def deterministic_checks(config: Any) -> dict[str, Any]:
    """Small self-check against production transmission semantics and AR law."""
    dt = config.wireless.channel_slot_duration_s
    fixed_db = 10.0
    rate = effective_transmission_rate_bps(config.wireless.phy_efficiency, config.wireless.bandwidth_hz, fixed_db)
    trace = ChannelTrace(dt, 0, tuple([fixed_db] * 50), fixed_db, 0.0, 1.0)
    payload_bytes = 100_000
    start = dt  # exact slot boundary
    horizon = start + 0.25
    expected = transmit_payload(
        payload_bits=payload_bytes * 8, starting_time_s=start, channel_trace=trace,
        wireless_config=config.wireless, direction="uplink", simulation_horizon_s=horizon,
    )
    manual_end, manual_bytes, manual_timeout = _manual_transmission(
        payload_bytes=payload_bytes, start_s=start, horizon_s=horizon,
        first_slot=0, values_db=np.asarray(trace.snr_db_values), slot_s=dt,
        efficiency=config.wireless.phy_efficiency, bandwidth_hz=config.wireless.bandwidth_hz,
    )
    assert expected.timed_out and manual_timeout
    assert manual_bytes == expected.bytes_transmitted == min(payload_bytes, math.floor(rate * (horizon - start) / 8.0))
    assert abs(manual_end - expected.transmission_completion_time_s) <= 1e-12

    # Exact completion and slot-boundary accounting on a one-byte payload.
    one_byte_duration = 8.0 / rate
    exact_horizon = start + one_byte_duration
    exact_trace = ChannelTrace(dt, 0, tuple([fixed_db] * 50), fixed_db, 0.0, 1.0)
    exact_prod = transmit_payload(
        payload_bits=8, starting_time_s=start, channel_trace=exact_trace,
        wireless_config=config.wireless, direction="uplink", simulation_horizon_s=exact_horizon,
    )
    exact_end, exact_bytes, exact_timeout = _manual_transmission(
        payload_bytes=1, start_s=start, horizon_s=exact_horizon,
        first_slot=0, values_db=np.asarray(exact_trace.snr_db_values), slot_s=dt,
        efficiency=config.wireless.phy_efficiency, bandwidth_hz=config.wireless.bandwidth_hz,
    )
    assert not exact_timeout and exact_bytes == 1 and not exact_prod.timed_out
    assert abs(exact_end - exact_horizon) <= 1e-12

    first, samples_a = sample_slot_trajectories(
        scenario_id="fixed-ar-check", mean_snr_db=5.0, variance_db2=0.0,
        channel_std_db=8.0, rho=0.9, slot_s=dt, receipt_s=0.0, horizon_s=0.05, count=2,
    )
    _, samples_b = sample_slot_trajectories(
        scenario_id="fixed-ar-check", mean_snr_db=5.0, variance_db2=0.0,
        channel_std_db=8.0, rho=0.9, slot_s=dt, receipt_s=0.0, horizon_s=0.05, count=2,
    )
    assert first == 0 and np.array_equal(samples_a, samples_b)
    assert np.all(np.isfinite(samples_a)) and not np.array_equal(samples_a[:, 0], samples_a[:, 1])

    # One complete fixed-channel Edge pipeline agrees with the real environment.
    task = Task(9001, 1000, 1e9, 1.0, 10000, 0.0)
    full_trace = ChannelTrace(dt, 0, tuple([fixed_db] * 1001), fixed_db, 0.0, 1.0)
    full_row = {
        "query_receipt_timestamp_s": "0", "hard_horizon_s": "10",
        "deadline_s": "1", "input_size_bytes": "1000",
        "required_cpu_cycles": str(1e9), "output_size_bytes": "10000",
        "query_bytes_delivered": "0", "query_energy_j": "0",
    }
    full_model = predict_edge_trajectory(
        row=full_row, first_slot=0, values_db=np.full(1001, fixed_db), config=config,
    )
    full_actual = execute_episode(
        episode_id="sprint9-fixed-completion", task=task, action="edge", config=config,
        channel_trace=full_trace, observation_seed=1,
    )
    actual_full_bytes = sum(
        event.delivered_bytes for event in full_actual.events
        if event.event_type in {"input_transmission", "result_transmission"}
    )
    assert full_actual.completed and full_actual.deadline_met
    assert full_model["completed"] and full_model["deadline_success"]
    assert abs(float(full_model["latency_s"]) - full_actual.elapsed_time_s) <= 1e-12
    assert abs(float(full_model["device_energy_j"]) - full_actual.device_energy_j) <= 1e-12
    assert int(full_model["communication_bytes"]) == actual_full_bytes

    # A very short hard horizon interrupts uplink; predicted byte/energy/cost
    # accounting agrees with the actual environment's timeout record.
    short_horizon = 0.001
    short_config = replace(config, task=replace(config.task, episode_timeout_s=short_horizon))
    low_db = -20.0
    timeout_task = Task(9002, 1000, 1e9, 1.0, 10000, 0.0)
    timeout_trace = ChannelTrace(dt, 0, tuple([low_db] * 2), low_db, 0.0, 1.0)
    timeout_row = {
        "query_receipt_timestamp_s": "0", "hard_horizon_s": str(short_horizon),
        "deadline_s": "1", "input_size_bytes": "1000",
        "required_cpu_cycles": str(1e9), "output_size_bytes": "10000",
        "query_bytes_delivered": "0", "query_energy_j": "0",
    }
    timeout_model = predict_edge_trajectory(
        row=timeout_row, first_slot=0, values_db=np.asarray([low_db, low_db]), config=short_config,
    )
    timeout_actual = execute_episode(
        episode_id="sprint9-fixed-timeout", task=timeout_task, action="edge", config=short_config,
        channel_trace=timeout_trace, observation_seed=1,
    )
    actual_timeout_bytes = sum(
        event.delivered_bytes for event in timeout_actual.events
        if event.event_type in {"input_transmission", "result_transmission"}
    )
    timeout_objective = aggregate_metrics(
        [TaskOutcome(timeout_task, timeout_actual)], short_config.evaluation
    ).objective_value
    assert not timeout_actual.completed and timeout_actual.elapsed_time_s == short_horizon
    assert not timeout_model["completed"] and not timeout_model["deadline_success"]
    assert int(timeout_model["communication_bytes"]) == actual_timeout_bytes == 1
    assert abs(float(timeout_model["device_energy_j"]) - timeout_actual.device_energy_j) <= 1e-12
    assert abs(float(timeout_model["objective"]) - timeout_objective) <= 1e-12
    return {
        "constant_channel_partial_transfer_matches_transmit_payload": True,
        "whole_byte_partial_delivery_matches_independent_floor_formula": True,
        "exact_slot_boundary_completion_matches_transmit_payload": True,
        "ar_trajectories_reproducible_and_evolving": True,
        "constant_channel_complete_edge_pipeline_matches_environment": True,
        "interrupted_uplink_hard_timeout_energy_bytes_and_objective_match_environment": True,
        "channel_trace_or_future_outcome_passed_to_predictor": False,
        "constant_channel_rate_bps": rate,
        "partial_test_delivered_bytes": manual_bytes,
    }


def _record_predictions(raw: dict[str, dict[str, str]], config: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    checks = deterministic_checks(config)
    predictions: list[dict[str, Any]] = []
    started = time.perf_counter()
    for number, (sid, row) in enumerate(raw.items(), start=1):
        receipt = _float(row, "query_receipt_timestamp_s")
        horizon = _float(row, "hard_horizon_s")
        mean = _float(row, "posterior_mean_snr_db")
        variance = _float(row, "posterior_variance_db2")
        first_slot, paths = sample_slot_trajectories(
            scenario_id=sid, mean_snr_db=mean, variance_db2=variance,
            channel_std_db=config.wireless.channel_std_dev_db,
            rho=config.wireless.temporal_correlation,
            slot_s=config.wireless.channel_slot_duration_s,
            receipt_s=receipt, horizon_s=horizon,
        )
        results = [
            predict_edge_trajectory(row=row, first_slot=first_slot, values_db=path, config=config)
            for path in paths
        ]
        count = len(results)
        success = sum(bool(x["deadline_success"]) for x in results) / count
        completed = sum(bool(x["completed"]) for x in results) / count
        output: dict[str, Any] = {
            "scenario_id": sid,
            "predictive_trajectories": count,
            "slot_aware_edge_deadline_success_probability": success,
            "slot_aware_edge_completion_probability": completed,
        }
        fields = (
            "latency_s", "device_energy_j", "communication_bytes", "task_communication_bytes",
            "query_bytes", "objective", "objective_deadline_penalty", "objective_latency",
            "objective_energy", "objective_communication",
        )
        for field in fields:
            output[f"slot_aware_expected_{field}"] = float(np.mean([x[field] for x in results]))
        predictions.append(output)
        if number % 100 == 0:
            print(f"Predicted {number}/{len(raw)} episodes", flush=True)
    metadata = {
        "prediction_elapsed_seconds": time.perf_counter() - started,
        "episodes": len(predictions),
        "trajectories_per_episode": TRAJECTORIES,
        "total_predictive_trajectories": len(predictions) * TRAJECTORIES,
        "master_seed": MASTER_SEED,
        "seed_derivation": "uint64 from first 8 bytes of SHA256(f'{master_seed}|{scenario_id}|{trajectory_index}')",
        "randomness": "Each trajectory has an independent deterministically derived NumPy Generator; one posterior current sample followed by dependent AR(1) innovations.",
        "validation_checks": checks,
    }
    return predictions, metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "candidate_predictions.csv")
    parser.add_argument("--check-only", action="store_true", help="run only deterministic consistency checks")
    args = parser.parse_args()
    config = load_config(DEFAULT_CONFIG)
    if args.check_only:
        checks = deterministic_checks(config)
        metadata_path = OUTPUT_DIR / "prediction_generation_metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["validation_checks"] = checks
            metadata["post_generation_check_command"] = "python results/slot_aware_prediction_sprint9/slot_aware_predictor.py --check-only"
            metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(checks, indent=2))
        return 0
    raw, _s8_beliefs = read_inputs()
    predictions, details = _record_predictions(raw, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    metadata = {
        "phase": "candidate_prediction_generation",
        "source_commit": "51312105a350894a51c723aa2955798ba58910aa",
        "exact_command": "python results/slot_aware_prediction_sprint9/slot_aware_predictor.py",
        "exit_status": 0,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "input_sha256": {
            "sprint8_edge_prediction_comparison.csv": sha256(SPRINT8_CSV),
            "sprint3_raw_policy_results.csv": sha256(SPRINT3_CSV),
            "default.toml": sha256(DEFAULT_CONFIG),
        },
        "config_path": str(DEFAULT_CONFIG),
        "config_sha256": sha256(DEFAULT_CONFIG),
        "candidate_predictions_path": str(args.output.resolve()),
        "candidate_predictions_sha256": sha256(args.output),
        **details,
    }
    (OUTPUT_DIR / "prediction_generation_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Saved {len(predictions)} episode predictions to {args.output}")
    print(f"Elapsed seconds: {details['prediction_elapsed_seconds']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
