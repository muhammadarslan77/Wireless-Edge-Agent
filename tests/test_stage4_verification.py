from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from wireless_edge import load_config
from wireless_edge.channel import ChannelTrace, generate_channel_trace
from wireless_edge.environment import EpisodeEnvironment
from wireless_edge.models import Task
from wireless_edge.physics import effective_transmission_rate_bps
from wireless_edge.transmission import transmit_payload
from wireless_edge.verification import verify_episode


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "configs" / "default.toml")


def make_trace(config=CONFIG, *, mean_snr_db: float = 30.0, sigma_db: float = 0.0, seed: int = 3):
    return generate_channel_trace(
        seed=seed,
        horizon_s=config.task.episode_timeout_s,
        mean_snr_db=mean_snr_db,
        sigma_db=sigma_db,
        temporal_correlation=config.wireless.temporal_correlation,
        slot_duration_s=config.wireless.channel_slot_duration_s,
        prehistory_s=max(config.observation.initial_observation_age_s, 0.05),
    )


def make_task(*, input_bytes=1_000, cycles=1_000_000_000, output_bytes=1_000, deadline_s=5.0):
    return Task(3, input_bytes, cycles, deadline_s, output_bytes, 0.0)


def execute(task, action="edge", config=CONFIG, *, mean_snr_db=30.0, seed=17):
    trace = make_trace(config, mean_snr_db=mean_snr_db, seed=seed)
    result = EpisodeEnvironment(
        episode_id="verify-episode", task=task, config=config,
        channel_trace=trace, observation_seed=9,
    ).execute(action)
    return trace, result


def test_independent_verifier_reconstructs_local_outcome_and_energy() -> None:
    task = make_task(deadline_s=1.0)
    trace, result = execute(task, "local")
    report = verify_episode(task=task, config=CONFIG, channel_trace=trace, result=result)
    assert report.verified, report.errors
    assert report.local_computation_duration_s == pytest.approx(1.0)
    assert report.reconstructed_completion_time_s == pytest.approx(1.0)
    assert report.deadline_met
    assert report.reconstructed_device_energy_j == pytest.approx(1.0)
    assert report.communication_overhead_bytes == 0
    assert report.query_execution_time_s == 0


def test_independent_verifier_reconstructs_edge_transmission_and_total_time() -> None:
    task = make_task(input_bytes=1_000, cycles=2_000_000_000, output_bytes=500)
    trace, result = execute(task, "edge", mean_snr_db=35.0)
    report = verify_episode(task=task, config=CONFIG, channel_trace=trace, result=result)
    assert report.verified, report.errors
    assert report.input_payload_bits == 8_000
    assert report.input_delivered_bits == 8_000
    assert report.output_payload_bits == 4_000
    assert report.output_delivered_bits == 4_000
    assert report.edge_computation_duration_s == pytest.approx(0.2)
    assert report.propagation_delay_s == pytest.approx(2 * CONFIG.query.propagation_delay_s)
    assert report.communication_overhead_bytes == 1_500
    assert report.attempted_communication_bytes == 1_500
    assert report.reconstructed_completion_time_s == pytest.approx(result.completion_time_s)
    assert report.reconstructed_device_energy_j == pytest.approx(result.device_energy_j)
    assert report.query_execution_time_s == 0


def test_verifier_detects_tampered_environment_totals_and_event_records() -> None:
    task = make_task()
    trace, result = execute(task)
    changed_total = replace(result, device_energy_j=result.device_energy_j + 1.0)
    report_total = verify_episode(task=task, config=CONFIG, channel_trace=trace, result=changed_total)
    assert not report_total.verified
    assert any("device_energy_j" in error for error in report_total.errors)

    changed_event = replace(result.events[0], delivered_bytes=result.events[0].delivered_bytes - 1)
    changed_log = replace(result, events=(changed_event,) + result.events[1:])
    report_log = verify_episode(task=task, config=CONFIG, channel_trace=trace, result=changed_log)
    assert not report_log.verified
    assert any("delivered_bytes" in error for error in report_log.errors)


def test_verifier_checks_event_ordering_and_reliable_link_counters() -> None:
    task = make_task()
    trace, result = execute(task)
    first, second, *tail = result.events
    out_of_order = replace(result, events=(second, first, *tail))
    report = verify_episode(task=task, config=CONFIG, channel_trace=trace, result=out_of_order)
    assert not report.verified
    assert any("chronologically" in error or "expected input_transmission" in error for error in report.errors)

    retry_event = replace(result.events[0], retry_count=1)
    retry_result = replace(result, events=(retry_event,) + result.events[1:])
    retry_report = verify_episode(task=task, config=CONFIG, channel_trace=trace, result=retry_result)
    assert not retry_report.verified
    assert any("retries or ACK losses" in error for error in retry_report.errors)


def test_verifier_reconstructs_timeout_and_dropped_partial_transfer() -> None:
    short = replace(CONFIG, task=replace(CONFIG.task, episode_timeout_s=0.01))
    task = make_task(input_bytes=100_000)
    trace, result = execute(task, config=short, mean_snr_db=-20.0)
    report = verify_episode(task=task, config=short, channel_trace=trace, result=result)
    assert report.verified, report.errors
    assert report.hard_timeout and report.dropped
    assert not report.deadline_met
    assert report.reconstructed_end_time_s == pytest.approx(0.01)
    assert report.input_delivered_bits == result.events[0].delivered_bytes * 8
    assert report.communication_overhead_bytes == result.events[0].delivered_bytes


def test_exact_slot_boundary_uses_next_slot() -> None:
    trace = ChannelTrace(0.01, 0, (0.0, 30.0, 30.0), 15.0, 15.0, 0.0)
    result = transmit_payload(
        payload_bits=8_000,
        starting_time_s=0.01,
        channel_trace=trace,
        wireless_config=CONFIG.wireless,
        direction="uplink",
        simulation_horizon_s=0.02,
    )
    expected = 8_000 / effective_transmission_rate_bps(0.8, 1_000_000, 30.0)
    assert result.channel_slot_references == (1,)
    assert result.actual_transmission_duration_s == pytest.approx(expected)


def test_decimal_slot_boundary_does_not_stop_multi_slot_transfer() -> None:
    trace = ChannelTrace(0.01, 0, tuple([20.0] * 1_002), 20.0, 0.0, 0.9)
    assert trace.slot_index_at(0.29) == 29
    result = transmit_payload(
        payload_bits=80_000,
        starting_time_s=0.0,
        channel_trace=trace,
        wireless_config=CONFIG.wireless,
        direction="uplink",
        simulation_horizon_s=1.0,
    )
    assert not result.timed_out
    assert result.bytes_transmitted == 10_000
    assert result.channel_slot_references[0] == 0
    assert result.channel_slot_references[-1] > 0


def test_very_low_snr_rate_is_positive_and_transfer_times_out_cleanly() -> None:
    rate = effective_transmission_rate_bps(0.8, 1_000_000, -300.0)
    assert rate > 0
    trace = ChannelTrace(0.01, 0, (-300.0, -300.0), -300.0, 0.0, 0.9)
    transfer = transmit_payload(
        payload_bits=8,
        starting_time_s=0.0,
        channel_trace=trace,
        wireless_config=CONFIG.wireless,
        direction="uplink",
        simulation_horizon_s=0.02,
    )
    assert transfer.timed_out and not transfer.partial_transfer
    assert transfer.bytes_transmitted == transfer.successfully_delivered_bits == 0


@pytest.mark.parametrize(
    ("task", "expected_completed"),
    [
        (make_task(input_bytes=1, cycles=1, output_bytes=1, deadline_s=1.0), True),
        (make_task(input_bytes=2_000_000, cycles=100_000_000, output_bytes=10_000, deadline_s=10.0), True),
    ],
)
def test_small_and_large_edge_tasks_reach_verified_completion(task, expected_completed) -> None:
    trace, result = execute(task, mean_snr_db=50.0)
    report = verify_episode(task=task, config=CONFIG, channel_trace=trace, result=result)
    assert result.completed is expected_completed
    assert report.verified, report.errors


def test_deadline_equality_and_late_completion_are_independently_classified() -> None:
    equality_task = make_task(input_bytes=1, cycles=1_000_000_000, output_bytes=1, deadline_s=1.0)
    trace, result = execute(equality_task, "local")
    report = verify_episode(task=equality_task, config=CONFIG, channel_trace=trace, result=result)
    assert report.verified and report.deadline_met
    late_task = replace(equality_task, deadline_s=0.999)
    late_trace, late_result = execute(late_task, "local")
    late_report = verify_episode(task=late_task, config=CONFIG, channel_trace=late_trace, result=late_result)
    assert late_report.verified and not late_report.deadline_met
    assert late_report.reconstructed_completion_time_s == pytest.approx(1.0)


def test_invalid_configuration_is_rejected_by_environment_and_verifier() -> None:
    invalid = replace(CONFIG, computing=replace(CONFIG.computing, user_cpu_frequency_hz=0.0))
    trace = make_trace(invalid)
    task = make_task()
    with pytest.raises(ValueError, match="user_cpu_frequency_hz"):
        EpisodeEnvironment(
            episode_id="invalid", task=task, config=invalid,
            channel_trace=trace, observation_seed=1,
        )
    _, valid_result = execute(task, "local")
    report = verify_episode(task=task, config=invalid, channel_trace=trace, result=valid_result)
    assert not report.verified
    assert any("invalid configuration" in error for error in report.errors)


def test_policy_view_contains_only_public_task_and_observation_snapshot() -> None:
    task = make_task()
    trace, _ = execute(task, "local")
    env = EpisodeEnvironment(
        episode_id="view", task=task, config=CONFIG, channel_trace=trace, observation_seed=5
    )
    view = env.policy_view()
    field_names = {field.name for field in fields(view)}
    assert field_names == {"task_info", "observation", "simulation_time_s"}
    assert view.task_info == task
    assert not hasattr(view, "channel_trace")
    assert not hasattr(view, "future_channel")
    assert not hasattr(view.observation, "actual_snr_db")
    assert not hasattr(view.observation, "channel_trace")
    assert not hasattr(view.observation, "hidden_state")


def test_long_seeded_channel_trace_has_stationary_statistics() -> None:
    mean_db = 6.0
    sigma_db = 3.0
    rho = 0.7
    trace = generate_channel_trace(
        seed=712,
        horizon_s=2_000.0,
        mean_snr_db=mean_db,
        sigma_db=sigma_db,
        temporal_correlation=rho,
        slot_duration_s=0.01,
    )
    samples = np.asarray(trace.snr_db_values, dtype=np.float64)
    deviations = samples - mean_db
    sample_mean = float(np.mean(samples))
    sample_variance = float(np.var(deviations))
    lag_correlation = float(np.corrcoef(deviations[:-1], deviations[1:])[0, 1])
    assert abs(sample_mean - mean_db) < 0.10
    assert sample_variance == pytest.approx(sigma_db**2, rel=0.04)
    assert lag_correlation == pytest.approx(rho, abs=0.01)
    repeated = generate_channel_trace(
        seed=712,
        horizon_s=2_000.0,
        mean_snr_db=mean_db,
        sigma_db=sigma_db,
        temporal_correlation=rho,
        slot_duration_s=0.01,
    )
    assert trace == repeated


def test_invalid_channel_configuration_file_is_reported() -> None:
    path = ROOT / "configs" / "default.toml"
    original = path.read_text(encoding="utf-8")
    bad = original.replace("channel_slot_duration_s = 0.01", "channel_slot_duration_s = 0.0")
    temp = path.parent / "_invalid_stage4_test.toml"
    try:
        temp.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError, match="channel_slot_duration_s"):
            load_config(temp)
    finally:
        if temp.exists():
            temp.unlink()
