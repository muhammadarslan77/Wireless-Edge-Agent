from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from wireless_edge import load_config
from wireless_edge.channel import ChannelTrace, generate_channel_trace
from wireless_edge.environment import EpisodeEnvironment
from wireless_edge.models import Task
from wireless_edge.physics import effective_transmission_rate_bps
from wireless_edge.transmission import transmit_payload


ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = load_config(ROOT / "configs" / "default.toml")


def trace_for(config=BASE_CONFIG, *, mean_snr_db: float = 30.0, sigma_db: float = 0.0, seed: int = 7):
    return generate_channel_trace(
        seed=seed,
        horizon_s=config.task.episode_timeout_s,
        mean_snr_db=mean_snr_db,
        sigma_db=sigma_db,
        temporal_correlation=config.wireless.temporal_correlation,
        slot_duration_s=config.wireless.channel_slot_duration_s,
        prehistory_s=max(config.observation.initial_observation_age_s, 0.05),
    )


def task(*, cycles: float = 1_000_000_000, deadline_s: float = 5.0, input_bytes: int = 1_000, output_bytes: int = 1_000) -> Task:
    return Task(8, input_bytes, cycles, deadline_s, output_bytes, 0.0)


def test_channel_trace_is_reproducible_and_evolves() -> None:
    args = dict(
        horizon_s=1.0,
        mean_snr_db=4.0,
        sigma_db=3.0,
        temporal_correlation=0.8,
        slot_duration_s=0.01,
        prehistory_s=0.05,
    )
    first = generate_channel_trace(seed=99, **args)
    second = generate_channel_trace(seed=99, **args)
    other = generate_channel_trace(seed=100, **args)
    assert first == second
    assert first.snr_db_values != other.snr_db_values
    assert len(set(first.snr_db_values)) > 1
    assert first.slot_duration_s == 0.01


def test_channel_supports_poor_and_good_mean_snr_scenarios() -> None:
    poor = generate_channel_trace(
        seed=1, horizon_s=0.1, mean_snr_db=-5.0, sigma_db=0.0,
        temporal_correlation=0.9, slot_duration_s=0.01,
    )
    good = generate_channel_trace(
        seed=1, horizon_s=0.1, mean_snr_db=15.0, sigma_db=0.0,
        temporal_correlation=0.9, slot_duration_s=0.01,
    )
    assert poor.mean_snr_db == -5.0 and poor.snr_db_at(0.0) == -5.0
    assert good.mean_snr_db == 15.0 and good.snr_db_at(0.0) == 15.0
    assert BASE_CONFIG.wireless.channel_slot_duration_s == 0.01


def test_negative_time_prehistory_supports_stale_observation() -> None:
    trace = generate_channel_trace(
        seed=3,
        horizon_s=0.1,
        mean_snr_db=8.0,
        sigma_db=2.0,
        temporal_correlation=0.7,
        slot_duration_s=0.01,
        prehistory_s=0.05,
    )
    assert trace.first_slot_index == -5
    assert trace.snr_db_at(-0.02) == trace.snr_db_for_slot(-2)
    observation = trace.observe(
        observed_at_s=0.0,
        age_s=0.02,
        noise_std_dev_db=0.0,
        rng=np.random.default_rng(1),
    )
    assert observation.sample_age_s == 0.02
    assert observation.observed_snr_db == trace.snr_db_at(-0.02)


def test_transmission_duration_uses_actual_slot_and_partial_final_slot() -> None:
    trace = ChannelTrace(0.01, 0, (30.0, 30.0), 30.0, 0.0, 0.9)
    result = transmit_payload(
        payload_bits=8_000,
        starting_time_s=0.0,
        channel_trace=trace,
        wireless_config=BASE_CONFIG.wireless,
        direction="uplink",
        simulation_horizon_s=0.02,
    )
    expected_rate = effective_transmission_rate_bps(0.8, 1_000_000, 30.0)
    assert result.successfully_delivered_bits == 8_000
    assert result.bytes_transmitted == 1_000
    assert result.actual_transmission_duration_s == pytest.approx(8_000 / expected_rate)
    assert result.actual_transmission_duration_s < 0.01
    assert result.channel_slot_references == (0,)
    assert result.energy_consumption_j == pytest.approx(0.2 * result.actual_transmission_duration_s)


def test_transmission_integrates_changing_channel_across_slots() -> None:
    trace = ChannelTrace(0.01, 0, (0.0, 30.0, 30.0), 15.0, 15.0, 0.5)
    result = transmit_payload(
        payload_bits=80_000,
        starting_time_s=0.0,
        channel_trace=trace,
        wireless_config=BASE_CONFIG.wireless,
        direction="uplink",
        simulation_horizon_s=0.03,
    )
    low_rate = effective_transmission_rate_bps(0.8, 1_000_000, 0.0)
    high_rate = effective_transmission_rate_bps(0.8, 1_000_000, 30.0)
    expected = 0.01 + (80_000 - low_rate * 0.01) / high_rate
    assert result.transmission_completion_time_s == pytest.approx(expected)
    assert result.channel_slot_references == (0, 1)
    assert result.transmission_completion_time_s > 0.01


def test_partial_timeout_has_exact_whole_byte_accounting_and_zero_payload() -> None:
    trace = ChannelTrace(0.01, 0, (0.0, 0.0), 0.0, 0.0, 0.9)
    partial = transmit_payload(
        payload_bits=80_000,
        starting_time_s=0.0,
        channel_trace=trace,
        wireless_config=BASE_CONFIG.wireless,
        direction="uplink",
        simulation_horizon_s=0.015,
    )
    zero = transmit_payload(
        payload_bits=0,
        starting_time_s=0.015,
        channel_trace=trace,
        wireless_config=BASE_CONFIG.wireless,
        direction="uplink",
        simulation_horizon_s=0.015,
    )
    assert partial.timed_out and partial.partial_transfer
    assert partial.actual_transmission_duration_s == pytest.approx(0.015)
    assert partial.successfully_delivered_bits == partial.bytes_transmitted * 8
    assert partial.bytes_transmitted == 1_500
    assert not zero.timed_out and zero.bytes_transmitted == zero.successfully_delivered_bits == 0
    assert zero.actual_transmission_duration_s == 0


def test_local_execution_time_energy_deadline_and_event_accounting() -> None:
    env = EpisodeEnvironment(
        episode_id="local-1", task=task(deadline_s=1.1), config=BASE_CONFIG,
        channel_trace=trace_for(), observation_seed=5,
    )
    result = env.execute("local")
    assert result.completed and result.deadline_met
    assert result.completion_time_s == pytest.approx(1.0)
    assert result.device_energy_j == pytest.approx(1.0)
    compute_event = result.events[0]
    assert compute_event.event_type == "local_computation"
    assert compute_event.energy_j == pytest.approx(1.0)
    assert compute_event.channel_slot_references[0] == 0
    assert compute_event.channel_slot_references[-1] == 99
    assert all(e.retry_count == e.ack_loss_count == 0 for e in result.events)


def test_local_late_completion_and_hard_timeout() -> None:
    late = EpisodeEnvironment(
        episode_id="late", task=task(deadline_s=0.5), config=BASE_CONFIG,
        channel_trace=trace_for(), observation_seed=5,
    ).execute("local")
    short_config = replace(BASE_CONFIG, task=replace(BASE_CONFIG.task, episode_timeout_s=0.5))
    timeout = EpisodeEnvironment(
        episode_id="timeout", task=task(deadline_s=5.0), config=short_config,
        channel_trace=trace_for(short_config), observation_seed=5,
    ).execute("local")
    assert late.completed and not late.deadline_met and late.completion_status == "completed_late"
    assert late.events[-1].completion_status == "completed_late"
    assert not timeout.completed and not timeout.deadline_met
    assert timeout.completion_time_s is None
    assert timeout.end_time_s == pytest.approx(0.5)
    assert timeout.device_energy_j == pytest.approx(0.5)
    assert timeout.events[0].completion_status == "timeout"


def test_edge_pipeline_completion_uses_transfers_propagation_and_edge_compute() -> None:
    config = replace(BASE_CONFIG, query=replace(BASE_CONFIG.query, propagation_delay_s=0.05))
    trace = trace_for(config, mean_snr_db=30.0)
    result = EpisodeEnvironment(
        episode_id="edge-1", task=task(cycles=2_000_000_000, deadline_s=1.0), config=config,
        channel_trace=trace, observation_seed=9,
    ).execute("edge")
    by_type = {event.event_type: event for event in result.events}
    upload = by_type["input_transmission"]
    upload_propagation = by_type["uplink_propagation"]
    edge_compute = by_type["edge_processing"]
    download = by_type["result_transmission"]
    download_propagation = by_type["downlink_propagation"]
    expected_completion = (
        upload.end_time_s
        + 0.05
        + edge_compute.end_time_s - edge_compute.start_time_s
        + download.end_time_s - download.start_time_s
        + 0.05
    )
    assert result.completed and result.deadline_met
    assert result.completion_time_s == pytest.approx(expected_completion)
    assert upload_propagation.end_time_s - upload_propagation.start_time_s == pytest.approx(0.05)
    assert download_propagation.end_time_s - download_propagation.start_time_s == pytest.approx(0.05)
    assert edge_compute.end_time_s - edge_compute.start_time_s == pytest.approx(0.2)
    assert upload.delivered_bytes == 1_000 and download.delivered_bytes == 1_000
    assert upload.payload_bytes == upload.delivered_bytes
    assert upload.energy_j == pytest.approx(0.2 * (upload.end_time_s - upload.start_time_s))
    assert result.device_energy_j == pytest.approx(
        upload.energy_j + BASE_CONFIG.computing.idle_power_w * (result.elapsed_time_s - (upload.end_time_s - upload.start_time_s))
    )
    assert len(edge_compute.channel_slot_references) > 1
    assert result.events[-1].event_type == "task_completion"


def test_edge_timeout_and_policy_interface_do_not_return_latent_trace() -> None:
    config = replace(BASE_CONFIG, task=replace(BASE_CONFIG.task, episode_timeout_s=0.01))
    trace = trace_for(config, mean_snr_db=-20.0)
    env = EpisodeEnvironment(
        episode_id="edge-timeout", task=task(input_bytes=100_000), config=config,
        channel_trace=trace, observation_seed=11,
    )
    observation = env.observe_channel()
    result = env.execute("edge")
    assert not hasattr(env, "channel_trace")
    assert not hasattr(observation, "actual_snr_db")
    assert result.completion_status == "timeout"
    assert not result.completed
    tx_event = result.events[0]
    assert tx_event.completion_status in {"timeout", "timeout_partial"}
    assert tx_event.delivered_bytes <= tx_event.payload_bytes
    assert tx_event.retry_count == tx_event.ack_loss_count == 0
