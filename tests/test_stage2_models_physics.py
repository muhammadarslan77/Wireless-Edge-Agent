from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from wireless_edge import load_config
from wireless_edge.models import Task
from wireless_edge.physics import (
    bytes_to_bits,
    deadline_from_local_time_s,
    edge_computation_time_s,
    effective_transmission_rate_bps,
    local_computation_time_s,
    local_device_energy_j,
    noise_power_dbm,
    required_cpu_cycles,
    snr_db_to_linear,
)
from wireless_edge.task_generation import generate_episode_task, generate_task


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "configs" / "default.toml")


def test_noise_power_at_10_mhz_and_7_db_noise_figure() -> None:
    assert noise_power_dbm(10_000_000, 7.0) == pytest.approx(-97.0)


@pytest.mark.parametrize(
    ("snr_db", "expected_linear"),
    [(5.0, 3.1622776601683795), (15.0, 31.622776601683793)],
)
def test_snr_db_to_linear(snr_db: float, expected_linear: float) -> None:
    assert snr_db_to_linear(snr_db) == pytest.approx(expected_linear)


@pytest.mark.parametrize(
    ("snr_db", "expected_rate_bps"),
    [(5.0, 16_458_985.668854361), (15.0, 40_222_461.386804156)],
)
def test_effective_transmission_rate(snr_db: float, expected_rate_bps: float) -> None:
    actual = effective_transmission_rate_bps(0.8, 10_000_000, snr_db)
    assert actual == pytest.approx(expected_rate_bps, rel=2e-4)


def test_computation_times_and_energy() -> None:
    assert local_computation_time_s(1_000_000_000, 1_000_000_000) == pytest.approx(1.0)
    assert edge_computation_time_s(1_000_000_000, 10_000_000_000) == pytest.approx(0.1)
    assert local_device_energy_j(2.5, 1.0) == pytest.approx(2.5)


def test_byte_to_bit_conversion_is_explicit() -> None:
    assert bytes_to_bits(10_000) == 80_000


def test_required_cpu_cycles_has_independent_golden_input_output() -> None:
    assert required_cpu_cycles(1_250_000, 800.0) == 1_000_000_000.0


@pytest.mark.parametrize(("alpha", "expected_deadline_s"), [(0.75, 0.75), (2.0, 2.0)])
def test_deadline_formula_has_independent_golden_input_output(
    alpha: float, expected_deadline_s: float
) -> None:
    assert deadline_from_local_time_s(1.0, alpha) == expected_deadline_s


def test_task_size_cycles_and_deadline_generation() -> None:
    task = generate_episode_task(
        task_id=0,
        rng=np.random.default_rng(2026),
        config=CONFIG,
        deadline_mode="strict",
    )
    assert 250_000 <= task.input_size_bytes <= 2_000_000
    assert task.output_size_bytes == 10_000
    cycles_per_byte = task.required_cpu_cycles / task.input_size_bytes
    assert 500.0 <= cycles_per_byte <= 2_000.0
    local_time = task.required_cpu_cycles / CONFIG.computing.user_cpu_frequency_hz
    assert task.deadline_s == pytest.approx(0.75 * local_time)


def test_relaxed_deadline_uses_configured_multiplier() -> None:
    task = generate_episode_task(
        task_id=1,
        rng=np.random.default_rng(19),
        config=CONFIG,
        deadline_mode="relaxed",
    )
    local_time = task.required_cpu_cycles / CONFIG.computing.user_cpu_frequency_hz
    assert task.deadline_s == pytest.approx(2.0 * local_time)


def test_identical_seed_reproduces_identical_task() -> None:
    first = generate_episode_task(
        task_id=4, rng=np.random.default_rng(55), config=CONFIG, deadline_mode="strict"
    )
    second = generate_episode_task(
        task_id=4, rng=np.random.default_rng(55), config=CONFIG, deadline_mode="strict"
    )
    assert first == second


def test_task_is_immutable_and_rejects_invalid_values() -> None:
    task = Task(0, 1, 10.0, 1.0, 1, 0.0)
    with pytest.raises(FrozenInstanceError):
        task.task_id = 2  # type: ignore[misc]
    with pytest.raises(ValueError, match="input_size_bytes"):
        Task(0, 0, 10.0, 1.0, 1, 0.0)


@pytest.mark.parametrize(
    "call",
    [
        lambda: noise_power_dbm(0, 7),
        lambda: effective_transmission_rate_bps(1.1, 1e6, 5),
        lambda: local_computation_time_s(1e9, 0),
        lambda: edge_computation_time_s(-1, 1e9),
        lambda: local_device_energy_j(1, -1),
    ],
)
def test_invalid_physical_parameters_are_rejected(call) -> None:
    with pytest.raises(ValueError):
        call()


def test_generator_requires_explicit_numpy_generator() -> None:
    with pytest.raises(TypeError, match="numpy.random.Generator"):
        generate_task(
            task_id=0,
            rng=42,  # type: ignore[arg-type]
            task_config=CONFIG.task,
            user_cpu_frequency_hz=CONFIG.computing.user_cpu_frequency_hz,
        )
