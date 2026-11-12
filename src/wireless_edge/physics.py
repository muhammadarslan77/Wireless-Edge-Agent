"""Pure physical formula helpers using named SI units.

Noise power is returned in dBm. Frequencies are in hertz, rates in bits/second,
computation times in seconds, power in watts, and energy in joules. The noise
power formula uses the thermal noise density constant ``-174 dBm/Hz`` directly;
it does not convert that result to linear watts.
"""

from __future__ import annotations

import math


def _finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def bytes_to_bits(payload_bytes: int) -> int:
    """Convert a non-negative payload size in bytes to bits (8 bits per byte)."""
    if isinstance(payload_bytes, bool) or not isinstance(payload_bytes, int) or payload_bytes < 0:
        raise ValueError("payload_bytes must be a non-negative integer number of bytes.")
    return payload_bytes * 8


def required_cpu_cycles(input_size_bytes: int, cycles_per_byte: float) -> float:
    """Return required CPU cycles as ``input_bytes * cycles_per_byte``."""
    if isinstance(input_size_bytes, bool) or not isinstance(input_size_bytes, int) or input_size_bytes <= 0:
        raise ValueError("input_size_bytes must be a positive integer number of bytes.")
    cycles_per_byte = _finite("cycles_per_byte", cycles_per_byte)
    if cycles_per_byte <= 0:
        raise ValueError("cycles_per_byte must be greater than zero.")
    return input_size_bytes * cycles_per_byte


def deadline_from_local_time_s(local_time_s: float, alpha: float) -> float:
    """Return deadline ``alpha * local_time_s`` in seconds."""
    local_time_s = _finite("local_time_s", local_time_s)
    alpha = _finite("alpha", alpha)
    if local_time_s <= 0:
        raise ValueError("local_time_s must be greater than zero.")
    if alpha <= 0:
        raise ValueError("alpha must be greater than zero.")
    return alpha * local_time_s


def noise_power_dbm(bandwidth_hz: float, noise_figure_db: float) -> float:
    """Return ``-174 + 10 log10(B_Hz) + NF_dB`` in dBm."""
    bandwidth_hz = _finite("bandwidth_hz", bandwidth_hz)
    noise_figure_db = _finite("noise_figure_db", noise_figure_db)
    if bandwidth_hz <= 0:
        raise ValueError("bandwidth_hz must be greater than zero.")
    if noise_figure_db < 0:
        raise ValueError("noise_figure_db must be zero or greater.")
    return -174.0 + 10.0 * math.log10(bandwidth_hz) + noise_figure_db


def snr_db_to_linear(snr_db: float) -> float:
    """Convert SNR in dB to dimensionless linear ratio ``10 ** (SNR_dB / 10)``."""
    snr_db = _finite("snr_db", snr_db)
    try:
        result = 10.0 ** (snr_db / 10.0)
    except OverflowError as exc:
        raise ValueError("snr_db is outside the supported numeric range.") from exc
    if not math.isfinite(result):
        raise ValueError("snr_db is outside the supported numeric range.")
    return result


def effective_transmission_rate_bps(
    efficiency: float,
    bandwidth_hz: float,
    snr_db: float,
) -> float:
    """Return ``efficiency * B * log2(1 + gamma)`` in bits/second."""
    efficiency = _finite("efficiency", efficiency)
    bandwidth_hz = _finite("bandwidth_hz", bandwidth_hz)
    if not 0 < efficiency <= 1:
        raise ValueError("efficiency must be greater than zero and at most one.")
    if bandwidth_hz <= 0:
        raise ValueError("bandwidth_hz must be greater than zero.")
    gamma = snr_db_to_linear(snr_db)
    # log1p avoids rounding 1 + gamma back to 1 for very low, but valid, SNR.
    rate_bps = efficiency * bandwidth_hz * (math.log1p(gamma) / math.log(2.0))
    if not math.isfinite(rate_bps):
        raise ValueError("effective transmission rate is outside the supported numeric range.")
    return rate_bps


def local_computation_time_s(required_cpu_cycles: float, user_cpu_frequency_hz: float) -> float:
    """Return local compute time ``cycles / user_frequency_Hz`` in seconds."""
    required_cpu_cycles = _finite("required_cpu_cycles", required_cpu_cycles)
    user_cpu_frequency_hz = _finite("user_cpu_frequency_hz", user_cpu_frequency_hz)
    if required_cpu_cycles <= 0:
        raise ValueError("required_cpu_cycles must be greater than zero.")
    if user_cpu_frequency_hz <= 0:
        raise ValueError("user_cpu_frequency_hz must be greater than zero.")
    return required_cpu_cycles / user_cpu_frequency_hz


def edge_computation_time_s(required_cpu_cycles: float, edge_cpu_frequency_hz: float) -> float:
    """Return edge compute time ``cycles / edge_frequency_Hz`` in seconds."""
    required_cpu_cycles = _finite("required_cpu_cycles", required_cpu_cycles)
    edge_cpu_frequency_hz = _finite("edge_cpu_frequency_hz", edge_cpu_frequency_hz)
    if required_cpu_cycles <= 0:
        raise ValueError("required_cpu_cycles must be greater than zero.")
    if edge_cpu_frequency_hz <= 0:
        raise ValueError("edge_cpu_frequency_hz must be greater than zero.")
    return required_cpu_cycles / edge_cpu_frequency_hz


def local_device_energy_j(cpu_power_w: float, local_time_s: float) -> float:
    """Return local device energy ``CPU_power_W * local_time_s`` in joules."""
    cpu_power_w = _finite("cpu_power_w", cpu_power_w)
    local_time_s = _finite("local_time_s", local_time_s)
    if cpu_power_w <= 0:
        raise ValueError("cpu_power_w must be greater than zero.")
    if local_time_s < 0:
        raise ValueError("local_time_s must be zero or greater.")
    return cpu_power_w * local_time_s
