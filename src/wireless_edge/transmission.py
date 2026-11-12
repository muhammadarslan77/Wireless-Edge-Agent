"""Reliable-link, slot-integrated payload transmission."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from .channel import ChannelTrace
from .config import WirelessConfig
from .physics import effective_transmission_rate_bps


TransmissionDirection = Literal["uplink", "downlink"]


@dataclass(frozen=True, slots=True)
class TransmissionResult:
    transmission_start_time_s: float
    transmission_completion_time_s: float
    actual_transmission_duration_s: float
    successfully_delivered_bits: int
    bytes_transmitted: int
    energy_consumption_j: float
    timed_out: bool
    partial_transfer: bool
    channel_slot_references: tuple[int, ...]
    direction: TransmissionDirection


def transmit_payload(
    *,
    payload_bits: int,
    starting_time_s: float,
    channel_trace: ChannelTrace,
    wireless_config: WirelessConfig,
    direction: TransmissionDirection,
    simulation_horizon_s: float,
) -> TransmissionResult:
    """Transmit whole-byte payload over a time-varying SNR trace.

    Rate is recomputed for each occupied slot. Incomplete timeout delivery is
    rounded down to whole bytes; reported bits are exactly eight times bytes.
    Energy is transmitter-side radio energy ``P_tx_W * airtime_s``. For
    downlink this is edge transmitter energy, not device receive energy.
    """
    if isinstance(payload_bits, bool) or not isinstance(payload_bits, int) or payload_bits < 0:
        raise ValueError("payload_bits must be a non-negative integer number of bits.")
    if payload_bits % 8:
        raise ValueError("payload_bits must be divisible by 8 for exact whole-byte accounting.")
    if direction not in ("uplink", "downlink"):
        raise ValueError("direction must be 'uplink' or 'downlink'.")
    for name, value in (("starting_time_s", starting_time_s), ("simulation_horizon_s", simulation_horizon_s)):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")
    if starting_time_s < 0:
        raise ValueError("starting_time_s must be zero or greater.")
    if simulation_horizon_s < starting_time_s:
        raise ValueError("simulation_horizon_s must be at or after starting_time_s.")

    requested_bits = payload_bits
    if requested_bits == 0:
        return TransmissionResult(starting_time_s, starting_time_s, 0.0, 0, 0, 0.0, False, False, (), direction)

    dt = channel_trace.slot_duration_s
    time_s = starting_time_s
    continuous_capacity_bits = 0.0
    slots: list[int] = []
    completed = False
    while time_s < simulation_horizon_s:
        slot_index = channel_trace.slot_index_at(time_s)
        slot_end_s = (slot_index + 1) * dt
        interval_end_s = min(slot_end_s, simulation_horizon_s)
        interval_s = interval_end_s - time_s
        if interval_s <= 0:
            break
        snr_db = channel_trace.snr_db_for_slot(slot_index)
        rate_bps = effective_transmission_rate_bps(
            wireless_config.phy_efficiency,
            wireless_config.bandwidth_hz,
            snr_db,
        )
        if rate_bps <= 0 or not math.isfinite(rate_bps):
            raise ValueError("channel produced an invalid transmission rate.")
        if slot_index not in slots:
            slots.append(slot_index)
        interval_capacity_bits = rate_bps * interval_s
        remaining_bits = requested_bits - continuous_capacity_bits
        if interval_capacity_bits >= remaining_bits:
            time_s += remaining_bits / rate_bps
            continuous_capacity_bits = float(requested_bits)
            completed = True
            break
        continuous_capacity_bits += interval_capacity_bits
        time_s = interval_end_s

    end_time_s = time_s if completed else simulation_horizon_s
    duration_s = max(0.0, end_time_s - starting_time_s)
    if completed:
        delivered_bits = requested_bits
    else:
        delivered_bits = min(requested_bits, int(continuous_capacity_bits // 8) * 8)
    delivered_bytes = delivered_bits // 8
    timed_out = not completed
    partial = timed_out and delivered_bits > 0
    return TransmissionResult(
        transmission_start_time_s=starting_time_s,
        transmission_completion_time_s=end_time_s,
        actual_transmission_duration_s=duration_s,
        successfully_delivered_bits=delivered_bits,
        bytes_transmitted=delivered_bytes,
        energy_consumption_j=wireless_config.transmit_power_w * duration_s,
        timed_out=timed_out,
        partial_transfer=partial,
        channel_slot_references=tuple(slots),
        direction=direction,
    )
