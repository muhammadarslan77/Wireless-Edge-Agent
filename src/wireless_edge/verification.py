"""Independent reconstruction and integrity checks for episode execution.

The verifier consumes a task, configuration, trace, and structured events. It
recalculates compute durations, slot-integrated radio capacity, propagation,
completion, deadline status, and device energy; final episode totals are only
compared against those independent reconstructions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .channel import ChannelTrace
from .config import ProjectConfig
from .environment import EpisodeResult, EventRecord
from .models import Task


@dataclass(frozen=True, slots=True)
class VerificationReport:
    verified: bool
    errors: tuple[str, ...]
    reconstructed_completion_time_s: float | None
    reconstructed_end_time_s: float
    reconstructed_elapsed_time_s: float
    local_computation_duration_s: float
    edge_computation_duration_s: float
    propagation_delay_s: float
    input_payload_bits: int
    input_delivered_bits: int
    output_payload_bits: int
    output_delivered_bits: int
    attempted_communication_bytes: int
    communication_overhead_bytes: int
    reconstructed_device_energy_j: float
    deadline_met: bool
    hard_timeout: bool
    dropped: bool
    query_execution_time_s: float


@dataclass(frozen=True, slots=True)
class _Transfer:
    expected_end_s: float
    completed: bool
    delivered_bytes: int
    slots: tuple[int, ...]
    energy_j: float


def _close(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-9)


def _independent_rate_bps(efficiency: float, bandwidth_hz: float, snr_db: float) -> float:
    """Independent Shannon-rate evaluation, intentionally not imported from physics."""
    gamma = 10.0 ** (snr_db / 10.0)
    return efficiency * bandwidth_hz * math.log1p(gamma) / math.log(2.0)


def _integrate_transfer(
    *, payload_bytes: int, start_s: float, horizon_s: float,
    trace: ChannelTrace, efficiency: float, bandwidth_hz: float, transmit_power_w: float,
) -> _Transfer:
    if payload_bytes == 0:
        return _Transfer(start_s, True, 0, (), 0.0)
    remaining_bits = payload_bytes * 8.0
    capacity_bits = 0.0
    time_s = start_s
    slots: list[int] = []
    complete_end: float | None = None
    while time_s < horizon_s:
        slot = trace.slot_index_at(time_s)
        end_of_slot = (slot + 1) * trace.slot_duration_s
        segment_end = min(end_of_slot, horizon_s)
        segment_duration = segment_end - time_s
        if segment_duration <= 0:
            break
        snr_db = trace.snr_db_for_slot(slot)
        rate = _independent_rate_bps(efficiency, bandwidth_hz, snr_db)
        if not math.isfinite(rate) or rate <= 0:
            # A mathematically valid but subnormal channel contributes no
            # representable capacity; continue to the next slot/horizon.
            time_s = segment_end
            if slot not in slots:
                slots.append(slot)
            continue
        if slot not in slots:
            slots.append(slot)
        capacity_this_slot = rate * segment_duration
        if capacity_this_slot >= remaining_bits - capacity_bits:
            complete_end = time_s + (remaining_bits - capacity_bits) / rate
            capacity_bits = remaining_bits
            break
        capacity_bits += capacity_this_slot
        time_s = segment_end

    completed = complete_end is not None
    expected_end = complete_end if completed else horizon_s
    delivered_bytes = payload_bytes if completed else min(payload_bytes, math.floor(capacity_bits / 8.0))
    airtime = max(0.0, expected_end - start_s)
    return _Transfer(expected_end, completed, delivered_bytes, tuple(slots), transmit_power_w * airtime)


def verify_episode(
    *,
    task: Task,
    config: ProjectConfig,
    channel_trace: ChannelTrace,
    result: EpisodeResult,
) -> VerificationReport:
    """Reconstruct and verify one local or edge episode from its records."""
    errors: list[str] = []
    input_payload_bits = task.input_size_bytes * 8
    output_payload_bits = task.output_size_bytes * 8
    input_delivered_bits = 0
    output_delivered_bits = 0
    attempted_comm_bytes = 0
    comm_bytes = 0
    local_duration = 0.0
    edge_duration = 0.0
    propagation_total = 0.0
    energy_j = 0.0
    query_time = 0.0
    query_energy = 0.0

    def fail(message: str) -> None:
        errors.append(message)

    def compare(label: str, actual: float, expected: float) -> None:
        if not math.isfinite(actual) or not _close(actual, expected):
            fail(f"{label}: recorded {actual!r}, reconstructed {expected!r}.")

    # Configuration sanity is checked here independently of environment setup.
    positive_config = {
        "task.episode_timeout_s": config.task.episode_timeout_s,
        "computing.user_cpu_frequency_hz": config.computing.user_cpu_frequency_hz,
        "computing.edge_cpu_frequency_hz": config.computing.edge_cpu_frequency_hz,
        "computing.cpu_power_w": config.computing.cpu_power_w,
        "computing.idle_power_w": config.computing.idle_power_w,
        "wireless.bandwidth_hz": config.wireless.bandwidth_hz,
        "wireless.phy_efficiency": config.wireless.phy_efficiency,
        "wireless.transmit_power_w": config.wireless.transmit_power_w,
        "wireless.channel_slot_duration_s": config.wireless.channel_slot_duration_s,
    }
    for name, value in positive_config.items():
        if not math.isfinite(value) or value <= 0:
            fail(f"invalid configuration: {name} must be finite and positive.")
    if config.wireless.phy_efficiency > 1:
        fail("invalid configuration: wireless.phy_efficiency must not exceed one.")
    if config.query.propagation_delay_s < 0 or not math.isfinite(config.query.propagation_delay_s):
        fail("invalid configuration: query.propagation_delay_s must be finite and non-negative.")
    if channel_trace.slot_duration_s != config.wireless.channel_slot_duration_s:
        fail("invalid configuration: channel trace slot duration does not match wireless configuration.")

    events = result.events
    for index, event in enumerate(events):
        if event.episode_id != result.episode_id or event.task_id != task.task_id:
            fail(f"event {index} has mismatched episode or task identity.")
        if not all(math.isfinite(v) for v in (event.start_time_s, event.end_time_s, event.energy_j)):
            fail(f"event {index} contains non-finite timestamps or energy.")
        if event.end_time_s < event.start_time_s:
            fail(f"event {index} ends before it starts.")
        if event.payload_bytes < 0 or event.delivered_bytes < 0 or event.delivered_bytes > event.payload_bytes:
            fail(f"event {index} violates payload byte conservation.")
        if event.retry_count != 0 or event.ack_loss_count != 0:
            fail(f"event {index} reports retries or ACK losses in the reliable-link model.")
        if index and event.start_time_s < events[index - 1].start_time_s - 1e-12:
            fail("event log is not chronologically ordered.")
        if index and event.start_time_s < events[index - 1].end_time_s - 1e-9:
            fail(f"event {index} overlaps the preceding event.")
    start_s = task.arrival_time_s
    horizon_s = start_s + config.task.episode_timeout_s
    if result.episode_id == "" or result.task_id != task.task_id:
        fail("episode result identity does not match the task.")
    if result.action not in ("local", "edge"):
        fail(f"unknown action {result.action!r}.")

    # Event consumption is sequential and checks the declared type at each
    # point in the reconstructed execution path.
    event_index = 0

    def take(expected_type: str) -> EventRecord | None:
        nonlocal event_index
        if event_index >= len(events):
            fail(f"missing {expected_type} event.")
            return None
        event = events[event_index]
        event_index += 1
        if event.event_type != expected_type:
            fail(f"expected {expected_type} event, found {event.event_type}.")
        return event

    def check_event(
        event: EventRecord | None,
        *, expected_start: float, expected_end: float, payload: int,
        delivered: int, energy: float = 0.0, status: str,
        slots: tuple[int, ...] | None = None,
    ) -> None:
        if event is None:
            return
        compare(f"{event.event_type}.start_time_s", event.start_time_s, expected_start)
        compare(f"{event.event_type}.end_time_s", event.end_time_s, expected_end)
        if event.payload_bytes != payload:
            fail(f"{event.event_type}.payload_bytes: recorded {event.payload_bytes}, expected {payload}.")
        if event.delivered_bytes != delivered:
            fail(f"{event.event_type}.delivered_bytes: recorded {event.delivered_bytes}, expected {delivered}.")
        compare(f"{event.event_type}.energy_j", event.energy_j, energy)
        if event.completion_status != status:
            fail(f"{event.event_type}.completion_status: recorded {event.completion_status}, expected {status}.")
        if slots is not None and event.channel_slot_references != slots:
            fail(f"{event.event_type} has incorrect channel slot references.")

    def check_transfer(
        event_type: str, payload: int, expected_start: float,
        *, device_energy_override: float | None = None,
    ) -> _Transfer:
        nonlocal attempted_comm_bytes, comm_bytes
        event = take(event_type)
        transfer = _integrate_transfer(
            payload_bytes=payload,
            start_s=expected_start,
            horizon_s=horizon_s,
            trace=channel_trace,
            efficiency=config.wireless.phy_efficiency,
            bandwidth_hz=config.wireless.bandwidth_hz,
            transmit_power_w=config.wireless.transmit_power_w,
        )
        attempted_comm_bytes += payload
        comm_bytes += transfer.delivered_bytes
        status = "completed" if transfer.completed else "timeout_partial" if transfer.delivered_bytes else "timeout"
        check_event(
            event,
            expected_start=expected_start,
            expected_end=transfer.expected_end_s,
            payload=payload,
            delivered=transfer.delivered_bytes,
            energy=transfer.energy_j if device_energy_override is None else device_energy_override,
            status=status,
            slots=transfer.slots,
        )
        return transfer

    start_s = task.arrival_time_s
    horizon_s = start_s + config.task.episode_timeout_s
    action_start_s = start_s

    # A query is a verified event prefix. Reconstruct both transfers,
    # propagation and server processing from the same hidden scenario trace.
    query_types = {
        "query_request_transmission", "query_uplink_propagation",
        "query_server_processing", "query_measurement",
        "query_response_transmission", "query_downlink_propagation",
    }
    if events and events[0].event_type in query_types:
        query_begin_s = start_s
        request_bytes = config.query.request_size_bytes
        response_bytes = config.query.response_size_bytes
        request = check_transfer("query_request_transmission", request_bytes, start_s)
        if request.completed:
            up_prop = take("query_uplink_propagation")
            up_end, up_done = _propagate(request.expected_end_s, config.query.propagation_delay_s, horizon_s)
            propagation_total += up_end - request.expected_end_s
            check_event(
                up_prop, expected_start=request.expected_end_s, expected_end=up_end,
                payload=request_bytes, delivered=request_bytes if up_done else 0,
                energy=config.computing.idle_power_w * (up_end - request.expected_end_s),
                status="completed" if up_done else "timeout",
                slots=_slots_between(channel_trace, request.expected_end_s, up_end),
            )
            action_start_s = up_end
            if up_done:
                server_full_end = up_end + config.query.server_processing_delay_s
                server_end = min(server_full_end, horizon_s)
                server_done = server_full_end <= horizon_s
                server = take("query_server_processing")
                check_event(
                    server, expected_start=up_end, expected_end=server_end,
                    payload=0, delivered=0,
                    energy=config.computing.idle_power_w * (server_end - up_end),
                    status="completed" if server_done else "timeout",
                    slots=_slots_between(channel_trace, up_end, server_end),
                )
                action_start_s = server_end
                if server_done:
                    measurement = take("query_measurement")
                    check_event(
                        measurement, expected_start=server_end, expected_end=server_end,
                        payload=0, delivered=0, status="completed", slots=(),
                    )
                    if measurement is not None:
                        if measurement.measurement_time_s is None:
                            fail("query measurement event is missing its timestamp.")
                        else:
                            compare("query.measurement_time_s", measurement.measurement_time_s, server_end)
                    response_start = server_end
                    predicted_response = _integrate_transfer(
                        payload_bytes=response_bytes, start_s=response_start,
                        horizon_s=horizon_s, trace=channel_trace,
                        efficiency=config.wireless.phy_efficiency,
                        bandwidth_hz=config.wireless.bandwidth_hz,
                        transmit_power_w=config.wireless.transmit_power_w,
                    )
                    response = check_transfer(
                        "query_response_transmission", response_bytes, response_start,
                        device_energy_override=config.computing.idle_power_w *
                        (predicted_response.expected_end_s - response_start),
                    )
                    action_start_s = response.expected_end_s
                    if response.completed:
                        down_prop = take("query_downlink_propagation")
                        down_end, down_done = _propagate(response.expected_end_s, config.query.propagation_delay_s, horizon_s)
                        propagation_total += down_end - response.expected_end_s
                        check_event(
                            down_prop, expected_start=response.expected_end_s, expected_end=down_end,
                            payload=response_bytes, delivered=response_bytes if down_done else 0,
                            energy=config.computing.idle_power_w * (down_end - response.expected_end_s),
                            status="completed" if down_done else "timeout",
                            slots=_slots_between(channel_trace, response.expected_end_s, down_end),
                        )
                        action_start_s = down_end
        else:
            action_start_s = request.expected_end_s
        query_time = action_start_s - query_begin_s
        query_energy = request.energy_j + config.computing.idle_power_w * max(
            0.0, query_time - (request.expected_end_s - query_begin_s)
        )

    completed = False
    completion_time: float | None = None
    end_time = horizon_s

    if result.action == "local" and all(v > 0 and math.isfinite(v) for v in positive_config.values()):
        expected_duration = task.required_cpu_cycles / config.computing.user_cpu_frequency_hz
        expected_end = min(action_start_s + expected_duration, horizon_s)
        local_duration = expected_end - action_start_s
        completed = action_start_s + expected_duration <= horizon_s
        end_time = expected_end
        energy_j = config.computing.cpu_power_w * local_duration
        event = take("local_computation")
        local_slots = _slots_between(channel_trace, action_start_s, expected_end)
        check_event(
            event, expected_start=action_start_s, expected_end=expected_end,
            payload=task.input_size_bytes,
            delivered=task.input_size_bytes if completed else 0,
            energy=energy_j,
            status="completed" if completed else "timeout",
            slots=local_slots,
        )
        if completed:
            completion_time = expected_end
    elif result.action == "edge" and all(v > 0 and math.isfinite(v) for v in positive_config.values()):
        uplink = check_transfer("input_transmission", task.input_size_bytes, action_start_s)
        input_delivered_bits = uplink.delivered_bytes * 8
        if uplink.completed:
            prop_event = take("uplink_propagation")
            prop_end, prop_done = _propagate(
                uplink.expected_end_s, config.query.propagation_delay_s, horizon_s
            )
            prop_duration = prop_end - uplink.expected_end_s
            propagation_total += prop_duration
            check_event(
                prop_event, expected_start=uplink.expected_end_s, expected_end=prop_end,
                payload=task.input_size_bytes,
                delivered=task.input_size_bytes if prop_done else 0,
                status="completed" if prop_done else "timeout",
                slots=_slots_between(channel_trace, uplink.expected_end_s, prop_end),
            )
            if prop_done:
                edge_full_duration = task.required_cpu_cycles / config.computing.edge_cpu_frequency_hz
                edge_full_end = prop_end + edge_full_duration
                edge_end = min(edge_full_end, horizon_s)
                edge_duration = edge_end - prop_end
                edge_done = edge_full_end <= horizon_s
                edge_event = take("edge_processing")
                check_event(
                    edge_event, expected_start=prop_end, expected_end=edge_end,
                    payload=task.input_size_bytes,
                    delivered=task.input_size_bytes if edge_done else 0,
                    status="completed" if edge_done else "timeout",
                    slots=_slots_between(channel_trace, prop_end, edge_end),
                )
                if edge_done:
                    downlink = check_transfer("result_transmission", task.output_size_bytes, edge_end)
                    output_delivered_bits = downlink.delivered_bytes * 8
                    if downlink.completed:
                        down_prop_event = take("downlink_propagation")
                        final_end, down_prop_done = _propagate(
                            downlink.expected_end_s, config.query.propagation_delay_s, horizon_s
                        )
                        propagation_total += final_end - downlink.expected_end_s
                        check_event(
                            down_prop_event, expected_start=downlink.expected_end_s,
                            expected_end=final_end, payload=task.output_size_bytes,
                            delivered=task.output_size_bytes if down_prop_done else 0,
                            status="completed" if down_prop_done else "timeout",
                            slots=_slots_between(channel_trace, downlink.expected_end_s, final_end),
                        )
                        if down_prop_done:
                            completed = True
                            completion_time = final_end
                            end_time = final_end
        if not completed:
            end_time = horizon_s
        energy_j = uplink.energy_j + config.computing.idle_power_w * max(0.0, end_time - action_start_s - (uplink.expected_end_s - action_start_s))
    else:
        fail("invalid configuration prevents independent execution reconstruction.")

    if completed:
        deadline_met = completion_time is not None and completion_time <= task.arrival_time_s + task.deadline_s
        terminal_status = "completed_on_time" if deadline_met else "completed_late"
        terminal = take("task_completion")
        check_event(
            terminal, expected_start=completion_time, expected_end=completion_time,
            payload=0, delivered=0, status=terminal_status, slots=(),
        )
    else:
        deadline_met = False
    if event_index != len(events):
        fail(f"unexpected event(s) after reconstructed execution: {len(events) - event_index}.")

    if completed:
        end_time = completion_time if completion_time is not None else end_time
    hard_timeout = not completed and _close(end_time, horizon_s)
    dropped = not completed
    compare("episode.start_time_s", result.start_time_s, start_s)
    compare("episode.end_time_s", result.end_time_s, end_time)
    compare("episode.elapsed_time_s", result.elapsed_time_s, end_time - start_s)
    if result.completion_time_s is None:
        if completion_time is not None:
            fail("episode completion_time_s is missing for a completed task.")
    elif completion_time is None:
        fail("episode reports completion_time_s for an incomplete task.")
    else:
        compare("episode.completion_time_s", result.completion_time_s, completion_time)
    if result.completed != completed:
        fail(f"episode.completed: recorded {result.completed}, reconstructed {completed}.")
    if result.deadline_met != deadline_met:
        fail(f"episode.deadline_met: recorded {result.deadline_met}, reconstructed {deadline_met}.")
    expected_result_status = "timeout" if not completed else "completed_on_time" if deadline_met else "completed_late"
    if result.completion_status != expected_result_status:
        fail(f"episode.completion_status: recorded {result.completion_status}, expected {expected_result_status}.")
    compare("episode.device_energy_j", result.device_energy_j, energy_j + query_energy)
    if input_delivered_bits == 0 and result.action == "edge":
        input_event = next((e for e in events if e.event_type == "input_transmission"), None)
        if input_event is not None:
            input_delivered_bits = input_event.delivered_bytes * 8
    if result.action == "local":
        input_delivered_bits = input_payload_bits if completed else 0
    return VerificationReport(
        verified=not errors,
        errors=tuple(errors),
        reconstructed_completion_time_s=completion_time,
        reconstructed_end_time_s=end_time,
        reconstructed_elapsed_time_s=end_time - start_s,
        local_computation_duration_s=local_duration,
        edge_computation_duration_s=edge_duration,
        propagation_delay_s=propagation_total,
        input_payload_bits=input_payload_bits,
        input_delivered_bits=input_delivered_bits,
        output_payload_bits=output_payload_bits,
        output_delivered_bits=output_delivered_bits,
        attempted_communication_bytes=attempted_comm_bytes,
        communication_overhead_bytes=comm_bytes,
        reconstructed_device_energy_j=energy_j,
        deadline_met=deadline_met,
        hard_timeout=hard_timeout,
        dropped=dropped,
        query_execution_time_s=query_time,
    )


def _slots_between(trace: ChannelTrace, start_s: float, end_s: float) -> tuple[int, ...]:
    if end_s <= start_s:
        return ()
    first = trace.slot_index_at(start_s)
    last = trace.slot_index_before(end_s)
    return tuple(range(first, last + 1))


def _propagate(start_s: float, delay_s: float, horizon_s: float) -> tuple[float, bool]:
    full_end = start_s + delay_s
    return min(full_end, horizon_s), full_end <= horizon_s
