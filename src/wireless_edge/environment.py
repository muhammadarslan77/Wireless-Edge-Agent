"""Single-task episode execution over a pre-generated hidden channel trace."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Literal

import numpy as np

from .channel import ChannelObservation, ChannelTrace
from .computing import plan_edge_execution, plan_local_execution
from .config import ProjectConfig
from .models import Task
from .transmission import TransmissionResult, transmit_payload


ExecutionAction = Literal["local", "edge"]


@dataclass(frozen=True, slots=True)
class EventRecord:
    episode_id: str
    task_id: int
    event_type: str
    start_time_s: float
    end_time_s: float
    payload_bytes: int
    delivered_bytes: int
    channel_slot_references: tuple[int, ...]
    energy_j: float
    retry_count: int
    ack_loss_count: int
    completion_status: str
    measurement_time_s: float | None = None


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    episode_id: str
    task_id: int
    action: ExecutionAction
    start_time_s: float
    end_time_s: float
    completion_time_s: float | None
    elapsed_time_s: float
    completed: bool
    deadline_met: bool
    completion_status: str
    device_energy_j: float
    events: tuple[EventRecord, ...]


@dataclass(frozen=True, slots=True)
class PolicyView:
    """Complete policy-facing snapshot with no latent environment objects."""

    task_info: Task
    observation: ChannelObservation
    simulation_time_s: float


class EpisodeEnvironment:
    """Execute one task while keeping the actual trace behind the public API.

    Policies can read ``task_info`` and request a noisy, stale
    ``ChannelObservation`` through ``observe_channel``. Results and event logs
    contain slot references but never actual SNR values or the trace object.
    Pass the same pre-generated ``channel_trace`` to environments used to
    compare policies under the same scenario.
    """

    def __init__(
        self,
        *,
        episode_id: str,
        task: Task,
        config: ProjectConfig,
        channel_trace: ChannelTrace,
        observation_seed: int,
    ) -> None:
        self.episode_id = str(episode_id)
        self._task = task
        self._config = config
        self._channel_trace = channel_trace
        positive_values = {
            "episode_timeout_s": config.task.episode_timeout_s,
            "user_cpu_frequency_hz": config.computing.user_cpu_frequency_hz,
            "edge_cpu_frequency_hz": config.computing.edge_cpu_frequency_hz,
            "cpu_power_w": config.computing.cpu_power_w,
            "idle_power_w": config.computing.idle_power_w,
            "bandwidth_hz": config.wireless.bandwidth_hz,
            "transmit_power_w": config.wireless.transmit_power_w,
            "channel_slot_duration_s": config.wireless.channel_slot_duration_s,
        }
        for name, value in positive_values.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"configuration {name} must be finite and greater than zero.")
        if not 0 < config.wireless.phy_efficiency <= 1:
            raise ValueError("configuration phy_efficiency must be greater than zero and at most one.")
        if not math.isfinite(config.query.propagation_delay_s) or config.query.propagation_delay_s < 0:
            raise ValueError("configuration propagation_delay_s must be finite and non-negative.")
        if (
            not math.isfinite(config.observation.initial_observation_age_s)
            or config.observation.initial_observation_age_s < 0
            or not math.isfinite(config.observation.observation_noise_std_dev_db)
            or config.observation.observation_noise_std_dev_db < 0
        ):
            raise ValueError("observation age and noise standard deviation must be finite and non-negative.")
        if isinstance(observation_seed, bool) or not isinstance(observation_seed, int):
            raise ValueError("observation_seed must be an integer.")
        self._observation_rng = np.random.default_rng(observation_seed)
        self._clock_s = task.arrival_time_s
        self._horizon_s = task.arrival_time_s + config.task.episode_timeout_s
        if channel_trace.slot_duration_s != config.wireless.channel_slot_duration_s:
            raise ValueError("channel trace slot duration must match wireless configuration.")
        if channel_trace.last_slot_index < channel_trace.slot_index_at(self._horizon_s):
            raise ValueError("channel trace does not cover the episode horizon.")
        if task.arrival_time_s - config.observation.initial_observation_age_s < (
            channel_trace.first_slot_index * channel_trace.slot_duration_s
        ):
            raise ValueError("channel trace prehistory is too short for the initial observation age.")
        self._has_executed = False
        self._query_events: list[EventRecord] = []
        self._query_energy_j = 0.0
        self._query_count = 0

    @property
    def task_info(self) -> Task:
        """Public immutable task description; contains no channel state."""
        return self._task

    @property
    def simulation_time_s(self) -> float:
        """Current public simulation clock."""
        return self._clock_s

    def observe_channel(self) -> ChannelObservation:
        """Return the configured noisy observation of a stale channel sample."""
        return self._channel_trace.observe(
            observed_at_s=self._clock_s,
            age_s=self._config.observation.initial_observation_age_s,
            noise_std_dev_db=self._config.observation.observation_noise_std_dev_db,
            rng=self._observation_rng,
        )

    def policy_view(self) -> PolicyView:
        """Return the explicit policy-facing data snapshot for this time."""
        return PolicyView(
            task_info=self._task,
            observation=self.observe_channel(),
            simulation_time_s=self._clock_s,
        )

    def _slot_references(self, start_time_s: float, end_time_s: float) -> tuple[int, ...]:
        if end_time_s <= start_time_s:
            return ()
        first = self._channel_trace.slot_index_at(start_time_s)
        last = self._channel_trace.slot_index_before(end_time_s)
        return tuple(range(first, last + 1))

    def _event(
        self,
        event_type: str,
        start_s: float,
        end_s: float,
        *,
        payload_bytes: int = 0,
        delivered_bytes: int = 0,
        energy_j: float = 0.0,
        slots: tuple[int, ...] | None = None,
        status: str = "completed",
        measurement_time_s: float | None = None,
    ) -> EventRecord:
        return EventRecord(
            episode_id=self.episode_id,
            task_id=self._task.task_id,
            event_type=event_type,
            start_time_s=start_s,
            end_time_s=end_s,
            payload_bytes=payload_bytes,
            delivered_bytes=delivered_bytes,
            channel_slot_references=slots if slots is not None else self._slot_references(start_s, end_s),
            energy_j=energy_j,
            retry_count=0,
            ack_loss_count=0,
            completion_status=status,
            measurement_time_s=measurement_time_s,
        )

    @property
    def query_port(self):
        """Restricted capability for one configured query transaction."""
        return _RestrictedQueryPort(self)

    def _perform_query_transaction(self):
        """Run the configured query internally; no latent values leave here."""
        from .query_tool import QueryResult

        if self._has_executed:
            raise RuntimeError("cannot query after task execution has started.")
        if self._query_count >= min(1, self._config.query.max_queries_per_task):
            raise RuntimeError("query limit for this task has been reached.")
        self._query_count += 1
        start_s = self._clock_s
        events: list[EventRecord] = []
        request_bytes = self._config.query.request_size_bytes
        response_bytes = self._config.query.response_size_bytes
        request = transmit_payload(
            payload_bits=request_bytes * 8, starting_time_s=start_s,
            channel_trace=self._channel_trace, wireless_config=self._config.wireless,
            direction="uplink", simulation_horizon_s=self._horizon_s,
        )
        events.append(self._transmission_event("query_request_transmission", request, request_bytes))
        now_s = request.transmission_completion_time_s
        measurement_s: float | None = None
        receipt_s = now_s
        observation: ChannelObservation | None = None

        def propagate(kind: str, at_s: float, payload_bytes: int) -> tuple[float, bool]:
            end_s, done, event = self._propagation_event(kind, at_s, payload_bytes)
            event = replace(
                event,
                energy_j=self._config.computing.idle_power_w * (end_s - at_s),
            )
            events.append(event)
            return end_s, done

        finished = not request.timed_out
        if finished:
            now_s, finished = propagate("query_uplink_propagation", now_s, request_bytes)
        if finished:
            delay = self._config.query.server_processing_delay_s
            end_s = min(now_s + delay, self._horizon_s)
            finished = now_s + delay <= self._horizon_s
            events.append(self._event(
                "query_server_processing", now_s, end_s,
                energy_j=self._config.computing.idle_power_w * (end_s - now_s),
                status="completed" if finished else "timeout",
            ))
            now_s = end_s
        if finished:
            measurement_s = now_s
            events.append(self._event(
                "query_measurement", now_s, now_s,
                measurement_time_s=measurement_s,
            ))
            # The environment samples the hidden process and adds sensor noise;
            # neither the trace nor its RNG is exposed through QueryPort.
            snr = self._channel_trace.snr_db_at(measurement_s)
            noise = float(self._observation_rng.normal(
                0.0, self._config.observation.observation_noise_std_dev_db
            ))
            response = transmit_payload(
                payload_bits=response_bytes * 8, starting_time_s=now_s,
                channel_trace=self._channel_trace, wireless_config=self._config.wireless,
                direction="downlink", simulation_horizon_s=self._horizon_s,
            )
            response_idle = self._config.computing.idle_power_w * response.actual_transmission_duration_s
            response_event = self._transmission_event("query_response_transmission", response, response_bytes)
            events.append(replace(response_event, energy_j=response_idle))
            now_s = response.transmission_completion_time_s
            finished = not response.timed_out
            if finished:
                now_s, finished = propagate("query_downlink_propagation", now_s, response_bytes)
            if finished:
                receipt_s = now_s
                observation = ChannelObservation(
                    observed_at_s=receipt_s,
                    sample_age_s=max(0.0, receipt_s - measurement_s),
                    observed_snr_db=snr + noise,
                )

        # Idle energy covers propagation, server work, and response reception;
        # request transmission is accounted as radio use.
        idle_query_energy = sum(
            event.energy_j for event in events
            if event.event_type != "query_request_transmission"
        )
        self._query_events.extend(events)
        self._query_energy_j += request.energy_consumption_j + idle_query_energy
        self._clock_s = now_s
        return QueryResult(
            observation=observation,
            measurement_timestamp_s=measurement_s,
            response_receipt_timestamp_s=receipt_s if finished else now_s,
            actual_query_latency_s=max(0.0, now_s - start_s),
            request_bytes=sum(e.delivered_bytes for e in events if e.event_type == "query_request_transmission"),
            response_bytes=sum(e.delivered_bytes for e in events if e.event_type == "query_response_transmission"),
            query_energy_j=request.energy_consumption_j + idle_query_energy,
            query_events=tuple(events),
            completed=finished,
        )

    def _completion_event(self, completion_time_s: float) -> EventRecord:
        deadline_at_s = self._task.arrival_time_s + self._task.deadline_s
        status = "completed_on_time" if completion_time_s <= deadline_at_s else "completed_late"
        return self._event("task_completion", completion_time_s, completion_time_s, status=status)

    def _finish_result(
        self,
        action: ExecutionAction,
        start_s: float,
        completion_time_s: float | None,
        end_s: float,
        completed: bool,
        device_energy_j: float,
        events: list[EventRecord],
    ) -> EpisodeResult:
        deadline_at_s = self._task.arrival_time_s + self._task.deadline_s
        deadline_met = completed and completion_time_s is not None and completion_time_s <= deadline_at_s
        if not completed:
            status = "timeout"
        elif deadline_met:
            status = "completed_on_time"
        else:
            status = "completed_late"
        self._clock_s = end_s
        return EpisodeResult(
            episode_id=self.episode_id,
            task_id=self._task.task_id,
            action=action,
            start_time_s=self._task.arrival_time_s,
            end_time_s=end_s,
            completion_time_s=completion_time_s,
            elapsed_time_s=end_s - self._task.arrival_time_s,
            completed=completed,
            deadline_met=deadline_met,
            completion_status=status,
            device_energy_j=device_energy_j + self._query_energy_j,
            events=tuple(events),
        )

    def execute(self, action: ExecutionAction) -> EpisodeResult:
        """Run one complete local or edge action, clipping at hard timeout."""
        if self._has_executed:
            raise RuntimeError("an episode environment can execute only one task action.")
        if action not in ("local", "edge"):
            raise ValueError("action must be 'local' or 'edge'.")
        self._has_executed = True
        start_s = max(self._clock_s, self._task.arrival_time_s)
        events: list[EventRecord] = list(self._query_events)

        if action == "local":
            plan = plan_local_execution(self._task, self._config.computing)
            full_end = start_s + plan.duration_s
            end_s = min(full_end, self._horizon_s)
            completed = full_end <= self._horizon_s
            elapsed_compute_s = end_s - start_s
            device_energy = self._config.computing.cpu_power_w * elapsed_compute_s
            events.append(
                self._event(
                    "local_computation",
                    start_s,
                    end_s,
                    payload_bytes=self._task.input_size_bytes,
                    delivered_bytes=self._task.input_size_bytes if completed else 0,
                    energy_j=device_energy,
                    status="completed" if completed else "timeout",
                )
            )
            if completed:
                events.append(self._completion_event(end_s))
            return self._finish_result(
                action, start_s, end_s if completed else None, end_s, completed, device_energy, events
            )

        return self._execute_edge(start_s, events)

    def _propagation_event(self, event_type: str, start_s: float, payload_bytes: int) -> tuple[float, bool, EventRecord]:
        delay_s = self._config.query.propagation_delay_s
        full_end = start_s + delay_s
        end_s = min(full_end, self._horizon_s)
        completed = full_end <= self._horizon_s
        return (
            end_s,
            completed,
            self._event(
                event_type,
                start_s,
                end_s,
                payload_bytes=payload_bytes,
                delivered_bytes=payload_bytes if completed else 0,
                status="completed" if completed else "timeout",
            ),
        )

    def _execute_edge(self, start_s: float, events: list[EventRecord]) -> EpisodeResult:
        payload_bits = self._task.input_size_bytes * 8
        uplink = transmit_payload(
            payload_bits=payload_bits,
            starting_time_s=start_s,
            channel_trace=self._channel_trace,
            wireless_config=self._config.wireless,
            direction="uplink",
            simulation_horizon_s=self._horizon_s,
        )
        events.append(self._transmission_event("input_transmission", uplink, self._task.input_size_bytes))
        if uplink.timed_out:
            return self._timeout_edge(start_s, uplink.transmission_completion_time_s, uplink, events)

        uplink_arrival_s, propagated, event = self._propagation_event(
            "uplink_propagation", uplink.transmission_completion_time_s, self._task.input_size_bytes
        )
        events.append(event)
        if not propagated:
            return self._timeout_edge(start_s, uplink_arrival_s, uplink, events)

        plan = plan_edge_execution(self._task, self._config.computing)
        edge_end_full = uplink_arrival_s + plan.duration_s
        edge_end_s = min(edge_end_full, self._horizon_s)
        edge_completed = edge_end_full <= self._horizon_s
        events.append(
            self._event(
                "edge_processing",
                uplink_arrival_s,
                edge_end_s,
                payload_bytes=self._task.input_size_bytes,
                delivered_bytes=self._task.input_size_bytes if edge_completed else 0,
                status="completed" if edge_completed else "timeout",
            )
        )
        if not edge_completed:
            return self._timeout_edge(start_s, edge_end_s, uplink, events)

        downlink = transmit_payload(
            payload_bits=self._task.output_size_bytes * 8,
            starting_time_s=edge_end_s,
            channel_trace=self._channel_trace,
            wireless_config=self._config.wireless,
            direction="downlink",
            simulation_horizon_s=self._horizon_s,
        )
        events.append(self._transmission_event("result_transmission", downlink, self._task.output_size_bytes))
        if downlink.timed_out:
            return self._timeout_edge(start_s, downlink.transmission_completion_time_s, uplink, events)

        completion_s, propagated, event = self._propagation_event(
            "downlink_propagation", downlink.transmission_completion_time_s, self._task.output_size_bytes
        )
        events.append(event)
        if not propagated:
            return self._timeout_edge(start_s, completion_s, uplink, events)

        elapsed = completion_s - start_s
        idle_duration_s = max(0.0, elapsed - uplink.actual_transmission_duration_s)
        device_energy = uplink.energy_consumption_j + self._config.computing.idle_power_w * idle_duration_s
        events.append(self._completion_event(completion_s))
        return self._finish_result(
            "edge", start_s, completion_s, completion_s, True, device_energy, events
        )

    def _transmission_event(self, event_type: str, result: TransmissionResult, payload_bytes: int) -> EventRecord:
        status = "timeout_partial" if result.partial_transfer else "timeout" if result.timed_out else "completed"
        return self._event(
            event_type,
            result.transmission_start_time_s,
            result.transmission_completion_time_s,
            payload_bytes=payload_bytes,
            delivered_bytes=result.bytes_transmitted,
            energy_j=result.energy_consumption_j,
            slots=result.channel_slot_references,
            status=status,
        )

    def _timeout_edge(
        self,
        start_s: float,
        end_s: float,
        uplink: TransmissionResult,
        events: list[EventRecord],
    ) -> EpisodeResult:
        bounded_end_s = min(max(end_s, start_s), self._horizon_s)
        elapsed = bounded_end_s - start_s
        idle_duration_s = max(0.0, elapsed - min(uplink.actual_transmission_duration_s, elapsed))
        device_energy = uplink.energy_consumption_j + self._config.computing.idle_power_w * idle_duration_s
        return self._finish_result("edge", start_s, None, bounded_end_s, False, device_energy, events)


def execute_episode(
    *,
    episode_id: str,
    task: Task,
    action: ExecutionAction,
    config: ProjectConfig,
    channel_trace: ChannelTrace,
    observation_seed: int,
) -> EpisodeResult:
    """Convenience execution entry point; still requires a pre-generated trace."""
    environment = EpisodeEnvironment(
        episode_id=episode_id,
        task=task,
        config=config,
        channel_trace=channel_trace,
        observation_seed=observation_seed,
    )
    return environment.execute(action)


class _RestrictedQueryPort:
    """Small capability object; callers can request a query but not inspect state."""

    __slots__ = ("__environment",)

    def __init__(self, environment: EpisodeEnvironment) -> None:
        self.__environment = environment

    def perform_query(self):
        return self.__environment._perform_query_transaction()
