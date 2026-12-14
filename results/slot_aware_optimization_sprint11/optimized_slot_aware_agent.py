"""Vectorized implementation of the isolated Sprint 10 slot-aware policy.

The original Sprint 10 class remains the reference. This subclass preserves
its belief/query estimator and decision logic, replacing only trajectory
propagation and per-trajectory Edge accounting with batched NumPy operations.
The same SHA256-derived seed is retained for every trajectory, so its sampled
AR(1) paths match the reference generator for fixed states.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from results.slot_aware_policy_sprint10.slot_aware_agent import (
    SlotAwareInformationAwarePolicy as ReferenceSlotAwareInformationAwarePolicy,
)
from results.slot_aware_prediction_sprint9.slot_aware_predictor import (
    TRAJECTORIES,
    _seed_for,
)
from wireless_edge.policies.base import ExecutionAction, PolicyInput
from wireless_edge.belief import GaussianChannelBelief


class OptimizedSlotAwareInformationAwarePolicy(ReferenceSlotAwareInformationAwarePolicy):
    """Same estimator/decisions as Sprint 10, with vectorized path accounting."""

    def __init__(self, config, *, scenario_id: str, decision_margin: float = 0.0):
        super().__init__(config, scenario_id=scenario_id, decision_margin=decision_margin)
        self._batch_cache: dict[tuple, dict[str, np.ndarray]] = {}
        self.profile_seconds = {
            "trajectory_generation_s": 0.0,
            "slot_accounting_s": 0.0,
            "query_expectation_s": 0.0,
            "edge_cost_aggregation_s": 0.0,
        }

    @staticmethod
    def sample_paths_same_streams(
        *, scenario_id: str, mean_snr_db: float, variance_db2: float,
        channel_std_db: float, rho: float, slot_s: float, receipt_s: float,
        horizon_s: float, count: int = TRAJECTORIES,
    ) -> tuple[int, np.ndarray]:
        """Generate reference-identical paths using vectorized AR(1) recurrence.

        Each row uses the exact Sprint 9 SHA256-derived trajectory seed and the
        same initial-normal then innovation draw ordering. Only the recurrence
        across trajectories is batched, preserving the estimator's path set.
        """
        first_slot = math.floor(receipt_s / slot_s + 1e-12)
        last_slot = math.floor(horizon_s / slot_s + 1e-12)
        n_slots = last_slot - first_slot + 1
        if n_slots < 1:
            raise ValueError("Decision timestamp must not be after the hard horizon.")
        deviations = np.empty((count, n_slots), dtype=np.float64)
        innovations = np.empty((count, max(0, n_slots - 1)), dtype=np.float64)
        initial_scale = math.sqrt(variance_db2)
        for trajectory in range(count):
            rng = np.random.default_rng(_seed_for(scenario_id, trajectory))
            deviations[trajectory, 0] = rng.normal(0.0, initial_scale)
            if n_slots > 1:
                innovations[trajectory] = rng.standard_normal(n_slots - 1)
        innovation_scale = channel_std_db * math.sqrt(1.0 - rho * rho)
        for slot in range(1, n_slots):
            deviations[:, slot] = (
                rho * deviations[:, slot - 1]
                + innovation_scale * innovations[:, slot - 1]
            )
        return first_slot, mean_snr_db + deviations

    @staticmethod
    def transmit_batch(
        *, payload_bytes: int | np.ndarray, start_times_s: np.ndarray,
        horizon_s: float, first_slot: int, snr_db: np.ndarray,
        slot_s: float, efficiency: float, bandwidth_hz: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized counterpart of ``transmit_payload``.

        Returns end time, whole delivered bytes, and timeout flags. It follows
        production's slot-boundary tolerance, integrated capacity, and floor
        whole-byte rule for interrupted transfers.
        """
        n = int(start_times_s.size)
        if np.isscalar(payload_bytes):
            payload = np.full(n, int(payload_bytes), dtype=np.int64)
        else:
            payload = np.asarray(payload_bytes, dtype=np.int64)
            if payload.shape != (n,):
                raise ValueError("payload_bytes array must match the number of trajectories.")
        if np.any(payload < 0) or np.any(start_times_s > horizon_s):
            raise ValueError("payloads must be nonnegative and start times must not exceed the horizon.")
        ends = np.asarray(start_times_s, dtype=np.float64).copy()
        delivered = np.zeros(n, dtype=np.int64)
        timeout = np.zeros(n, dtype=bool)
        active = np.flatnonzero(payload > 0)
        if active.size == 0:
            return ends, delivered, timeout
        capacity_bits = np.zeros(n, dtype=np.float64)
        requested_bits = payload.astype(np.float64) * 8.0
        completed = np.zeros(n, dtype=bool)
        while active.size:
            times = ends[active]
            position = times / slot_s
            nearest = np.rint(position)
            slots = np.where(np.abs(position - nearest) <= 1e-12, nearest, np.floor(position)).astype(np.int64)
            indexes = slots - first_slot
            if np.any(indexes < 0) or np.any(indexes >= snr_db.shape[1]):
                raise IndexError("Synthetic channel matrix does not cover a requested transmission slot.")
            segment_end = np.minimum((slots + 1) * slot_s, horizon_s)
            segment_duration = segment_end - times
            valid = segment_duration > 0.0
            if not np.all(valid):
                active = active[valid]
                times = times[valid]
                slots = slots[valid]
                indexes = indexes[valid]
                segment_end = segment_end[valid]
                segment_duration = segment_duration[valid]
                if not active.size:
                    break
            snr = snr_db[active, indexes]
            try:
                gamma = np.power(10.0, snr / 10.0)
            except FloatingPointError as exc:
                raise ValueError("Predicted SNR produced an invalid linear ratio.") from exc
            rates = efficiency * bandwidth_hz * (np.log1p(gamma) / math.log(2.0))
            if np.any(~np.isfinite(rates)) or np.any(rates <= 0.0):
                raise ValueError("Predicted channel produced an invalid transmission rate.")
            interval_capacity = rates * segment_duration
            remaining = requested_bits[active] - capacity_bits[active]
            done_mask = interval_capacity >= remaining
            if np.any(done_mask):
                done_ids = active[done_mask]
                ends[done_ids] = times[done_mask] + remaining[done_mask] / rates[done_mask]
                capacity_bits[done_ids] = requested_bits[done_ids]
                completed[done_ids] = True
            pending_mask = ~done_mask
            if np.any(pending_mask):
                pending_ids = active[pending_mask]
                capacity_bits[pending_ids] += interval_capacity[pending_mask]
                ends[pending_ids] = segment_end[pending_mask]
            active = active[pending_mask]
        timeout = ~completed & (payload > 0)
        partial = np.floor(capacity_bits / 8.0).astype(np.int64)
        delivered = np.where(completed, payload, np.minimum(payload, partial))
        return ends, delivered, timeout

    def _batch_edge(self, policy_input: PolicyInput, belief: GaussianChannelBelief,
                    action_start_s: float) -> dict[str, np.ndarray]:
        task = policy_input.task_info
        public = policy_input.public_config
        key = self._state_key(task, belief, action_start_s, public)
        if key in self._batch_cache:
            return self._batch_cache[key]
        self._predictive_state_evaluations += 1
        horizon = task.arrival_time_s + self._config.task.episode_timeout_s
        stream_id = self._stream_id(belief, action_start_s)
        t0 = time.perf_counter()
        first_slot, paths = self.sample_paths_same_streams(
            scenario_id=stream_id,
            mean_snr_db=belief.mean_snr_db,
            variance_db2=belief.variance_db2,
            channel_std_db=public.channel_std_dev_db,
            rho=public.temporal_correlation,
            slot_s=public.channel_slot_duration_s,
            receipt_s=action_start_s,
            horizon_s=horizon,
            count=TRAJECTORIES,
        )
        self.profile_seconds["trajectory_generation_s"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        n = paths.shape[0]
        starts = np.full(n, action_start_s, dtype=np.float64)
        up_end, up_bytes, up_timeout = self.transmit_batch(
            payload_bytes=task.input_size_bytes,
            start_times_s=starts,
            horizon_s=horizon,
            first_slot=first_slot,
            snr_db=paths,
            slot_s=public.channel_slot_duration_s,
            efficiency=public.phy_efficiency,
            bandwidth_hz=public.bandwidth_hz,
        )
        uplink_duration = up_end - starts
        now = up_end.copy()
        active = ~up_timeout
        prop_end = np.minimum(now + self._config.query.propagation_delay_s, horizon)
        prop_complete = active & (now + self._config.query.propagation_delay_s <= horizon)
        now[active] = prop_end[active]
        active = prop_complete
        compute_duration = task.required_cpu_cycles / public.edge_cpu_frequency_hz
        compute_end = np.minimum(now + compute_duration, horizon)
        compute_complete = active & (now + compute_duration <= horizon)
        now[active] = compute_end[active]
        active = compute_complete
        down_payloads = np.where(active, task.output_size_bytes, 0).astype(np.int64)
        down_end, down_bytes, down_timeout = self.transmit_batch(
            payload_bytes=down_payloads,
            start_times_s=now,
            horizon_s=horizon,
            first_slot=first_slot,
            snr_db=paths,
            slot_s=public.channel_slot_duration_s,
            efficiency=public.phy_efficiency,
            bandwidth_hz=public.bandwidth_hz,
        )
        down_complete = active & ~down_timeout
        now[active] = down_end[active]
        final_end = np.minimum(now + self._config.query.propagation_delay_s, horizon)
        complete = down_complete & (now + self._config.query.propagation_delay_s <= horizon)
        now[down_complete] = final_end[down_complete]

        # A failed stage ends at H. All successful stages set ``now`` to their
        # actual end. Device energy is execution-only; query energy is added in
        # _action_cost exactly once, preserving Sprint 10's idle-energy fix.
        latency = np.maximum(0.0, now - task.arrival_time_s)
        execution_elapsed = np.maximum(0.0, now - action_start_s)
        edge_energy = (
            self._config.wireless.transmit_power_w * uplink_duration
            + self._config.computing.idle_power_w
            * np.maximum(0.0, execution_elapsed - uplink_duration)
        )
        communication = up_bytes + down_bytes
        deadline_success = complete & (now <= task.arrival_time_s + task.deadline_s)
        evaluation = self._config.evaluation
        missed = ~deadline_success
        components = {
            "deadline_penalty": evaluation.deadline_penalty * missed.astype(np.float64),
            "latency": evaluation.latency_weight * latency,
            "energy": evaluation.energy_weight * edge_energy / evaluation.energy_normalization_j,
            "communication": evaluation.communication_weight * communication / evaluation.communication_normalization_bytes,
        }
        objective = sum(components.values())
        result = {
            "completed": complete,
            "deadline_success": deadline_success,
            "latency_s": latency,
            "device_energy_j": edge_energy,
            "communication_bytes": communication,
            "task_communication_bytes": communication,
            "objective": objective,
            "objective_deadline_penalty": components["deadline_penalty"],
            "objective_latency": components["latency"],
            "objective_energy": components["energy"],
            "objective_communication": components["communication"],
        }
        self.profile_seconds["slot_accounting_s"] += time.perf_counter() - t0
        self._predictive_trajectory_evaluations += n
        self._batch_cache[key] = result
        return result

    def _action_cost(self, policy_input: PolicyInput, belief: GaussianChannelBelief,
                     action_start_s: float, *, query_duration_s: float = 0.0,
                     query_energy_j: float = 0.0, query_bytes: int = 0,
                     action: ExecutionAction) -> float:
        if action == "local":
            return super()._action_cost(
                policy_input, belief, action_start_s,
                query_duration_s=query_duration_s, query_energy_j=query_energy_j,
                query_bytes=query_bytes, action="local",
            )
        t0 = time.perf_counter()
        outcomes = self._batch_edge(policy_input, belief, action_start_s)
        e = self._config.evaluation
        query_component = (
            e.energy_weight * query_energy_j / e.energy_normalization_j
            + e.communication_weight * query_bytes / e.communication_normalization_bytes
        )
        costs = (
            outcomes["objective"]
            + query_component
        )
        self.profile_seconds["edge_cost_aggregation_s"] += time.perf_counter() - t0
        return float(np.mean(costs))

    def _edge_outcomes(self, policy_input: PolicyInput, belief: GaussianChannelBelief,
                       action_start_s: float) -> tuple[dict[str, float | int | bool], ...]:
        """Materialize per-path records only for final decision explanation."""
        arrays = self._batch_edge(policy_input, belief, action_start_s)
        output = []
        for i in range(TRAJECTORIES):
            output.append({key: (bool(value[i]) if key in {"completed", "deadline_success"}
                                 else float(value[i]) if key not in {"communication_bytes", "task_communication_bytes"}
                                 else int(value[i]))
                           for key, value in arrays.items()})
        return tuple(output)

    def _expected_query_cost(self, policy_input: PolicyInput, belief: GaussianChannelBelief) -> float:
        t0 = time.perf_counter()
        try:
            return super()._expected_query_cost(policy_input, belief)
        finally:
            self.profile_seconds["query_expectation_s"] += time.perf_counter() - t0

