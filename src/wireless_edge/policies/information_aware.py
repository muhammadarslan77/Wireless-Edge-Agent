"""Cost-aware query and execution decisions using Gaussian value of information."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..belief import GaussianChannelBelief
from ..channel import ChannelObservation
from ..config import ProjectConfig
from ..physics import effective_transmission_rate_bps
from ..query_tool import QueryResult, QueryTool
from .base import ExecutionAction, PolicyInput


@dataclass(frozen=True, slots=True)
class InformationAwareDecision:
    policy_name: str
    action: ExecutionAction
    initial_observation: ChannelObservation
    initial_observation_age_s: float
    estimated_snr_db: float
    uncertainty_std_dev_db: float
    expected_cost_without_query: float
    expected_cost_with_query: float
    query_decision: bool
    query_reason: str
    query_result: QueryResult | None
    predicted_completion_time_s: float
    predicted_deadline_feasible: bool
    posterior_belief: GaussianChannelBelief


class InformationAwarePolicy:
    """One-query VOI policy followed by a belief-based local/edge choice.

    The policy receives no environment object or channel realization. It can
    transact only through the supplied :class:`QueryTool` capability.
    """

    name = "InformationAwarePolicy"

    def __init__(self, config: ProjectConfig, *, decision_margin: float = 0.0,
                 quadrature_points: int = 21) -> None:
        if not math.isfinite(decision_margin) or decision_margin < 0:
            raise ValueError("decision_margin must be finite and non-negative.")
        if quadrature_points != 21:
            raise ValueError("the initial information-aware implementation uses 21 quadrature points.")
        self._config = config
        self._decision_margin = float(decision_margin)
        self._nodes, self._weights = np.polynomial.hermite.hermgauss(21)
        self._weights = self._weights / math.sqrt(math.pi)

    def _belief(self, observation: ChannelObservation, public) -> GaussianChannelBelief:
        return GaussianChannelBelief.from_observation(
            observation,
            channel_mean_snr_db=public.channel_mean_snr_db,
            channel_std_dev_db=public.channel_std_dev_db,
            observation_noise_std_dev_db=public.observation_noise_std_dev_db,
            temporal_correlation=public.temporal_correlation,
            slot_duration_s=public.channel_slot_duration_s,
        )

    def _quadrature(self, mean: float, variance: float):
        if variance <= 1e-18:
            yield mean, 1.0
            return
        scale = math.sqrt(2.0 * variance)
        for node, weight in zip(self._nodes, self._weights):
            yield mean + scale * float(node), float(weight)

    def _execution_duration(self, task, action: ExecutionAction, snr_db: float, public) -> tuple[float, float, int, float]:
        c = self._config
        local_s = task.required_cpu_cycles / public.user_cpu_frequency_hz
        if action == "local":
            return local_s, c.computing.cpu_power_w * local_s, 0, local_s
        rate = effective_transmission_rate_bps(
            public.phy_efficiency, public.bandwidth_hz, snr_db
        )
        upload_s = task.input_size_bytes * 8.0 / rate
        output_s = task.output_size_bytes * 8.0 / rate
        edge_compute_s = task.required_cpu_cycles / public.edge_cpu_frequency_hz
        total_s = upload_s + public.propagation_delay_s + edge_compute_s + output_s + public.propagation_delay_s
        device_energy = c.wireless.transmit_power_w * upload_s + c.computing.idle_power_w * max(0.0, total_s - upload_s)
        return total_s, device_energy, task.input_size_bytes + task.output_size_bytes, upload_s

    def _bounded_execution_accounting(
        self,
        task,
        action: ExecutionAction,
        snr_db: float,
        public,
        action_start_s: float,
    ) -> tuple[float, bool, float, int]:
        """Return elapsed, completed, device energy, and delivered bytes.

        The planning rate remains frozen at ``snr_db``, but execution stages
        stop at the same absolute horizon as the environment. Edge stages are
        consumed in simulator order; a truncated transfer contributes only
        complete bytes from its available rate-time capacity.
        """
        horizon_s = task.arrival_time_s + self._config.task.episode_timeout_s
        remaining_s = max(0.0, horizon_s - action_start_s)
        elapsed_s = 0.0
        communication_bytes = 0

        def consume(duration_s: float) -> tuple[float, bool]:
            nonlocal remaining_s, elapsed_s
            used_s = min(duration_s, remaining_s)
            remaining_s = max(0.0, remaining_s - used_s)
            elapsed_s += used_s
            return used_s, used_s >= duration_s

        if action == "local":
            local_s = task.required_cpu_cycles / public.user_cpu_frequency_hz
            used_s, completed = consume(local_s)
            energy_j = self._config.computing.cpu_power_w * used_s
            return elapsed_s, completed, energy_j, 0

        rate_bps = effective_transmission_rate_bps(
            public.phy_efficiency, public.bandwidth_hz, snr_db
        )
        upload_s = task.input_size_bytes * 8.0 / rate_bps
        output_s = task.output_size_bytes * 8.0 / rate_bps
        edge_compute_s = task.required_cpu_cycles / public.edge_cpu_frequency_hz
        stages = (
            ("uplink", upload_s, task.input_size_bytes),
            ("propagation", public.propagation_delay_s, 0),
            ("computation", edge_compute_s, 0),
            ("downlink", output_s, task.output_size_bytes),
            ("propagation", public.propagation_delay_s, 0),
        )
        uplink_airtime_s = 0.0
        completed = True
        for stage, duration_s, payload_bytes in stages:
            used_s, stage_completed = consume(duration_s)
            if stage == "uplink":
                uplink_airtime_s = used_s
            if stage in {"uplink", "downlink"}:
                if stage_completed:
                    communication_bytes += payload_bytes
                else:
                    delivered = math.floor(rate_bps * used_s / 8.0)
                    communication_bytes += min(payload_bytes, delivered)
            if not stage_completed:
                completed = False
                break

        # Match EpisodeEnvironment._timeout_edge and the successful edge path:
        # radio energy is charged for uplink airtime, then device idle power for
        # the elapsed episode time after that uplink. Downlink is edge-side TX.
        energy_j = (
            self._config.wireless.transmit_power_w * uplink_airtime_s
            + self._config.computing.idle_power_w * max(0.0, elapsed_s - uplink_airtime_s)
        )
        return elapsed_s, completed, energy_j, communication_bytes

    def _action_cost(self, policy_input: PolicyInput, belief: GaussianChannelBelief,
                     action_start_s: float, *, query_duration_s: float = 0.0,
                     query_energy_j: float = 0.0, query_bytes: int = 0,
                     action: ExecutionAction) -> float:
        task = policy_input.task_info
        e = self._config.evaluation
        total = 0.0
        for snr_db, weight in self._quadrature(belief.mean_snr_db, belief.variance_db2):
            elapsed_s, completed, energy, communication_bytes = self._bounded_execution_accounting(
                task, action, snr_db, policy_input.public_config, action_start_s
            )
            completion_abs = action_start_s + elapsed_s
            task_elapsed = min(
                self._config.task.episode_timeout_s,
                max(0.0, completion_abs - task.arrival_time_s),
            )
            deadline_late = completed and completion_abs > task.arrival_time_s + task.deadline_s + 1e-12
            hard_drop = not completed
            cost = (
                e.deadline_penalty * float(deadline_late or hard_drop)
                + e.latency_weight * task_elapsed
                + e.energy_weight * (energy + query_energy_j) / e.energy_normalization_j
                + e.communication_weight * (communication_bytes + query_bytes) / e.communication_normalization_bytes
            )
            total += weight * cost
        return total

    def _best_action(self, policy_input: PolicyInput, belief: GaussianChannelBelief,
                     action_start_s: float, *, query_duration_s: float = 0.0,
                     query_energy_j: float = 0.0, query_bytes: int = 0):
        local = self._action_cost(
            policy_input, belief, action_start_s, query_duration_s=query_duration_s,
            query_energy_j=query_energy_j, query_bytes=query_bytes, action="local",
        )
        edge = self._action_cost(
            policy_input, belief, action_start_s, query_duration_s=query_duration_s,
            query_energy_j=query_energy_j, query_bytes=query_bytes, action="edge",
        )
        return ("edge", edge) if edge < local else ("local", local)

    def _query_plan(self, policy_input: PolicyInput, belief: GaussianChannelBelief):
        c = self._config
        request_bytes = c.query.request_size_bytes
        response_bytes = c.query.response_size_bytes
        duration = energy = 0.0
        for snr_db, weight in self._quadrature(belief.mean_snr_db, belief.variance_db2):
            public = policy_input.public_config
            rate = effective_transmission_rate_bps(public.phy_efficiency, public.bandwidth_hz, snr_db)
            request_s = request_bytes * 8.0 / rate
            response_s = response_bytes * 8.0 / rate
            query_s = request_s + response_s + c.query.server_processing_delay_s + 2.0 * public.propagation_delay_s
            query_energy_scenario = c.wireless.transmit_power_w * request_s + c.computing.idle_power_w * max(0.0, query_s - request_s)
            duration += weight * query_s
            energy += weight * query_energy_scenario
        # Integrate the actual request path at the same quadrature nodes for a
        # better expected measurement timestamp than a single-SNR shortcut.
        request_mean = 0.0
        response_mean = 0.0
        for snr_db, weight in self._quadrature(belief.mean_snr_db, belief.variance_db2):
            rate = effective_transmission_rate_bps(
                policy_input.public_config.phy_efficiency,
                policy_input.public_config.bandwidth_hz, snr_db,
            )
            request_mean += weight * request_bytes * 8.0 / rate
            response_mean += weight * response_bytes * 8.0 / rate
        measurement_s = policy_input.observation_timestamp_s + request_mean + policy_input.public_config.propagation_delay_s + c.query.server_processing_delay_s
        receipt_s = measurement_s + response_mean + policy_input.public_config.propagation_delay_s
        return duration, energy, request_bytes + response_bytes, measurement_s, receipt_s

    def _expected_query_cost(self, policy_input: PolicyInput, belief: GaussianChannelBelief):
        c = self._config
        query_duration, query_energy, query_bytes, measurement_s, receipt_s = self._query_plan(policy_input, belief)
        measurement_prior = belief.predict(measurement_s)
        observation_variance = measurement_prior.variance_db2 + policy_input.public_config.observation_noise_std_dev_db**2
        expected = 0.0
        for value, weight in self._quadrature(measurement_prior.mean_snr_db, observation_variance):
            posterior = belief.update(
                value,
                measurement_timestamp_s=measurement_s,
                noise_variance_db2=policy_input.public_config.observation_noise_std_dev_db**2,
            ).predict(receipt_s)
            _, best = self._best_action(
                policy_input, posterior, receipt_s, query_energy_j=query_energy,
                query_bytes=query_bytes,
            )
            expected += weight * best
        return expected, (query_duration, query_energy, query_bytes, measurement_s, receipt_s)

    def decide(self, policy_input: PolicyInput, query_tool: QueryTool | None = None) -> InformationAwareDecision:
        task = policy_input.task_info
        now_s = policy_input.observation_timestamp_s
        belief = self._belief(policy_input.observation, policy_input.public_config).predict(now_s)
        age = policy_input.observation.sample_age_s + max(
            0.0, now_s - policy_input.observation.observed_at_s
        )
        _, cost_noquery = self._best_action(policy_input, belief, now_s)
        cost_query, query_plan = self._expected_query_cost(policy_input, belief)
        query_choice = cost_query + self._decision_margin < cost_noquery
        reason = "expected_query_value_exceeds_cost" if query_choice else "query_cost_not_justified"
        query_result = None
        final_belief = belief
        execution_start = now_s
        charged_query_energy = 0.0
        charged_query_bytes = 0
        if query_choice and query_tool is not None and self._config.query.max_queries_per_task > 0:
            query_result = query_tool.query()
            execution_start = query_result.response_receipt_timestamp_s
            charged_query_energy = query_result.query_energy_j
            charged_query_bytes = query_result.request_bytes + query_result.response_bytes
            if query_result.completed and query_result.observation is not None and query_result.measurement_timestamp_s is not None:
                final_belief = belief.update(
                    query_result.observation.observed_snr_db,
                    measurement_timestamp_s=query_result.measurement_timestamp_s,
                    noise_variance_db2=policy_input.public_config.observation_noise_std_dev_db**2,
                ).predict(query_result.response_receipt_timestamp_s)
            else:
                final_belief = belief.predict(execution_start)
        elif query_choice:
            query_choice = False
            reason = (
                "query_interface_unavailable" if query_tool is None
                else "query_limit_is_zero"
            )

        action, _ = self._best_action(
            policy_input, final_belief, execution_start,
            query_energy_j=charged_query_energy, query_bytes=charged_query_bytes,
        )
        mean_duration, _, _, _ = self._execution_duration(
            task, action, final_belief.mean_snr_db, policy_input.public_config
        )
        predicted_completion = execution_start + mean_duration
        deadline_feasible = (
            predicted_completion <= task.arrival_time_s + task.deadline_s
            and predicted_completion <= task.arrival_time_s + self._config.task.episode_timeout_s
        )
        return InformationAwareDecision(
            policy_name=self.name,
            action=action,
            initial_observation=policy_input.observation,
            initial_observation_age_s=age,
            estimated_snr_db=final_belief.mean_snr_db,
            uncertainty_std_dev_db=math.sqrt(final_belief.variance_db2),
            expected_cost_without_query=cost_noquery,
            expected_cost_with_query=cost_query,
            query_decision=query_choice,
            query_reason=reason,
            query_result=query_result,
            predicted_completion_time_s=predicted_completion,
            predicted_deadline_feasible=deadline_feasible,
            posterior_belief=final_belief,
        )
