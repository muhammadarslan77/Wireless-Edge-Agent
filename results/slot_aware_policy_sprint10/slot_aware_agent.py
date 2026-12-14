"""Isolated slot-aware variant of the Information-Aware Agent.

The inherited Gaussian belief, Gauss-Hermite query transaction estimator, and
decision rule are retained. Only Edge execution expected costs and the final
Edge completion forecast are replaced with Sprint 9 slot-aware trajectories.
No production policy or simulator source is changed.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any

import numpy as np

from wireless_edge.belief import GaussianChannelBelief
from wireless_edge.channel import ChannelObservation
from wireless_edge.policies.base import ExecutionAction, PolicyInput
from wireless_edge.policies.information_aware import InformationAwarePolicy
from wireless_edge.query_tool import QueryResult, QueryTool
from results.slot_aware_prediction_sprint9.slot_aware_predictor import (
    TRAJECTORIES,
    predict_edge_trajectory,
    sample_slot_trajectories,
)


@dataclass(frozen=True, slots=True)
class SlotAwareDecision:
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
    predicted_deadline_success_probability: float


class SlotAwareInformationAwarePolicy(InformationAwarePolicy):
    """Same information-acquisition logic, with slot-aware Edge cost estimates."""

    name = "slot_aware_information_aware_agent"

    def __init__(self, config, *, scenario_id: str, decision_margin: float = 0.0):
        super().__init__(config, decision_margin=decision_margin, quadrature_points=21)
        self._scenario_id = scenario_id
        # Per-decision cache. It stores only trajectory outcomes for exactly
        # identical task/belief/action-start states; query costs are applied
        # separately because they vary by hypothetical transaction.
        self._edge_cache: dict[tuple, tuple[dict[str, float | int | bool], ...]] = {}
        self._predictive_state_evaluations = 0
        self._predictive_trajectory_evaluations = 0

    @property
    def predictive_state_evaluations(self) -> int:
        return self._predictive_state_evaluations

    @property
    def predictive_trajectory_evaluations(self) -> int:
        return self._predictive_trajectory_evaluations

    def _state_key(self, task, belief: GaussianChannelBelief, start_s: float, public) -> tuple:
        return (
            task.task_id, task.input_size_bytes, task.required_cpu_cycles,
            task.deadline_s, task.output_size_bytes, task.arrival_time_s,
            belief.mean_snr_db.hex(), belief.variance_db2.hex(),
            float(belief.prediction_timestamp_s).hex(), float(start_s).hex(),
            public.channel_mean_snr_db.hex(), public.channel_std_dev_db.hex(),
            public.temporal_correlation.hex(), public.channel_slot_duration_s.hex(),
            public.bandwidth_hz.hex(), public.phy_efficiency.hex(),
        )

    def _edge_outcomes(self, policy_input: PolicyInput, belief: GaussianChannelBelief,
                       action_start_s: float) -> tuple[dict[str, float | int | bool], ...]:
        task = policy_input.task_info
        public = policy_input.public_config
        key = self._state_key(task, belief, action_start_s, public)
        cached = self._edge_cache.get(key)
        if cached is not None:
            return cached
        self._predictive_state_evaluations += 1
        horizon = task.arrival_time_s + self._config.task.episode_timeout_s
        if action_start_s >= horizon:
            # The horizon state has no future channel-dependent capacity. Keep
            # the declared 128-path accounting while avoiding redundant noise
            # generation for an execution with exactly zero time remaining.
            no_query_row = {
                "query_receipt_timestamp_s": str(action_start_s),
                "hard_horizon_s": str(horizon), "deadline_s": str(task.deadline_s),
                "input_size_bytes": str(task.input_size_bytes),
                "required_cpu_cycles": str(task.required_cpu_cycles),
                "output_size_bytes": str(task.output_size_bytes),
                "query_energy_j": "0", "query_bytes_delivered": "0",
            }
            first, paths = sample_slot_trajectories(
                scenario_id=self._stream_id(belief, action_start_s),
                mean_snr_db=belief.mean_snr_db, variance_db2=belief.variance_db2,
                channel_std_db=public.channel_std_dev_db,
                rho=public.temporal_correlation, slot_s=public.channel_slot_duration_s,
                receipt_s=action_start_s, horizon_s=horizon, count=TRAJECTORIES,
            )
            # Sampling at H is still a valid 128-path prediction; the outcomes
            # are invariant because no transmission stage can consume time.
            outcomes = tuple(predict_edge_trajectory(
                row=no_query_row, first_slot=first, values_db=path, config=self._config,
            ) for path in paths)
        else:
            row = {
                "query_receipt_timestamp_s": str(action_start_s),
                "hard_horizon_s": str(horizon), "deadline_s": str(task.deadline_s),
                "input_size_bytes": str(task.input_size_bytes),
                "required_cpu_cycles": str(task.required_cpu_cycles),
                "output_size_bytes": str(task.output_size_bytes),
                # Sunk query resources are applied later in _action_cost.
                "query_energy_j": "0", "query_bytes_delivered": "0",
            }
            stream_id = self._stream_id(belief, action_start_s)
            first, paths = sample_slot_trajectories(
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
            outcomes = tuple(
                predict_edge_trajectory(row=row, first_slot=first, values_db=path, config=self._config)
                for path in paths
            )
        # The Sprint 9 helper reports task energy after setting episode arrival
        # to zero. Its ``latency_s - uplink_airtime`` idle term therefore also
        # includes time already spent in the query transaction when
        # action_start_s > arrival. The environment charges that idle time in
        # query_energy_j. Remove exactly this pre-action idle portion here so
        # the returned execution energy plus separately supplied query energy
        # matches EpisodeEnvironment without double counting.
        prior_elapsed_s = max(0.0, action_start_s - task.arrival_time_s)
        prior_idle_j = self._config.computing.idle_power_w * prior_elapsed_s
        normalized = []
        for original in outcomes:
            outcome = dict(original)
            bounded_prior_idle = min(float(outcome["device_energy_j"]), prior_idle_j)
            outcome["device_energy_j"] = float(outcome["device_energy_j"]) - bounded_prior_idle
            energy_component = (
                self._config.evaluation.energy_weight * bounded_prior_idle
                / self._config.evaluation.energy_normalization_j
            )
            outcome["objective_energy"] = float(outcome["objective_energy"]) - energy_component
            outcome["objective"] = float(outcome["objective"]) - energy_component
            normalized.append(outcome)
        outcomes = tuple(normalized)
        self._predictive_trajectory_evaluations += len(outcomes)
        self._edge_cache[key] = outcomes
        return outcomes

    def _stream_id(self, belief: GaussianChannelBelief, action_start_s: float) -> str:
        state = "|".join((
            self._scenario_id,
            belief.mean_snr_db.hex(), belief.variance_db2.hex(),
            float(belief.prediction_timestamp_s).hex(), float(action_start_s).hex(),
        ))
        return hashlib.sha256(state.encode("utf-8")).hexdigest()

    def _action_cost(self, policy_input: PolicyInput, belief: GaussianChannelBelief,
                     action_start_s: float, *, query_duration_s: float = 0.0,
                     query_energy_j: float = 0.0, query_bytes: int = 0,
                     action: ExecutionAction) -> float:
        if action == "local":
            # Preserve the production exact local accounting verbatim.
            return super()._action_cost(
                policy_input, belief, action_start_s,
                query_duration_s=query_duration_s, query_energy_j=query_energy_j,
                query_bytes=query_bytes, action="local",
            )
        outcomes = self._edge_outcomes(policy_input, belief, action_start_s)
        e = self._config.evaluation
        query_increment = (
            e.energy_weight * query_energy_j / e.energy_normalization_j
            + e.communication_weight * query_bytes / e.communication_normalization_bytes
        )
        return math.fsum(float(outcome["objective"]) + query_increment for outcome in outcomes) / len(outcomes)

    def decide(self, policy_input: PolicyInput, query_tool: QueryTool | None = None) -> SlotAwareDecision:
        """Mirror the baseline decision sequence, dispatching Edge costs here."""
        task = policy_input.task_info
        now_s = policy_input.observation_timestamp_s
        belief = self._belief(policy_input.observation, policy_input.public_config).predict(now_s)
        age = policy_input.observation.sample_age_s + max(
            0.0, now_s - policy_input.observation.observed_at_s
        )
        _, cost_noquery = self._best_action(policy_input, belief, now_s)
        cost_query = self._expected_query_cost(policy_input, belief)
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
            if (query_result.completed and query_result.observation is not None
                    and query_result.measurement_timestamp_s is not None):
                final_belief = belief.update(
                    query_result.observation.observed_snr_db,
                    measurement_timestamp_s=query_result.measurement_timestamp_s,
                    noise_variance_db2=policy_input.public_config.observation_noise_std_dev_db**2,
                ).predict(query_result.response_receipt_timestamp_s)
            else:
                final_belief = belief.predict(execution_start)
        elif query_choice:
            query_choice = False
            reason = "query_interface_unavailable" if query_tool is None else "query_limit_is_zero"

        action, _ = self._best_action(
            policy_input, final_belief, execution_start,
            query_energy_j=charged_query_energy, query_bytes=charged_query_bytes,
        )
        horizon = task.arrival_time_s + self._config.task.episode_timeout_s
        if action == "local":
            local_s = task.required_cpu_cycles / policy_input.public_config.user_cpu_frequency_hz
            completion = min(horizon, execution_start + local_s)
            probability = float(completion <= task.arrival_time_s + task.deadline_s)
        else:
            outcomes = self._edge_outcomes(policy_input, final_belief, execution_start)
            durations = [
                max(0.0, float(o["latency_s"]) - (execution_start - task.arrival_time_s))
                for o in outcomes
            ]
            completion = execution_start + math.fsum(durations) / len(durations)
            probability = math.fsum(bool(o["deadline_success"]) for o in outcomes) / len(outcomes)
        return SlotAwareDecision(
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
            predicted_completion_time_s=completion,
            predicted_deadline_feasible=probability >= 0.5,
            posterior_belief=final_belief,
            predicted_deadline_success_probability=probability,
        )
