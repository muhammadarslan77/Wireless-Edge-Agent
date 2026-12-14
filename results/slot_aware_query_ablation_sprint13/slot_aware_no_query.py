"""Slot-Aware execution policy ablation with query capability removed.

This class reuses the accepted Sprint 11 optimized candidate's belief model,
128 trajectory generator, local and Edge cost functions, objective, and action
tie-break. Its decision interface accepts no query capability and evaluates only the
initial observation state.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from results.slot_aware_optimization_sprint11.optimized_slot_aware_agent import (
    OptimizedSlotAwareInformationAwarePolicy,
)
from results.slot_aware_prediction_sprint9.slot_aware_predictor import TRAJECTORIES
from wireless_edge.belief import GaussianChannelBelief
from wireless_edge.channel import ChannelObservation
from wireless_edge.policies.base import ExecutionAction, PolicyInput


@dataclass(frozen=True, slots=True)
class SlotAwareNoQueryDecision:
    policy_name: str
    action: ExecutionAction
    initial_observation: ChannelObservation
    initial_observation_age_s: float
    estimated_snr_db: float
    uncertainty_std_dev_db: float
    expected_cost_without_query: float
    expected_cost_with_query: None
    query_decision: bool
    query_reason: str
    query_result: None
    predicted_completion_time_s: float
    predicted_deadline_feasible: bool
    posterior_belief: GaussianChannelBelief
    predicted_deadline_success_probability: float


class SlotAwareNoQueryPolicy(OptimizedSlotAwareInformationAwarePolicy):
    """Same initial-state Slot-Aware decision, with querying unavailable."""

    name = "slot_aware_no_query"

    def decide(self, policy_input: PolicyInput) -> SlotAwareNoQueryDecision:
        task = policy_input.task_info
        now_s = policy_input.observation_timestamp_s
        belief = self._belief(policy_input.observation, policy_input.public_config).predict(now_s)
        age = policy_input.observation.sample_age_s + max(
            0.0, now_s - policy_input.observation.observed_at_s
        )
        action, cost_noquery = self._best_action(policy_input, belief, now_s)
        horizon = task.arrival_time_s + self._config.task.episode_timeout_s
        if action == "local":
            local_duration_s = task.required_cpu_cycles / policy_input.public_config.user_cpu_frequency_hz
            completion = min(horizon, now_s + local_duration_s)
            probability = float(completion <= task.arrival_time_s + task.deadline_s)
        else:
            outcomes = self._edge_outcomes(policy_input, belief, now_s)
            action_elapsed = [
                max(0.0, float(outcome["latency_s"]) - (now_s - task.arrival_time_s))
                for outcome in outcomes
            ]
            completion = now_s + math.fsum(action_elapsed) / len(action_elapsed)
            probability = math.fsum(bool(outcome["deadline_success"]) for outcome in outcomes) / len(outcomes)
        return SlotAwareNoQueryDecision(
            policy_name=self.name,
            action=action,
            initial_observation=policy_input.observation,
            initial_observation_age_s=age,
            estimated_snr_db=belief.mean_snr_db,
            uncertainty_std_dev_db=math.sqrt(belief.variance_db2),
            expected_cost_without_query=cost_noquery,
            expected_cost_with_query=None,
            query_decision=False,
            query_reason="query_capability_disabled_by_ablation",
            query_result=None,
            predicted_completion_time_s=completion,
            predicted_deadline_feasible=probability >= 0.5,
            posterior_belief=belief,
            predicted_deadline_success_probability=probability,
        )


__all__ = ["TRAJECTORIES", "SlotAwareNoQueryDecision", "SlotAwareNoQueryPolicy"]
