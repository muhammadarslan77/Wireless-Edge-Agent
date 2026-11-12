"""Three deterministic execution-only baseline policies."""

from __future__ import annotations

import math

from ..physics import effective_transmission_rate_bps
from .base import ExecutionDecision, ExecutionPolicy, PolicyInput


class AlwaysLocalPolicy(ExecutionPolicy):
    @property
    def name(self) -> str:
        return "always_local"

    def decide(self, policy_input: PolicyInput) -> ExecutionDecision:
        return ExecutionDecision(policy_name=self.name, action="local")


class AlwaysEdgePolicy(ExecutionPolicy):
    @property
    def name(self) -> str:
        return "always_edge"

    def decide(self, policy_input: PolicyInput) -> ExecutionDecision:
        return ExecutionDecision(policy_name=self.name, action="edge")


class EstimatedCompletionTimePolicy(ExecutionPolicy):
    """Choose by predicted local versus edge completion time, without queries."""

    @property
    def name(self) -> str:
        return "estimated_completion_time"

    @staticmethod
    def estimate_current_snr_db(policy_input: PolicyInput) -> float:
        """AR(1) conditional-mean estimate with noisy stale observation.

        The observed deviation from the public scenario mean is mean-reverted
        according to its age. The gain also discounts configured observation
        noise relative to stationary channel variance.
        """
        public = policy_input.public_config
        observation = policy_input.observation
        age_s = observation.sample_age_s
        exponent = age_s / public.channel_slot_duration_s
        rho = public.temporal_correlation
        correlation = 1.0 if exponent == 0 else (0.0 if rho == 0 else rho**exponent)
        signal_variance = public.channel_std_dev_db**2
        noise_variance = public.observation_noise_std_dev_db**2
        if signal_variance == 0:
            gain = 0.0
        else:
            gain = correlation * signal_variance / (signal_variance + noise_variance)
        return public.channel_mean_snr_db + gain * (
            observation.observed_snr_db - public.channel_mean_snr_db
        )

    def decide(self, policy_input: PolicyInput) -> ExecutionDecision:
        task = policy_input.task_info
        public = policy_input.public_config
        estimated_snr_db = self.estimate_current_snr_db(policy_input)
        local_time = task.required_cpu_cycles / public.user_cpu_frequency_hz
        edge_compute_time = task.required_cpu_cycles / public.edge_cpu_frequency_hz
        try:
            rate_bps = effective_transmission_rate_bps(
                public.phy_efficiency, public.bandwidth_hz, estimated_snr_db
            )
        except ValueError:
            rate_bps = 0.0
        if rate_bps <= 0 or not math.isfinite(rate_bps):
            edge_time = math.inf
        else:
            upload_time = (task.input_size_bytes * 8) / rate_bps
            output_time = (task.output_size_bytes * 8) / rate_bps
            edge_time = (
                upload_time
                + edge_compute_time
                + output_time
                + 2.0 * public.propagation_delay_s
            )
        action = "edge" if edge_time < local_time else "local"
        return ExecutionDecision(
            policy_name=self.name,
            action=action,
            estimated_current_snr_db=estimated_snr_db,
            estimated_local_completion_time_s=local_time,
            estimated_edge_completion_time_s=edge_time,
        )
