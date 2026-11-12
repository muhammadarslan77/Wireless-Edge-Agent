"""Public policy input and structured execution decisions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Literal

from ..channel import ChannelObservation
from ..config import ProjectConfig
from ..models import Task


ExecutionAction = Literal["local", "edge"]


@dataclass(frozen=True, slots=True)
class PublicPolicyConfig:
    """Only public model parameters needed by baseline policies.

    Scenario mean SNR is a declared scenario parameter, not a realized channel
    sample. No trace, random generator, environment object, or future value is
    included.
    """

    user_cpu_frequency_hz: float
    edge_cpu_frequency_hz: float
    bandwidth_hz: float
    phy_efficiency: float
    channel_mean_snr_db: float
    channel_std_dev_db: float
    temporal_correlation: float
    channel_slot_duration_s: float
    observation_noise_std_dev_db: float
    propagation_delay_s: float

    @classmethod
    def from_project_config(
        cls, config: ProjectConfig, *, channel_mean_snr_db: float
    ) -> "PublicPolicyConfig":
        return cls(
            user_cpu_frequency_hz=config.computing.user_cpu_frequency_hz,
            edge_cpu_frequency_hz=config.computing.edge_cpu_frequency_hz,
            bandwidth_hz=config.wireless.bandwidth_hz,
            phy_efficiency=config.wireless.phy_efficiency,
            channel_mean_snr_db=channel_mean_snr_db,
            channel_std_dev_db=config.wireless.channel_std_dev_db,
            temporal_correlation=config.wireless.temporal_correlation,
            channel_slot_duration_s=config.wireless.channel_slot_duration_s,
            observation_noise_std_dev_db=config.observation.observation_noise_std_dev_db,
            propagation_delay_s=config.query.propagation_delay_s,
        )


@dataclass(frozen=True, slots=True)
class PolicyInput:
    task_info: Task
    observation: ChannelObservation
    observation_timestamp_s: float
    public_config: PublicPolicyConfig

    def __post_init__(self) -> None:
        if not math.isfinite(self.observation_timestamp_s):
            raise ValueError("observation_timestamp_s must be finite.")
        if self.observation_timestamp_s != self.observation.observed_at_s:
            raise ValueError("observation timestamp must match observation.observed_at_s.")


@dataclass(frozen=True, slots=True)
class ExecutionDecision:
    policy_name: str
    action: ExecutionAction
    estimated_current_snr_db: float | None = None
    estimated_local_completion_time_s: float | None = None
    estimated_edge_completion_time_s: float | None = None


class ExecutionPolicy(ABC):
    """Interface for policies choosing local or edge task execution."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable policy name used in raw results and summaries."""

    @abstractmethod
    def decide(self, policy_input: PolicyInput) -> ExecutionDecision:
        """Return a structured action based only on the supplied public input."""
