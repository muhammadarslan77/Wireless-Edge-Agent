"""Reproducible paired scenario construction for the Stage 7 factorial study."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..channel import ChannelTrace, generate_channel_trace
from ..config import ProjectConfig, QueryConfig
from ..models import Task
from ..physics import deadline_from_local_time_s, local_computation_time_s
from ..task_generation import STRICT_DEADLINE_ALPHA, generate_episode_task


FACTOR_LEVELS: dict[str, tuple[str, str]] = {
    "average_channel": ("poor", "good"),
    "observation_quality": ("accurate", "noisy"),
    "observation_age": ("fresh", "outdated"),
    "query_cost": ("low", "high"),
    "deadline": ("strict", "relaxed"),
}
CHANNEL_MEAN_SNR_DB = {"poor": 5.0, "good": 15.0}
OBSERVATION_NOISE_DB = {"accurate": 1.0, "noisy": 6.0}
OBSERVATION_AGE_S = {"fresh": 0.0, "outdated": 0.5}


@dataclass(frozen=True, slots=True)
class QueryCostLevel:
    """Configured query transaction cost; propagation remains a shared network parameter."""

    request_size_bytes: int
    response_size_bytes: int
    server_processing_delay_s: float

    def __post_init__(self) -> None:
        if isinstance(self.request_size_bytes, bool) or not isinstance(self.request_size_bytes, int) or self.request_size_bytes < 0:
            raise ValueError("query request_size_bytes must be a non-negative integer.")
        if isinstance(self.response_size_bytes, bool) or not isinstance(self.response_size_bytes, int) or self.response_size_bytes < 0:
            raise ValueError("query response_size_bytes must be a non-negative integer.")
        if self.request_size_bytes == 0 and self.response_size_bytes == 0:
            raise ValueError("a query cost level must transmit at least one byte.")
        if self.server_processing_delay_s < 0 or not np.isfinite(self.server_processing_delay_s):
            raise ValueError("query server_processing_delay_s must be finite and non-negative.")


@dataclass(frozen=True, slots=True)
class FactorialCondition:
    average_channel: str
    observation_quality: str
    observation_age: str
    query_cost: str
    deadline: str

    def __post_init__(self) -> None:
        for factor, allowed in FACTOR_LEVELS.items():
            if getattr(self, factor) not in allowed:
                raise ValueError(f"{factor} must be one of {allowed}; received {getattr(self, factor)!r}.")

    @property
    def condition_id(self) -> str:
        return (
            f"ch-{self.average_channel}__obs-{self.observation_quality}__"
            f"age-{self.observation_age}__query-{self.query_cost}__deadline-{self.deadline}"
        )

    def as_dict(self) -> dict[str, str]:
        return {name: getattr(self, name) for name in FACTOR_LEVELS}


def factorial_conditions(
    *,
    average_channels: Sequence[str] = FACTOR_LEVELS["average_channel"],
    observation_qualities: Sequence[str] = FACTOR_LEVELS["observation_quality"],
    observation_ages: Sequence[str] = FACTOR_LEVELS["observation_age"],
    query_costs: Sequence[str] = FACTOR_LEVELS["query_cost"],
    deadlines: Sequence[str] = FACTOR_LEVELS["deadline"],
) -> tuple[FactorialCondition, ...]:
    """Return a deterministic Cartesian factorial design.

    Passing both levels for every factor produces the complete 2^5 design.
    Smaller level sequences are supported for explicitly configured pilot runs.
    """
    selected = {
        "average_channel": tuple(average_channels),
        "observation_quality": tuple(observation_qualities),
        "observation_age": tuple(observation_ages),
        "query_cost": tuple(query_costs),
        "deadline": tuple(deadlines),
    }
    for factor, values in selected.items():
        if not values or len(set(values)) != len(values):
            raise ValueError(f"{factor} must have one or more unique levels.")
        invalid = set(values) - set(FACTOR_LEVELS[factor])
        if invalid:
            raise ValueError(f"invalid {factor} level(s): {', '.join(sorted(invalid))}.")
    return tuple(
        FactorialCondition(*values)
        for values in product(*(selected[name] for name in FACTOR_LEVELS))
    )


def full_factorial_conditions() -> tuple[FactorialCondition, ...]:
    """Return all 32 combinations of the five required two-level factors."""
    return factorial_conditions()


@dataclass(frozen=True, slots=True)
class ScenarioFamily:
    """Shared task/channel realization expanded into observation/query/deadline cells."""

    family_id: str
    seed: int
    task_index: int
    average_channel: str
    mean_snr_db: float
    base_task: Task
    channel_trace: ChannelTrace
    task_rng_seed: int
    channel_rng_seed: int
    observation_rng_seed: int

    def scenario(self, condition: FactorialCondition, config: ProjectConfig) -> "ExperimentScenario":
        if condition.average_channel != self.average_channel:
            raise ValueError("condition channel must match its scenario family channel.")
        alpha = STRICT_DEADLINE_ALPHA if condition.deadline == "strict" else config.task.deadline_multiplier
        local_s = local_computation_time_s(
            self.base_task.required_cpu_cycles, config.computing.user_cpu_frequency_hz
        )
        task = replace(
            self.base_task,
            deadline_s=deadline_from_local_time_s(local_s, alpha),
        )
        return ExperimentScenario(
            scenario_id=f"{self.family_id}__{condition.condition_id}",
            family_id=self.family_id,
            seed=self.seed,
            task_index=self.task_index,
            condition=condition,
            mean_snr_db=self.mean_snr_db,
            task=task,
            channel_trace=self.channel_trace,
            task_rng_seed=self.task_rng_seed,
            channel_rng_seed=self.channel_rng_seed,
            observation_rng_seed=self.observation_rng_seed,
        )


@dataclass(frozen=True, slots=True)
class ExperimentScenario:
    scenario_id: str
    family_id: str
    seed: int
    task_index: int
    condition: FactorialCondition
    mean_snr_db: float
    task: Task
    channel_trace: ChannelTrace
    task_rng_seed: int
    channel_rng_seed: int
    observation_rng_seed: int


def _derived_seed(seed: int, task_index: int, channel_index: int, purpose: int) -> int:
    sequence = np.random.SeedSequence([int(seed), int(task_index), int(channel_index), int(purpose)])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def iter_scenario_families(
    *,
    config: ProjectConfig,
    seeds: Iterable[int],
    tasks_per_seed: int,
    channel_levels: Mapping[str, float] = CHANNEL_MEAN_SNR_DB,
    channel_pre_history_s: float = 0.5,
) -> Iterable[ScenarioFamily]:
    """Yield each task/channel realization once, for reuse across factorial cells and policies."""
    seed_values = tuple(seeds)
    if not seed_values:
        raise ValueError("at least one random seed is required.")
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("random seeds must be unique.")
    if any(isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0 for seed in seed_values):
        raise ValueError("random seeds must be non-negative integers.")
    if tasks_per_seed <= 0:
        raise ValueError("tasks_per_seed must be positive.")
    if not np.isfinite(channel_pre_history_s) or channel_pre_history_s < 0:
        raise ValueError("channel_pre_history_s must be finite and non-negative.")
    if set(channel_levels) != set(FACTOR_LEVELS["average_channel"]):
        raise ValueError("channel_levels must define exactly the poor and good channel means.")
    if not all(np.isfinite(value) for value in channel_levels.values()):
        raise ValueError("channel mean SNRs must be finite.")

    for seed in seed_values:
        for task_index in range(tasks_per_seed):
            task_seed = _derived_seed(seed, task_index, 0, 1101)
            task_rng = np.random.default_rng(task_seed)
            # Draw input size and compute demand once; deadline is varied by replacing
            # only its derived value when the family is expanded into conditions.
            task = generate_episode_task(
                task_id=int(seed) * 100_000 + task_index,
                rng=task_rng,
                config=config,
                deadline_mode="strict",
            )
            for channel_index, channel_name in enumerate(FACTOR_LEVELS["average_channel"]):
                mean_snr_db = float(channel_levels[channel_name])
                channel_seed = _derived_seed(seed, task_index, channel_index, 2303)
                observation_seed = _derived_seed(seed, task_index, channel_index, 3701)
                trace = generate_channel_trace(
                    seed=channel_seed,
                    horizon_s=config.task.episode_timeout_s,
                    mean_snr_db=mean_snr_db,
                    sigma_db=config.wireless.channel_std_dev_db,
                    temporal_correlation=config.wireless.temporal_correlation,
                    slot_duration_s=config.wireless.channel_slot_duration_s,
                    prehistory_s=channel_pre_history_s,
                )
                family_id = f"seed-{int(seed):04d}__task-{task_index:04d}__channel-{channel_name}"
                yield ScenarioFamily(
                    family_id=family_id,
                    seed=int(seed),
                    task_index=task_index,
                    average_channel=channel_name,
                    mean_snr_db=mean_snr_db,
                    base_task=task,
                    channel_trace=trace,
                    task_rng_seed=task_seed,
                    channel_rng_seed=channel_seed,
                    observation_rng_seed=observation_seed,
                )


def apply_condition_config(
    base_config: ProjectConfig,
    condition: FactorialCondition,
    query_cost_levels: Mapping[str, QueryCostLevel],
) -> ProjectConfig:
    """Apply experimental factors without changing the simulator's equations."""
    try:
        query_cost = query_cost_levels[condition.query_cost]
    except KeyError as exc:
        raise ValueError(f"missing query cost configuration for {condition.query_cost!r}.") from exc
    query = replace(
        base_config.query,
        request_size_bytes=query_cost.request_size_bytes,
        response_size_bytes=query_cost.response_size_bytes,
        server_processing_delay_s=query_cost.server_processing_delay_s,
        # Propagation is shared network physics; it is held constant across query-cost levels.
        max_queries_per_task=1,
    )
    observation = replace(
        base_config.observation,
        observation_noise_std_dev_db=OBSERVATION_NOISE_DB[condition.observation_quality],
        initial_observation_age_s=OBSERVATION_AGE_S[condition.observation_age],
    )
    return replace(base_config, query=query, observation=observation)

