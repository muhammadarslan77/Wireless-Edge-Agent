"""Reproducible generation of one independent episode task at a time."""

from __future__ import annotations

from typing import Literal

import numpy as np

from .config import ProjectConfig, TaskConfig
from .models import Task
from .physics import (
    deadline_from_local_time_s,
    local_computation_time_s,
    required_cpu_cycles,
)


STRICT_DEADLINE_ALPHA = 0.75
DeadlineMode = Literal["strict", "relaxed"]


def generate_task(
    *,
    task_id: int,
    rng: np.random.Generator,
    task_config: TaskConfig,
    user_cpu_frequency_hz: float,
    deadline_mode: DeadlineMode = "relaxed",
    arrival_time_s: float = 0.0,
) -> Task:
    """Generate exactly one task using the supplied NumPy generator.

    Input sizes are sampled uniformly over configured integer byte counts
    corresponding to 0.25--2 decimal MB by default. CPU intensity is sampled
    uniformly over configured cycles/byte. Strict alpha is fixed at 0.75;
    relaxed alpha uses ``task_config.deadline_multiplier`` (2.0 by default).
    No global RNG or environment state is read.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be an explicit numpy.random.Generator.")
    if deadline_mode not in ("strict", "relaxed"):
        raise ValueError("deadline_mode must be 'strict' or 'relaxed'.")
    # NumPy's integer sampler uses an exclusive upper limit, so increment it to
    # include the specified 2 MB endpoint in the discrete byte range.
    input_size_bytes = int(rng.integers(task_config.min_input_bytes, task_config.max_input_bytes + 1))
    cycles_per_byte = float(rng.uniform(task_config.min_cycles_per_byte, task_config.max_cycles_per_byte))
    cycle_count = required_cpu_cycles(input_size_bytes, cycles_per_byte)
    alpha = STRICT_DEADLINE_ALPHA if deadline_mode == "strict" else task_config.deadline_multiplier
    if alpha <= 0:
        raise ValueError("deadline multiplier must be greater than zero.")
    local_time_s = local_computation_time_s(cycle_count, user_cpu_frequency_hz)
    return Task(
        task_id=task_id,
        input_size_bytes=input_size_bytes,
        required_cpu_cycles=cycle_count,
        deadline_s=deadline_from_local_time_s(local_time_s, alpha),
        output_size_bytes=task_config.output_size_bytes,
        arrival_time_s=arrival_time_s,
    )


def generate_episode_task(
    *,
    task_id: int,
    rng: np.random.Generator,
    config: ProjectConfig,
    deadline_mode: DeadlineMode = "relaxed",
    arrival_time_s: float = 0.0,
) -> Task:
    """Generate one task from Stage 1 project settings for a single episode."""
    return generate_task(
        task_id=task_id,
        rng=rng,
        task_config=config.task,
        user_cpu_frequency_hz=config.computing.user_cpu_frequency_hz,
        deadline_mode=deadline_mode,
        arrival_time_s=arrival_time_s,
    )
