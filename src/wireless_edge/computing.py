"""Local and edge compute duration calculations for a single task."""

from __future__ import annotations

from dataclasses import dataclass

from .config import ComputingConfig
from .models import Task
from .physics import edge_computation_time_s, local_computation_time_s, local_device_energy_j


@dataclass(frozen=True, slots=True)
class ComputationPlan:
    required_cpu_cycles: float
    duration_s: float
    device_energy_j: float
    execution_location: str


def plan_local_execution(task: Task, computing_config: ComputingConfig) -> ComputationPlan:
    """Plan local execution duration and device CPU energy."""
    duration_s = local_computation_time_s(
        task.required_cpu_cycles,
        computing_config.user_cpu_frequency_hz,
    )
    return ComputationPlan(
        required_cpu_cycles=task.required_cpu_cycles,
        duration_s=duration_s,
        device_energy_j=local_device_energy_j(computing_config.cpu_power_w, duration_s),
        execution_location="local",
    )


def plan_edge_execution(task: Task, computing_config: ComputingConfig) -> ComputationPlan:
    """Plan edge processing duration; edge-side energy is not configured."""
    duration_s = edge_computation_time_s(
        task.required_cpu_cycles,
        computing_config.edge_cpu_frequency_hz,
    )
    return ComputationPlan(
        required_cpu_cycles=task.required_cpu_cycles,
        duration_s=duration_s,
        device_energy_j=0.0,
        execution_location="edge",
    )
