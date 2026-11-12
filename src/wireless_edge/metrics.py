"""Aggregate execution, deadline, communication, energy, and objective metrics."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Iterable

import numpy as np

from .config import EvaluationConfig
from .environment import EpisodeResult
from .models import Task


@dataclass(frozen=True, slots=True)
class TaskOutcome:
    task: Task
    result: EpisodeResult


@dataclass(frozen=True, slots=True)
class MetricsSummary:
    task_count: int
    completed_count: int
    dropped_count: int
    deadline_success_count: int
    completion_rate: float
    deadline_success_rate: float
    deadline_miss_rate: float
    mean_latency_s: float
    median_latency_s: float
    p95_latency_s: float
    communication_bits_per_task: float
    device_energy_j_per_task: float
    local_execution_frequency: float
    edge_execution_frequency: float
    objective_value: float


def communication_delivered_bits(result: EpisodeResult) -> int:
    """Count successfully delivered network bits in upload and result events."""
    return sum(
        event.delivered_bytes * 8
        for event in result.events
        if event.event_type in {
            "input_transmission", "result_transmission",
            "query_request_transmission", "query_response_transmission",
        }
    )


def aggregate_metrics(
    outcomes: Iterable[TaskOutcome], evaluation: EvaluationConfig
) -> MetricsSummary:
    """Aggregate task outcomes; dropped latency is time elapsed until timeout.

    Completion/deadline rates use all tasks as the denominator. Latency uses
    elapsed episode time for every task, including dropped tasks stopped at the
    hard timeout. Communication is successful delivered uplink/downlink bits.
    """
    items = tuple(outcomes)
    if not items:
        raise ValueError("at least one task outcome is required to calculate metrics.")
    count = len(items)
    completed = sum(item.result.completed for item in items)
    dropped = count - completed
    deadline_success = sum(item.result.deadline_met for item in items)
    latencies = [item.result.elapsed_time_s for item in items]
    mean_latency = float(np.mean(latencies))
    median_latency = float(median(latencies))
    p95_latency = float(np.percentile(latencies, 95))
    communication_bits = sum(communication_delivered_bits(item.result) for item in items)
    energy_j = sum(item.result.device_energy_j for item in items)
    local_count = sum(item.result.action == "local" for item in items)
    edge_count = sum(item.result.action == "edge" for item in items)
    completion_rate = completed / count
    success_rate = deadline_success / count
    miss_rate = 1.0 - success_rate
    bits_per_task = communication_bits / count
    energy_per_task = energy_j / count
    communication_bytes_per_task = bits_per_task / 8.0
    objective = (
        evaluation.deadline_penalty * miss_rate
        + evaluation.latency_weight * mean_latency
        + evaluation.energy_weight * energy_per_task / evaluation.energy_normalization_j
        + evaluation.communication_weight
        * communication_bytes_per_task
        / evaluation.communication_normalization_bytes
    )
    return MetricsSummary(
        task_count=count,
        completed_count=completed,
        dropped_count=dropped,
        deadline_success_count=deadline_success,
        completion_rate=completion_rate,
        deadline_success_rate=success_rate,
        deadline_miss_rate=miss_rate,
        mean_latency_s=mean_latency,
        median_latency_s=median_latency,
        p95_latency_s=p95_latency,
        communication_bits_per_task=bits_per_task,
        device_energy_j_per_task=energy_per_task,
        local_execution_frequency=local_count / count,
        edge_execution_frequency=edge_count / count,
        objective_value=objective,
    )
