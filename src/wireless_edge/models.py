"""Immutable domain models with explicit units."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class Task:
    """A single computational task.

    ``input_size_bytes`` and ``output_size_bytes`` count bytes; ``required_cpu_cycles``
    counts CPU cycles; ``deadline_s`` and ``arrival_time_s`` are seconds.
    Arrival time may be zero (the start of an episode); all other quantities
    are strictly positive.
    """

    task_id: int
    input_size_bytes: int
    required_cpu_cycles: float
    deadline_s: float
    output_size_bytes: int
    arrival_time_s: float

    def __post_init__(self) -> None:
        if isinstance(self.task_id, bool) or not isinstance(self.task_id, int) or self.task_id < 0:
            raise ValueError("task_id must be a non-negative integer.")
        for name in ("input_size_bytes", "output_size_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer number of bytes.")
        for name in ("required_cpu_cycles", "deadline_s", "arrival_time_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number.")
        if self.required_cpu_cycles <= 0:
            raise ValueError("required_cpu_cycles must be greater than zero.")
        if self.deadline_s <= 0:
            raise ValueError("deadline_s must be greater than zero.")
        if self.arrival_time_s < 0:
            raise ValueError("arrival_time_s must be zero or greater.")
