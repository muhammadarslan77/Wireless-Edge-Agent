"""Restricted query transaction API for policy-facing agents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .channel import ChannelObservation
from .environment import EventRecord


@dataclass(frozen=True, slots=True)
class QueryResult:
    observation: ChannelObservation | None
    measurement_timestamp_s: float | None
    response_receipt_timestamp_s: float
    actual_query_latency_s: float
    request_bytes: int
    response_bytes: int
    query_energy_j: float
    query_events: tuple[EventRecord, ...]
    completed: bool

    @property
    def query_event_record(self) -> tuple[EventRecord, ...]:
        """The auditable sequence of events for this query transaction."""
        return self.query_events


class QueryPort(Protocol):
    """Capability interface: run a configured transaction, no state access."""

    def perform_query(self) -> QueryResult: ...


class QueryTool:
    """Agent-visible handle to the environment's restricted query port."""

    __slots__ = ("_port",)

    def __init__(self, port: QueryPort) -> None:
        self._port = port

    def query(self) -> QueryResult:
        return self._port.perform_query()
