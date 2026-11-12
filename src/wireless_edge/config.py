"""Typed TOML configuration loading and validation.

All physical quantities use SI units unless a field name explicitly says dB.
The module contains configuration only; it does not implement simulation logic.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tomllib
from typing import Any, Mapping


class ConfigError(ValueError):
    """Raised when configuration data is missing or invalid."""


@dataclass(frozen=True, slots=True)
class TaskConfig:
    min_input_bytes: int
    max_input_bytes: int
    min_cycles_per_byte: float
    max_cycles_per_byte: float
    output_size_bytes: int
    deadline_multiplier: float
    episode_timeout_s: float


@dataclass(frozen=True, slots=True)
class ComputingConfig:
    user_cpu_frequency_hz: float
    edge_cpu_frequency_hz: float
    cpu_power_w: float
    idle_power_w: float


@dataclass(frozen=True, slots=True)
class PathLossConfig:
    reference_distance_m: float
    reference_loss_db: float
    path_loss_exponent: float


@dataclass(frozen=True, slots=True)
class WirelessConfig:
    bandwidth_hz: float
    transmit_power_w: float
    noise_spectral_density_w_per_hz: float
    noise_figure_db: float
    channel_slot_duration_s: float
    channel_std_dev_db: float
    temporal_correlation: float
    phy_efficiency: float
    path_loss: PathLossConfig


@dataclass(frozen=True, slots=True)
class ObservationConfig:
    observation_noise_std_dev_db: float
    initial_observation_age_s: float


@dataclass(frozen=True, slots=True)
class QueryConfig:
    request_size_bytes: int
    response_size_bytes: int
    server_processing_delay_s: float
    propagation_delay_s: float
    max_queries_per_task: int


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    random_seeds: tuple[int, ...]
    tasks_per_seed: int
    deadline_penalty: float
    latency_weight: float
    energy_weight: float
    communication_weight: float
    energy_normalization_j: float
    communication_normalization_bytes: float


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    task: TaskConfig
    computing: ComputingConfig
    wireless: WirelessConfig
    observation: ObservationConfig
    query: QueryConfig
    evaluation: EvaluationConfig


_SCHEMA: dict[str, set[str]] = {
    "task": set(TaskConfig.__dataclass_fields__),
    "computing": set(ComputingConfig.__dataclass_fields__),
    "wireless": set(WirelessConfig.__dataclass_fields__) - {"path_loss"},
    "path_loss": set(PathLossConfig.__dataclass_fields__),
    "observation": set(ObservationConfig.__dataclass_fields__),
    "query": set(QueryConfig.__dataclass_fields__),
    "evaluation": set(EvaluationConfig.__dataclass_fields__),
}


def _section(data: Mapping[str, Any], name: str, expected: set[str]) -> Mapping[str, Any]:
    value = data.get(name)
    if not isinstance(value, dict):
        raise ConfigError(f"Missing or invalid [{name}] section; expected a TOML table.")
    missing = sorted(expected - value.keys())
    extra = sorted(value.keys() - expected)
    if missing:
        raise ConfigError(f"[{name}] is missing required value(s): {', '.join(missing)}.")
    if extra:
        raise ConfigError(f"[{name}] has unknown value(s): {', '.join(extra)}.")
    return value


def _number(section: str, field: str, value: Any, *, integer: bool = False) -> int | float:
    if integer:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"[{section}].{field} must be an integer.")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"[{section}].{field} must be a number.")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"[{section}].{field} must be finite.")
    return result


def _positive(section: str, values: Mapping[str, Any], fields: tuple[str, ...]) -> None:
    for field in fields:
        if values[field] <= 0:
            raise ConfigError(f"[{section}].{field} must be greater than zero.")


def _nonnegative(section: str, values: Mapping[str, Any], fields: tuple[str, ...]) -> None:
    for field in fields:
        if values[field] < 0:
            raise ConfigError(f"[{section}].{field} must be zero or greater.")


def _construct(data: Mapping[str, Any]) -> ProjectConfig:
    for name in ("task", "computing", "wireless", "observation", "query", "evaluation"):
        if name not in data:
            raise ConfigError(f"Missing required [{name}] section.")
    unknown_sections = sorted(set(data) - {"task", "computing", "wireless", "observation", "query", "evaluation"})
    if unknown_sections:
        raise ConfigError(f"Unknown top-level section(s): {', '.join(unknown_sections)}.")

    raw_task = _section(data, "task", _SCHEMA["task"])
    t = {k: _number("task", k, v, integer=k in {"min_input_bytes", "max_input_bytes", "output_size_bytes"}) for k, v in raw_task.items()}
    if t["min_input_bytes"] <= 0 or t["max_input_bytes"] < t["min_input_bytes"]:
        raise ConfigError("[task] input byte limits must be positive and max_input_bytes >= min_input_bytes.")
    if t["output_size_bytes"] < 0:
        raise ConfigError("[task].output_size_bytes must be zero or greater.")
    _positive("task", t, ("min_cycles_per_byte", "max_cycles_per_byte", "deadline_multiplier", "episode_timeout_s"))
    if t["max_cycles_per_byte"] < t["min_cycles_per_byte"]:
        raise ConfigError("[task] max_cycles_per_byte must be >= min_cycles_per_byte.")

    raw_computing = _section(data, "computing", _SCHEMA["computing"])
    c = {k: _number("computing", k, v) for k, v in raw_computing.items()}
    _positive("computing", c, tuple(c))

    raw_wireless = _section(data, "wireless", _SCHEMA["wireless"] | {"path_loss"})
    w = {k: _number("wireless", k, v) for k, v in raw_wireless.items() if k != "path_loss"}
    _positive("wireless", w, ("bandwidth_hz", "transmit_power_w", "noise_spectral_density_w_per_hz", "channel_slot_duration_s"))
    _nonnegative("wireless", w, ("noise_figure_db", "channel_std_dev_db"))
    if not 0 <= w["temporal_correlation"] <= 1:
        raise ConfigError("[wireless].temporal_correlation must be between 0 and 1 inclusive.")
    if not 0 < w["phy_efficiency"] <= 1:
        raise ConfigError("[wireless].phy_efficiency must be greater than 0 and at most 1.")
    raw_path = raw_wireless["path_loss"]
    if not isinstance(raw_path, dict):
        raise ConfigError("[wireless.path_loss] must be a TOML table.")
    p = {k: _number("wireless.path_loss", k, v) for k, v in _section({"path_loss": raw_path}, "path_loss", _SCHEMA["path_loss"]).items()}
    _positive("wireless.path_loss", p, ("reference_distance_m", "path_loss_exponent"))
    _nonnegative("wireless.path_loss", p, ("reference_loss_db",))

    raw_observation = _section(data, "observation", _SCHEMA["observation"])
    o = {k: _number("observation", k, v) for k, v in raw_observation.items()}
    _nonnegative("observation", o, tuple(o))

    raw_query = _section(data, "query", _SCHEMA["query"])
    q = {k: _number("query", k, v, integer=k in {"request_size_bytes", "response_size_bytes", "max_queries_per_task"}) for k, v in raw_query.items()}
    _nonnegative("query", q, ("request_size_bytes", "response_size_bytes", "server_processing_delay_s", "propagation_delay_s"))
    if q["max_queries_per_task"] < 0:
        raise ConfigError("[query].max_queries_per_task must be zero or greater.")

    raw_evaluation = _section(data, "evaluation", _SCHEMA["evaluation"])
    expected_eval = _SCHEMA["evaluation"]
    missing = sorted(expected_eval - raw_evaluation.keys())
    extra = sorted(raw_evaluation.keys() - expected_eval)
    if missing:
        raise ConfigError(f"[evaluation] is missing required value(s): {', '.join(missing)}.")
    if extra:
        raise ConfigError(f"[evaluation] has unknown value(s): {', '.join(extra)}.")
    seeds_raw = raw_evaluation["random_seeds"]
    if not isinstance(seeds_raw, list) or not seeds_raw:
        raise ConfigError("[evaluation].random_seeds must be a non-empty array of integers.")
    seeds = tuple(_number("evaluation", "random_seeds[]", seed, integer=True) for seed in seeds_raw)
    e = {k: _number("evaluation", k, v, integer=k == "tasks_per_seed") for k, v in raw_evaluation.items() if k != "random_seeds"}
    if e["tasks_per_seed"] <= 0:
        raise ConfigError("[evaluation].tasks_per_seed must be greater than zero.")
    _nonnegative("evaluation", e, ("deadline_penalty", "latency_weight", "energy_weight", "communication_weight"))
    _positive("evaluation", e, ("energy_normalization_j", "communication_normalization_bytes"))

    return ProjectConfig(
        task=TaskConfig(**t),
        computing=ComputingConfig(**c),
        wireless=WirelessConfig(**w, path_loss=PathLossConfig(**p)),
        observation=ObservationConfig(**o),
        query=QueryConfig(**q),
        evaluation=EvaluationConfig(random_seeds=seeds, **e),
    )


def load_config(path: str | Path) -> ProjectConfig:
    """Load and validate a TOML file, returning immutable typed settings."""
    config_path = Path(path)
    try:
        with config_path.open("rb") as stream:
            data = tomllib.load(stream)
    except FileNotFoundError as exc:
        raise ConfigError(f"Configuration file not found: {config_path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {config_path}: {exc}") from exc
    return _construct(data)
