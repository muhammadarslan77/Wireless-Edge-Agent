"""Paired, reproducible Stage 7 factorial experiment runner."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import csv
import json
import math
from pathlib import Path
import tomllib
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .. import load_config
from ..channel import ChannelObservation
from ..config import ProjectConfig
from ..environment import EpisodeEnvironment, EpisodeResult
from ..metrics import communication_delivered_bits
from ..policies.base import ExecutionDecision, PolicyInput, PublicPolicyConfig
from ..policies.baselines import AlwaysEdgePolicy, AlwaysLocalPolicy, EstimatedCompletionTimePolicy
from ..policies.information_aware import InformationAwareDecision, InformationAwarePolicy
from ..query_tool import QueryTool
from ..verification import VerificationReport, verify_episode
from .scenarios import (
    FACTOR_LEVELS,
    CHANNEL_MEAN_SNR_DB,
    FactorialCondition,
    QueryCostLevel,
    ScenarioFamily,
    apply_condition_config,
    factorial_conditions,
    iter_scenario_families,
)
from .statistics import (
    AGGREGATE_METRIC_FIELDS,
    METRIC_FIELDS,
    factorial_effects,
    paired_policy_comparisons,
    summarize_seed_metrics,
)


POLICY_NAMES = (
    "always_local",
    "always_edge",
    "estimated_completion_time",
    "cost_aware_no_query",
    "information_aware_agent",
)
CONDITION_FIELDS = tuple(FACTOR_LEVELS)
_TRANSMISSION_EVENTS = {"query_request_transmission", "query_response_transmission"}


@dataclass(frozen=True, slots=True)
class ExperimentSettings:
    seeds: tuple[int, ...]
    tasks_per_seed: int
    conditions: tuple[FactorialCondition, ...]
    policies: tuple[str, ...]
    query_cost_levels: Mapping[str, QueryCostLevel]
    channel_pre_history_s: float = 0.5
    decision_margin: float = 0.0
    reference_policy: str = "information_aware_agent"

    def __post_init__(self) -> None:
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("experiment seeds must be non-empty and unique.")
        if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in self.seeds):
            raise ValueError("experiment seeds must be non-negative integers.")
        if self.tasks_per_seed <= 0:
            raise ValueError("tasks_per_seed must be positive.")
        if not self.conditions:
            raise ValueError("at least one experimental condition is required.")
        ids = [condition.condition_id for condition in self.conditions]
        if len(ids) != len(set(ids)):
            raise ValueError("experimental conditions must be unique.")
        if set(ids) != {condition.condition_id for condition in factorial_conditions()}:
            raise ValueError("Stage 7 evaluation requires the complete 2^5 factorial condition set.")
        if not self.policies or len(self.policies) != len(set(self.policies)):
            raise ValueError("policies must be non-empty and unique.")
        unknown = set(self.policies) - set(POLICY_NAMES)
        if unknown:
            raise ValueError(f"unknown policy name(s): {', '.join(sorted(unknown))}.")
        if self.reference_policy not in self.policies:
            raise ValueError("reference_policy must be one of the evaluated policies.")
        if not math.isfinite(self.channel_pre_history_s) or self.channel_pre_history_s < 0.5:
            raise ValueError("channel_pre_history_s must cover the 0.5 s outdated observation.")
        if not math.isfinite(self.decision_margin) or self.decision_margin < 0:
            raise ValueError("decision_margin must be finite and non-negative.")
        if set(self.query_cost_levels) != set(FACTOR_LEVELS["query_cost"]):
            raise ValueError("query_cost_levels must define exactly low and high.")


@dataclass(frozen=True, slots=True)
class ExperimentOutputs:
    raw_per_task: Path
    per_seed_summaries: Path
    aggregated_results: Path
    paired_policy_differences: Path
    factor_effects: Path
    seed_manifest: Path
    experiment_configuration: Path
    scenario_count: int
    policy_run_count: int


class _SeedAccumulator:
    """Streaming per-seed summary; stores only the latency sample for quantiles."""

    def __init__(self) -> None:
        self.count = 0
        self.completed = 0
        self.deadline_success = 0
        self.queried = 0
        self.query_latency_total = 0.0
        self.query_latency_values: list[float] = []
        self.query_bytes_attempted = 0
        self.query_bytes_delivered = 0
        self.communication_bits = 0
        self.energy_j = 0.0
        self.latencies: list[float] = []
        self.objective_total = 0.0
        self.local = 0
        self.edge = 0

    def add(self, row: Mapping[str, Any]) -> None:
        self.count += 1
        self.completed += int(bool(row["completed"]))
        self.deadline_success += int(bool(row["deadline_met"]))
        self.queried += int(bool(row["query_performed"]))
        self.query_latency_total += float(row["query_latency_s"])
        if row["query_performed"]:
            self.query_latency_values.append(float(row["query_latency_s"]))
        self.query_bytes_attempted += int(row["query_bytes_attempted"])
        self.query_bytes_delivered += int(row["query_bytes_delivered"])
        self.communication_bits += int(row["communication_bits_delivered"])
        self.energy_j += float(row["device_energy_j"])
        self.latencies.append(float(row["elapsed_time_s"]))
        self.objective_total += float(row["objective_contribution"])
        self.local += int(row["action"] == "local")
        self.edge += int(row["action"] == "edge")

    def summary(self, *, seed: int, condition: FactorialCondition, policy: str) -> dict[str, Any]:
        if self.count == 0:
            raise ValueError("cannot summarize an empty seed-condition-policy group.")
        latency = np.asarray(self.latencies, dtype=np.float64)
        n = self.count
        return {
            "seed": seed,
            **condition.as_dict(),
            "condition_id": condition.condition_id,
            "policy": policy,
            "task_count": n,
            "completion_rate": self.completed / n,
            "deadline_success_rate": self.deadline_success / n,
            "deadline_miss_rate": 1.0 - self.deadline_success / n,
            "completed_count": self.completed,
            "deadline_miss_count": n - self.deadline_success,
            "mean_latency_s": float(np.mean(latency)),
            "median_latency_s": float(np.median(latency)),
            "p95_latency_s": float(np.percentile(latency, 95)),
            "communication_bits_per_task": self.communication_bits / n,
            "query_frequency": self.queried / n,
            "query_latency_s_per_task": self.query_latency_total / n,
            "mean_query_latency_s_when_queried": (
                float(np.mean(self.query_latency_values)) if self.query_latency_values else None
            ),
            "query_bytes_attempted_per_task": self.query_bytes_attempted / n,
            "query_bytes_delivered_per_task": self.query_bytes_delivered / n,
            "device_energy_j_per_task": self.energy_j / n,
            "local_execution_frequency": self.local / n,
            "edge_execution_frequency": self.edge / n,
            "objective_value": self.objective_total / n,
        }


def _csv_write(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_rows(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _condition_rows(conditions: Sequence[FactorialCondition]) -> list[dict[str, str]]:
    return [{"condition_id": condition.condition_id, **condition.as_dict()} for condition in conditions]


def _condition_for_policy_input(scenario, config: ProjectConfig, observation: ChannelObservation) -> PolicyInput:
    public = PublicPolicyConfig.from_project_config(config, channel_mean_snr_db=scenario.mean_snr_db)
    return PolicyInput(
        task_info=scenario.task,
        observation=observation,
        observation_timestamp_s=observation.observed_at_s,
        public_config=public,
    )


def _policy_decision(
    policy_name: str,
    policy_input: PolicyInput,
    config: ProjectConfig,
    environment: EpisodeEnvironment,
    decision_margin: float,
) -> ExecutionDecision | InformationAwareDecision:
    if policy_name == "always_local":
        return AlwaysLocalPolicy().decide(policy_input)
    if policy_name == "always_edge":
        return AlwaysEdgePolicy().decide(policy_input)
    if policy_name == "estimated_completion_time":
        return EstimatedCompletionTimePolicy().decide(policy_input)
    if policy_name == "cost_aware_no_query":
        # Reuse the Stage 6 expected-cost execution decision with no query
        # capability. It chooses an action under the current belief only.
        return InformationAwarePolicy(config, decision_margin=decision_margin).decide(policy_input)
    if policy_name == "information_aware_agent":
        return InformationAwarePolicy(config, decision_margin=decision_margin).decide(
            policy_input, QueryTool(environment.query_port)
        )
    raise ValueError(f"unsupported policy {policy_name!r}.")


def _run_one(
    scenario,
    policy_name: str,
    base_config: ProjectConfig,
    decision_margin: float,
    query_cost_levels: Mapping[str, QueryCostLevel],
):
    config = apply_condition_config(base_config, scenario.condition, query_cost_levels)
    environment = EpisodeEnvironment(
        episode_id=f"{scenario.scenario_id}__policy-{policy_name}",
        task=scenario.task,
        config=config,
        channel_trace=scenario.channel_trace,
        observation_seed=scenario.observation_rng_seed,
    )
    # Generate exactly one initial observation per policy environment. The
    # deterministic seed makes its measured value identical across policies.
    observation = environment.observe_channel()
    policy_input = _condition_for_policy_input(scenario, config, observation)
    decision = _policy_decision(policy_name, policy_input, config, environment, decision_margin)
    result = environment.execute(decision.action)
    verification = verify_episode(task=scenario.task, config=config, channel_trace=scenario.channel_trace, result=result)
    if not verification.verified:
        raise RuntimeError(
            f"independent verification failed for {scenario.scenario_id}/{policy_name}: "
            + "; ".join(verification.errors)
        )
    return config, observation, decision, result, verification


def _raw_result_row(scenario, policy_name, observation, decision, result, verification, config) -> dict[str, Any]:
    query_events = [event for event in result.events if event.event_type.startswith("query_")]
    tx_events = [event for event in query_events if event.event_type in _TRANSMISSION_EVENTS]
    query_performed = bool(query_events)
    query_latency = (
        max(event.end_time_s for event in query_events) - min(event.start_time_s for event in query_events)
        if query_events else 0.0
    )
    comm_bits = communication_delivered_bits(result)
    task = scenario.task
    eval_cfg = config.evaluation
    objective = (
        eval_cfg.deadline_penalty * float(not result.deadline_met)
        + eval_cfg.latency_weight * result.elapsed_time_s
        + eval_cfg.energy_weight * result.device_energy_j / eval_cfg.energy_normalization_j
        + eval_cfg.communication_weight
        * (comm_bits / 8.0) / eval_cfg.communication_normalization_bytes
    )
    return {
        "scenario_id": scenario.scenario_id,
        "family_id": scenario.family_id,
        "seed": scenario.seed,
        "task_index": scenario.task_index,
        **scenario.condition.as_dict(),
        "condition_id": scenario.condition.condition_id,
        "channel_mean_snr_db": scenario.mean_snr_db,
        "task_rng_seed": scenario.task_rng_seed,
        "channel_rng_seed": scenario.channel_rng_seed,
        "observation_rng_seed": scenario.observation_rng_seed,
        "task_id": task.task_id,
        "input_size_bytes": task.input_size_bytes,
        "required_cpu_cycles": task.required_cpu_cycles,
        "deadline_s": task.deadline_s,
        "output_size_bytes": task.output_size_bytes,
        "observation_snr_db": observation.observed_snr_db,
        "observation_age_s": observation.sample_age_s,
        "policy": policy_name,
        "action": decision.action,
        "query_performed": query_performed,
        "query_decision": getattr(decision, "query_decision", False),
        "query_reason": getattr(decision, "query_reason", "not_applicable"),
        "expected_cost_without_query": getattr(decision, "expected_cost_without_query", None),
        "expected_cost_with_query": getattr(decision, "expected_cost_with_query", None),
        "predicted_completion_time_s": getattr(decision, "predicted_completion_time_s", None),
        "predicted_deadline_feasible": getattr(decision, "predicted_deadline_feasible", None),
        "completed": result.completed,
        "deadline_met": result.deadline_met,
        "deadline_missed": not result.deadline_met,
        "completion_status": result.completion_status,
        "completion_time_s": result.completion_time_s,
        "elapsed_time_s": result.elapsed_time_s,
        "communication_bits_delivered": comm_bits,
        "communication_bytes_delivered": verification.communication_overhead_bytes,
        "communication_bytes_attempted": verification.attempted_communication_bytes,
        "query_latency_s": query_latency,
        "query_bytes_attempted": sum(event.payload_bytes for event in tx_events),
        "query_bytes_delivered": sum(event.delivered_bytes for event in tx_events),
        "device_energy_j": result.device_energy_j,
        "objective_contribution": objective,
        "verifier_passed": verification.verified,
        "verification_errors": "",
        "events_json": json.dumps([asdict_event(event) for event in result.events], separators=(",", ":")),
    }


def asdict_event(event) -> dict[str, Any]:
    return {
        "episode_id": event.episode_id,
        "task_id": event.task_id,
        "event_type": event.event_type,
        "start_time_s": event.start_time_s,
        "end_time_s": event.end_time_s,
        "payload_bytes": event.payload_bytes,
        "delivered_bytes": event.delivered_bytes,
        "channel_slot_references": list(event.channel_slot_references),
        "energy_j": event.energy_j,
        "retry_count": event.retry_count,
        "ack_loss_count": event.ack_loss_count,
        "completion_status": event.completion_status,
        "measurement_time_s": event.measurement_time_s,
    }


def _write_manifest_row(writer, family: ScenarioFamily) -> None:
    writer.writerow({
        "family_id": family.family_id,
        "seed": family.seed,
        "task_index": family.task_index,
        "average_channel": family.average_channel,
        "mean_snr_db": family.mean_snr_db,
        "task_rng_seed": family.task_rng_seed,
        "channel_rng_seed": family.channel_rng_seed,
        "observation_rng_seed": family.observation_rng_seed,
    })


def run_stage7(
    *,
    project_root: Path,
    base_config: ProjectConfig,
    settings: ExperimentSettings,
    output_dir: Path,
    config_source: Path | None = None,
) -> ExperimentOutputs:
    """Run the configured paired experiment and write auditable result files.

    Raw and seed-manifest files are written to ``.partial`` paths and promoted
    only after every expected scenario-policy run has passed independent
    verification. On failure, partial files are retained for diagnosis.
    """
    output_dir = output_dir if output_dir.is_absolute() else project_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "raw_per_task": output_dir / "raw_per_task.csv",
        "per_seed_summaries": output_dir / "per_seed_summaries.csv",
        "aggregated_results": output_dir / "aggregated_results.csv",
        "paired_policy_differences": output_dir / "paired_policy_differences.csv",
        "factor_effects": output_dir / "factor_effects.csv",
        "seed_manifest": output_dir / "random_seed_manifest.csv",
        "experiment_configuration": output_dir / "experiment_configuration.json",
    }
    raw_partial = paths["raw_per_task"].with_suffix(".csv.partial")
    manifest_partial = paths["seed_manifest"].with_suffix(".csv.partial")
    condition_count = len(settings.conditions)
    expected_scenarios = len(settings.seeds) * settings.tasks_per_seed * condition_count
    expected_runs = expected_scenarios * len(settings.policies)
    seed_accumulators: dict[tuple[int, str, str], _SeedAccumulator] = {}
    raw_count = 0
    family_count = 0
    manifest_fields = (
        "family_id", "seed", "task_index", "average_channel", "mean_snr_db",
        "task_rng_seed", "channel_rng_seed", "observation_rng_seed",
    )
    raw_fields: list[str] | None = None

    try:
        with raw_partial.open("w", newline="", encoding="utf-8") as raw_stream, manifest_partial.open(
            "w", newline="", encoding="utf-8"
        ) as manifest_stream:
            manifest_writer = csv.DictWriter(manifest_stream, fieldnames=manifest_fields)
            manifest_writer.writeheader()
            raw_writer = None
            for family in iter_scenario_families(
                config=base_config,
                seeds=settings.seeds,
                tasks_per_seed=settings.tasks_per_seed,
                channel_pre_history_s=settings.channel_pre_history_s,
            ):
                family_count += 1
                _write_manifest_row(manifest_writer, family)
                conditions = [c for c in settings.conditions if c.average_channel == family.average_channel]
                for condition in conditions:
                    scenario = family.scenario(condition, base_config)
                    for policy in settings.policies:
                        configured, observation, decision, result, verification = _run_one(
                            scenario, policy, base_config, settings.decision_margin,
                            settings.query_cost_levels,
                        )
                        row = _raw_result_row(
                            scenario, policy, observation, decision, result, verification, configured
                        )
                        if raw_writer is None:
                            raw_fields = list(row)
                            raw_writer = csv.DictWriter(raw_stream, fieldnames=raw_fields)
                            raw_writer.writeheader()
                        raw_writer.writerow(row)
                        raw_count += 1
                        key = (scenario.seed, condition.condition_id, policy)
                        seed_accumulators.setdefault(key, _SeedAccumulator()).add(row)

        if family_count != len(settings.seeds) * settings.tasks_per_seed * 2:
            raise RuntimeError(
                f"scenario-family count mismatch: expected {len(settings.seeds) * settings.tasks_per_seed * 2}, got {family_count}"
            )
        if raw_count != expected_runs:
            raise RuntimeError(f"policy-run count mismatch: expected {expected_runs}, got {raw_count}")

        seed_rows: list[dict[str, Any]] = []
        for seed in settings.seeds:
            for condition in settings.conditions:
                for policy in settings.policies:
                    key = (seed, condition.condition_id, policy)
                    if key not in seed_accumulators:
                        raise RuntimeError(f"missing seed summary group {key}.")
                    summary = seed_accumulators[key].summary(seed=seed, condition=condition, policy=policy)
                    if summary["task_count"] != settings.tasks_per_seed:
                        raise RuntimeError(f"condition {key} has {summary['task_count']} tasks, expected {settings.tasks_per_seed}.")
                    seed_rows.append(summary)

        aggregated = summarize_seed_metrics(
            seed_rows, condition_fields=(*CONDITION_FIELDS, "condition_id"), metrics=AGGREGATE_METRIC_FIELDS
        )
        paired = paired_policy_comparisons(
            seed_rows,
            reference_policy=settings.reference_policy,
            condition_fields=(*CONDITION_FIELDS, "condition_id"),
            policies=settings.policies,
            metrics=METRIC_FIELDS,
        )
        effects = factorial_effects(
            seed_rows, factor_levels=FACTOR_LEVELS,
            condition_fields=CONDITION_FIELDS, metrics=METRIC_FIELDS,
        )
        _csv_write(paths["per_seed_summaries"], seed_rows)
        _csv_write(paths["aggregated_results"], aggregated)
        _csv_write(paths["paired_policy_differences"], paired)
        _csv_write(paths["factor_effects"], effects)
        raw_partial.replace(paths["raw_per_task"])
        manifest_partial.replace(paths["seed_manifest"])

        metadata = {
            "design": "complete 2^5 factorial" if condition_count == 32 else "configured factorial subset",
            "scenario_count": expected_scenarios,
            "scenario_family_count": family_count,
            "policy_run_count": raw_count,
            "seeds": list(settings.seeds),
            "tasks_per_seed": settings.tasks_per_seed,
            "conditions": _condition_rows(settings.conditions),
            "policies": list(settings.policies),
            "reference_policy": settings.reference_policy,
            "decision_margin": settings.decision_margin,
            "channel_pre_history_s": settings.channel_pre_history_s,
            "query_cost_levels": {key: asdict(value) for key, value in settings.query_cost_levels.items()},
            "seed_derivation": "numpy.random.SeedSequence([seed, task_index, channel_index, purpose])",
            "statistical_unit": "seed-level condition-policy summaries",
            "confidence_interval": "two-sided Student-t 95% CI across seeds; no p-values reported",
            "conditional_query_latency": "summarized only over seed-level groups in which a query occurred; n_seeds is reported per metric",
            "paired_reference": settings.reference_policy,
            "paired_difference_direction": "comparison policy minus reference policy",
            "effect_size": "Cohen's dz on within-seed paired differences",
            "project_config": asdict(base_config),
            "source_experiment_config": str(config_source) if config_source else None,
        }
        paths["experiment_configuration"].write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
        )
        return ExperimentOutputs(**paths, scenario_count=expected_scenarios, policy_run_count=raw_count)
    except Exception:
        # The partial raw and manifest files are deliberately preserved.
        raise


def settings_from_toml(path: Path) -> tuple[ExperimentSettings, Path]:
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    experiment = data.get("experiment", {})
    factors = data.get("factors", {})
    costs_raw = data.get("query_cost", {})
    if not isinstance(experiment, dict) or not isinstance(factors, dict) or not isinstance(costs_raw, dict):
        raise ValueError("experiment, factors, and query_cost must be TOML tables.")
    required_costs = {}
    for level in FACTOR_LEVELS["query_cost"]:
        raw = costs_raw.get(level)
        if not isinstance(raw, dict):
            raise ValueError(f"missing [query_cost.{level}] table.")
        required_costs[level] = QueryCostLevel(
            request_size_bytes=int(raw["request_size_bytes"]),
            response_size_bytes=int(raw["response_size_bytes"]),
            server_processing_delay_s=float(raw["server_processing_delay_s"]),
        )
    conditions = factorial_conditions(
        average_channels=factors.get("average_channel", FACTOR_LEVELS["average_channel"]),
        observation_qualities=factors.get("observation_quality", FACTOR_LEVELS["observation_quality"]),
        observation_ages=factors.get("observation_age", FACTOR_LEVELS["observation_age"]),
        query_costs=factors.get("query_cost", FACTOR_LEVELS["query_cost"]),
        deadlines=factors.get("deadline", FACTOR_LEVELS["deadline"]),
    )
    configured_policy_names = tuple(experiment.get("policies", POLICY_NAMES))
    settings = ExperimentSettings(
        seeds=tuple(int(seed) for seed in experiment.get("seeds", ())),
        tasks_per_seed=int(experiment.get("tasks_per_seed", 0)),
        conditions=conditions,
        policies=configured_policy_names,
        query_cost_levels=required_costs,
        channel_pre_history_s=float(experiment.get("channel_pre_history_s", 0.5)),
        decision_margin=float(experiment.get("decision_margin", 0.0)),
        reference_policy=str(experiment.get("reference_policy", "information_aware_agent")),
    )
    output_dir = Path(experiment.get("output_dir", "results/stage7"))
    return settings, output_dir


def run_from_files(project_root: Path, experiment_config_path: Path) -> ExperimentOutputs:
    base = load_config(project_root / "configs" / "default.toml")
    settings, output_dir = settings_from_toml(experiment_config_path)
    return run_stage7(
        project_root=project_root,
        base_config=base,
        settings=settings,
        output_dir=output_dir,
        config_source=experiment_config_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/stage7_experiment.toml"))
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[3]
    config_path = args.config if args.config.is_absolute() else project_root / args.config
    outputs = run_from_files(project_root, config_path)
    print(f"Scenarios: {outputs.scenario_count}")
    print(f"Policy runs: {outputs.policy_run_count}")
    print(f"Raw per-task results: {outputs.raw_per_task}")
    print(f"Per-seed summaries: {outputs.per_seed_summaries}")
    print(f"Aggregated results: {outputs.aggregated_results}")
    print(f"Paired policy differences: {outputs.paired_policy_differences}")
    print(f"Factor effects: {outputs.factor_effects}")
    print(f"Random seed manifest: {outputs.seed_manifest}")
    print(f"Experiment configuration: {outputs.experiment_configuration}")


if __name__ == "__main__":
    main()
