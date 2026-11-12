"""Stage 8 publication figures from the completed Stage 7 experiment outputs."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import subprocess
from typing import Any, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..experiments.scenarios import full_factorial_conditions
from ..experiments.statistics import describe


POLICY_ORDER = (
    "always_local",
    "always_edge",
    "estimated_completion_time",
    "cost_aware_no_query",
    "information_aware_agent",
)
POLICY_LABELS = {
    "always_local": "Always Local",
    "always_edge": "Always Edge",
    "estimated_completion_time": "ETC",
    "cost_aware_no_query": "Cost-aware No-Query",
    "information_aware_agent": "Information-Aware Agent",
}
POLICY_COLORS = {
    "always_local": "#2878B5",
    "always_edge": "#F28E2B",
    "estimated_completion_time": "#59A14F",
    "cost_aware_no_query": "#B07AA1",
    "information_aware_agent": "#E15759",
}
BASELINE_POLICIES = POLICY_ORDER[:3]
FACTOR_ORDER = (
    "average_channel",
    "observation_quality",
    "observation_age",
    "query_cost",
    "deadline",
)
CORE_PLOT_METRICS = (
    "deadline_success_rate",
    "mean_latency_s",
    "device_energy_j_per_task",
    "communication_bits_per_task",
    "query_frequency",
    "query_latency_s_per_task",
    "query_bytes_attempted_per_task",
    "query_bytes_delivered_per_task",
    "objective_value",
    "completion_rate",
    "local_execution_frequency",
    "edge_execution_frequency",
)


@dataclass(frozen=True, slots=True)
class Stage8Outputs:
    figure_files: tuple[Path, ...]
    summary_files: tuple[Path, ...]
    reproducibility_manifest: Path
    audited_raw_rows: int


def _bool(value: object, *, field: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0"}:
        return False
    raise ValueError(f"invalid boolean value for {field}: {value!r}.")


def _float(row: Mapping[str, Any], field: str) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"missing or invalid numeric field {field!r}.") from exc
    if not math.isfinite(value):
        raise ValueError(f"field {field!r} must be finite.")
    return value


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to create an empty visualization summary: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"required Stage 7 result file is missing: {path}")
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def validate_experiment_metadata(metadata: Mapping[str, Any]) -> tuple[list[int], list[dict[str, str]], list[str]]:
    seeds = metadata.get("seeds")
    conditions = metadata.get("conditions")
    policies = metadata.get("policies")
    if not isinstance(seeds, list) or not seeds or any(isinstance(x, bool) or not isinstance(x, int) for x in seeds):
        raise ValueError("experiment metadata must contain a non-empty integer seed list.")
    if not isinstance(conditions, list) or len(conditions) != 32:
        raise ValueError("Stage 8 requires all 32 Stage 7 factorial conditions.")
    expected = {condition.condition_id for condition in full_factorial_conditions()}
    condition_ids = {row.get("condition_id") for row in conditions}
    if condition_ids != expected:
        raise ValueError("experiment metadata is missing or contains unexpected factorial conditions.")
    for row in conditions:
        for factor in FACTOR_ORDER:
            if factor not in row:
                raise ValueError(f"condition metadata is missing factor {factor!r}.")
    if not isinstance(policies, list) or set(policies) != set(POLICY_ORDER):
        raise ValueError("Stage 8 requires all five Stage 7 policies.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("experiment metadata contains duplicate seeds.")
    return list(seeds), conditions, list(policies)


def validate_seed_summaries(
    rows: Sequence[Mapping[str, Any]],
    *,
    seeds: Sequence[int],
    conditions: Sequence[Mapping[str, Any]],
    policies: Sequence[str],
    tasks_per_seed: int,
) -> dict[tuple[int, str, str], Mapping[str, Any]]:
    """Reject duplicate, incomplete, or malformed per-seed summaries."""
    lookup: dict[tuple[int, str, str], Mapping[str, Any]] = {}
    condition_map = {str(row["condition_id"]): row for row in conditions}
    for row in rows:
        try:
            key = (int(row["seed"]), str(row["condition_id"]), str(row["policy"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("seed summary is missing seed, condition_id, or policy.") from exc
        if key in lookup:
            raise ValueError(f"duplicate seed summary row: {key}.")
        if key[0] not in seeds or key[1] not in condition_map or key[2] not in policies:
            raise ValueError(f"unexpected seed summary row: {key}.")
        if int(row.get("task_count", -1)) != tasks_per_seed:
            raise ValueError(f"seed summary {key} contains an unexpected task count.")
        for factor in FACTOR_ORDER:
            if str(row.get(factor)) != str(condition_map[key[1]][factor]):
                raise ValueError(f"seed summary factor mismatch for {key}: {factor}.")
        for metric in CORE_PLOT_METRICS:
            _float(row, metric)
        lookup[key] = row
    expected_keys = {
        (seed, str(condition["condition_id"]), policy)
        for seed in seeds for condition in conditions for policy in policies
    }
    missing = expected_keys - set(lookup)
    extra = set(lookup) - expected_keys
    if missing or extra:
        sample = next(iter(missing or extra))
        raise ValueError(f"incomplete factorial seed summaries; expected {len(expected_keys)} rows, found {len(lookup)} (example {sample}).")
    return lookup


def audit_raw_against_seed_summaries(
    raw_path: Path,
    seed_lookup: Mapping[tuple[int, str, str], Mapping[str, Any]],
    *,
    seeds: Sequence[int],
    conditions: Sequence[Mapping[str, Any]],
    policies: Sequence[str],
    tasks_per_seed: int,
) -> int:
    """Stream raw records, check policy pairing/verifier status, and reconcile metrics.

    Every plotted metric is reconciled from raw task rows to the Stage 7
    per-seed summary before aggregation. The multi-gigabyte raw file is not
    loaded into memory.
    """
    if not raw_path.is_file():
        raise FileNotFoundError(f"raw per-task results are missing: {raw_path}")
    condition_ids = {str(row["condition_id"]) for row in conditions}
    policy_set = set(policies)
    sums: dict[tuple[int, str, str], dict[str, float]] = {}
    counts: dict[tuple[int, str, str], int] = {}
    scenario_policies: dict[str, set[str]] = {}
    scenario_signature: dict[str, tuple[str, ...]] = {}
    condition_policy_counts: dict[tuple[str, str], int] = {}
    raw_count = 0
    with raw_path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required_fields = {
            "scenario_id", "seed", "condition_id", "policy", "task_id",
            "input_size_bytes", "required_cpu_cycles", "deadline_s",
            "channel_rng_seed", "observation_rng_seed", "observation_snr_db",
            "verifier_passed", "completed", "deadline_met", "elapsed_time_s",
            "communication_bits_delivered", "query_performed", "query_latency_s",
            "query_bytes_attempted", "query_bytes_delivered", "device_energy_j",
            "objective_contribution", "action",
        }
        missing_columns = required_fields - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(f"raw Stage 7 CSV is missing required columns: {', '.join(sorted(missing_columns))}.")
        for row in reader:
            raw_count += 1
            try:
                seed = int(row["seed"])
                condition_id = row["condition_id"]
                policy = row["policy"]
                scenario_id = row["scenario_id"]
            except (TypeError, ValueError) as exc:
                raise ValueError("raw result contains missing scenario identifiers.") from exc
            if seed not in seeds or condition_id not in condition_ids or policy not in policy_set:
                raise ValueError(f"raw result contains an unexpected scenario/policy row: {scenario_id}/{policy}.")
            if not _bool(row["verifier_passed"], field="verifier_passed"):
                raise ValueError(f"raw episode did not pass independent verification: {scenario_id}/{policy}.")
            assigned = scenario_policies.setdefault(scenario_id, set())
            if policy in assigned:
                raise ValueError(f"duplicate policy run for scenario {scenario_id}/{policy}.")
            assigned.add(policy)
            signature = (
                row["task_id"], row["input_size_bytes"], row["required_cpu_cycles"],
                row["deadline_s"], row["channel_rng_seed"], row["observation_rng_seed"],
                row["observation_snr_db"], *(row[factor] for factor in FACTOR_ORDER),
            )
            previous_signature = scenario_signature.setdefault(scenario_id, signature)
            if signature != previous_signature:
                raise ValueError(f"policies were not paired on identical task/channel/observation data for {scenario_id}.")

            key = (seed, condition_id, policy)
            target = sums.setdefault(key, {
                "completion_rate": 0.0,
                "deadline_success_rate": 0.0,
                "deadline_miss_rate": 0.0,
                "mean_latency_s": 0.0,
                "communication_bits_per_task": 0.0,
                "query_frequency": 0.0,
                "query_latency_s_per_task": 0.0,
                "query_bytes_attempted_per_task": 0.0,
                "query_bytes_delivered_per_task": 0.0,
                "device_energy_j_per_task": 0.0,
                "local_execution_frequency": 0.0,
                "edge_execution_frequency": 0.0,
                "objective_value": 0.0,
            })
            completed = _bool(row["completed"], field="completed")
            deadline_met = _bool(row["deadline_met"], field="deadline_met")
            queried = _bool(row["query_performed"], field="query_performed")
            action = row["action"]
            if action not in {"local", "edge"}:
                raise ValueError(f"raw result has invalid execution action {action!r}.")
            values = {
                "completion_rate": float(completed),
                "deadline_success_rate": float(deadline_met),
                "deadline_miss_rate": float(not deadline_met),
                "mean_latency_s": _float(row, "elapsed_time_s"),
                "communication_bits_per_task": _float(row, "communication_bits_delivered"),
                "query_frequency": float(queried),
                "query_latency_s_per_task": _float(row, "query_latency_s"),
                "query_bytes_attempted_per_task": _float(row, "query_bytes_attempted"),
                "query_bytes_delivered_per_task": _float(row, "query_bytes_delivered"),
                "device_energy_j_per_task": _float(row, "device_energy_j"),
                "local_execution_frequency": float(action == "local"),
                "edge_execution_frequency": float(action == "edge"),
                "objective_value": _float(row, "objective_contribution"),
            }
            for metric, value in values.items():
                target[metric] += value
            counts[key] = counts.get(key, 0) + 1
            condition_policy_counts[(condition_id, policy)] = condition_policy_counts.get((condition_id, policy), 0) + 1

    expected_scenarios = len(seeds) * tasks_per_seed * len(conditions)
    expected_rows = expected_scenarios * len(policies)
    if raw_count != expected_rows:
        raise ValueError(f"raw result count mismatch: expected {expected_rows}, found {raw_count}.")
    if len(scenario_policies) != expected_scenarios:
        raise ValueError(f"raw scenario count mismatch: expected {expected_scenarios}, found {len(scenario_policies)}.")
    incomplete_pair = next((sid for sid, found in scenario_policies.items() if found != policy_set), None)
    if incomplete_pair is not None:
        raise ValueError(f"scenario {incomplete_pair} is missing one or more policy runs.")
    for condition in conditions:
        for policy in policies:
            observed = condition_policy_counts.get((condition["condition_id"], policy), 0)
            expected = len(seeds) * tasks_per_seed
            if observed != expected:
                raise ValueError(f"missing raw rows for {condition['condition_id']}/{policy}: {observed}, expected {expected}.")

    if set(counts) != set(seed_lookup):
        raise ValueError("raw-derived seed groups do not match the provided per-seed summaries.")
    for key, group_count in counts.items():
        if group_count != tasks_per_seed:
            raise ValueError(f"raw group {key} has {group_count} task rows, expected {tasks_per_seed}.")
        summary = seed_lookup[key]
        for metric, total in sums[key].items():
            reconstructed = total / group_count
            recorded = _float(summary, metric)
            if not math.isclose(reconstructed, recorded, rel_tol=1e-8, abs_tol=1e-9):
                raise ValueError(
                    f"raw/per-seed mismatch for {key} metric {metric}: "
                    f"raw {reconstructed}, summary {recorded}."
                )
    return raw_count


def _summarize_seed_means(
    seed_rows: Sequence[Mapping[str, Any]],
    *,
    policy: str,
    metric: str,
    selectors: Mapping[str, Any],
    expected_cells_per_seed: int,
) -> dict[str, Any]:
    selected = [
        row for row in seed_rows
        if row["policy"] == policy
        and all(row.get(field) == value for field, value in selectors.items())
    ]
    by_seed: dict[int, list[float]] = {}
    for row in selected:
        by_seed.setdefault(int(row["seed"]), []).append(_float(row, metric))
    if not by_seed:
        raise ValueError(f"no data for {policy} {metric} with selectors {dict(selectors)}.")
    for seed, values in by_seed.items():
        if len(values) != expected_cells_per_seed:
            raise ValueError(
                f"missing cells for {policy} {metric}, seed {seed}, selectors {dict(selectors)}: "
                f"found {len(values)}, expected {expected_cells_per_seed}."
            )
    seed_means = [sum(values) / len(values) for _, values in sorted(by_seed.items())]
    stat = describe(seed_means)
    if stat.n < 2 or stat.ci95_low is None or stat.ci95_high is None or stat.standard_deviation is None:
        raise ValueError("at least two independent seeds are required to plot confidence intervals.")
    return {
        **selectors,
        "policy": policy,
        "metric": metric,
        "n_seeds": stat.n,
        "cells_per_seed": expected_cells_per_seed,
        "mean": stat.mean,
        "standard_deviation": stat.standard_deviation,
        "ci95_low": stat.ci95_low,
        "ci95_high": stat.ci95_high,
    }


def build_visualization_summaries(
    seed_rows: Sequence[Mapping[str, Any]],
    *,
    conditions: Sequence[Mapping[str, Any]],
    policies: Sequence[str],
) -> dict[str, list[dict[str, Any]]]:
    """Create long-form plot summaries from seed-level rows, without imputations."""
    expected_condition_ids = {str(row["condition_id"]) for row in conditions}
    if len(expected_condition_ids) != 32:
        raise ValueError("all 32 factorial conditions are required for Stage 8 plots.")
    seeds = sorted({int(row["seed"]) for row in seed_rows})
    if len(seeds) < 2:
        raise ValueError("at least two random seeds are required for error bars.")
    by_key: dict[tuple[int, str, str], Mapping[str, Any]] = {}
    for row in seed_rows:
        key = (int(row["seed"]), str(row["condition_id"]), str(row["policy"]))
        if key in by_key:
            raise ValueError(f"duplicate per-seed input for plot generation: {key}.")
        by_key[key] = row
    expected = {(seed, condition_id, policy) for seed in seeds for condition_id in expected_condition_ids for policy in policies}
    if set(by_key) != expected:
        raise ValueError("plot source summaries are missing or contain unexpected seed-condition-policy cells.")

    outputs: dict[str, list[dict[str, Any]]] = {f"figure{i}": [] for i in range(1, 7)}
    # Figure 1: classic baselines by mean channel and deadline, marginal over
    # observation quality, age and query cost (eight cells per seed).
    for metric in ("deadline_success_rate", "mean_latency_s", "device_energy_j_per_task", "communication_bits_per_task"):
        for policy in BASELINE_POLICIES:
            for channel in ("poor", "good"):
                for deadline in ("strict", "relaxed"):
                    outputs["figure1"].append(_summarize_seed_means(
                        seed_rows, policy=policy, metric=metric,
                        selectors={"average_channel": channel, "deadline": deadline},
                        expected_cells_per_seed=8,
                    ))

    # Figures 2 and 3: policy-level means averaged equally over all factorial cells.
    for policy in policies:
        for metric in ("deadline_success_rate", "mean_latency_s"):
            outputs["figure2"].append(_summarize_seed_means(
                seed_rows, policy=policy, metric=metric, selectors={}, expected_cells_per_seed=32,
            ))
        for metric in ("device_energy_j_per_task", "communication_bits_per_task"):
            outputs["figure3"].append(_summarize_seed_means(
                seed_rows, policy=policy, metric=metric, selectors={}, expected_cells_per_seed=32,
            ))

    # Figure 4: query use under observation quality/age, split by configured cost.
    for query_cost in ("low", "high"):
        for age in ("fresh", "outdated"):
            for quality in ("accurate", "noisy"):
                outputs["figure4"].append(_summarize_seed_means(
                    seed_rows, policy="information_aware_agent", metric="query_frequency",
                    selectors={"query_cost": query_cost, "observation_age": age,
                               "observation_quality": quality},
                    expected_cells_per_seed=4,
                ))

    # Figure 5: deadline success for the information-aware agent at each factor level.
    factor_levels = {
        "average_channel": ("poor", "good"),
        "observation_quality": ("accurate", "noisy"),
        "observation_age": ("fresh", "outdated"),
        "query_cost": ("low", "high"),
        "deadline": ("strict", "relaxed"),
    }
    for factor, levels in factor_levels.items():
        for level in levels:
            row = _summarize_seed_means(
                seed_rows, policy="information_aware_agent", metric="deadline_success_rate",
                selectors={factor: level}, expected_cells_per_seed=16,
            )
            row["factor"] = factor
            row["level"] = level
            for name in FACTOR_ORDER:
                row.setdefault(name, "")
            outputs["figure5"].append(row)

    # Figure 6: every factorial cell for the information-aware agent.
    for condition in conditions:
        outputs["figure6"].append(_summarize_seed_means(
            seed_rows,
            policy="information_aware_agent",
            metric="objective_value",
            selectors={"condition_id": condition["condition_id"], **{f: condition[f] for f in FACTOR_ORDER}},
            expected_cells_per_seed=1,
        ))
    return outputs


def _write_figure_csvs(summaries: Mapping[str, Sequence[Mapping[str, Any]]], summary_dir: Path) -> tuple[Path, ...]:
    names = {
        "figure1": "figure1_baseline_comparison.csv",
        "figure2": "figure2_all_policy_deadline_latency.csv",
        "figure3": "figure3_energy_communication.csv",
        "figure4": "figure4_query_frequency_observations.csv",
        "figure5": "figure5_agent_factor_performance.csv",
        "figure6": "figure6_agent_objective_factorial.csv",
    }
    summary_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for key, name in names.items():
        path = summary_dir / name
        _write_csv(path, summaries[key])
        paths.append(path)
    return tuple(paths)


def _errorbar(axis, positions, rows, color, *, horizontal=False, width=0.72, capsize=3):
    means = np.asarray([float(row["mean"]) for row in rows])
    low = np.asarray([float(row["ci95_low"]) for row in rows])
    high = np.asarray([float(row["ci95_high"]) for row in rows])
    errors = np.vstack((np.maximum(0.0, means - low), np.maximum(0.0, high - means)))
    if horizontal:
        axis.barh(positions, means, height=width, color=color, alpha=0.9, zorder=2)
        axis.errorbar(means, positions, xerr=errors, fmt="none", ecolor="#333333", capsize=capsize, linewidth=1, zorder=3)
    else:
        axis.bar(positions, means, width=width, color=color, alpha=0.9, zorder=2)
        axis.errorbar(positions, means, yerr=errors, fmt="none", ecolor="#333333", capsize=capsize, linewidth=1, zorder=3)


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.titlesize": 14,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def _save_figure(figure, path_stub: Path) -> tuple[Path, Path]:
    path_stub.parent.mkdir(parents=True, exist_ok=True)
    png = path_stub.with_suffix(".png")
    pdf = path_stub.with_suffix(".pdf")
    figure.savefig(png, dpi=300, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)
    return png, pdf


def _figure1(summaries, path_stub):
    metric_specs = (
        ("deadline_success_rate", "Deadline success", "Success rate (%)", 100.0, (0, 100)),
        ("mean_latency_s", "Mean latency", "Seconds per task (s)", 1.0, None),
        ("device_energy_j_per_task", "Device energy", "Joules per task (J)", 1.0, None),
        ("communication_bits_per_task", "Communication delivered", "Mbit per task", 1 / 1e6, None),
    )
    conditions = [(channel, deadline) for channel in ("poor", "good") for deadline in ("strict", "relaxed")]
    x = np.arange(len(conditions))
    width = 0.23
    figure, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))
    for axis, (metric, title, ylabel, scale, limits) in zip(axes.flat, metric_specs):
        for index, policy in enumerate(BASELINE_POLICIES):
            rows = []
            for channel, deadline in conditions:
                row = next(r for r in summaries["figure1"]
                           if r["policy"] == policy and r["metric"] == metric
                           and r["average_channel"] == channel and r["deadline"] == deadline)
                rows.append({**row, "mean": float(row["mean"]) * scale,
                             "ci95_low": float(row["ci95_low"]) * scale,
                             "ci95_high": float(row["ci95_high"]) * scale})
            positions = x + (index - 1) * width
            _errorbar(axis, positions, rows, POLICY_COLORS[policy], width=width * 0.92)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.set_xticks(x, [f"{channel.title()} channel\n{deadline.title()} deadline" for channel, deadline in conditions])
        axis.grid(axis="y", alpha=0.22, zorder=0)
        axis.set_axisbelow(True)
        if limits:
            axis.set_ylim(*limits)
        else:
            axis.set_ylim(bottom=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=POLICY_COLORS[p]) for p in BASELINE_POLICIES]
    figure.legend(handles, [POLICY_LABELS[p] for p in BASELINE_POLICIES],
                  loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=3, frameon=False)
    figure.suptitle("Stage 7 baseline comparison\nSimulated outcomes; marginal over observation and query-cost factors", y=1.02)
    figure.tight_layout(rect=(0, 0, 1, 0.91), h_pad=2.1, w_pad=1.5)
    return _save_figure(figure, path_stub)


def _figure2(summaries, path_stub):
    policies = list(POLICY_ORDER)
    labels = [POLICY_LABELS[p] for p in policies]
    y = np.arange(len(policies))
    figure, axes = plt.subplots(1, 2, figsize=(11.4, 5.1))
    specs = (
        ("deadline_success_rate", "Deadline success", "Tasks meeting deadline (%)", 100.0, 100),
        ("mean_latency_s", "Mean latency", "Elapsed time per task (s)", 1.0, None),
    )
    for axis, (metric, title, xlabel, scale, xlimit) in zip(axes, specs):
        rows = [next(r for r in summaries["figure2"] if r["policy"] == p and r["metric"] == metric) for p in policies]
        scaled = [{**row, "mean": float(row["mean"]) * scale,
                   "ci95_low": float(row["ci95_low"]) * scale,
                   "ci95_high": float(row["ci95_high"]) * scale} for row in rows]
        for pos, row, policy in zip(y, scaled, policies):
            _errorbar(axis, [pos], [row], POLICY_COLORS[policy], horizontal=True)
        axis.set_title(title)
        axis.set_xlabel(xlabel)
        axis.set_yticks(y, labels)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.22, zorder=0)
        axis.set_axisbelow(True)
        axis.set_xlim(0, xlimit if xlimit is not None else max(float(r["ci95_high"]) for r in scaled) * 1.12)
    figure.suptitle("All policy outcomes across the complete factorial design\nSimulated measurements; bars show means and 95% seed-level t intervals", y=1.04)
    figure.tight_layout(rect=(0, 0, 1, 0.91), w_pad=2.4)
    return _save_figure(figure, path_stub)


def _figure3(summaries, path_stub):
    policies = list(POLICY_ORDER)
    labels = [POLICY_LABELS[p] for p in policies]
    y = np.arange(len(policies))
    figure, axes = plt.subplots(1, 2, figsize=(11.4, 5.1))
    specs = (
        ("device_energy_j_per_task", "Device energy", "Joules per task (J)", 1.0),
        ("communication_bits_per_task", "Communication", "Successfully delivered (Mbit/task)", 1 / 1e6),
    )
    for axis, (metric, title, xlabel, scale) in zip(axes, specs):
        rows = [next(r for r in summaries["figure3"] if r["policy"] == p and r["metric"] == metric) for p in policies]
        scaled = [{**row, "mean": float(row["mean"]) * scale,
                   "ci95_low": float(row["ci95_low"]) * scale,
                   "ci95_high": float(row["ci95_high"]) * scale} for row in rows]
        for pos, row, policy in zip(y, scaled, policies):
            _errorbar(axis, [pos], [row], POLICY_COLORS[policy], horizontal=True)
        axis.set_title(title)
        axis.set_xlabel(xlabel)
        axis.set_yticks(y, labels)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.22, zorder=0)
        axis.set_axisbelow(True)
        axis.set_xlim(left=0)
    figure.suptitle("Energy and communication across the complete factorial design\nCommunication counts delivered task and query bits; means with 95% seed-level t intervals", y=1.04)
    figure.tight_layout(rect=(0, 0, 1, 0.91), w_pad=2.4)
    return _save_figure(figure, path_stub)


def _figure4(summaries, path_stub):
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), sharey=True)
    categories = [
        ("fresh", "accurate", "Fresh\nAccurate"),
        ("fresh", "noisy", "Fresh\nNoisy"),
        ("outdated", "accurate", "Outdated\nAccurate"),
        ("outdated", "noisy", "Outdated\nNoisy"),
    ]
    for axis, cost in zip(axes, ("low", "high")):
        rows = [next(r for r in summaries["figure4"]
                     if r["query_cost"] == cost and r["observation_age"] == age
                     and r["observation_quality"] == quality) for age, quality, _ in categories]
        scaled = [{**row, "mean": 100 * float(row["mean"]),
                   "ci95_low": 100 * float(row["ci95_low"]),
                   "ci95_high": 100 * float(row["ci95_high"])} for row in rows]
        x = np.arange(len(categories))
        _errorbar(axis, x, scaled, POLICY_COLORS["information_aware_agent"], width=0.62)
        for pos, row in zip(x, scaled):
            axis.annotate(f"{row['mean']:.1f}%", (pos, max(1.3, row["ci95_high"] + 0.8)),
                          ha="center", va="bottom", fontsize=8)
        axis.set_title(f"{cost.title()} query cost")
        axis.set_xticks(x, [label for _, _, label in categories])
        axis.set_ylabel("Tasks with a query (%)")
        axis.set_ylim(0, 100)
        axis.grid(axis="y", alpha=0.22, zorder=0)
        axis.set_axisbelow(True)
    figure.suptitle("Information-Aware Agent query frequency by observation condition\nSimulated query decisions; 95% seed-level t intervals", y=1.04)
    figure.tight_layout(rect=(0, 0, 1, 0.90), w_pad=2.0)
    return _save_figure(figure, path_stub)


def _figure5(summaries, path_stub):
    factors = (
        ("average_channel", "Average channel", ("poor", "good")),
        ("observation_quality", "Observation quality", ("accurate", "noisy")),
        ("observation_age", "Observation age", ("fresh", "outdated")),
        ("query_cost", "Query cost", ("low", "high")),
        ("deadline", "Deadline", ("strict", "relaxed")),
    )
    figure, axes = plt.subplots(2, 3, figsize=(11.4, 7.3), sharey=True)
    axes_flat = axes.flat
    for axis, (factor, title, levels) in zip(axes_flat, factors):
        rows = [next(r for r in summaries["figure5"] if r[factor] == level) for level in levels]
        scaled = [{**row, "mean": 100 * float(row["mean"]),
                   "ci95_low": 100 * float(row["ci95_low"]),
                   "ci95_high": 100 * float(row["ci95_high"])} for row in rows]
        x = np.arange(2)
        colors = ("#4E79A7", "#E15759")
        _errorbar(axis, x, scaled, colors[0], width=0.5)
        # Recolor the second bar while keeping identical error bar semantics.
        axis.patches[1].set_color(colors[1])
        axis.set_title(title)
        axis.set_xticks(x, [level.title() for level in levels])
        axis.set_ylim(0, 100)
        axis.grid(axis="y", alpha=0.22, zorder=0)
        axis.set_axisbelow(True)
        axis.set_ylabel("Deadline success (%)")
    axes[1, 2].axis("off")
    figure.suptitle("Information-Aware Agent deadline success across factor levels\nEach factor is marginalized over the other four; 95% seed-level t intervals", y=1.02)
    figure.tight_layout(rect=(0, 0, 1, 0.91), h_pad=2.0, w_pad=1.6)
    return _save_figure(figure, path_stub)


def _figure6(summaries, conditions, path_stub):
    row_conditions = []
    for channel in ("poor", "good"):
        for quality in ("accurate", "noisy"):
            for age in ("fresh", "outdated"):
                row_conditions.append((channel, quality, age))
    columns = [(cost, deadline) for cost in ("low", "high") for deadline in ("strict", "relaxed")]
    means = np.zeros((len(row_conditions), len(columns)))
    lows = np.zeros_like(means)
    highs = np.zeros_like(means)
    for y, (channel, quality, age) in enumerate(row_conditions):
        for x, (cost, deadline) in enumerate(columns):
            condition = next(row for row in conditions
                             if row["average_channel"] == channel
                             and row["observation_quality"] == quality
                             and row["observation_age"] == age
                             and row["query_cost"] == cost
                             and row["deadline"] == deadline)
            stat = next(row for row in summaries["figure6"] if row["condition_id"] == condition["condition_id"])
            means[y, x] = float(stat["mean"])
            lows[y, x] = float(stat["ci95_low"])
            highs[y, x] = float(stat["ci95_high"])
    figure, axis = plt.subplots(figsize=(10.3, 7.0))
    image = axis.imshow(means, aspect="auto", cmap="viridis")
    colorbar = figure.colorbar(image, ax=axis, pad=0.025)
    colorbar.set_label("Mean objective value (configured weighted cost; lower is better)")
    axis.set_xticks(np.arange(len(columns)), [f"{cost.title()}\n{deadline.title()}" for cost, deadline in columns])
    axis.set_yticks(np.arange(len(row_conditions)), [f"{c.title()} · {q.title()} · {a.title()}" for c, q, a in row_conditions])
    axis.set_xlabel("Query cost and deadline condition")
    axis.set_ylabel("Channel · observation quality · observation age")
    axis.set_title("Information-Aware Agent objective across all 32 factorial cells\nSimulated objective means; cell labels include 95% seed-level t intervals")
    midpoint = (float(means.min()) + float(means.max())) / 2
    for y in range(means.shape[0]):
        for x in range(means.shape[1]):
            label = f"{means[y, x]:.2f}\n[{lows[y, x]:.2f}, {highs[y, x]:.2f}]"
            color = "white" if means[y, x] < midpoint else "black"
            axis.text(x, y, label, ha="center", va="center", color=color, fontsize=8)
    axis.set_xticks(np.arange(-0.5, len(columns), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(row_conditions), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=1.1)
    axis.tick_params(which="minor", bottom=False, left=False)
    figure.tight_layout()
    return _save_figure(figure, path_stub)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _package_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_commit(project_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=project_root,
            check=True, capture_output=True, text=True, timeout=10,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def create_stage8_outputs(
    *,
    results_dir: Path,
    figures_dir: Path | None = None,
    summaries_dir: Path | None = None,
    project_root: Path | None = None,
) -> Stage8Outputs:
    """Audit Stage 7 raw data, generate six figures, and save plotted CSVs/metadata."""
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir) if figures_dir else results_dir / "figures"
    summaries_dir = Path(summaries_dir) if summaries_dir else results_dir / "visualization_summaries"
    project_root = Path(project_root) if project_root else results_dir.resolve().parents[1]
    metadata_path = results_dir / "experiment_configuration.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Stage 7 experiment configuration is missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    seeds, conditions, policies = validate_experiment_metadata(metadata)
    tasks_per_seed = int(metadata["tasks_per_seed"])
    seed_rows = read_csv(results_dir / "per_seed_summaries.csv")
    seed_lookup = validate_seed_summaries(
        seed_rows, seeds=seeds, conditions=conditions, policies=policies,
        tasks_per_seed=tasks_per_seed,
    )
    raw_count = audit_raw_against_seed_summaries(
        results_dir / "raw_per_task.csv", seed_lookup,
        seeds=seeds, conditions=conditions, policies=policies,
        tasks_per_seed=tasks_per_seed,
    )
    summaries = build_visualization_summaries(seed_rows, conditions=conditions, policies=policies)
    summary_files = _write_figure_csvs(summaries, summaries_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    functions = (_figure1, _figure2, _figure3, _figure4, _figure5)
    stubs = (
        figures_dir / "figure1_baseline_comparison",
        figures_dir / "figure2_all_policy_deadline_latency",
        figures_dir / "figure3_energy_communication",
        figures_dir / "figure4_query_frequency_observations",
        figures_dir / "figure5_agent_factor_performance",
    )
    figure_files: list[Path] = []
    for function, stub in zip(functions, stubs):
        figure_files.extend(function(summaries, stub))
    figure_files.extend(_figure6(summaries, conditions, figures_dir / "figure6_agent_objective_factorial"))

    generated_at = datetime.now(ZoneInfo("Asia/Seoul"))
    experiment_config_stat = metadata_path.stat()
    experiment_date = datetime.fromtimestamp(experiment_config_stat.st_mtime, ZoneInfo("Asia/Seoul")).date().isoformat()
    reproducibility = {
        "experiment_date": experiment_date,
        "visualization_generated_at": generated_at.isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "package_versions": {
            "numpy": _package_version("numpy"),
            "matplotlib": _package_version("matplotlib"),
            "pytest": _package_version("pytest"),
        },
        "git_commit_hash": _git_commit(project_root),
        "random_seeds": seeds,
        "tasks_per_seed": tasks_per_seed,
        "factorial_condition_count": len(conditions),
        "policies": policies,
        "source_files": {
            "raw_per_task_csv": {
                "path": str((results_dir / "raw_per_task.csv").resolve()),
                "bytes": (results_dir / "raw_per_task.csv").stat().st_size,
                "sha256": _sha256(results_dir / "raw_per_task.csv"),
            },
            "per_seed_summaries_csv": {
                "path": str((results_dir / "per_seed_summaries.csv").resolve()),
                "bytes": (results_dir / "per_seed_summaries.csv").stat().st_size,
            },
            "experiment_configuration_json": {
                "path": str(metadata_path.resolve()),
                "sha256": _sha256(metadata_path),
            },
        },
        "raw_rows_audited": raw_count,
        "raw_verifier_failures": 0,
        "data_validation": "all plotted per-seed metrics reconciled against raw task records; complete policy pairing required",
        "confidence_intervals": "two-sided Student-t 95% intervals across seed-level means",
        "figures": [str(path.resolve()) for path in figure_files],
        "numerical_summaries": [str(path.resolve()) for path in summary_files],
        "stage7_configuration": metadata,
    }
    manifest = results_dir / "visualization_reproducibility.json"
    manifest.write_text(json.dumps(reproducibility, indent=2, sort_keys=True), encoding="utf-8")
    return Stage8Outputs(tuple(figure_files), summary_files, manifest, raw_count)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/stage7"))
    parser.add_argument("--figures-dir", type=Path)
    parser.add_argument("--summaries-dir", type=Path)
    parser.add_argument("--project-root", type=Path)
    args = parser.parse_args()
    outputs = create_stage8_outputs(
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        summaries_dir=args.summaries_dir,
        project_root=args.project_root,
    )
    print(f"Audited raw rows: {outputs.audited_raw_rows}")
    print("Figures:")
    for path in outputs.figure_files:
        print(path)
    print("Numerical summaries:")
    for path in outputs.summary_files:
        print(path)
    print(f"Reproducibility manifest: {outputs.reproducibility_manifest}")


if __name__ == "__main__":
    main()

