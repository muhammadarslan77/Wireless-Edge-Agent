"""Seed-level descriptive statistics and paired comparisons for experiments."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
from typing import Iterable, Mapping, Sequence


METRIC_FIELDS = (
    "completion_rate",
    "deadline_success_rate",
    "deadline_miss_rate",
    "mean_latency_s",
    "median_latency_s",
    "p95_latency_s",
    "communication_bits_per_task",
    "query_frequency",
    "query_latency_s_per_task",
    "query_bytes_attempted_per_task",
    "query_bytes_delivered_per_task",
    "device_energy_j_per_task",
    "local_execution_frequency",
    "edge_execution_frequency",
    "objective_value",
)
AGGREGATE_METRIC_FIELDS = (*METRIC_FIELDS, "mean_query_latency_s_when_queried")


@dataclass(frozen=True, slots=True)
class DescriptiveStatistics:
    n: int
    mean: float | None
    standard_deviation: float | None
    ci95_low: float | None
    ci95_high: float | None


@dataclass(frozen=True, slots=True)
class PairedDifference:
    n: int
    mean_difference: float
    standard_deviation: float
    ci95_low: float
    ci95_high: float
    cohens_dz: float | None


_T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
    7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
    13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
    19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
    25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def _t_critical_975(degrees_freedom: int) -> float:
    if degrees_freedom <= 0:
        raise ValueError("degrees of freedom must be positive.")
    if degrees_freedom in _T975:
        return _T975[degrees_freedom]
    # Cornish-Fisher expansion around the standard normal for df > 30.
    z = NormalDist().inv_cdf(0.975)
    v = float(degrees_freedom)
    return (
        z + (z**3 + z) / (4.0 * v)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96.0 * v**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384.0 * v**3)
    )


def describe(values: Iterable[float | None]) -> DescriptiveStatistics:
    """Calculate mean, sample SD and a two-sided Student-t 95% CI.

    ``None`` values represent structurally undefined metrics (for example,
    query latency conditional on a query when no query occurred); the returned
    ``n`` makes that denominator explicit. No inference is made for n < 2.
    """
    data = [float(value) for value in values if value is not None]
    if not data:
        return DescriptiveStatistics(0, None, None, None, None)
    mean = sum(data) / len(data)
    if len(data) < 2:
        return DescriptiveStatistics(len(data), mean, None, None, None)
    variance = sum((value - mean) ** 2 for value in data) / (len(data) - 1)
    standard_deviation = variance**0.5
    half_width = _t_critical_975(len(data) - 1) * standard_deviation / (len(data) ** 0.5)
    return DescriptiveStatistics(
        len(data), mean, standard_deviation, mean - half_width, mean + half_width
    )


def paired_difference(
    values_a: Mapping[int, float], values_b: Mapping[int, float]
) -> PairedDifference:
    """Summarize paired ``B - A`` differences by seed, including Cohen's dz."""
    seeds_a, seeds_b = set(values_a), set(values_b)
    if not seeds_a or seeds_a != seeds_b:
        raise ValueError("paired comparisons require the same non-empty seed set for both policies.")
    differences = [float(values_b[seed]) - float(values_a[seed]) for seed in sorted(seeds_a)]
    desc = describe(differences)
    assert desc.mean is not None
    if len(differences) < 2:
        return PairedDifference(len(differences), desc.mean, 0.0, desc.mean, desc.mean, None)
    sd = desc.standard_deviation
    assert sd is not None and desc.ci95_low is not None and desc.ci95_high is not None
    effect = desc.mean / sd if sd > 0 else None
    return PairedDifference(len(differences), desc.mean, sd, desc.ci95_low, desc.ci95_high, effect)


def summarize_seed_metrics(
    seed_rows: Sequence[Mapping[str, object]],
    *,
    condition_fields: Sequence[str],
    policy_field: str = "policy",
    seed_field: str = "seed",
    metrics: Sequence[str] = METRIC_FIELDS,
) -> list[dict[str, object]]:
    """Aggregate seed-level summaries across seeds for each condition and policy."""
    groups: dict[tuple[object, ...], list[Mapping[str, object]]] = {}
    for row in seed_rows:
        key = tuple(row[field] for field in (*condition_fields, policy_field))
        groups.setdefault(key, []).append(row)
    results: list[dict[str, object]] = []
    for key, rows in sorted(groups.items(), key=lambda pair: tuple(map(str, pair[0]))):
        condition_values = dict(zip((*condition_fields, policy_field), key))
        for metric in metrics:
            stat = describe(row.get(metric) for row in rows)
            results.append({
                **condition_values,
                "metric": metric,
                "n_seeds": stat.n,
                "mean": stat.mean,
                "standard_deviation": stat.standard_deviation,
                "ci95_low": stat.ci95_low,
                "ci95_high": stat.ci95_high,
            })
    return results


def paired_policy_comparisons(
    seed_rows: Sequence[Mapping[str, object]],
    *,
    reference_policy: str,
    condition_fields: Sequence[str],
    policies: Sequence[str],
    metrics: Sequence[str] = METRIC_FIELDS,
) -> list[dict[str, object]]:
    """Compare each policy with a reference using within-seed paired differences.

    Difference direction is ``comparison policy - reference policy``. The
    function reports CIs and Cohen's dz, and intentionally does not emit p-values.
    """
    if reference_policy not in policies:
        raise ValueError("reference_policy must be included in policies.")
    by_key: dict[tuple[object, ...], dict[str, dict[int, Mapping[str, object]]]] = {}
    for row in seed_rows:
        cond_key = tuple(row[field] for field in condition_fields)
        policy = str(row["policy"])
        seed = int(row["seed"])
        policy_seeds = by_key.setdefault(cond_key, {}).setdefault(policy, {})
        if seed in policy_seeds:
            raise ValueError(f"duplicate seed summary for {cond_key}, {policy}, seed {seed}.")
        policy_seeds[seed] = row

    output: list[dict[str, object]] = []
    for cond_key, policy_data in by_key.items():
        if set(policy_data) != set(policies):
            raise ValueError(f"missing policies in paired condition {cond_key}.")
        reference_rows = policy_data[reference_policy]
        for policy in policies:
            if policy == reference_policy:
                continue
            other_rows = policy_data[policy]
            if set(other_rows) != set(reference_rows):
                raise ValueError(f"seed sets do not pair in condition {cond_key} for {policy}.")
            for metric in metrics:
                diff = paired_difference(
                    {seed: float(row[metric]) for seed, row in reference_rows.items()},
                    {seed: float(row[metric]) for seed, row in other_rows.items()},
                )
                output.append({
                    **dict(zip(condition_fields, cond_key)),
                    "reference_policy": reference_policy,
                    "comparison_policy": policy,
                    "metric": metric,
                    "difference_direction": "comparison_minus_reference",
                    "n_seeds": diff.n,
                    "mean_difference": diff.mean_difference,
                    "standard_deviation": diff.standard_deviation,
                    "ci95_low": diff.ci95_low,
                    "ci95_high": diff.ci95_high,
                    "cohens_dz": diff.cohens_dz,
                })
    return output


def factorial_effects(
    seed_rows: Sequence[Mapping[str, object]],
    *,
    factor_levels: Mapping[str, Sequence[str]],
    condition_fields: Sequence[str],
    metrics: Sequence[str] = METRIC_FIELDS,
) -> list[dict[str, object]]:
    """Estimate paired high-minus-low main effects across other factorial cells."""
    output: list[dict[str, object]] = []
    policies = sorted({str(row["policy"]) for row in seed_rows})
    seeds = sorted({int(row["seed"]) for row in seed_rows})
    for factor, levels in factor_levels.items():
        if len(levels) != 2:
            raise ValueError(f"factor {factor} must have exactly two levels for a paired effect.")
        for policy in policies:
            by_level_metric_seed: dict[str, dict[str, dict[int, float]]] = {
                level: {metric: {} for metric in metrics} for level in levels
            }
            for seed in seeds:
                for level in levels:
                    matching = [
                        row for row in seed_rows
                        if row["policy"] == policy and int(row["seed"]) == seed
                        and row[factor] == level
                    ]
                    if not matching:
                        raise ValueError(f"missing factor cell: {factor}={level}, {policy}, seed={seed}.")
                    for metric in metrics:
                        value = sum(float(row[metric]) for row in matching) / len(matching)
                        by_level_metric_seed[level][metric][seed] = value
            for level in levels:
                for metric in metrics:
                    vals = [by_level_metric_seed[level][metric][seed] for seed in seeds]
                    stat = describe(vals)
                    output.append({
                        "factor": factor,
                        "level": level,
                        "policy": policy,
                        "metric": metric,
                        "n_seeds": stat.n,
                        "mean": stat.mean,
                        "standard_deviation": stat.standard_deviation,
                        "ci95_low": stat.ci95_low,
                        "ci95_high": stat.ci95_high,
                        "contrast": "marginal_mean",
                        "cohens_dz": None,
                    })
            for metric in metrics:
                a_values = by_level_metric_seed[levels[0]][metric]
                b_values = by_level_metric_seed[levels[1]][metric]
                diff = paired_difference(a_values, b_values)
                output.append({
                    "factor": factor,
                    "level": f"{levels[1]} minus {levels[0]}",
                    "policy": policy,
                    "metric": metric,
                    "n_seeds": diff.n,
                    "mean": diff.mean_difference,
                    "standard_deviation": diff.standard_deviation,
                    "ci95_low": diff.ci95_low,
                    "ci95_high": diff.ci95_high,
                    "contrast": "paired_level_difference",
                    "cohens_dz": diff.cohens_dz,
                })
    return output

