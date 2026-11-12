from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import pytest

from wireless_edge import load_config
from wireless_edge.experiments.runner import (
    ExperimentSettings,
    POLICY_NAMES,
    run_stage7,
)
from wireless_edge.experiments.scenarios import (
    FACTOR_LEVELS,
    FactorialCondition,
    QueryCostLevel,
    apply_condition_config,
    factorial_conditions,
    iter_scenario_families,
)
from wireless_edge.experiments.statistics import (
    describe,
    factorial_effects,
    paired_difference,
    summarize_seed_metrics,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "configs" / "default.toml")
COSTS = {
    "low": QueryCostLevel(256, 512, 0.01),
    "high": QueryCostLevel(1024, 2048, 0.04),
}


def test_factorial_config_contains_exactly_all_32_unique_cells():
    conditions = factorial_conditions()
    assert len(conditions) == 32
    assert len({condition.condition_id for condition in conditions}) == 32
    for name, levels in FACTOR_LEVELS.items():
        assert {getattr(condition, name) for condition in conditions} == set(levels)
    assert {condition.average_channel for condition in conditions} == {"poor", "good"}


def test_factorial_rejects_unknown_levels_and_duplicate_levels():
    with pytest.raises(ValueError, match="invalid average_channel"):
        factorial_conditions(average_channels=("poor", "excellent"))
    with pytest.raises(ValueError, match="unique"):
        factorial_conditions(deadlines=("strict", "strict"))
    high_condition = next(condition for condition in factorial_conditions() if condition.query_cost == "high")
    with pytest.raises(ValueError, match="missing query cost"):
        apply_condition_config(CONFIG, high_condition, {"low": COSTS["low"]})


def test_reused_family_pairs_tasks_channel_and_seed_derivations():
    kwargs = dict(config=CONFIG, seeds=(6,), tasks_per_seed=2, channel_pre_history_s=0.5)
    families_a = tuple(iter_scenario_families(**kwargs))
    families_b = tuple(iter_scenario_families(**kwargs))
    assert families_a == families_b
    assert len(families_a) == 4  # two task draws x two channel means
    family = families_a[0]
    condition_strict = next(c for c in factorial_conditions() if c.average_channel == family.average_channel and c.deadline == "strict")
    condition_relaxed = replace(condition_strict, deadline="relaxed")
    strict_scenario = family.scenario(condition_strict, CONFIG)
    relaxed_scenario = family.scenario(condition_relaxed, CONFIG)
    assert strict_scenario.channel_trace is relaxed_scenario.channel_trace
    assert strict_scenario.task_rng_seed == relaxed_scenario.task_rng_seed
    assert strict_scenario.channel_rng_seed == relaxed_scenario.channel_rng_seed
    assert strict_scenario.observation_rng_seed == relaxed_scenario.observation_rng_seed
    assert strict_scenario.task.input_size_bytes == relaxed_scenario.task.input_size_bytes
    assert strict_scenario.task.required_cpu_cycles == relaxed_scenario.task.required_cpu_cycles
    assert strict_scenario.task.deadline_s < relaxed_scenario.task.deadline_s


def test_factor_application_keeps_network_propagation_fixed_and_changes_query_cost():
    low = FactorialCondition("poor", "accurate", "fresh", "low", "strict")
    high = replace(low, query_cost="high")
    low_config = apply_condition_config(CONFIG, low, COSTS)
    high_config = apply_condition_config(CONFIG, high, COSTS)
    assert low_config.query.request_size_bytes == 256
    assert high_config.query.request_size_bytes == 1024
    assert low_config.query.server_processing_delay_s == 0.01
    assert high_config.query.server_processing_delay_s == 0.04
    assert low_config.query.propagation_delay_s == high_config.query.propagation_delay_s
    assert low_config.query.max_queries_per_task == high_config.query.max_queries_per_task == 1


def test_descriptive_and_paired_seed_statistics():
    summary = describe([1.0, 2.0, 3.0])
    assert summary.n == 3
    assert summary.mean == pytest.approx(2.0)
    assert summary.standard_deviation == pytest.approx(1.0)
    assert summary.ci95_low == pytest.approx(2 - 4.303 / (3**0.5), abs=0.002)
    assert summary.ci95_high == pytest.approx(2 + 4.303 / (3**0.5), abs=0.002)
    one = describe([5.0])
    assert one.mean == 5.0 and one.ci95_low is None and one.ci95_high is None

    paired = paired_difference({1: 1.0, 2: 2.0, 3: 3.0}, {1: 2.0, 2: 4.0, 3: 6.0})
    assert paired.mean_difference == pytest.approx(2.0)
    assert paired.standard_deviation == pytest.approx(1.0)
    assert paired.cohens_dz == pytest.approx(2.0)
    with pytest.raises(ValueError, match="same non-empty seed set"):
        paired_difference({1: 1}, {2: 2})


def test_seed_summary_aggregation_uses_seeds_as_the_statistical_unit():
    rows = [
        {"seed": seed, "policy": "always_local", "condition_id": "cell-1",
         "deadline_success_rate": success}
        for seed, success in ((1, 0.4), (2, 0.6), (3, 0.8))
    ]
    aggregate = summarize_seed_metrics(
        rows,
        condition_fields=("condition_id",),
        metrics=("deadline_success_rate",),
    )
    assert len(aggregate) == 1
    assert aggregate[0]["n_seeds"] == 3
    assert aggregate[0]["mean"] == pytest.approx(0.6)
    assert aggregate[0]["standard_deviation"] == pytest.approx(0.2)


def test_factor_effects_use_within_seed_high_minus_low_contrasts():
    conditions = factorial_conditions()
    seed_rows = []
    for seed in (1, 2, 3):
        for condition in conditions:
            value = float(condition.query_cost == "high") + seed * 0.1
            seed_rows.append({
                "seed": seed,
                "policy": "information_aware_agent",
                **condition.as_dict(),
                "completion_rate": value,
            })
    effects = factorial_effects(
        seed_rows,
        factor_levels=FACTOR_LEVELS,
        condition_fields=tuple(FACTOR_LEVELS),
        metrics=("completion_rate",),
    )
    query_contrast = next(
        row for row in effects
        if row["factor"] == "query_cost" and row["contrast"] == "paired_level_difference"
    )
    assert query_contrast["mean"] == pytest.approx(1.0)
    assert query_contrast["cohens_dz"] is None  # no variation in paired contrasts


def test_small_full_factorial_run_is_paired_reproducible_and_writes_all_outputs(tmp_path: Path):
    settings = ExperimentSettings(
        seeds=(3,),
        tasks_per_seed=1,
        conditions=factorial_conditions(),
        policies=POLICY_NAMES,
        query_cost_levels=COSTS,
        channel_pre_history_s=0.5,
    )
    outputs = run_stage7(
        project_root=tmp_path,
        base_config=CONFIG,
        settings=settings,
        output_dir=Path("stage7-run"),
    )
    repeated = run_stage7(
        project_root=tmp_path,
        base_config=CONFIG,
        settings=settings,
        output_dir=Path("stage7-repeat"),
    )
    assert outputs.scenario_count == 32
    assert outputs.policy_run_count == 32 * len(POLICY_NAMES)
    for path in (
        outputs.raw_per_task,
        outputs.per_seed_summaries,
        outputs.aggregated_results,
        outputs.paired_policy_differences,
        outputs.factor_effects,
        outputs.seed_manifest,
        outputs.experiment_configuration,
    ):
        assert path.is_file()

    with outputs.raw_per_task.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert outputs.raw_per_task.read_bytes() == repeated.raw_per_task.read_bytes()
    assert len(rows) == 160
    by_scenario = {}
    for row in rows:
        by_scenario.setdefault(row["scenario_id"], []).append(row)
        assert row["verifier_passed"] == "True"
    assert len(by_scenario) == 32
    for paired_rows in by_scenario.values():
        assert {row["policy"] for row in paired_rows} == set(POLICY_NAMES)
        assert len({row["task_id"] for row in paired_rows}) == 1
        assert len({row["input_size_bytes"] for row in paired_rows}) == 1
        assert len({row["required_cpu_cycles"] for row in paired_rows}) == 1
        assert len({row["channel_rng_seed"] for row in paired_rows}) == 1
        assert len({row["observation_rng_seed"] for row in paired_rows}) == 1
        assert len({row["observation_snr_db"] for row in paired_rows}) == 1

    with outputs.per_seed_summaries.open(newline="", encoding="utf-8") as stream:
        summaries = list(csv.DictReader(stream))
    assert len(summaries) == 32 * len(POLICY_NAMES)
    assert all(int(row["task_count"]) == 1 for row in summaries)

