from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from wireless_edge import load_config
from wireless_edge.channel import ChannelObservation
from wireless_edge.environment import EpisodeEnvironment
from wireless_edge.experiments.baseline import build_scenarios, run_baselines
from wireless_edge.metrics import TaskOutcome, aggregate_metrics
from wireless_edge.models import Task
from wireless_edge.policies.base import PolicyInput, PublicPolicyConfig
from wireless_edge.policies.baselines import (
    AlwaysEdgePolicy,
    AlwaysLocalPolicy,
    EstimatedCompletionTimePolicy,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "configs" / "default.toml")


def context(
    *,
    task: Task | None = None,
    observation: ChannelObservation | None = None,
    public: PublicPolicyConfig | None = None,
) -> PolicyInput:
    task = task or Task(1, 1_000, 1_000_000_000, 2.0, 100, 0.0)
    observation = observation or ChannelObservation(0.0, 0.0, 30.0)
    public = public or PublicPolicyConfig(
        user_cpu_frequency_hz=1e9,
        edge_cpu_frequency_hz=10e9,
        bandwidth_hz=1e6,
        phy_efficiency=0.8,
        channel_mean_snr_db=30.0,
        channel_std_dev_db=0.0,
        temporal_correlation=0.9,
        channel_slot_duration_s=0.01,
        observation_noise_std_dev_db=0.0,
        propagation_delay_s=0.005,
    )
    return PolicyInput(task, observation, observation.observed_at_s, public)


def test_always_policies_return_correct_deterministic_actions() -> None:
    supplied = context()
    local = AlwaysLocalPolicy()
    edge = AlwaysEdgePolicy()
    assert local.decide(supplied).action == "local"
    assert edge.decide(supplied).action == "edge"
    assert local.decide(supplied) == local.decide(supplied)
    assert edge.decide(supplied) == edge.decide(supplied)


def test_etc_estimates_current_snr_from_age_and_selects_lower_completion_time() -> None:
    task = Task(1, 1_000, 1_000_000_000, 2.0, 100, 0.0)
    supplied = context(task=task)
    policy = EstimatedCompletionTimePolicy()
    decision = policy.decide(supplied)
    rate = 0.8 * 1_000_000 * np.log2(1 + 10 ** 3)
    expected_edge = 8_000 / rate + 0.1 + 800 / rate + 0.01
    assert decision.action == "edge"
    assert decision.estimated_current_snr_db == pytest.approx(30.0)
    assert decision.estimated_local_completion_time_s == pytest.approx(1.0)
    assert decision.estimated_edge_completion_time_s == pytest.approx(expected_edge)
    assert policy.decide(supplied) == decision


def test_etc_age_mean_reverts_noisy_observation() -> None:
    public = replace(
        context().public_config,
        channel_mean_snr_db=0.0,
        channel_std_dev_db=8.0,
        observation_noise_std_dev_db=2.0,
        temporal_correlation=0.9,
    )
    supplied = context(
        observation=ChannelObservation(observed_at_s=1.0, sample_age_s=0.02, observed_snr_db=20.0),
        public=public,
    )
    estimated = EstimatedCompletionTimePolicy.estimate_current_snr_db(supplied)
    expected = 0.9**2 * (8**2 / (8**2 + 2**2)) * 20.0
    assert estimated == pytest.approx(expected)


def test_common_policy_interface_never_receives_environment_or_trace() -> None:
    supplied = context()
    assert not hasattr(supplied, "channel_trace")
    assert not hasattr(supplied, "environment")
    assert not hasattr(supplied, "future_channel")
    assert not hasattr(supplied.observation, "actual_snr_db")
    assert not hasattr(supplied.observation, "channel_trace")


def test_scenario_builder_reuses_tasks_traces_and_observation_seeds_fairly() -> None:
    scenarios = build_scenarios(
        config=CONFIG,
        seeds=(8,),
        tasks_per_seed=2,
        channel_means_snr_db=(-5.0, 15.0),
        deadline_modes=("strict", "relaxed"),
        observation_age_s=0.02,
        observation_noise_std_dev_db=1.0,
        channel_pre_history_s=0.05,
    )
    assert len(scenarios) == 8
    poor_strict = next(s for s in scenarios if s.task_index == 0 and s.channel_condition == "poor" and s.deadline_mode == "strict")
    poor_relaxed = next(s for s in scenarios if s.task_index == 0 and s.channel_condition == "poor" and s.deadline_mode == "relaxed")
    good_strict = next(s for s in scenarios if s.task_index == 0 and s.channel_condition == "good" and s.deadline_mode == "strict")
    assert poor_strict.channel_trace is poor_relaxed.channel_trace
    assert poor_strict.observation_seed == poor_relaxed.observation_seed
    assert poor_strict.task.input_size_bytes == poor_relaxed.task.input_size_bytes
    assert poor_strict.task.required_cpu_cycles == poor_relaxed.task.required_cpu_cycles
    assert poor_strict.channel_trace is not good_strict.channel_trace
    runs = run_baselines((poor_strict,), config=replace(
        CONFIG, observation=replace(CONFIG.observation, initial_observation_age_s=0.02,
                                    observation_noise_std_dev_db=1.0)
    ))
    assert len(runs) == 3
    assert all(run.scenario.channel_trace is poor_strict.channel_trace for run in runs)
    assert all(
        run.result.events[0].episode_id.startswith(poor_strict.scenario_id + "_")
        for run in runs
    )
    assert all(run.verification.verified for run in runs)


def test_metrics_calculate_rates_latency_communication_energy_and_objective() -> None:
    task = Task(1, 1_000, 1e9, 2.0, 100, 0.0)
    trace = build_scenarios(
        config=CONFIG, seeds=(1,), tasks_per_seed=1, channel_means_snr_db=(30.0,),
        deadline_modes=("relaxed",), observation_age_s=0.0,
        observation_noise_std_dev_db=0.0, channel_pre_history_s=0.0,
    )[0].channel_trace
    local_task = replace(task, deadline_s=1.0)
    local_result = EpisodeEnvironment(
        episode_id="m1", task=local_task, config=CONFIG,
        channel_trace=trace, observation_seed=1,
    ).execute("local")
    late_task = replace(task, task_id=2, deadline_s=0.5)
    late_result = EpisodeEnvironment(
        episode_id="m2", task=late_task, config=CONFIG,
        channel_trace=trace, observation_seed=1,
    ).execute("local")
    timeout_config = replace(CONFIG, task=replace(CONFIG.task, episode_timeout_s=0.01))
    timeout_trace = build_scenarios(
        config=timeout_config, seeds=(1,), tasks_per_seed=1, channel_means_snr_db=(-100.0,),
        deadline_modes=("relaxed",), observation_age_s=0.0,
        observation_noise_std_dev_db=0.0, channel_pre_history_s=0.0,
    )[0].channel_trace
    dropped_task = Task(3, 100_000, 1e9, 3.0, 100, 0.0)
    dropped_result = EpisodeEnvironment(
        episode_id="m3", task=dropped_task, config=timeout_config,
        channel_trace=timeout_trace, observation_seed=1,
    ).execute("edge")
    summary = aggregate_metrics(
        (
            TaskOutcome(local_task, local_result),
            TaskOutcome(late_task, late_result),
            TaskOutcome(dropped_task, dropped_result),
        ),
        CONFIG.evaluation,
    )
    assert summary.task_count == 3
    assert summary.completed_count == 2 and summary.dropped_count == 1
    assert summary.completion_rate == pytest.approx(2 / 3)
    assert summary.deadline_success_rate == pytest.approx(1 / 3)
    assert summary.deadline_miss_rate == pytest.approx(2 / 3)
    assert summary.mean_latency_s == pytest.approx((1.0 + 1.0 + 0.01) / 3)
    assert summary.median_latency_s == pytest.approx(1.0)
    assert summary.p95_latency_s == pytest.approx(1.0)
    assert summary.local_execution_frequency == pytest.approx(2 / 3)
    assert summary.edge_execution_frequency == pytest.approx(1 / 3)
    assert summary.communication_bits_per_task >= 0
    assert summary.device_energy_j_per_task > 0
    expected_objective = (
        CONFIG.evaluation.deadline_penalty * summary.deadline_miss_rate
        + CONFIG.evaluation.latency_weight * summary.mean_latency_s
        + CONFIG.evaluation.energy_weight * summary.device_energy_j_per_task
        / CONFIG.evaluation.energy_normalization_j
        + CONFIG.evaluation.communication_weight
        * (summary.communication_bits_per_task / 8)
        / CONFIG.evaluation.communication_normalization_bytes
    )
    assert summary.objective_value == pytest.approx(expected_objective)


def test_metrics_reject_empty_aggregate() -> None:
    with pytest.raises(ValueError, match="at least one"):
        aggregate_metrics((), CONFIG.evaluation)


def test_scenario_generation_is_reproducible() -> None:
    parameters = dict(
        config=CONFIG,
        seeds=(5, 7),
        tasks_per_seed=3,
        channel_means_snr_db=(-5.0, 15.0),
        deadline_modes=("strict", "relaxed"),
        observation_age_s=0.02,
        observation_noise_std_dev_db=1.0,
        channel_pre_history_s=0.05,
    )
    assert build_scenarios(**parameters) == build_scenarios(**parameters)
