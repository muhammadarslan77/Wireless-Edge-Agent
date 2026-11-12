from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from wireless_edge import load_config
from wireless_edge.belief import GaussianChannelBelief
from wireless_edge.channel import ChannelObservation, generate_channel_trace
from wireless_edge.environment import EpisodeEnvironment
from wireless_edge.metrics import TaskOutcome, aggregate_metrics
from wireless_edge.models import Task
from wireless_edge.policies.base import PolicyInput, PublicPolicyConfig
from wireless_edge.policies.information_aware import InformationAwarePolicy
from wireless_edge.query_tool import QueryTool
from wireless_edge.verification import verify_episode


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "configs" / "default.toml")


def make_input(config=CONFIG, *, mean=10.0, sigma=8.0, noise=2.0, rho=0.9,
               snr=10.0, age=0.0, task=None):
    task = task or Task(7, 1_000, 5_000_000_000, 8.0, 10_000, 0.0)
    obs = ChannelObservation(0.0, age, snr)
    public = PublicPolicyConfig.from_project_config(config, channel_mean_snr_db=mean)
    public = replace(
        public,
        channel_std_dev_db=sigma,
        observation_noise_std_dev_db=noise,
        temporal_correlation=rho,
    )
    return PolicyInput(task, obs, 0.0, public)


def deterministic_action_cost(config, task, snr_db, action, *, action_start_s=None,
                              query_energy_j=0.0, query_bytes=0):
    supplied = make_input(
        config, mean=snr_db, sigma=0.0, noise=0.0, rho=config.wireless.temporal_correlation,
        snr=snr_db, task=task,
    )
    policy = InformationAwarePolicy(config)
    belief = policy._belief(supplied.observation, supplied.public_config).predict(0.0)
    cost = policy._action_cost(
        supplied, belief, task.arrival_time_s if action_start_s is None else action_start_s,
        query_energy_j=query_energy_j, query_bytes=query_bytes, action=action,
    )
    return cost, supplied


def realized_objective(task, config, result):
    return aggregate_metrics(
        [TaskOutcome(task, result)], config.evaluation
    ).objective_value


def constant_channel(config, snr_db, seed=101):
    return generate_channel_trace(
        seed=seed,
        horizon_s=config.task.episode_timeout_s,
        mean_snr_db=snr_db,
        sigma_db=0.0,
        temporal_correlation=config.wireless.temporal_correlation,
        slot_duration_s=config.wireless.channel_slot_duration_s,
    )


def test_belief_stationary_initialization_measurement_update_and_stale_prediction():
    obs = ChannelObservation(1.0, 0.0, 12.0)
    belief = GaussianChannelBelief.from_observation(
        obs, channel_mean_snr_db=0.0, channel_std_dev_db=10.0,
        observation_noise_std_dev_db=5.0, temporal_correlation=0.9,
        slot_duration_s=0.01,
    )
    assert belief.mean_snr_db == pytest.approx(9.6)
    assert belief.variance_db2 == pytest.approx(20.0)
    updated = belief.update(0.0, measurement_timestamp_s=1.0, noise_variance_db2=4.0)
    assert updated.mean_snr_db < belief.mean_snr_db
    assert updated.variance_db2 < belief.variance_db2
    stale = updated.predict(1.02)
    expected_var = (0.9**4) * updated.variance_db2 + 100 * (1 - 0.9**4)
    assert stale.mean_snr_db == pytest.approx(0.9**2 * updated.mean_snr_db)
    assert stale.variance_db2 == pytest.approx(expected_var)
    assert stale.observation_age_s(1.02) == pytest.approx(0.02)
    chained = updated.predict(1.01).predict(1.02)
    assert chained.mean_snr_db == pytest.approx(stale.mean_snr_db)
    assert chained.variance_db2 == pytest.approx(stale.variance_db2)

    before_boundary = GaussianChannelBelief.from_observation(
        ChannelObservation(0.0099, 0.0, 10.0),
        channel_mean_snr_db=0.0, channel_std_dev_db=10.0,
        observation_noise_std_dev_db=0.0, temporal_correlation=0.5,
        slot_duration_s=0.01,
    )
    after_boundary = before_boundary.predict(0.0101)
    assert after_boundary.mean_snr_db == pytest.approx(5.0)


def test_query_transaction_accounts_latency_bytes_energy_and_real_measurement_time():
    cfg = replace(
        CONFIG,
        query=replace(CONFIG.query, request_size_bytes=100, response_size_bytes=200,
                      server_processing_delay_s=0.02, propagation_delay_s=0.01),
    )
    trace = generate_channel_trace(
        seed=90, horizon_s=cfg.task.episode_timeout_s, mean_snr_db=35.0,
        sigma_db=0.0, temporal_correlation=0.9,
        slot_duration_s=cfg.wireless.channel_slot_duration_s,
    )
    task = Task(7, 1_000, 1_000_000_000, 5.0, 100, 0.0)
    env = EpisodeEnvironment(episode_id="q-1", task=task, config=cfg,
                             channel_trace=trace, observation_seed=15)
    outcome = QueryTool(env.query_port).query()
    assert outcome.completed and outcome.observation is not None
    assert outcome.request_bytes == 100
    assert outcome.response_bytes == 200
    assert outcome.measurement_timestamp_s == pytest.approx(
        outcome.query_events[1].end_time_s + cfg.query.server_processing_delay_s
    )
    assert outcome.response_receipt_timestamp_s > outcome.measurement_timestamp_s
    assert outcome.observation.sample_age_s == pytest.approx(
        outcome.response_receipt_timestamp_s - outcome.measurement_timestamp_s
    )
    assert outcome.actual_query_latency_s == pytest.approx(
        outcome.response_receipt_timestamp_s - task.arrival_time_s
    )
    assert outcome.query_energy_j > 0
    result = env.execute("local")
    report = verify_episode(task=task, config=cfg, channel_trace=trace, result=result)
    assert report.verified, report.errors
    assert report.query_execution_time_s == pytest.approx(outcome.actual_query_latency_s)
    assert report.communication_overhead_bytes == 300
    assert result.elapsed_time_s == pytest.approx(outcome.actual_query_latency_s + 1.0)
    assert result.device_energy_j == pytest.approx(outcome.query_energy_j + 1.0)


def test_information_aware_policy_chooses_local_or_edge_and_explains_prediction():
    task = Task(7, 2_000_000, 8_000_000_000, 30.0, 10_000, 0.0)
    action_cfg = replace(CONFIG, evaluation=replace(
        CONFIG.evaluation, communication_normalization_bytes=1e9
    ))
    policy = InformationAwarePolicy(action_cfg)
    high = policy.decide(make_input(mean=40, sigma=0, noise=0, snr=40, task=task))
    low = policy.decide(make_input(mean=-15, sigma=0, noise=0, snr=-15, task=task))
    assert high.action == "edge"
    assert low.action == "local"
    assert high.expected_cost_without_query >= 0
    assert high.predicted_completion_time_s > 0
    assert isinstance(high.predicted_deadline_feasible, bool)
    assert high.initial_observation.observed_snr_db == 40
    assert high.uncertainty_std_dev_db == pytest.approx(0.0)


def test_query_is_sometimes_justified_and_more_query_cost_reduces_its_value():
    task = Task(8, 2_000_000, 20_000_000_000, 12.0, 10_000, 0.0)
    good_query_cfg = replace(
        CONFIG,
        task=replace(CONFIG.task, episode_timeout_s=25.0),
        query=replace(CONFIG.query, request_size_bytes=32, response_size_bytes=32,
                      server_processing_delay_s=0.0, propagation_delay_s=0.0001),
        observation=replace(CONFIG.observation, initial_observation_age_s=0.5,
                            observation_noise_std_dev_db=4.0),
        evaluation=replace(CONFIG.evaluation, deadline_penalty=1_000.0,
                           communication_normalization_bytes=1e9),
    )
    supplied = make_input(good_query_cfg, mean=10, sigma=15, noise=4, rho=0.9,
                          snr=10, age=0.5, task=task)
    policy = InformationAwarePolicy(good_query_cfg)
    no_port = policy.decide(supplied)
    assert no_port.query_reason in {
        "query_interface_unavailable", "query_cost_not_justified"
    }
    # With a port, the decision performs the real transaction when VOI is positive.
    trace = generate_channel_trace(
        seed=10, horizon_s=good_query_cfg.task.episode_timeout_s,
        mean_snr_db=10, sigma_db=15, temporal_correlation=0.9,
        slot_duration_s=good_query_cfg.wireless.channel_slot_duration_s,
        prehistory_s=0.5,
    )
    env = EpisodeEnvironment(episode_id="voi", task=task, config=good_query_cfg,
                             channel_trace=trace, observation_seed=2)
    actual_input = PolicyInput(task, env.observe_channel(), 0.0, supplied.public_config)
    same_context_without_port = policy.decide(actual_input)
    decision = policy.decide(actual_input, QueryTool(env.query_port))
    assert decision.expected_cost_without_query >= 0
    assert decision.expected_cost_with_query >= 0
    assert decision.query_decision is (decision.query_result is not None)
    assert decision.query_decision, (
        decision.expected_cost_without_query, decision.expected_cost_with_query
    )
    assert decision.action in {"local", "edge"}
    assert decision.query_reason in {
        "expected_query_value_exceeds_cost", "query_cost_not_justified"
    }
    execution = env.execute(decision.action)
    verified = verify_episode(task=task, config=good_query_cfg,
                              channel_trace=trace, result=execution)
    assert verified.verified, verified.errors
    assert execution.action == decision.action
    assert any(event.event_type == "query_measurement" for event in execution.events)

    expensive_cfg = replace(
        good_query_cfg,
        query=replace(good_query_cfg.query, request_size_bytes=50_000,
                      response_size_bytes=50_000, server_processing_delay_s=0.5,
                      propagation_delay_s=0.1),
    )
    expensive_policy = InformationAwarePolicy(expensive_cfg)
    expensive_input = PolicyInput(task, actual_input.observation, 0.0,
                                  replace(actual_input.public_config, channel_mean_snr_db=10))
    expensive = expensive_policy.decide(expensive_input)
    small_query_gap = (
        same_context_without_port.expected_cost_without_query
        - same_context_without_port.expected_cost_with_query
    )
    expensive_query_gap = (
        expensive.expected_cost_without_query - expensive.expected_cost_with_query
    )
    assert expensive_query_gap <= small_query_gap


def test_agent_avoids_a_query_when_the_current_observation_is_already_certain():
    cfg = replace(
        CONFIG,
        wireless=replace(CONFIG.wireless, channel_std_dev_db=0.0),
        observation=replace(CONFIG.observation, observation_noise_std_dev_db=0.0),
        query=replace(CONFIG.query, request_size_bytes=10_000,
                      response_size_bytes=10_000, server_processing_delay_s=0.2),
    )
    task = Task(10, 1_000, 1_000_000_000, 5.0, 100, 0.0)
    supplied = make_input(cfg, mean=30, sigma=0, noise=0, rho=0.9,
                          snr=30, task=task)
    decision = InformationAwarePolicy(cfg).decide(supplied)
    assert not decision.query_decision
    assert decision.query_result is None
    assert decision.query_reason == "query_cost_not_justified"


def test_incomplete_query_is_logged_and_verifiable_as_a_hard_timeout():
    cfg = replace(
        CONFIG,
        task=replace(CONFIG.task, episode_timeout_s=0.01),
        query=replace(CONFIG.query, request_size_bytes=100_000,
                      response_size_bytes=512),
    )
    task = Task(11, 1_000, 1_000_000, 1.0, 100, 0.0)
    trace = generate_channel_trace(
        seed=11, horizon_s=cfg.task.episode_timeout_s, mean_snr_db=-100.0,
        sigma_db=0.0, temporal_correlation=0.9,
        slot_duration_s=cfg.wireless.channel_slot_duration_s,
    )
    env = EpisodeEnvironment(episode_id="query-timeout", task=task, config=cfg,
                             channel_trace=trace, observation_seed=3)
    query = QueryTool(env.query_port).query()
    assert not query.completed
    assert query.observation is None
    assert query.request_bytes < cfg.query.request_size_bytes
    result = env.execute("local")
    report = verify_episode(task=task, config=cfg, channel_trace=trace, result=result)
    assert report.verified, report.errors
    assert report.hard_timeout and report.dropped
    assert report.query_execution_time_s == pytest.approx(cfg.task.episode_timeout_s)


def test_agent_receives_no_latent_trace_or_private_random_generator():
    task = Task(9, 1_000, 1_000_000, 2.0, 100, 0.0)
    trace = generate_channel_trace(
        seed=4, horizon_s=CONFIG.task.episode_timeout_s, mean_snr_db=20,
        sigma_db=2, temporal_correlation=0.9,
        slot_duration_s=CONFIG.wireless.channel_slot_duration_s,
    )
    env = EpisodeEnvironment(episode_id="hidden", task=task, config=CONFIG,
                             channel_trace=trace, observation_seed=5)
    supplied = PolicyInput(task, env.observe_channel(), 0.0,
                           PublicPolicyConfig.from_project_config(CONFIG, channel_mean_snr_db=20))
    port = env.query_port
    tool = QueryTool(port)
    assert not hasattr(supplied, "channel_trace")
    assert not hasattr(supplied, "true_snr_db")
    assert not hasattr(supplied, "environment")
    assert not hasattr(tool, "channel_trace")
    assert not hasattr(port, "channel_trace")
    assert not hasattr(supplied.observation, "hidden_state")


def test_local_computation_is_capped_at_hard_timeout_and_matches_metrics():
    cfg = replace(CONFIG, task=replace(CONFIG.task, episode_timeout_s=0.5))
    task = Task(20, 100, 2_000_000_000, 5.0, 100, 0.0)
    predicted, _ = deterministic_action_cost(cfg, task, 20.0, "local")
    env = EpisodeEnvironment(
        episode_id="local-timeout-cost", task=task, config=cfg,
        channel_trace=constant_channel(cfg, 20.0), observation_seed=2,
    )
    result = env.execute("local")
    verified = verify_episode(task=task, config=cfg, channel_trace=env._channel_trace, result=result)

    assert verified.verified, verified.errors
    assert result.completion_status == "timeout"
    assert not result.completed and not result.deadline_met
    assert result.elapsed_time_s == pytest.approx(0.5)
    assert result.device_energy_j == pytest.approx(0.5)
    assert predicted == pytest.approx(realized_objective(task, cfg, result))


def test_edge_uplink_timeout_counts_only_delivered_bytes_and_bounded_cost():
    cfg = replace(CONFIG, task=replace(CONFIG.task, episode_timeout_s=0.1))
    task = Task(21, 1_000, 1_000_000_000, 5.0, 100, 0.0)
    trace = constant_channel(cfg, -20.0)
    predicted, _ = deterministic_action_cost(cfg, task, -20.0, "edge")
    env = EpisodeEnvironment(
        episode_id="edge-uplink-timeout-cost", task=task, config=cfg,
        channel_trace=trace, observation_seed=3,
    )
    result = env.execute("edge")
    verified = verify_episode(task=task, config=cfg, channel_trace=trace, result=result)

    assert verified.verified, verified.errors
    assert not result.completed and result.completion_status == "timeout"
    uplink = next(event for event in result.events if event.event_type == "input_transmission")
    assert uplink.completion_status == "timeout_partial"
    assert 0 < uplink.delivered_bytes < task.input_size_bytes
    assert not any(event.event_type == "edge_processing" for event in result.events)
    assert predicted == pytest.approx(realized_objective(task, cfg, result))


def test_edge_timeout_during_computation_stops_later_stages_and_matches_cost():
    cfg = replace(CONFIG, task=replace(CONFIG.task, episode_timeout_s=0.1))
    task = Task(22, 1_000, 2_000_000_000, 5.0, 100, 0.0)
    trace = constant_channel(cfg, 30.0)
    predicted, _ = deterministic_action_cost(cfg, task, 30.0, "edge")
    env = EpisodeEnvironment(
        episode_id="edge-compute-timeout-cost", task=task, config=cfg,
        channel_trace=trace, observation_seed=4,
    )
    result = env.execute("edge")
    verified = verify_episode(task=task, config=cfg, channel_trace=trace, result=result)

    assert verified.verified, verified.errors
    assert not result.completed and result.elapsed_time_s == pytest.approx(0.1)
    event_types = [event.event_type for event in result.events]
    assert event_types == ["input_transmission", "uplink_propagation", "edge_processing"]
    processing = result.events[-1]
    assert processing.completion_status == "timeout"
    assert processing.end_time_s == pytest.approx(0.1)
    assert verified.communication_overhead_bytes == task.input_size_bytes
    assert predicted == pytest.approx(realized_objective(task, cfg, result))


def test_edge_downlink_timeout_counts_partial_result_bytes_only():
    cfg = replace(CONFIG, task=replace(CONFIG.task, episode_timeout_s=0.1))
    task = Task(23, 100, 1_000_000, 5.0, 100_000, 0.0)
    trace = constant_channel(cfg, 30.0)
    predicted, _ = deterministic_action_cost(cfg, task, 30.0, "edge")
    env = EpisodeEnvironment(
        episode_id="edge-downlink-timeout-cost", task=task, config=cfg,
        channel_trace=trace, observation_seed=5,
    )
    result = env.execute("edge")
    verified = verify_episode(task=task, config=cfg, channel_trace=trace, result=result)

    assert verified.verified, verified.errors
    assert not result.completed
    assert [event.event_type for event in result.events] == [
        "input_transmission", "uplink_propagation", "edge_processing", "result_transmission"
    ]
    input_event, output_event = result.events[0], result.events[-1]
    assert input_event.delivered_bytes == task.input_size_bytes
    assert output_event.completion_status == "timeout_partial"
    assert 0 < output_event.delivered_bytes < task.output_size_bytes
    assert verified.communication_overhead_bytes == (
        input_event.delivered_bytes + output_event.delivered_bytes
    )
    assert predicted == pytest.approx(realized_objective(task, cfg, result))


def test_completed_late_before_timeout_keeps_full_latency_and_miss_penalty():
    cfg = replace(CONFIG, task=replace(CONFIG.task, episode_timeout_s=5.0))
    task = Task(24, 100, 2_000_000_000, 1.0, 100, 0.0)
    predicted, _ = deterministic_action_cost(cfg, task, 20.0, "local")
    env = EpisodeEnvironment(
        episode_id="local-late-cost", task=task, config=cfg,
        channel_trace=constant_channel(cfg, 20.0), observation_seed=6,
    )
    result = env.execute("local")
    verified = verify_episode(
        task=task, config=cfg, channel_trace=env._channel_trace, result=result
    )

    assert verified.verified, verified.errors
    assert result.completed and not result.deadline_met
    assert result.completion_status == "completed_late"
    assert result.elapsed_time_s == pytest.approx(2.0)
    assert result.device_energy_j == pytest.approx(2.0)
    assert predicted == pytest.approx(realized_objective(task, cfg, result))


def test_non_timeout_action_cost_preserves_full_plan_and_combines_query_cost_once():
    task = Task(25, 1_000, 1_000_000_000, 10.0, 100, 0.0)
    action_start_s = 0.25
    query_energy_j = 0.3
    query_bytes = 300
    predicted, supplied = deterministic_action_cost(
        CONFIG, task, 35.0, "edge", action_start_s=action_start_s,
        query_energy_j=query_energy_j, query_bytes=query_bytes,
    )
    policy = InformationAwarePolicy(CONFIG)
    duration_s, energy_j, communication_bytes, _ = policy._execution_duration(
        task, "edge", 35.0, supplied.public_config
    )
    assert action_start_s + duration_s < CONFIG.task.episode_timeout_s
    expected = (
        CONFIG.evaluation.latency_weight * (action_start_s + duration_s - task.arrival_time_s)
        + CONFIG.evaluation.energy_weight * (energy_j + query_energy_j)
        / CONFIG.evaluation.energy_normalization_j
        + CONFIG.evaluation.communication_weight * (communication_bytes + query_bytes)
        / CONFIG.evaluation.communication_normalization_bytes
    )
    assert predicted == pytest.approx(expected)
