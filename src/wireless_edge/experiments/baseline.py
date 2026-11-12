"""Reproducible shared-scenario evaluation of the three Stage 5 baselines."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import csv
import json
from pathlib import Path
import tomllib
from typing import Iterable

import numpy as np

from .. import load_config
from ..channel import ChannelTrace, generate_channel_trace
from ..config import ProjectConfig
from ..environment import EpisodeEnvironment, EpisodeResult
from ..metrics import MetricsSummary, TaskOutcome, aggregate_metrics
from ..models import Task
from ..policies.base import ExecutionDecision, ExecutionPolicy, PolicyInput, PublicPolicyConfig
from ..policies.baselines import AlwaysEdgePolicy, AlwaysLocalPolicy, EstimatedCompletionTimePolicy
from ..task_generation import generate_episode_task
from ..verification import VerificationReport, verify_episode


@dataclass(frozen=True, slots=True)
class Scenario:
    scenario_id: str
    seed: int
    task_index: int
    channel_condition: str
    deadline_mode: str
    mean_snr_db: float
    task: Task
    channel_trace: ChannelTrace
    observation_seed: int


@dataclass(frozen=True, slots=True)
class BaselineRun:
    scenario: Scenario
    policy_name: str
    decision: ExecutionDecision
    result: EpisodeResult
    verification: VerificationReport


def _seed_sequence(seed: int, task_index: int, channel_index: int, purpose: int) -> np.random.SeedSequence:
    return np.random.SeedSequence([int(seed), int(task_index), int(channel_index), int(purpose)])


def _seed_int(sequence: np.random.SeedSequence) -> int:
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def build_scenarios(
    *,
    config: ProjectConfig,
    seeds: Iterable[int],
    tasks_per_seed: int,
    channel_means_snr_db: tuple[float, ...],
    deadline_modes: tuple[str, ...],
    observation_age_s: float,
    observation_noise_std_dev_db: float,
    channel_pre_history_s: float,
) -> tuple[Scenario, ...]:
    """Build common task/trace scenarios once, before running any policy."""
    if tasks_per_seed <= 0:
        raise ValueError("tasks_per_seed must be positive.")
    if not channel_means_snr_db:
        raise ValueError("at least one channel mean SNR is required.")
    if not deadline_modes or any(mode not in ("strict", "relaxed") for mode in deadline_modes):
        raise ValueError("deadline_modes may contain only strict and relaxed.")
    if observation_age_s < 0 or observation_noise_std_dev_db < 0 or channel_pre_history_s < 0:
        raise ValueError("observation and prehistory settings must be non-negative.")

    config = replace(
        config,
        observation=replace(
            config.observation,
            initial_observation_age_s=observation_age_s,
            observation_noise_std_dev_db=observation_noise_std_dev_db,
        ),
    )
    scenarios: list[Scenario] = []
    for seed in seeds:
        for task_index in range(tasks_per_seed):
            task_rng = np.random.default_rng(_seed_sequence(seed, task_index, 0, 11))
            strict_task = generate_episode_task(
                task_id=seed * 100_000 + task_index,
                rng=task_rng,
                config=config,
                deadline_mode="strict",
            )
            channel_cache: dict[int, tuple[str, float, ChannelTrace, int]] = {}
            for channel_index, mean_snr_db in enumerate(channel_means_snr_db):
                condition = "poor" if channel_index == 0 else "good" if channel_index == 1 else f"condition_{channel_index + 1}"
                trace_seed = _seed_int(_seed_sequence(seed, task_index, channel_index, 23))
                trace = generate_channel_trace(
                    seed=trace_seed,
                    horizon_s=config.task.episode_timeout_s,
                    mean_snr_db=mean_snr_db,
                    sigma_db=config.wireless.channel_std_dev_db,
                    temporal_correlation=config.wireless.temporal_correlation,
                    slot_duration_s=config.wireless.channel_slot_duration_s,
                    prehistory_s=channel_pre_history_s,
                )
                observation_seed = _seed_int(_seed_sequence(seed, task_index, channel_index, 37))
                channel_cache[channel_index] = (condition, mean_snr_db, trace, observation_seed)
            for channel_index, (condition, mean_snr_db, trace, observation_seed) in channel_cache.items():
                for mode in deadline_modes:
                    if mode == "strict":
                        scenario_task = strict_task
                    else:
                        deadline_s = (
                            config.task.deadline_multiplier
                            * strict_task.required_cpu_cycles
                            / config.computing.user_cpu_frequency_hz
                        )
                        scenario_task = replace(strict_task, deadline_s=deadline_s)
                    scenario_id = f"s{seed:04d}_t{task_index:03d}_{condition}_{mode}"
                    scenarios.append(
                        Scenario(
                            scenario_id=scenario_id,
                            seed=int(seed),
                            task_index=task_index,
                            channel_condition=condition,
                            deadline_mode=mode,
                            mean_snr_db=mean_snr_db,
                            task=scenario_task,
                            channel_trace=trace,
                            observation_seed=observation_seed,
                        )
                    )
    return tuple(scenarios)


def _shared_policy_input(scenario: Scenario, config: ProjectConfig) -> PolicyInput:
    rng = np.random.default_rng(scenario.observation_seed)
    observation = scenario.channel_trace.observe(
        observed_at_s=scenario.task.arrival_time_s,
        age_s=config.observation.initial_observation_age_s,
        noise_std_dev_db=config.observation.observation_noise_std_dev_db,
        rng=rng,
    )
    public = PublicPolicyConfig.from_project_config(
        config, channel_mean_snr_db=scenario.mean_snr_db
    )
    return PolicyInput(
        task_info=scenario.task,
        observation=observation,
        observation_timestamp_s=observation.observed_at_s,
        public_config=public,
    )


def run_baselines(
    scenarios: Iterable[Scenario], *, config: ProjectConfig
) -> tuple[BaselineRun, ...]:
    """Run all baselines on each exact same task, trace, and observation."""
    policies: tuple[ExecutionPolicy, ...] = (
        AlwaysLocalPolicy(),
        AlwaysEdgePolicy(),
        EstimatedCompletionTimePolicy(),
    )
    runs: list[BaselineRun] = []
    for scenario in scenarios:
        policy_input = _shared_policy_input(scenario, config)
        for policy in policies:
            decision = policy.decide(policy_input)
            episode_id = f"{scenario.scenario_id}_{policy.name}"
            environment = EpisodeEnvironment(
                episode_id=episode_id,
                task=scenario.task,
                config=config,
                channel_trace=scenario.channel_trace,
                observation_seed=scenario.observation_seed,
            )
            result = environment.execute(decision.action)
            verification = verify_episode(
                task=scenario.task,
                config=config,
                channel_trace=scenario.channel_trace,
                result=result,
            )
            if not verification.verified:
                detail = "; ".join(verification.errors)
                raise RuntimeError(f"independent verification failed for {episode_id}: {detail}")
            runs.append(BaselineRun(scenario, policy.name, decision, result, verification))
    return tuple(runs)


def _summary_rows(runs: tuple[BaselineRun, ...], config: ProjectConfig) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str], list[TaskOutcome]] = {}
    for run in runs:
        key = (run.policy_name, run.scenario.channel_condition, run.scenario.deadline_mode)
        groups.setdefault(key, []).append(TaskOutcome(run.scenario.task, run.result))
    rows: list[dict[str, object]] = []
    for (policy, condition, deadline_mode), outcomes in sorted(groups.items()):
        metrics: MetricsSummary = aggregate_metrics(outcomes, config.evaluation)
        row = {
            "policy": policy,
            "channel_condition": condition,
            "deadline_mode": deadline_mode,
            "seed_count": len({run.scenario.seed for run in runs if run.policy_name == policy and run.scenario.channel_condition == condition and run.scenario.deadline_mode == deadline_mode}),
            **asdict(metrics),
        }
        rows.append(row)
    return rows


def _raw_row(run: BaselineRun) -> dict[str, object]:
    scenario, result, decision, verification = run.scenario, run.result, run.decision, run.verification
    return {
        "scenario_id": scenario.scenario_id,
        "seed": scenario.seed,
        "task_index": scenario.task_index,
        "channel_condition": scenario.channel_condition,
        "channel_mean_snr_db": scenario.mean_snr_db,
        "deadline_mode": scenario.deadline_mode,
        "policy": run.policy_name,
        "task_id": scenario.task.task_id,
        "input_size_bytes": scenario.task.input_size_bytes,
        "required_cpu_cycles": scenario.task.required_cpu_cycles,
        "deadline_s": scenario.task.deadline_s,
        "output_size_bytes": scenario.task.output_size_bytes,
        "action": decision.action,
        "estimated_snr_db": decision.estimated_current_snr_db,
        "estimated_local_completion_time_s": decision.estimated_local_completion_time_s,
        "estimated_edge_completion_time_s": decision.estimated_edge_completion_time_s,
        "completed": result.completed,
        "deadline_met": result.deadline_met,
        "completion_status": result.completion_status,
        "completion_time_s": result.completion_time_s,
        "elapsed_time_s": result.elapsed_time_s,
        "device_energy_j": result.device_energy_j,
        "communication_bits": verification.communication_overhead_bytes * 8,
        "communication_bytes": verification.communication_overhead_bytes,
        "attempted_communication_bytes": verification.attempted_communication_bytes,
        "verifier_passed": verification.verified,
        "events_json": json.dumps([asdict(event) for event in result.events], separators=(",", ":")),
    }


def write_raw_csv(path: Path, runs: tuple[BaselineRun, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [_raw_row(run) for run in runs]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_comparison_figure(path: Path, rows: list[dict[str, object]]) -> None:
    import os

    mpl_config_dir = path.parent / ".mplconfig"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    metrics = (
        ("deadline_success_rate", "Deadline success rate", "Rate", (0.0, 1.0)),
        ("mean_latency_s", "Mean latency", "Seconds", None),
        ("device_energy_j_per_task", "Device energy per task", "Joules", None),
        ("communication_bits_per_task", "Communication per task", "Bits", None),
    )
    conditions = [(channel, deadline) for channel in ("poor", "good") for deadline in ("strict", "relaxed")]
    policies = ("always_local", "always_edge", "estimated_completion_time")
    colors = ("#2878B5", "#F28E2B", "#59A14F")
    figure, axes = plt.subplots(2, 2, figsize=(13, 8))
    figure.subplots_adjust(top=0.86, bottom=0.10, hspace=0.34, wspace=0.24)
    for axis, (field, title, ylabel, limits) in zip(axes.flat, metrics):
        x = np.arange(len(conditions), dtype=float)
        width = 0.23
        for policy_index, policy in enumerate(policies):
            vals = []
            for channel, deadline in conditions:
                row = next(
                    r for r in rows
                    if r["policy"] == policy
                    and r["channel_condition"] == channel
                    and r["deadline_mode"] == deadline
                )
                vals.append(float(row[field]))
            axis.bar(x + (policy_index - 1) * width, vals, width, label=policy, color=colors[policy_index])
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.set_xticks(x, [f"{c}\n{d}" for c, d in conditions])
        axis.grid(axis="y", alpha=0.25)
        if limits:
            axis.set_ylim(*limits)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=3, frameon=False)
    figure.suptitle("Preliminary baseline comparison", fontsize=15, y=1.035)
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)


def run_from_files(project_root: Path, experiment_config_path: Path) -> tuple[Path, Path, Path, int]:
    project_config = load_config(project_root / "configs" / "default.toml")
    with experiment_config_path.open("rb") as stream:
        experiment = tomllib.load(stream)["experiment"]
    configured = replace(
        project_config,
        wireless=replace(
            project_config.wireless,
            channel_std_dev_db=float(experiment.get("channel_std_dev_db", project_config.wireless.channel_std_dev_db)),
        ),
        observation=replace(
            project_config.observation,
            initial_observation_age_s=float(experiment["observation_age_s"]),
            observation_noise_std_dev_db=float(experiment["observation_noise_std_dev_db"]),
        ),
    )
    scenarios = build_scenarios(
        config=configured,
        seeds=experiment["seeds"],
        tasks_per_seed=int(experiment["tasks_per_seed"]),
        channel_means_snr_db=tuple(float(x) for x in experiment["channel_mean_snr_db"]),
        deadline_modes=tuple(experiment["deadline_modes"]),
        observation_age_s=float(experiment["observation_age_s"]),
        observation_noise_std_dev_db=float(experiment["observation_noise_std_dev_db"]),
        channel_pre_history_s=float(experiment["channel_pre_history_s"]),
    )
    runs = run_baselines(scenarios, config=configured)
    summaries = _summary_rows(runs, configured)
    def resolve(path_text: str) -> Path:
        output = Path(path_text)
        return output if output.is_absolute() else project_root / output

    raw_path = resolve(experiment["raw_output"])
    summary_path = resolve(experiment["summary_output"])
    figure_path = resolve(experiment["figure_output"])
    write_raw_csv(raw_path, runs)
    write_summary_csv(summary_path, summaries)
    write_comparison_figure(figure_path, summaries)
    return raw_path, summary_path, figure_path, len(scenarios)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_experiment.toml"))
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[3]
    experiment_path = args.config if args.config.is_absolute() else project_root / args.config
    raw, summary, figure, scenario_count = run_from_files(project_root, experiment_path)
    print(f"Scenarios: {scenario_count}")
    print(f"Policy runs: {scenario_count * 3}")
    print(f"Raw results: {raw}")
    print(f"Summary metrics: {summary}")
    print(f"Comparison figure: {figure}")


if __name__ == "__main__":
    main()
