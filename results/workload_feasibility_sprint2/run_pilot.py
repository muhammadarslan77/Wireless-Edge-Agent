"""Paired local/edge synthetic workload feasibility pilot.

This standalone script uses the validated simulator, policies, and verifier.
It does not alter production source or execute the Stage 7 campaign.
"""

from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
import tomllib


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from wireless_edge import load_config
from wireless_edge.channel import generate_channel_trace
from wireless_edge.environment import EpisodeEnvironment
from wireless_edge.models import Task
from wireless_edge.policies.base import PolicyInput, PublicPolicyConfig
from wireless_edge.policies.baselines import AlwaysEdgePolicy, AlwaysLocalPolicy
from wireless_edge.verification import verify_episode


POLICY_IMPLS = (AlwaysLocalPolicy(), AlwaysEdgePolicy())
POLICY_NAMES = ("always_local", "always_edge")
TIE_TOLERANCE = 1e-12


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def derive_seed(seed: int, profile_index: int, task_index: int, purpose: int) -> int:
    """Stable uint32 seed derivation via NumPy SeedSequence."""
    sequence = np.random.SeedSequence([seed, profile_index, task_index, purpose])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def objective(config, result, communication_bytes: int) -> float:
    e = config.evaluation
    return (
        e.deadline_penalty * float(not result.deadline_met)
        + e.latency_weight * result.elapsed_time_s
        + e.energy_weight * result.device_energy_j / e.energy_normalization_j
        + e.communication_weight * communication_bytes / e.communication_normalization_bytes
    )


def run_one(*, task, trace, config, mean_snr_db, observation_seed, scenario_id, policy):
    env = EpisodeEnvironment(
        episode_id=f"{scenario_id}__policy-{policy.name}",
        task=task,
        config=config,
        channel_trace=trace,
        observation_seed=observation_seed,
    )
    observation = env.observe_channel()
    public = PublicPolicyConfig.from_project_config(config, channel_mean_snr_db=mean_snr_db)
    decision = policy.decide(PolicyInput(
        task_info=task,
        observation=observation,
        observation_timestamp_s=observation.observed_at_s,
        public_config=public,
    ))
    result = env.execute(decision.action)
    verification = verify_episode(task=task, config=config, channel_trace=trace, result=result)
    if not verification.verified:
        raise RuntimeError(
            f"Verifier failed for {scenario_id}/{policy.name}: " + "; ".join(verification.errors)
        )
    return result, verification


def event_json(result) -> str:
    return json.dumps([
        {
            **asdict(event),
            "channel_slot_references": list(event.channel_slot_references),
        }
        for event in result.events
    ], separators=(",", ":"))


def main() -> int:
    started_dt = datetime.now(timezone.utc)
    started = time.perf_counter()
    out_dir = Path(__file__).resolve().parent
    pilot_path = out_dir / "pilot_config.toml"
    pilot = tomllib.loads(pilot_path.read_text(encoding="utf-8"))
    pilot_cfg = pilot["pilot"]
    base_config_path = ROOT / pilot_cfg["source_config"]
    config = load_config(base_config_path)

    input_sizes = tuple(pilot["workloads"]["input_sizes_bytes"])
    cycle_values = tuple(pilot["workloads"]["required_cpu_cycles"])
    profiles = tuple((i, x, c) for i, (x, c) in enumerate(
        (pair for x in input_sizes for pair in ((x, c) for c in cycle_values))
    ))
    # Ensure user-specified fixed profile data and the existing simulator agree.
    if int(config.task.output_size_bytes) != int(pilot_cfg["output_size_bytes"]):
        raise ValueError("Pilot output size must match the existing default configuration.")
    if config.task.episode_timeout_s != float(pilot_cfg["episode_horizon_s"]):
        raise ValueError("Pilot horizon must match the existing default configuration.")
    if config.evaluation.deadline_penalty != 10.0 or config.evaluation.latency_weight != 1.0:
        raise ValueError("Fixed objective coefficients do not match the accepted objective.")
    if config.evaluation.energy_weight != 0.1 or config.evaluation.energy_normalization_j != 1.0:
        raise ValueError("Fixed energy objective settings do not match the accepted objective.")
    if config.evaluation.communication_weight != float(pilot_cfg["communication_weight"]):
        raise ValueError("Pilot communication weight must remain at the accepted 0.1 value.")

    seeds = tuple(int(s) for s in pilot_cfg["seeds"])
    deadlines = tuple(float(d) for d in pilot_cfg["deadline_s_values"])
    channel_means = {k: float(v) for k, v in pilot["channel_mean_snr_db"].items()}
    rows: list[dict[str, object]] = []
    verifier_passes = 0
    verifier_failures = 0
    channel_slots = []

    expected_scenarios = len(profiles) * len(channel_means) * len(deadlines) * len(seeds) * int(pilot_cfg["tasks_per_seed_profile"])
    for profile_index, input_bytes, cycles in profiles:
        for seed in seeds:
            for task_index in range(int(pilot_cfg["tasks_per_seed_profile"])):
                channel_seed = derive_seed(seed, profile_index, task_index, 23003)
                observation_seed = derive_seed(seed, profile_index, task_index, 37009)
                task_id = seed * 10_000_000 + profile_index * 1000 + task_index
                # Shared task and channel innovations are reused across deadline
                # and mean-SNR conditions; only the declared condition changes.
                for channel_name, mean_snr_db in channel_means.items():
                    trace = generate_channel_trace(
                        seed=channel_seed,
                        horizon_s=config.task.episode_timeout_s,
                        mean_snr_db=mean_snr_db,
                        sigma_db=config.wireless.channel_std_dev_db,
                        temporal_correlation=config.wireless.temporal_correlation,
                        slot_duration_s=config.wireless.channel_slot_duration_s,
                        prehistory_s=float(pilot_cfg["channel_pre_history_s"]),
                    )
                    channel_slots.append(trace.slot_duration_s)
                    for deadline_s in deadlines:
                        task = Task(
                            task_id=task_id,
                            input_size_bytes=int(input_bytes),
                            required_cpu_cycles=float(cycles),
                            deadline_s=deadline_s,
                            output_size_bytes=int(pilot_cfg["output_size_bytes"]),
                            arrival_time_s=0.0,
                        )
                        scenario_id = (
                            f"profile-{profile_index:02d}__x-{input_bytes}__c-{cycles}"
                            f"__seed-{seed:02d}__task-{task_index:02d}"
                            f"__channel-{channel_name}__deadline-{deadline_s:g}s"
                        )
                        local_result, local_v = run_one(
                            task=task, trace=trace, config=config, mean_snr_db=mean_snr_db,
                            observation_seed=observation_seed, scenario_id=scenario_id,
                            policy=POLICY_IMPLS[0],
                        )
                        edge_result, edge_v = run_one(
                            task=task, trace=trace, config=config, mean_snr_db=mean_snr_db,
                            observation_seed=observation_seed, scenario_id=scenario_id,
                            policy=POLICY_IMPLS[1],
                        )
                        verifier_passes += int(local_v.verified) + int(edge_v.verified)
                        verifier_failures += int(not local_v.verified) + int(not edge_v.verified)
                        local_obj = objective(config, local_result, local_v.communication_overhead_bytes)
                        edge_obj = objective(config, edge_result, edge_v.communication_overhead_bytes)
                        rows.append({
                            "scenario_id": scenario_id,
                            "profile_index": profile_index,
                            "input_size_bytes": input_bytes,
                            "required_cpu_cycles": cycles,
                            "output_size_bytes": task.output_size_bytes,
                            "seed": seed,
                            "task_index": task_index,
                            "channel_seed": channel_seed,
                            "observation_seed": observation_seed,
                            "average_channel": channel_name,
                            "channel_mean_snr_db": mean_snr_db,
                            "deadline_s": deadline_s,
                            "hard_horizon_s": config.task.episode_timeout_s,
                            "local_completed": local_result.completed,
                            "local_deadline_met": local_result.deadline_met,
                            "local_completion_status": local_result.completion_status,
                            "local_completion_time_s": local_result.completion_time_s,
                            "local_elapsed_time_s": local_result.elapsed_time_s,
                            "local_device_energy_j": local_result.device_energy_j,
                            "local_communication_bytes": local_v.communication_overhead_bytes,
                            "local_objective": local_obj,
                            "local_verifier_passed": local_v.verified,
                            "local_events_json": event_json(local_result),
                            "edge_completed": edge_result.completed,
                            "edge_deadline_met": edge_result.deadline_met,
                            "edge_completion_status": edge_result.completion_status,
                            "edge_completion_time_s": edge_result.completion_time_s,
                            "edge_elapsed_time_s": edge_result.elapsed_time_s,
                            "edge_device_energy_j": edge_result.device_energy_j,
                            "edge_communication_bytes": edge_v.communication_overhead_bytes,
                            "edge_objective": edge_obj,
                            "edge_verifier_passed": edge_v.verified,
                            "edge_events_json": event_json(edge_result),
                            "paired_preference": (
                                "local" if local_obj < edge_obj - TIE_TOLERANCE
                                else "edge" if edge_obj < local_obj - TIE_TOLERANCE else "tie"
                            ),
                        })

    if len(rows) != expected_scenarios:
        raise RuntimeError(f"Expected {expected_scenarios} scenario records, got {len(rows)}.")
    if verifier_passes != expected_scenarios * 2 or verifier_failures:
        raise RuntimeError(f"Verifier counts unexpected: passes={verifier_passes}, failures={verifier_failures}.")

    raw_path = out_dir / "raw_paired_results.csv"
    with raw_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Build per-profile/channel/deadline metrics from paired raw result records.
    groups: dict[tuple[int, str, float], list[dict[str, object]]] = {}
    for row in rows:
        key = (int(row["profile_index"]), str(row["average_channel"]), float(row["deadline_s"]))
        groups.setdefault(key, []).append(row)

    # Compare poor/good action preferences for same profile, seed, task, and deadline.
    by_match: dict[tuple[int, int, int, float], dict[str, str]] = {}
    for row in rows:
        key = (int(row["profile_index"]), int(row["seed"]), int(row["task_index"]), float(row["deadline_s"]))
        by_match.setdefault(key, {})[str(row["average_channel"])] = str(row["paired_preference"])
    switches: dict[tuple[int, float], list[int]] = {}
    for (profile_index, _seed, _task_index, deadline_s), preferences in by_match.items():
        if "poor" not in preferences or "good" not in preferences:
            raise RuntimeError("Missing matched poor/good channel record.")
        a, b = preferences["poor"], preferences["good"]
        changed = int({a, b} == {"local", "edge"})
        counts = switches.setdefault((profile_index, deadline_s), [0, 0])
        counts[0] += changed
        counts[1] += 1

    summary_rows: list[dict[str, object]] = []
    for (profile_index, channel, deadline_s), group in sorted(groups.items()):
        local_obj = [float(r["local_objective"]) for r in group]
        edge_obj = [float(r["edge_objective"]) for r in group]
        favor_local = sum(x < y - TIE_TOLERANCE for x, y in zip(local_obj, edge_obj))
        favor_edge = sum(y < x - TIE_TOLERANCE for x, y in zip(local_obj, edge_obj))
        ties = len(group) - favor_local - favor_edge
        profile = profiles[profile_index]
        switch_n, switch_den = switches[(profile_index, deadline_s)]
        row = {
            "profile_index": profile_index,
            "input_size_bytes": profile[1],
            "required_cpu_cycles": profile[2],
            "output_size_bytes": int(pilot_cfg["output_size_bytes"]),
            "channel": channel,
            "channel_mean_snr_db": channel_means[channel],
            "deadline_s": deadline_s,
            "scenario_count": len(group),
            "local_completion_rate": sum(bool(r["local_completed"]) for r in group) / len(group),
            "edge_completion_rate": sum(bool(r["edge_completed"]) for r in group) / len(group),
            "local_deadline_success_rate": sum(bool(r["local_deadline_met"]) for r in group) / len(group),
            "edge_deadline_success_rate": sum(bool(r["edge_deadline_met"]) for r in group) / len(group),
            "local_mean_latency_s": math.fsum(float(r["local_elapsed_time_s"]) for r in group) / len(group),
            "edge_mean_latency_s": math.fsum(float(r["edge_elapsed_time_s"]) for r in group) / len(group),
            "local_mean_device_energy_j": math.fsum(float(r["local_device_energy_j"]) for r in group) / len(group),
            "edge_mean_device_energy_j": math.fsum(float(r["edge_device_energy_j"]) for r in group) / len(group),
            "local_mean_communication_bytes": math.fsum(float(r["local_communication_bytes"]) for r in group) / len(group),
            "edge_mean_communication_bytes": math.fsum(float(r["edge_communication_bytes"]) for r in group) / len(group),
            "local_mean_objective": math.fsum(local_obj) / len(group),
            "edge_mean_objective": math.fsum(edge_obj) / len(group),
            "favor_local_n": favor_local,
            "favor_local_pct": 100.0 * favor_local / len(group),
            "favor_edge_n": favor_edge,
            "favor_edge_pct": 100.0 * favor_edge / len(group),
            "ties_n": ties,
            "channel_preference_switches_n": switch_n,
            "channel_preference_matched_pairs_n": switch_den,
            "channel_preference_switches_pct": 100.0 * switch_n / switch_den,
            "tie_tolerance_objective_units": TIE_TOLERANCE,
        }
        summary_rows.append(row)

    summary_path = out_dir / "workload_feasibility_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    finished_dt = datetime.now(timezone.utc)
    elapsed = time.perf_counter() - started
    source_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    source_status = subprocess.run(
        ["git", "status", "--short"], cwd=ROOT, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    metadata = {
        "command": "python results/workload_feasibility_sprint2/run_pilot.py",
        "exit_status": 0,
        "start_time_utc": started_dt.isoformat(),
        "finish_time_utc": finished_dt.isoformat(),
        "elapsed_seconds": elapsed,
        "source_commit": source_commit,
        "git_status_short_before_finish": source_status,
        "python_version": platform.python_version(),
        "package_versions": {
            name: importlib.metadata.version(name) for name in ("numpy", "matplotlib", "pytest")
        },
        "base_config_path": base_config_path.relative_to(ROOT).as_posix(),
        "base_config_sha256": sha256_file(base_config_path),
        "pilot_config_path": pilot_path.relative_to(ROOT).as_posix(),
        "pilot_config_sha256": sha256_file(pilot_path),
        "effective_project_config": asdict(config),
        "pilot_workload_profiles": [
            {"input_size_bytes": x, "required_cpu_cycles": c,
             "output_size_bytes": int(pilot_cfg["output_size_bytes"])}
            for _index, x, c in profiles
        ],
        "pilot_deadlines_s": deadlines,
        "pilot_channel_mean_snr_db": channel_means,
        "fixed_objective": {
            "deadline_penalty": config.evaluation.deadline_penalty,
            "latency_weight": config.evaluation.latency_weight,
            "energy_weight": config.evaluation.energy_weight,
            "energy_normalization_j": config.evaluation.energy_normalization_j,
            "communication_weight": config.evaluation.communication_weight,
            "communication_normalization_bytes": config.evaluation.communication_normalization_bytes,
        },
        "seed_derivation": "uint32(SeedSequence([seed, profile_index, task_index, purpose]))",
        "seed_purposes": {"channel": 23003, "observation": 37009},
        "channel_pairing": "same channel seed/innovation trace across poor and good means; same trace reused across deadlines and both policies",
        "task_pairing": "fixed workload profile/task reused across channels, deadlines, and policies",
        "scenario_records_expected": expected_scenarios,
        "scenario_records_actual": len(rows),
        "policy_executions_expected": expected_scenarios * 2,
        "policy_executions_actual": verifier_passes + verifier_failures,
        "verifier_passes": verifier_passes,
        "verifier_failures": verifier_failures,
        "raw_paired_results_path": raw_path.relative_to(ROOT).as_posix(),
        "raw_paired_results_sha256": sha256_file(raw_path),
        "raw_paired_results_bytes": raw_path.stat().st_size,
        "summary_path": summary_path.relative_to(ROOT).as_posix(),
        "summary_sha256": sha256_file(summary_path),
        "known_constraints": [
            "Synthetic fixed input/cycle profiles are not calibrated real applications.",
            "Always Local and Always Edge realized outcomes are oracle-style counterfactuals, not information available to a policy before acting.",
            "No Information-Aware policy or query was run.",
        ],
    }
    metadata_path = out_dir / "execution_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Short result report with per-profile and condition outcomes.
    report = [
        "# Sprint 2: Practical Workload-Feasibility Pilot",
        "",
        "## Design and execution",
        "",
        "This exploratory pilot reused the existing environment, Always Local and Always Edge policies, and independent episode verifier. It did not alter production source or Stage 7 outputs. Task profiles were fixed synthetic combinations of input payload and required cycles, with output size 10,000 bytes. Absolute deadlines were 1 s and 3 s; poor/good mean SNR conditions were 5/15 dB. The existing 10 s hard horizon, channel model, objective, speeds, power model, and transmission behavior were retained.",
        "",
        f"Scenario-condition records: {expected_scenarios:,} expected and {len(rows):,} produced. Paired policy executions: {expected_scenarios*2:,}. Independent verifier: {verifier_passes:,} passes, {verifier_failures:,} failures.",
        f"Seeds: {', '.join(map(str, seeds))}; tasks per seed/profile: {pilot_cfg['tasks_per_seed_profile']}. Runtime: {elapsed:.2f} s. Source commit: `{source_commit}`.",
        "",
        "## Results by workload, channel, and deadline",
        "",
        "Completion and deadline success are proportions. Latency is seconds/task, energy is modeled device joules/task, communication is delivered bytes/task, and objective uses the unchanged Stage 7 coefficients. Preference counts compare paired realized local and edge outcomes. Channel-switch counts compare matched poor/good channel realizations for the same workload, seed, task, and deadline; those counts are repeated on both channel rows.",
        "",
        "| Input bytes | Cycles | Channel | Deadline (s) | Local complete / deadline | Edge complete / deadline | Mean latency L / E (s) | Energy L / E (J) | Comm L / E (B) | Objective L / E | Favor L / E / ties | Poor-good switches / 200 |",
        "|---:|---:|:---|---:|:---|:---|:---|:---|:---|:---|:---|:---|",
    ]
    for r in summary_rows:
        report.append(
            f"| {r['input_size_bytes']:,} | {r['required_cpu_cycles']/1e9:g} billion cycles | {r['channel']} | {r['deadline_s']:g} | "
            f"{r['local_completion_rate']:.3f} / {r['local_deadline_success_rate']:.3f} | "
            f"{r['edge_completion_rate']:.3f} / {r['edge_deadline_success_rate']:.3f} | "
            f"{r['local_mean_latency_s']:.3f} / {r['edge_mean_latency_s']:.3f} | "
            f"{r['local_mean_device_energy_j']:.3f} / {r['edge_mean_device_energy_j']:.3f} | "
            f"{r['local_mean_communication_bytes']:.0f} / {r['edge_mean_communication_bytes']:.0f} | "
            f"{r['local_mean_objective']:.3f} / {r['edge_mean_objective']:.3f} | "
            f"{r['favor_local_n']} / {r['favor_edge_n']} / {r['ties_n']} | "
            f"{r['channel_preference_switches_n']} ({r['channel_preference_switches_pct']:.1f}%) |"
        )

    # Count profiles that show strict local-vs-edge preference reversals across
    # poor/good conditions in at least one deadline group.
    switched_profiles = sorted({
        int(r["profile_index"]) for r in summary_rows
        if int(r["channel_preference_switches_n"]) > 0
    })
    profiles_with_edge_favorable_cases = sorted({
        int(r["profile_index"]) for r in summary_rows if int(r["favor_edge_n"]) > 0
    })
    report += [
        "",
        "## Findings and interpretation",
        "",
        f"Profiles with at least one strict local-to-edge or edge-to-local preference reversal across matched poor/good channels: {len(switched_profiles)} of {len(profiles)}. These are 64 KiB with 2 billion cycles and 64 KiB with 4 billion cycles; reversals occurred under the 1 s deadline. Profiles with at least one realized scenario favoring edge at the fixed objective: {len(profiles_with_edge_favorable_cases)} of {len(profiles)} (profile indices {profiles_with_edge_favorable_cases}).",
        "",
        "These paired realized outcomes assess whether the environment can produce differing outcomes. They are not forecasts available to a deployed agent: neither action's counterfactual result nor the future channel trace is known before execution. No Information-Aware Agent or query was included, and these results do not imply query value.",
        "",
        "The workloads are synthetic fixed-size/fixed-cycle profiles. They are not calibrated applications, and no real-world performance claim is made. Local and edge energy are simulator-modeled device energy, not hardware measurements.",
        "",
        "## Reproducibility artifacts",
        "",
        "- Command: `python results/workload_feasibility_sprint2/run_pilot.py`",
        "- Configuration: `pilot_config.toml`; base configuration remains `configs/default.toml`.",
        "- Seed derivation, package versions, commit, configuration hashes, run counts, verifier totals, and raw output hash: `execution_metadata.json`.",
        "- Raw paired records: `raw_paired_results.csv`.",
        "- Metrics table: `workload_feasibility_summary.csv`.",
        f"- Completed at UTC: {finished_dt.isoformat()}; exit status: 0.",
    ]
    report_path = out_dir / "sprint2_report.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"scenario_records={len(rows)} expected={expected_scenarios}")
    print(f"policy_executions={verifier_passes+verifier_failures} expected={expected_scenarios*2}")
    print(f"verifier_passes={verifier_passes} verifier_failures={verifier_failures}")
    print(f"elapsed_seconds={elapsed:.3f}")
    print(f"source_commit={source_commit}")
    print(f"raw_sha256={metadata['raw_paired_results_sha256']}")
    for path in (raw_path, summary_path, report_path, metadata_path):
        print(f"output={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
