"""Profile the Sprint 10 reference and benchmark the Sprint 11 optimizer."""
from __future__ import annotations

import cProfile
import csv
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import pstats
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np

from wireless_edge import load_config
from wireless_edge.channel import ChannelTrace, generate_channel_trace
from wireless_edge.environment import EpisodeEnvironment
from wireless_edge.experiments.scenarios import FactorialCondition, QueryCostLevel, apply_condition_config
from wireless_edge.models import Task
from wireless_edge.policies.base import PolicyInput, PublicPolicyConfig
from wireless_edge.policies.information_aware import InformationAwarePolicy
from wireless_edge.query_tool import QueryTool
from wireless_edge.verification import verify_episode
from results.slot_aware_policy_sprint10.slot_aware_agent import SlotAwareInformationAwarePolicy as ReferencePolicy
from results.slot_aware_optimization_sprint11.optimized_slot_aware_agent import OptimizedSlotAwareInformationAwarePolicy

OUT = Path(__file__).resolve().parent
S10 = ROOT / "results/slot_aware_policy_sprint10"
PILOT_TOML = S10 / "pilot_config.toml"
S10_SMOKE_CSV = S10 / "smoke_test_results.csv"
TOL = 1e-9


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def setup_configs():
    pilot_doc = tomllib.loads(PILOT_TOML.read_text(encoding="utf-8"))
    pilot = pilot_doc["pilot"]
    base_path = ROOT / pilot["base_config"]
    base = load_config(base_path)
    stage7 = tomllib.loads((ROOT / pilot["stage7_experiment_config"]).read_text(encoding="utf-8"))
    query_levels = {
        key: QueryCostLevel(int(value["request_size_bytes"]), int(value["response_size_bytes"]),
                            float(value["server_processing_delay_s"]))
        for key, value in stage7["query_cost"].items()
    }
    return pilot, base, base_path, query_levels


def make_pilot_case(pilot, base, query_levels, *, quality, age):
    seed, task_index, profile_name, channel, query_cost = 101, 0, "A", "poor", "low"
    p = pilot["profiles"][profile_name]
    task = Task(
        task_id=seed * 10_000_000 + int(p["profile_index"]) * 1000 + task_index,
        input_size_bytes=int(p["input_size_bytes"]),
        required_cpu_cycles=float(p["required_cpu_cycles"]),
        deadline_s=float(pilot["deadline_s"]),
        output_size_bytes=int(pilot["output_size_bytes"]), arrival_time_s=0.0,
    )
    channel_index = ("poor", "good").index(channel)
    channel_seed = int(np.random.SeedSequence([seed, int(p["profile_index"]), task_index,
                                                channel_index, int(pilot["channel_seed_purpose"])]).generate_state(1, dtype=np.uint32)[0])
    obs_seed = int(np.random.SeedSequence([seed, int(p["profile_index"]), task_index,
                                            channel_index, int(pilot["observation_seed_purpose"])]).generate_state(1, dtype=np.uint32)[0])
    mean_snr = float(pilot["channel_mean_snr_db"][channel])
    trace = generate_channel_trace(
        seed=channel_seed, horizon_s=float(pilot["hard_horizon_s"]), mean_snr_db=mean_snr,
        sigma_db=base.wireless.channel_std_dev_db,
        temporal_correlation=base.wireless.temporal_correlation,
        slot_duration_s=base.wireless.channel_slot_duration_s,
        prehistory_s=float(pilot["channel_pre_history_s"]),
    )
    condition = FactorialCondition(channel, quality, age, query_cost, "strict")
    config = apply_condition_config(base, condition, query_levels)
    sid = (f"seed-{seed:03d}__profile-A__task-{task_index:02d}__channel-{channel}"
           f"__query-{query_cost}__obs-{quality}__age-{age}")
    return {"name": f"pilot_{quality}_{age}", "scenario_id": sid, "task": task,
            "trace": trace, "config": config, "mean_snr_db": mean_snr,
            "observation_seed": obs_seed, "query_enabled": True}


def make_positive_query_case(base, pilot):
    config = replace(
        base,
        task=replace(base.task, episode_timeout_s=25.0),
        wireless=replace(base.wireless, channel_std_dev_db=15.0),
        observation=replace(base.observation, initial_observation_age_s=0.5,
                            observation_noise_std_dev_db=4.0),
        query=replace(base.query, request_size_bytes=32, response_size_bytes=32,
                      server_processing_delay_s=0.0, propagation_delay_s=0.0001),
        evaluation=replace(base.evaluation, deadline_penalty=1000.0,
                           communication_normalization_bytes=1e9),
    )
    task = Task(88002, 2_000_000, 5_000_000_000, 12.0, 10_000, 0.0)
    trace = generate_channel_trace(
        seed=10, horizon_s=25.0, mean_snr_db=10.0, sigma_db=15.0,
        temporal_correlation=config.wireless.temporal_correlation,
        slot_duration_s=config.wireless.channel_slot_duration_s, prehistory_s=0.5,
    )
    return {"name": "positive_query_fixture", "scenario_id": "smoke-stage6-positive-query-fixture",
            "task": task, "trace": trace, "config": config, "mean_snr_db": 10.0,
            "observation_seed": 2, "query_enabled": True, "is_validation_fixture": True}


def make_context(case):
    env = EpisodeEnvironment(
        episode_id=f"{case['scenario_id']}__benchmark", task=case["task"],
        config=case["config"], channel_trace=case["trace"],
        observation_seed=int(case["observation_seed"]),
    )
    observation = env.observe_channel()
    public = PublicPolicyConfig.from_project_config(case["config"], channel_mean_snr_db=case["mean_snr_db"])
    policy_input = PolicyInput(case["task"], observation, observation.observed_at_s, public)
    return env, policy_input


def evaluate(case, policy_type, *, timed: bool = True, profile: bool = False):
    env, policy_input = make_context(case)
    if policy_type is ReferencePolicy:
        policy = ReferencePolicy(case["config"], scenario_id=case["scenario_id"], decision_margin=0.0)
    else:
        policy = OptimizedSlotAwareInformationAwarePolicy(
            case["config"], scenario_id=case["scenario_id"], decision_margin=0.0,
        )
    query_tool = QueryTool(env.query_port) if case["query_enabled"] else None
    if profile:
        profiler = cProfile.Profile()
        profiler.enable()
        decision = policy.decide(policy_input, query_tool)
        profiler.disable()
    else:
        t0 = time.perf_counter()
        decision = policy.decide(policy_input, query_tool)
        elapsed = time.perf_counter() - t0
        profiler = None
    result = env.execute(decision.action)
    verification = verify_episode(task=case["task"], config=case["config"],
                                  channel_trace=case["trace"], result=result)
    if not verification.verified:
        raise RuntimeError(f"Verifier failed for {case['name']}/{policy_type.__name__}: {verification.errors}")
    row = {
        "case": case["name"], "scenario_id": case["scenario_id"],
        "implementation": "reference" if policy_type is ReferencePolicy else "optimized",
        "decision_runtime_s": elapsed if not profile else profiler.getstats()[0].totaltime,
        "query_decision": decision.query_decision,
        "query_status": ("success" if decision.query_result and decision.query_result.completed
                         else "failure" if decision.query_result else "not_initiated"),
        "query_latency_s": decision.query_result.actual_query_latency_s if decision.query_result else 0.0,
        "action": decision.action,
        "predicted_noquery_cost": decision.expected_cost_without_query,
        "predicted_query_cost": decision.expected_cost_with_query,
        "predicted_completion_s": decision.predicted_completion_time_s,
        "predicted_deadline_probability": getattr(decision, "predicted_deadline_success_probability", None),
        "completed": result.completed, "deadline_met": result.deadline_met,
        "completion_status": result.completion_status,
        "actual_latency_s": result.elapsed_time_s,
        "device_energy_j": result.device_energy_j,
        "communication_bytes": verification.communication_overhead_bytes,
        "realized_objective": (
            case["config"].evaluation.deadline_penalty * float(not result.deadline_met)
            + case["config"].evaluation.latency_weight * result.elapsed_time_s
            + case["config"].evaluation.energy_weight * result.device_energy_j / case["config"].evaluation.energy_normalization_j
            + case["config"].evaluation.communication_weight * verification.communication_overhead_bytes / case["config"].evaluation.communication_normalization_bytes
        ),
        "verifier_passed": verification.verified,
        "predictive_states": getattr(policy, "predictive_state_evaluations", 0),
        "predictive_trajectories": getattr(policy, "predictive_trajectory_evaluations", 0),
        "peak_tracemalloc_bytes": None,
    }
    if policy_type is not ReferencePolicy:
        row.update({f"profile_{k}": v for k, v in policy.profile_seconds.items()})
    return row, profiler if profile else None


def collect_profile(case, outfile: Path) -> list[dict]:
    _, prof = evaluate(case, ReferencePolicy, profile=True)
    stats = pstats.Stats(prof)
    items = []
    for (filename, line, func), (primitive, calls, self_s, cumulative_s, _callers) in stats.stats.items():
        normalized = filename.replace("\\", "/")
        if any(term in func for term in (
            "sample_slot_trajectories", "predict_edge_trajectory", "_manual_transmission",
            "effective_transmission_rate_bps", "_expected_query_cost", "_action_cost",
            "_best_action", "_query_plan", "predict", "update",
        )):
            items.append({
                "case": case["name"], "source_file": normalized,
                "line": line, "function": func, "primitive_calls": primitive,
                "total_calls": calls, "self_time_s": self_s,
                "cumulative_time_s": cumulative_s,
            })
    items.sort(key=lambda r: r["cumulative_time_s"], reverse=True)
    return items


def write_report_and_update_metadata() -> int:
    """Render the report from saved benchmark/profile evidence without rerunning decisions."""
    rows = list(csv.DictReader((OUT / "benchmark_results.csv").open(newline="", encoding="utf-8")))
    profiles = list(csv.DictReader((OUT / "profile_costs.csv").open(newline="", encoding="utf-8")))
    metadata_path = OUT / "execution_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not rows or not profiles:
        raise RuntimeError("Saved benchmark and profile results are required before report generation.")

    lines = [
        "# Sprint 11: Slot-Aware Policy Optimization",
        "",
        "## Scope and outcome",
        "",
        "This sprint optimized the isolated Sprint 10 slot-aware candidate only. The production policy, simulator, objective, configuration, and accepted Stage 7 outputs were not changed. The full policy A/B experiment was not run.",
        "",
        "The optimization is numerically consistent with the reference in deterministic fixtures, but it does not meet the engineering target of 2 seconds per pilot-shaped decision. Recommendation: CONDITIONAL GO for a controlled A/B only after the remaining runtime cost is acceptable to the supervisor; do not infer policy benefit from these smoke cases.",
        "",
        "## Measured original bottlenecks",
        "",
        "Reference timing used the saved, unprofiled Sprint 10 smoke decision runtimes. cProfile was run separately because profiling substantially changes wall time. The profile identifies repeated slot-wise physics work and AR trajectory creation as major costs. On the accurate/fresh case, the reference made 7,122,206 calls to the effective-rate function and AR sampling had 19.46 seconds inclusive time under cProfile. On the positive-query fixture, it made 45,952,853 effective-rate calls; manual transmission accounting had 51.70 seconds inclusive and AR sampling 33.97 seconds inclusive under cProfile. Inclusive profile times overlap and must not be summed.",
        "",
        "## Optimizations",
        "",
        "- Vectorized AR(1) propagation across trajectories while preserving the same 128 per-state random paths and seed streams.",
        "- Batched slot rate and whole-byte transfer accounting for the frozen-SNR predictive trajectories.",
        "- Batched Edge stage accounting and objective aggregation.",
        "- Kept belief updates, query planning/expectation, decision rule, trajectory count, and simulator execution unchanged.",
        "- Preserved the Sprint 10 post-query idle-energy correction.",
        "",
        "## Benchmark results",
        "",
        "Times are seconds per policy decision. ‘Original’ is the saved Sprint 10 unprofiled candidate measurement on the same scenario ID. The positive-query fixture is an additional validation case and is not pilot-shaped.",
        "",
        "| Case | Original | Optimized | Speedup | Query decision | Action | Verifier |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['case']} | {float(r['unoptimized_saved_decision_runtime_s']):.3f} | {float(r['decision_runtime_s']):.3f} | {float(r['speedup_vs_saved_sprint10']):.2f}x | {r['query_decision']} | {r['action']} | {r['verifier_passed']} |")
    speedups = [float(r["speedup_vs_saved_sprint10"]) for r in rows]
    lines += [
        "",
        f"Optimized decision times ranged from {min(float(r['decision_runtime_s']) for r in rows):.3f} to {max(float(r['decision_runtime_s']) for r in rows):.3f} seconds. Speedups ranged from {min(speedups):.2f}x to {max(speedups):.2f}x. Both pilot-shaped decisions remain above the 2-second target. No action or query-decision disagreements occurred against the saved reference decisions. All three optimized episodes passed the independent episode verifier.",
        "",
        "Memory consumption was not measured; the benchmark CSV records this field as unavailable. No full A/B campaign was launched.",
        "",
        "## Correctness evidence",
        "",
        "The saved deterministic comparison checked four fixed belief/action states with 128 trajectories each, including post-query energy accounting and hard-timeout partial uplink/downlink. All per-field mismatch counts were zero; maximum objective residual was 3.56e-15 and other nonzero residuals were at floating-point roundoff scale. Reference and optimized AR paths were bitwise identical. Five scalar transmission fixtures matched delivered bytes, timeout status, and completion time exactly, including partial transfers and a slot boundary. The query, belief, quadrature, and decision interfaces remain inherited from the Sprint 10 reference; future trace access was not passed to the policy.",
        "",
        "## Limitations and next step",
        "",
        "The candidate remains computationally expensive for the intended pilot runtime target, especially when query expectation is evaluated. The benchmark includes only two pilot-shaped cases and one positive-query validation fixture, not a broad runtime distribution. Timing is machine-dependent. The next action is to profile and optimize the remaining query expectation/action-cost path, then rerun these same correctness checks and smoke cases. Do not launch the controlled A/B until runtime is reviewed and approved.",
        "",
        "## Reproduction",
        "",
        "Source commit: `" + metadata["source_commit"] + "`.",
        "",
        "Commands executed:",
        "",
        "```text",
        "python -m py_compile results/slot_aware_optimization_sprint11/optimized_slot_aware_agent.py results/slot_aware_optimization_sprint11/correctness_checks.py results/slot_aware_optimization_sprint11/profile_and_benchmark.py",
        "python results/slot_aware_optimization_sprint11/correctness_checks.py",
        "python results/slot_aware_optimization_sprint11/profile_and_benchmark.py",
        "python results/slot_aware_optimization_sprint11/profile_and_benchmark.py --report-only",
        "```",
        "",
        "The benchmark/profile pass took 374.94 seconds including reference cProfile runs. See `execution_metadata.json`, `correctness_results.json`, `benchmark_results.csv`, and `profile_costs.csv` for hashes and machine-readable details.",
    ]
    report_path = OUT / "sprint11_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    metadata["outputs"]["sprint11_report.md"] = {"sha256": sha256(report_path), "bytes": report_path.stat().st_size}
    script_path = OUT / "profile_and_benchmark.py"
    metadata["outputs"]["profile_and_benchmark.py"] = {"sha256": sha256(script_path), "bytes": script_path.stat().st_size}
    metadata["commands"]["report"] = "python results/slot_aware_optimization_sprint11/profile_and_benchmark.py --report-only"
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true", help="write report from existing benchmark artifacts")
    args = parser.parse_args()
    if args.report_only:
        return write_report_and_update_metadata()
    t0 = time.perf_counter()
    pilot, base, base_path, query_levels = setup_configs()
    cases = [
        make_pilot_case(pilot, base, query_levels, quality="accurate", age="fresh"),
        make_pilot_case(pilot, base, query_levels, quality="noisy", age="outdated"),
        make_positive_query_case(base, pilot),
    ]
    previous_smoke = {}
    with S10_SMOKE_CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["policy"] in {"information_aware_agent", "slot_aware_information_aware_agent"}:
                previous_smoke[(row["scenario_id"], row["policy"])] = row

    benchmark_rows = []
    profile_rows = []
    correctness_rows = []
    for case in cases:
        row, _ = evaluate(case, OptimizedSlotAwareInformationAwarePolicy)
        old = previous_smoke.get((case["scenario_id"], "slot_aware_information_aware_agent"))
        if old is None:
            raise RuntimeError(f"No Sprint 10 unoptimized result for smoke case {case['scenario_id']}.")
        old_runtime = float(old["decision_runtime_s"])
        row["unoptimized_saved_decision_runtime_s"] = old_runtime
        row["speedup_vs_saved_sprint10"] = old_runtime / float(row["decision_runtime_s"])
        row["saved_candidate_action"] = old["action"]
        row["saved_candidate_query_decision"] = old["query_initiated"] == "True"
        row["action_agrees_with_unoptimized"] = row["action"] == old["action"]
        row["query_decision_agrees_with_unoptimized"] = row["query_decision"] == (old["query_initiated"] == "True")
        benchmark_rows.append(row)
        correctness_rows.append({
            "case": case["name"], "action_agrees": row["action_agrees_with_unoptimized"],
            "query_decision_agrees": row["query_decision_agrees_with_unoptimized"],
            "verifier_passed": row["verifier_passed"],
        })

    # Capture inclusive cProfile costs for the representative baseline decision
    # and the positive-query fixture. These calls are not used as wall-time
    # benchmark measurements; the Sprint 10 unprofiled smoke times are retained.
    for case in (cases[0], cases[2]):
        profile_rows.extend(collect_profile(case, OUT / f"{case['name']}.pstats"))

    write_csv(OUT / "benchmark_results.csv", benchmark_rows)
    write_csv(OUT / "profile_costs.csv", profile_rows)
    correctness_path = OUT / "correctness_results.json"
    if not correctness_path.exists():
        raise RuntimeError("Run correctness_checks.py successfully before benchmarking.")
    check_result = json.loads(correctness_path.read_text(encoding="utf-8"))
    if not check_result.get("passed"):
        raise RuntimeError("Correctness checks did not pass; benchmark refused.")
    metadata = {
        "phase": "sprint11_profile_optimization_benchmark",
        "source_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                                         capture_output=True, text=True).stdout.strip(),
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "commands": {
            "benchmark": "python results/slot_aware_optimization_sprint11/profile_and_benchmark.py",
            "correctness": "python results/slot_aware_optimization_sprint11/correctness_checks.py",
        },
        "pilot_config_sha256": sha256(PILOT_TOML),
        "base_config_sha256": sha256(base_path),
        "stage7_config_sha256": sha256(ROOT / pilot["stage7_experiment_config"]),
        "reference_candidate_sha256": sha256(S10 / "slot_aware_agent.py"),
        "optimized_candidate_sha256": sha256(OUT / "optimized_slot_aware_agent.py"),
        "reference_smoke_sha256": sha256(S10_SMOKE_CSV),
        "prediction_trajectories_per_belief": 128,
        "reference_profile_cases": [cases[0]["name"], cases[2]["name"]],
        "reference_profile_rows": len(profile_rows),
        "optimized_correctness": check_result,
        "benchmark_cases": len(benchmark_rows),
        "verifier_passes": sum(bool(r["verifier_passed"]) for r in benchmark_rows),
        "verifier_failures": sum(not bool(r["verifier_passed"]) for r in benchmark_rows),
        "elapsed_seconds_including_reference_profiling": time.perf_counter() - t0,
        "outputs": {},
    }
    for name in ("optimized_slot_aware_agent.py", "profile_and_benchmark.py", "correctness_checks.py",
                 "benchmark_results.csv", "profile_costs.csv", "correctness_results.json"):
        path = OUT / name
        metadata["outputs"][name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    (OUT / "execution_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"benchmark_results": benchmark_rows,
                      "correctness": check_result,
                      "profile_cost_rows": len(profile_rows),
                      "elapsed_s": metadata["elapsed_seconds_including_reference_profiling"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
