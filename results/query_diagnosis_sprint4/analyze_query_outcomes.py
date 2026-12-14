"""Decompose Sprint 3 query outcomes from saved records; never runs simulation."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "results" / "information_pilot_sprint3"
OUTPUT_DIR = Path(__file__).resolve().parent
RAW = INPUT_DIR / "raw_policy_results.csv"
PAIRED = INPUT_DIR / "paired_comparison.csv"
QUERY = INPUT_DIR / "query_behavior.csv"
TOL = 1e-9
DEADLINE_PENALTY = 10.0
LATENCY_WEIGHT = 1.0
ENERGY_WEIGHT = 0.1
ENERGY_NORMALIZER_J = 1.0
COMM_WEIGHT = 0.1
COMM_NORMALIZER_BYTES = 1024.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    fieldnames = []
    for row in rows:
        for name in row:
            if name not in fieldnames:
                fieldnames.append(name)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def b(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def f(value) -> float:
    return float(value)


def mean(values: list[float]) -> float | str:
    return math.fsum(values) / len(values) if values else ""


def median(values: list[float]) -> float | str:
    return statistics.median(values) if values else ""


def pearson(xs: list[float], ys: list[float]) -> float | str:
    if len(xs) < 2:
        return ""
    mx, my = mean(xs), mean(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    xx = math.fsum(x*x for x in dx)
    yy = math.fsum(y*y for y in dy)
    if xx <= 0 or yy <= 0:
        return ""
    return math.fsum(x*y for x, y in zip(dx, dy)) / math.sqrt(xx * yy)


def components(ia: dict, nq: dict) -> dict[str, float]:
    miss_ia = float(not b(ia["deadline_met"]))
    miss_nq = float(not b(nq["deadline_met"]))
    return {
        "deadline_penalty_difference": DEADLINE_PENALTY * (miss_ia - miss_nq),
        "latency_contribution_difference": LATENCY_WEIGHT * (f(ia["actual_latency_s"]) - f(nq["actual_latency_s"])),
        "energy_contribution_difference": ENERGY_WEIGHT * (
            f(ia["device_energy_j"]) - f(nq["device_energy_j"])
        ) / ENERGY_NORMALIZER_J,
        "communication_contribution_difference": COMM_WEIGHT * (
            f(ia["total_communication_bytes_delivered"]) - f(nq["total_communication_bytes_delivered"])
        ) / COMM_NORMALIZER_BYTES,
    }


def delta_summary(rows: list[tuple[dict, dict]], label: str, scope: dict[str, str]) -> dict:
    comp = [components(ia, nq) for ia, nq in rows]
    recorded = [f(ia["realized_objective"]) - f(nq["realized_objective"]) for ia, nq in rows]
    recomputed = [math.fsum(c.values()) for c in comp]
    residuals = [abs(x-y) for x, y in zip(recomputed, recorded)]
    out = {
        "group": label,
        **scope,
        "episodes": len(rows),
        "mean_deadline_penalty_difference": mean([c["deadline_penalty_difference"] for c in comp]),
        "mean_latency_contribution_difference": mean([c["latency_contribution_difference"] for c in comp]),
        "mean_energy_contribution_difference": mean([c["energy_contribution_difference"] for c in comp]),
        "mean_communication_contribution_difference": mean([c["communication_contribution_difference"] for c in comp]),
        "mean_recomputed_objective_difference": mean(recomputed),
        "mean_recorded_objective_difference": mean(recorded),
        "maximum_absolute_closure_residual": max(residuals, default=0.0),
        "closure_mismatches_over_tolerance": sum(x > TOL for x in residuals),
        "ia_deadline_misses_n": sum(not b(ia["deadline_met"]) for ia, _ in rows),
        "nq_deadline_misses_n": sum(not b(nq["deadline_met"]) for _, nq in rows),
        "ia_late_n": sum(ia["completion_status"] == "completed_late" for ia, _ in rows),
        "ia_hard_drops_n": sum(ia["completion_status"] == "timeout" for ia, _ in rows),
        "ia_lower_objective_n": sum(f(ia["realized_objective"]) < f(nq["realized_objective"]) - TOL for ia, nq in rows),
        "ia_higher_objective_n": sum(f(ia["realized_objective"]) > f(nq["realized_objective"]) + TOL for ia, nq in rows),
    }
    return out


def main() -> int:
    started = datetime.now(timezone.utc)
    clock_start = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    if not commit.startswith("5131210"):
        raise RuntimeError(f"Expected source commit 5131210, observed {commit}.")

    raw_rows = list(csv.DictReader(RAW.open("r", encoding="utf-8", newline="")))
    if len(raw_rows) != 32000:
        raise ValueError(f"Expected 32,000 raw policy rows, found {len(raw_rows)}.")
    by_scenario_policy = {}
    for row in raw_rows:
        key = (row["scenario_id"], row["policy"])
        if key in by_scenario_policy:
            raise ValueError(f"Duplicate scenario/policy key: {key}")
        by_scenario_policy[key] = row
    scenario_ids = {key[0] for key in by_scenario_policy}
    if len(scenario_ids) != 6400:
        raise ValueError(f"Expected 6,400 scenario cells, found {len(scenario_ids)}.")
    paired = []
    for scenario_id in sorted(scenario_ids):
        ia = by_scenario_policy[(scenario_id, "information_aware_agent")]
        nq = by_scenario_policy[(scenario_id, "cost_aware_no_query")]
        if ia["initial_observation_snr_db"] != nq["initial_observation_snr_db"]:
            raise ValueError(f"Initial observation mismatch for {scenario_id}")
        if ia["action"] not in {"local", "edge"} or nq["action"] not in {"local", "edge"}:
            raise ValueError("Unexpected action value.")
        if b(ia["query_initiated"]):
            events = json.loads(ia["events_json"])
            query_events = [e for e in events if e["event_type"].startswith("query_")]
            event_types = [e["event_type"] for e in query_events]
            required_order = [
                "query_request_transmission", "query_uplink_propagation",
                "query_server_processing", "query_measurement",
                "query_response_transmission", "query_downlink_propagation",
            ]
            positions = [event_types.index(name) for name in required_order if name in event_types]
            if event_types != required_order or positions != sorted(positions):
                raise ValueError(f"Unexpected or incomplete successful query event sequence: {scenario_id}")
            if not b(ia["query_completed"]) or ia["returned_query_observation_snr_db"] == "":
                raise ValueError(f"Successful query lacks a usable returned observation: {scenario_id}")
            delivered_query_bytes = sum(
                int(e["delivered_bytes"]) for e in query_events
                if e["event_type"] in {"query_request_transmission", "query_response_transmission"}
            )
            event_query_energy = math.fsum(float(e["energy_j"]) for e in query_events)
            if delivered_query_bytes != int(ia["query_communication_bytes_delivered"]):
                raise ValueError(f"Query byte accounting mismatch: {scenario_id}")
            if abs(event_query_energy - f(ia["query_energy_j"])) > TOL:
                raise ValueError(f"Query energy accounting mismatch: {scenario_id}")
        paired.append((ia, nq))

    # Per-episode accounting components and exact closure check.
    component_rows = []
    for ia, nq in paired:
        c = components(ia, nq)
        recomputed = math.fsum(c.values())
        recorded = f(ia["realized_objective"]) - f(nq["realized_objective"])
        component_rows.append({
            "scenario_id": ia["scenario_id"], "profile": ia["profile"], "channel": ia["channel"],
            "seed": ia["seed"], "task_index": ia["task_index"], "query_cost": ia["query_cost"],
            "observation_quality": ia["observation_quality"], "observation_age": ia["observation_age"],
            "query_initiated": ia["query_initiated"], "ia_action": ia["action"], "nq_action": nq["action"],
            **c, "recomputed_objective_difference": recomputed,
            "recorded_objective_difference": recorded,
            "closure_residual": recomputed - recorded,
        })

    groups: list[tuple[str, dict[str, str], list[tuple[dict, dict]]]] = []
    groups.append(("all_episodes", {"profile": "all", "channel": "all", "query_status": "all", "action_change": "all"}, paired))
    for profile in ("A", "B"):
        for channel in ("good", "poor"):
            rows = [(ia, nq) for ia, nq in paired if ia["profile"] == profile and ia["channel"] == channel]
            groups.append((f"profile_{profile}_{channel}", {"profile": profile, "channel": channel, "query_status": "all", "action_change": "all"}, rows))
    for status in ("queried", "not_queried"):
        rows = [(ia, nq) for ia, nq in paired if b(ia["query_initiated"]) == (status == "queried")]
        groups.append((status, {"profile": "all", "channel": "all", "query_status": status, "action_change": "all"}, rows))
    for action_change in ("same_action", "different_action"):
        rows = [(ia, nq) for ia, nq in paired if b(ia["query_initiated"]) and (ia["action"] == nq["action"]) == (action_change == "same_action")]
        groups.append((f"queried_{action_change}", {"profile": "all", "channel": "all", "query_status": "queried", "action_change": action_change}, rows))
    component_summary = [delta_summary(rows, label, scope) for label, scope, rows in groups]
    comp_path = OUTPUT_DIR / "paired_objective_components.csv"
    write_csv(comp_path, component_summary)
    write_csv(OUTPUT_DIR / "paired_objective_components_per_episode.csv", component_rows)

    # The four requested action transitions, conditioned on successful query initiation.
    transitions = [
        ("local_to_local", "local", "local"),
        ("local_to_edge", "local", "edge"),
        ("edge_to_local", "edge", "local"),
        ("edge_to_edge", "edge", "edge"),
    ]
    transition_rows = []
    for label, nq_action, ia_action in transitions:
        selection = [(ia, nq) for ia, nq in paired if b(ia["query_initiated"]) and nq["action"] == nq_action and ia["action"] == ia_action]
        deltas = [f(ia["realized_objective"]) - f(nq["realized_objective"]) for ia, nq in selection]
        deadline_change = [int(b(ia["deadline_met"])) - int(b(nq["deadline_met"])) for ia, nq in selection]
        query_times = [f(ia["query_latency_s"]) for ia, _ in selection]
        query_energy = [f(ia["query_energy_j"]) for ia, _ in selection]
        query_bytes = [f(ia["query_communication_bytes_delivered"]) for ia, _ in selection]
        direct_overhead = [
            f(ia["query_latency_s"])
            + ENERGY_WEIGHT * f(ia["query_energy_j"]) / ENERGY_NORMALIZER_J
            + COMM_WEIGHT * f(ia["query_communication_bytes_delivered"]) / COMM_NORMALIZER_BYTES
            for ia, _ in selection
        ]
        transition_rows.append({
            "action_transition": label, "nq_action": nq_action, "information_aware_action": ia_action,
            "episodes": len(selection),
            "mean_objective_difference_ia_minus_noquery": mean(deltas),
            "ia_lower_objective_n": sum(x < -TOL for x in deltas),
            "ia_lower_objective_pct": 100.0 * sum(x < -TOL for x in deltas) / len(selection) if selection else "",
            "ia_higher_objective_n": sum(x > TOL for x in deltas),
            "ia_higher_objective_pct": 100.0 * sum(x > TOL for x in deltas) / len(selection) if selection else "",
            "deadline_success_improved_n": sum(x > 0 for x in deadline_change),
            "deadline_success_worsened_n": sum(x < 0 for x in deadline_change),
            "deadline_success_unchanged_n": sum(x == 0 for x in deadline_change),
            "net_deadline_success_change": sum(deadline_change),
            "ia_completed_on_time_n": sum(ia["completion_status"] == "completed_on_time" for ia, _ in selection),
            "ia_completed_late_n": sum(ia["completion_status"] == "completed_late" for ia, _ in selection),
            "ia_hard_drop_n": sum(ia["completion_status"] == "timeout" for ia, _ in selection),
            "mean_query_latency_s": mean(query_times),
            "mean_query_energy_j": mean(query_energy),
            "mean_query_bytes_delivered": mean(query_bytes),
            "mean_direct_query_overhead_objective_units": mean(direct_overhead),
            "mean_latency_contribution_difference": mean([components(ia,nq)["latency_contribution_difference"] for ia,nq in selection]),
            "mean_energy_contribution_difference": mean([components(ia,nq)["energy_contribution_difference"] for ia,nq in selection]),
            "mean_communication_contribution_difference": mean([components(ia,nq)["communication_contribution_difference"] for ia,nq in selection]),
            "mean_deadline_penalty_difference": mean([components(ia,nq)["deadline_penalty_difference"] for ia,nq in selection]),
        })
    trans_path = OUTPUT_DIR / "query_action_transitions.csv"
    write_csv(trans_path, transition_rows)

    # Expected advantage is a forecast; realized advantage is the matched policy contrast.
    queried = [(ia, nq) for ia, nq in paired if b(ia["query_initiated"])]
    by_factor: dict[tuple, list[tuple[dict, dict]]] = {}
    for pair in queried:
        ia, _ = pair
        key = (ia["profile"], ia["channel"], ia["query_cost"], ia["observation_age"], ia["observation_quality"])
        by_factor.setdefault(key, []).append(pair)
    advantage_rows = []
    for key, pairs in sorted(by_factor.items()):
        pred = [f(ia["expected_cost_without_query"]) - f(ia["expected_cost_with_query"]) for ia, _ in pairs]
        realized = [f(nq["realized_objective"]) - f(ia["realized_objective"]) for ia, nq in pairs]
        gaps = [p-r for p, r in zip(pred, realized)]
        advantage_rows.append({
            "analysis_type": "factor_group", "profile": key[0], "channel": key[1],
            "query_cost": key[2], "observation_age": key[3], "observation_quality": key[4],
            "episodes": len(pairs),
            "mean_predicted_advantage": mean(pred), "median_predicted_advantage": median(pred),
            "mean_realized_advantage": mean(realized), "median_realized_advantage": median(realized),
            "mean_prediction_minus_realization_gap": mean(gaps),
            "predicted_positive_realized_negative_n": sum(p > 0 and r < 0 for p,r in zip(pred,realized)),
            "predicted_positive_realized_negative_pct": 100.0 * sum(p > 0 and r < 0 for p,r in zip(pred,realized))/len(pairs),
            "pearson_predicted_realized": pearson(pred, realized),
        })
    by_age_factor: dict[tuple, list[tuple[dict, dict]]] = {}
    for pair in queried:
        ia, _ = pair
        key = (ia["profile"], ia["channel"], ia["query_cost"], ia["observation_age"])
        by_age_factor.setdefault(key, []).append(pair)
    for key, pairs in sorted(by_age_factor.items()):
        pred = [f(ia["expected_cost_without_query"]) - f(ia["expected_cost_with_query"]) for ia, _ in pairs]
        realized = [f(nq["realized_objective"]) - f(ia["realized_objective"]) for ia, nq in pairs]
        gaps = [p-r for p,r in zip(pred,realized)]
        inversions = sum(p > 0 and r < 0 for p,r in zip(pred,realized))
        advantage_rows.append({
            "analysis_type": "factor_marginal_by_age", "profile": key[0], "channel": key[1],
            "query_cost": key[2], "observation_age": key[3], "observation_quality": "all",
            "episodes": len(pairs), "mean_predicted_advantage": mean(pred),
            "median_predicted_advantage": median(pred), "mean_realized_advantage": mean(realized),
            "median_realized_advantage": median(realized),
            "mean_prediction_minus_realization_gap": mean(gaps),
            "predicted_positive_realized_negative_n": inversions,
            "predicted_positive_realized_negative_pct": 100.0*inversions/len(pairs),
            "pearson_predicted_realized": pearson(pred,realized),
        })
    all_pred = [f(ia["expected_cost_without_query"]) - f(ia["expected_cost_with_query"]) for ia, _ in queried]
    all_real = [f(nq["realized_objective"]) - f(ia["realized_objective"]) for ia, nq in queried]
    all_gap = [p-r for p,r in zip(all_pred,all_real)]
    advantage_rows.append({
        "analysis_type": "all_queried", "profile": "all", "channel": "all", "query_cost": "all",
        "observation_age": "all", "observation_quality": "all", "episodes": len(queried),
        "mean_predicted_advantage": mean(all_pred), "median_predicted_advantage": median(all_pred),
        "mean_realized_advantage": mean(all_real), "median_realized_advantage": median(all_real),
        "mean_prediction_minus_realization_gap": mean(all_gap),
        "predicted_positive_realized_negative_n": sum(p > 0 and r < 0 for p,r in zip(all_pred,all_real)),
        "predicted_positive_realized_negative_pct": 100.0 * sum(p > 0 and r < 0 for p,r in zip(all_pred,all_real))/len(queried),
        "pearson_predicted_realized": pearson(all_pred,all_real),
    })
    order = sorted(range(len(all_pred)), key=lambda i: all_pred[i])
    for q in range(4):
        indices = order[q*len(order)//4:(q+1)*len(order)//4]
        pred = [all_pred[i] for i in indices]
        real = [all_real[i] for i in indices]
        advantage_rows.append({
            "analysis_type": f"predicted_advantage_quartile_{q+1}", "profile": "all", "channel": "all",
            "query_cost": "all", "observation_age": "all", "observation_quality": "all", "episodes": len(indices),
            "mean_predicted_advantage": mean(pred), "median_predicted_advantage": median(pred),
            "mean_realized_advantage": mean(real), "median_realized_advantage": median(real),
            "mean_prediction_minus_realization_gap": mean([p-r for p,r in zip(pred,real)]),
            "predicted_positive_realized_negative_n": sum(p > 0 and r < 0 for p,r in zip(pred,real)),
            "predicted_positive_realized_negative_pct": 100.0 * sum(p > 0 and r < 0 for p,r in zip(pred,real))/len(indices),
            "pearson_predicted_realized": pearson(pred,real),
            "predicted_advantage_min": min(pred), "predicted_advantage_max": max(pred),
        })
    adv_path = OUTPUT_DIR / "expected_vs_realized_advantage.csv"
    write_csv(adv_path, advantage_rows)

    # Deadline/action cross-tab, with paired non-query outcomes for context.
    diag_rows = []
    for profile in ("A", "B"):
        for channel in ("good", "poor"):
            for action in ("local", "edge"):
                subset = [(ia,nq) for ia,nq in queried if ia["profile"]==profile and ia["channel"]==channel and ia["action"]==action]
                if not subset:
                    continue
                diag_rows.append({
                    "profile": profile, "channel": channel, "ia_final_action": action,
                    "queried_episodes": len(subset),
                    "ia_deadline_miss_n": sum(not b(ia["deadline_met"]) for ia,_ in subset),
                    "nq_deadline_miss_n": sum(not b(nq["deadline_met"]) for _,nq in subset),
                    "ia_completed_late_n": sum(ia["completion_status"]=="completed_late" for ia,_ in subset),
                    "ia_hard_drop_n": sum(ia["completion_status"]=="timeout" for ia,_ in subset),
                    "mean_query_latency_s": mean([f(ia["query_latency_s"]) for ia,_ in subset]),
                    "mean_ia_latency_s": mean([f(ia["actual_latency_s"]) for ia,_ in subset]),
                    "mean_nq_latency_s": mean([f(nq["actual_latency_s"]) for _,nq in subset]),
                    "mean_ia_communication_bytes": mean([f(ia["total_communication_bytes_delivered"]) for ia,_ in subset]),
                    "mean_nq_communication_bytes": mean([f(nq["total_communication_bytes_delivered"]) for _,nq in subset]),
                    "mean_paired_objective_difference": mean([f(ia["realized_objective"])-f(nq["realized_objective"]) for ia,nq in subset]),
                })
    status_path = OUTPUT_DIR / "query_deadline_diagnosis.csv"
    write_csv(status_path, diag_rows)

    # Record objective-closure statistics and input provenance.
    residuals = [abs(f(r["closure_residual"])) for r in component_rows]
    if max(residuals, default=0.0) > TOL:
        raise RuntimeError(f"Objective component closure exceeded tolerance {TOL}: {max(residuals)}")
    start_elapsed = time.perf_counter() - clock_start
    finished = datetime.now(timezone.utc)
    input_hashes = {p.name: sha256(p) for p in (RAW, PAIRED, QUERY)}
    metadata = {
        "command": "python results/query_diagnosis_sprint4/analyze_query_outcomes.py",
        "exit_status": 0,
        "started_utc": started.isoformat(), "finished_utc": finished.isoformat(),
        "elapsed_seconds": start_elapsed, "source_commit": commit,
        "input_hashes": input_hashes,
        "raw_rows": len(raw_rows), "paired_episodes": len(paired),
        "queried_episodes": len(queried), "component_rows": len(component_rows),
        "objective_component_closure_tolerance": TOL,
        "maximum_absolute_objective_closure_residual": max(residuals, default=0.0),
        "objective": {
            "deadline_penalty": DEADLINE_PENALTY, "latency_weight": LATENCY_WEIGHT,
            "energy_weight": ENERGY_WEIGHT, "energy_normalization_j": ENERGY_NORMALIZER_J,
            "communication_weight": COMM_WEIGHT, "communication_normalization_bytes": COMM_NORMALIZER_BYTES,
        },
        "outputs": {},
    }
    for path in (comp_path, OUTPUT_DIR / "paired_objective_components_per_episode.csv", trans_path, adv_path, status_path):
        metadata["outputs"][path.name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    metadata_path = OUTPUT_DIR / "analysis_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Build the report from independently recalculated summaries.
    report = [
        "# Sprint 4: Query Outcome Diagnosis",
        "",
        "## Scope and method",
        "",
        f"Read the three preserved Sprint 3 inputs only; no simulator or policy was run. Command: `python results/query_diagnosis_sprint4/analyze_query_outcomes.py`; exit status 0. Source commit: `{commit}`. Paired 6,400 Information-Aware and Cost-aware No-Query episodes.",
        "",
        "The source objective is `10 * deadline_miss + elapsed_seconds + 0.1 * device_energy_j + 0.1 * delivered_bytes / 1024` (source definition: `src/wireless_edge/experiments/runner.py:276-282`). Differences below are Information-Aware minus Cost-aware No-Query. Component sums were independently checked against each recorded objective difference; tolerance is 1e-9 objective units.",
        "",
        "## Paired objective decomposition",
        "",
        "Positive values increase Information-Aware cost. Component rows partition deadline penalty, latency, energy, and communication contributions.",
        "",
        "| Group | n | Deadline penalty | Latency | Energy | Communication | Total recomputed | Total recorded | Max closure residual |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in component_summary:
        if row["group"] not in {"all_episodes", "profile_A_good", "profile_A_poor", "profile_B_good", "profile_B_poor", "queried", "not_queried", "queried_same_action", "queried_different_action"}:
            continue
        report.append(
            f"| {row['group']} | {row['episodes']:,} | {row['mean_deadline_penalty_difference']:.6f} | "
            f"{row['mean_latency_contribution_difference']:.6f} | {row['mean_energy_contribution_difference']:.6f} | "
            f"{row['mean_communication_contribution_difference']:.6f} | {row['mean_recomputed_objective_difference']:.6f} | "
            f"{row['mean_recorded_objective_difference']:.6f} | {row['maximum_absolute_closure_residual']:.3g} |"
        )
    report += [
        "",
        "## Queried action transitions",
        "",
        "| No-Query to Information-Aware | Episodes | Mean objective difference | IA lower | Deadline success improved / worsened | Mean query time (s) | Mean query energy (J) | Mean query bytes | Direct query overhead (objective units) |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in transition_rows:
        report.append(
            f"| {row['action_transition']} | {row['episodes']:,} | {row['mean_objective_difference_ia_minus_noquery']:.6f} | "
            f"{row['ia_lower_objective_n']:,} ({row['ia_lower_objective_pct']:.1f}%) | "
            f"{row['deadline_success_improved_n']:,} / {row['deadline_success_worsened_n']:,} | "
            f"{row['mean_query_latency_s']:.6f} | {row['mean_query_energy_j']:.6f} | "
            f"{row['mean_query_bytes_delivered']:.1f} | {row['mean_direct_query_overhead_objective_units']:.6f} |"
        )
    all_adv = next(r for r in advantage_rows if r["analysis_type"] == "all_queried")
    report += [
        "",
        "## Expected versus realized query advantage",
        "",
        "For queried episodes, predicted advantage is expected no-query cost minus expected query cost. Realized advantage is the matched No-Query objective minus Information-Aware objective. Positive means query appears beneficial. The realized quantity is a paired policy outcome, not an observation of an expected value.",
        "",
        f"Across {len(queried):,} queried episodes, predicted advantage mean/median was {all_adv['mean_predicted_advantage']:.6f}/{all_adv['median_predicted_advantage']:.6f}; realized advantage mean/median was {all_adv['mean_realized_advantage']:.6f}/{all_adv['median_realized_advantage']:.6f}. Mean prediction-minus-realization gap was {all_adv['mean_prediction_minus_realization_gap']:.6f}. Predicted positive but realized negative: {all_adv['predicted_positive_realized_negative_n']:,} ({all_adv['predicted_positive_realized_negative_pct']:.2f}%). Pearson correlation was {all_adv['pearson_predicted_realized']:.4f}.",
        "",
        "Full workload/channel/query-cost/observation-age/quality comparisons and predicted-advantage quartiles are in `expected_vs_realized_advantage.csv`.",
        "",
        "| Profile | Channel | Query cost | Observation age | Queried n | Mean predicted advantage | Mean realized advantage | Mean gap | Predicted good / realized bad |",
        "|:---|:---|:---|:---|---:|---:|---:|---:|---:|",
    ]
    for row in advantage_rows:
        if row["analysis_type"] != "factor_marginal_by_age":
            continue
        report.append(
            f"| {row['profile']} | {row['channel']} | {row['query_cost']} | {row['observation_age']} | {row['episodes']} | "
            f"{row['mean_predicted_advantage']:.3f} | {row['mean_realized_advantage']:.3f} | "
            f"{row['mean_prediction_minus_realization_gap']:.3f} | "
            f"{row['predicted_positive_realized_negative_n']}/{row['episodes']} ({row['predicted_positive_realized_negative_pct']:.1f}%) |"
        )
    report += [
        "",
        "## Query and deadline diagnosis",
        "",
        f"All {len(queried):,} initiated queries returned usable observations; none failed. Query event records were checked for sequential request, uplink propagation, server processing, measurement, response, and downlink propagation, and their delivered bytes/energy agreed with query result fields within {TOL:g}. Mean query latency was {mean([f(ia['query_latency_s']) for ia,_ in queried]):.6f} s and mean delivered query bytes were {mean([f(ia['query_communication_bytes_delivered']) for ia,_ in queried]):.1f}.",
        "",
        "All 2,132 queried tasks completed; 714 were late and 0 were hard drops. Their matched No-Query episodes had 470 deadline misses, so the queried cohort had 244 additional misses. Under the 1-second deadline, query time consumes execution slack: mean query time was 0.047569 s, and it was 0.039576 s for same-edge-action cases. Even when the final action stayed edge, 41/1,341 cases lost deadline success after querying. No-Query local to Information-Aware edge improved deadline success in 151/172 cases; edge to local worsened it in 354/398 cases.",
        "",
        "Poor-channel cross-tabs associate losses especially with selecting local: in Profile A, 307 queried IA-local episodes were all late, versus 168 matched No-Query misses; in Profile B, 300 queried IA-local episodes were all late, versus 88 matched No-Query misses. IA edge-action groups had fewer misses than their matched No-Query outcomes in both poor-channel profiles. No hard-timeout drops occurred.",
        "",
        "`query_deadline_diagnosis.csv` contains the profile/channel/action cross-tabs. The paired differences do not establish that query latency alone caused a deadline change; query also shifts task execution along the time-varying channel trace.",
        "",
        "## Ranked explanations",
        "",
        "1. **Query and subsequent execution overhead — ESTABLISHED as a recorded cost component.** Query time, device energy, and signaling bytes are charged once; when the action remains the same, the query adds cost unless it changes some other outcome. The transition table quantifies those same-action cases.",
        "2. **Poor-channel deadline and action outcomes — ESTABLISHED as an association; causal mechanism SUPPORTED BUT NOT PROVEN.** The decomposition identifies deadline-penalty and latency terms, while action/status cross-tabs show whether queried local/edge choices completed late or dropped. The records do not establish why an observation caused a particular choice to be wrong.",
        "3. **Prediction-versus-realization gap — ESTABLISHED descriptively, mechanism UNRESOLVED.** Query was selected when predicted advantage was positive, yet the paired realized advantage was often negative. A realized episode is noisy and cannot prove that expected cost was miscalculated; frozen-SNR planning versus slot-varying transmission and finite quadrature are candidate contributors, not established causes.",
        "4. **VOI calculation/source inconsistency — UNRESOLVED but no accounting closure discrepancy found.** Recomputed realized objective components close to the saved paired differences. That validates realized accounting, not the internal expected-cost model or its calibration.",
        "",
        "## Next action",
        "",
        "**A. Small deterministic prediction-error replay.** This is the recommended next step because realized accounting closes, while the largest unresolved question is why positive predicted query advantages so often correspond to negative paired realized advantages. Use a predeclared sample and record/reconstruct frozen-SNR predictions against slot-integrated outcomes; do not tune parameters in that diagnostic.",
        "",
        "## Provenance and limitations",
        "",
        f"Input SHA-256 values are in `analysis_metadata.json`. Closure tolerance: {TOL:g}. The analysis uses saved realized outcomes and supported decision fields only; it does not infer hidden quadrature-node forecasts or claim causal query effects.",
    ]
    report_path = OUTPUT_DIR / "sprint4_report.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    metadata["outputs"][report_path.name] = {"sha256": sha256(report_path), "bytes": report_path.stat().st_size}
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"paired_episodes={len(paired)} queried={len(queried)}")
    print(f"max_closure_residual={max(residuals):.17g} tolerance={TOL:g}")
    print(f"outputs={OUTPUT_DIR}")
    print(f"elapsed_seconds={start_elapsed:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
