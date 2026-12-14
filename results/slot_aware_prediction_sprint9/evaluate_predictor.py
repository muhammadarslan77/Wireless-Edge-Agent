"""Compare saved Sprint 9 predictions with accepted Sprint 8 outcomes."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import statistics
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
S8_CSV = ROOT / "results/edge_prediction_validation_sprint8/edge_prediction_comparison.csv"
PRED_CSV = OUT / "candidate_predictions.csv"
GEN_META = OUT / "prediction_generation_metadata.json"
S3_RAW = ROOT / "results/information_pilot_sprint3/raw_policy_results.csv"
S3_CONFIG = ROOT / "results/information_pilot_sprint3/pilot_config.toml"
S7_CONFIG = ROOT / "configs/stage7_experiment.toml"
BASE_CONFIG = ROOT / "configs/default.toml"
T_CRIT_DF9 = 2.2621571627409915
TOL = 1e-9
BIN_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_unique(path: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = row["scenario_id"]
            if sid in out:
                raise ValueError(f"Duplicate scenario ID in {path}: {sid}")
            out[sid] = row
    return out


def value(row: dict[str, str], key: str) -> float:
    return float(row[key])


def mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else math.nan


def mae(values: list[float]) -> float:
    return float(np.mean(np.abs(values))) if values else math.nan


def predict_fields(row: dict[str, str], prefix: str) -> dict[str, float]:
    if prefix == "frozen_snr":
        return {
            "success_probability": value(row, "predicted_edge_deadline_success_probability"),
            "objective": value(row, "predicted_edge_total_objective"),
            "deadline_penalty": value(row, "predicted_edge_deadline_penalty"),
            "latency": value(row, "predicted_edge_latency_contribution"),
            "energy": value(row, "predicted_edge_energy_contribution"),
            "communication": value(row, "predicted_edge_communication_contribution"),
        }
    return {
        "success_probability": value(row, "slot_aware_edge_deadline_success_probability"),
        "objective": value(row, "slot_aware_expected_objective"),
        "deadline_penalty": value(row, "slot_aware_expected_objective_deadline_penalty"),
        "latency": value(row, "slot_aware_expected_objective_latency"),
        "energy": value(row, "slot_aware_expected_objective_energy"),
        "communication": value(row, "slot_aware_expected_objective_communication"),
    }


def calibration_rows(comparison: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groupings = [
        ("overall", "all", lambda r: True),
        ("channel", "good", lambda r: r["channel"] == "good"),
        ("channel", "poor", lambda r: r["channel"] == "poor"),
        ("profile", "A", lambda r: r["profile"] == "A"),
        ("profile", "B", lambda r: r["profile"] == "B"),
        ("selected_action", "local", lambda r: r["selected_action"] == "local"),
        ("selected_action", "edge", lambda r: r["selected_action"] == "edge"),
    ]
    output: list[dict[str, Any]] = []
    for group_type, group_value, predicate in groupings:
        subset = [r for r in comparison if predicate(r)]
        for predictor, probability_key, objective_key, component_prefix in (
            ("frozen_snr", "baseline_probability", "baseline_objective", "baseline"),
            ("slot_aware", "candidate_probability", "candidate_objective", "candidate"),
        ):
            probs = [r[probability_key] for r in subset]
            observed = [r["actual_success"] for r in subset]
            squared = [(p - y) ** 2 for p, y in zip(probs, observed)]
            edges = BIN_EDGES
            bin_records = []
            abs_gaps = []
            for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                if i == len(edges) - 2:
                    in_bin = [r for r in subset if lo <= r[probability_key] <= hi]
                    label = f"[{lo:.1f},{hi:.1f}]"
                else:
                    in_bin = [r for r in subset if lo <= r[probability_key] < hi]
                    label = f"[{lo:.1f},{hi:.1f})"
                if not in_bin:
                    bin_records.append((label, 0, math.nan, math.nan))
                else:
                    pmean = mean([r[probability_key] for r in in_bin])
                    ymean = mean([r["actual_success"] for r in in_bin])
                    gap = abs(pmean - ymean)
                    abs_gaps.append((len(in_bin) / len(subset)) * gap if subset else math.nan)
                    bin_records.append((label, len(in_bin), pmean, ymean))
            objs = [r[objective_key] for r in subset]
            actual_objs = [r["actual_objective"] for r in subset]
            signed_obj = [p - a for p, a in zip(objs, actual_objs)]
            base: dict[str, Any] = {
                "group_type": group_type, "group_value": group_value,
                "predictor": predictor, "row_type": "aggregate", "probability_bin": "ALL",
                "n_episodes": len(subset),
                "mean_predicted_success_probability": mean(probs),
                "actual_edge_success_rate": mean(observed),
                "brier_score": mean(squared),
                "mean_absolute_calibration_error_fixed_bins": sum(abs_gaps) if abs_gaps else math.nan,
                "mean_predicted_edge_objective": mean(objs),
                "mean_realized_edge_objective": mean(actual_objs),
                "mean_predicted_minus_realized_objective": mean(signed_obj),
                "edge_objective_mae": mae(signed_obj),
            }
            for component in ("deadline_penalty", "latency", "energy", "communication"):
                errors = [r[f"{component_prefix}_{component}"] - r[f"actual_{component}"] for r in subset]
                base[f"mean_predicted_minus_realized_{component}"] = mean(errors)
                base[f"mean_absolute_{component}_prediction_error"] = mae(errors)
            output.append(base)
            for label, count, pmean, ymean in bin_records:
                output.append({
                    "group_type": group_type, "group_value": group_value,
                    "predictor": predictor, "row_type": "reliability_bin", "probability_bin": label,
                    "n_episodes": count, "mean_predicted_success_probability": pmean,
                    "actual_edge_success_rate": ymean,
                    "brier_score": math.nan,
                    "mean_absolute_calibration_error_fixed_bins": abs(pmean - ymean) if count else math.nan,
                    "mean_predicted_edge_objective": math.nan,
                    "mean_realized_edge_objective": math.nan,
                    "mean_predicted_minus_realized_objective": math.nan,
                    "edge_objective_mae": math.nan,
                    **{f"mean_predicted_minus_realized_{k}": math.nan for k in ("deadline_penalty", "latency", "energy", "communication")},
                    **{f"mean_absolute_{k}_prediction_error": math.nan for k in ("deadline_penalty", "latency", "energy", "communication")},
                })
    return output


def paired_seed_differences(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_seed[int(row["seed"])].append(row)
    seed_values: dict[str, list[float]] = defaultdict(list)
    for seed, items in by_seed.items():
        brier_delta = mean([
            (r["candidate_probability"] - r["actual_success"]) ** 2
            - (r["baseline_probability"] - r["actual_success"]) ** 2 for r in items
        ])
        objective_mae_delta = mean([
            abs(r["candidate_objective"] - r["actual_objective"])
            - abs(r["baseline_objective"] - r["actual_objective"]) for r in items
        ])
        seed_values["brier_score_candidate_minus_frozen_snr"].append(brier_delta)
        seed_values["objective_mae_candidate_minus_frozen_snr"].append(objective_mae_delta)
    results = []
    for metric, vals in seed_values.items():
        n = len(vals)
        m = mean(vals)
        sd = float(np.std(vals, ddof=1)) if n > 1 else math.nan
        se = sd / math.sqrt(n) if n > 1 else math.nan
        half = T_CRIT_DF9 * se if n == 10 else math.nan
        results.append({
            "metric": metric, "cluster_unit": "seed", "seed_clusters": n,
            "paired_mean_difference": m, "sample_sd_of_seed_differences": sd,
            "standard_error": se,
            "ci95_lower_t_df9": m - half if n == 10 else math.nan,
            "ci95_upper_t_df9": m + half if n == 10 else math.nan,
            "critical_value": T_CRIT_DF9 if n == 10 else math.nan,
            "interpretation": "Negative favors slot-aware predictive loss; descriptive paired interval, not a policy effect.",
        })
    return results


def action_ranking(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for r in rows:
        local = r["predicted_local_objective"]
        base_edge = r["baseline_objective"]
        candidate_edge = r["candidate_objective"]
        baseline_pref = "edge" if base_edge < local else "local"
        candidate_pref = "edge" if candidate_edge < local else "local"
        local_actual = r["actual_local_objective"]
        edge_actual = r["actual_objective"]
        tie = abs(local_actual - edge_actual) <= 1e-12
        realized_pref = "tie" if tie else ("edge" if edge_actual < local_actual else "local")
        output.append({
            "scenario_id": r["scenario_id"], "seed": r["seed"],
            "profile": r["profile"], "channel": r["channel"],
            "observation_age": r["observation_age"],
            "observation_quality": r["observation_quality"], "query_cost": r["query_cost"],
            "selected_action": r["selected_action"],
            "existing_predicted_local_objective": local,
            "frozen_snr_predicted_edge_objective": base_edge,
            "slot_aware_predicted_edge_objective": candidate_edge,
            "baseline_preferred_action": baseline_pref,
            "slot_aware_preferred_action": candidate_pref,
            "candidate_changes_preference": candidate_pref != baseline_pref,
            "realized_local_counterfactual_objective": local_actual,
            "realized_edge_counterfactual_objective": edge_actual,
            "realized_preferred_action": realized_pref,
            "candidate_preference_matches_realized_lower_cost": (
                False if tie else candidate_pref == realized_pref
            ),
            "baseline_preference_matches_realized_lower_cost": (
                False if tie else baseline_pref == realized_pref
            ),
            "realized_tie": tie,
        })
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty output table: {path}")
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def build_report(rows: list[dict[str, Any]], calibration: list[dict[str, Any]],
                 paired: list[dict[str, Any]], ranking: list[dict[str, Any]]) -> str:
    aggregate = {(r["group_type"], r["group_value"], r["predictor"]): r for r in calibration if r["row_type"] == "aggregate"}
    groups = [("overall", "all", "Overall"), ("channel", "good", "Good channel"),
              ("channel", "poor", "Poor channel"), ("profile", "A", "Profile A"),
              ("profile", "B", "Profile B"), ("selected_action", "local", "Selected Local"),
              ("selected_action", "edge", "Selected Edge")]
    lines = [
        "# Sprint 9: Slot-aware Edge prediction prototype",
        "",
        "## Scope and safeguards",
        "",
        "This is an offline prediction comparison on the 2,132 accepted queried Sprint 3 episodes. No task execution was rerun and the Information-Aware Agent, objective, and environment were not modified. The candidate used only each saved post-query Gaussian belief, the decision timestamp, task/public configuration, and independently seeded synthetic channel trajectories. Historical realized Edge outcomes were joined only after candidate predictions had been saved.",
        "",
        f"Each episode used 128 predictive trajectories ({128 * len(rows):,} total; exact total is recorded in execution_metadata.json). The current latent SNR was sampled from the saved post-query Gaussian belief at the decision time; later 10 ms values followed the existing AR(1) transition with rho=0.9 and stationary standard deviation 8 dB. Edge stages used slot-integrated rate, whole-byte accounting, stage ordering, the 10 s horizon, and existing query resource accounting. The candidate expected objective averages per-trajectory objective costs.",
        "",
        "## Predictive comparison",
        "",
        "| Group | Predictor | n | Mean predicted Edge success | Realized Edge success | Brier | Fixed-bin ECE | Mean predicted objective | Mean realized objective | Objective bias | Objective MAE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for typ, val, label in groups:
        for name, key in (("Frozen SNR", "frozen_snr"), ("Slot-aware", "slot_aware")):
            r = aggregate[(typ, val, key)]
            lines.append(
                f"| {label} | {name} | {r['n_episodes']} | {r['mean_predicted_success_probability']:.4f} | {r['actual_edge_success_rate']:.4f} | {r['brier_score']:.4f} | {r['mean_absolute_calibration_error_fixed_bins']:.4f} | {r['mean_predicted_edge_objective']:.4f} | {r['mean_realized_edge_objective']:.4f} | {r['mean_predicted_minus_realized_objective']:.4f} | {r['edge_objective_mae']:.4f} |"
            )
    lines.extend(["", "## Paired prediction-loss differences", "",
                  "Seed-level means were used as clusters (10 seeds), retaining within-seed repetitions caused by query cost and observation settings. Differences are candidate minus frozen-SNR, so negative values favor the candidate prediction loss. The 95% intervals use a two-sided Student-t critical value with 9 degrees of freedom. These are descriptive predictive comparisons, not policy treatment effects.",
                  "", "| Loss | Seed clusters | Mean paired difference | 95% t interval |", "|---|---:|---:|---:|"])
    for r in paired:
        lines.append(f"| {r['metric']} | {r['seed_clusters']} | {r['paired_mean_difference']:.6f} | [{r['ci95_lower_t_df9']:.6f}, {r['ci95_upper_t_df9']:.6f}] |")

    changed = [r for r in ranking if r["candidate_changes_preference"]]
    aligned = sum(bool(r["candidate_preference_matches_realized_lower_cost"]) for r in changed)
    all_aligned = sum(bool(r["candidate_preference_matches_realized_lower_cost"]) for r in ranking)
    ties = sum(bool(r["realized_tie"]) for r in ranking)
    lines.extend(["", "## Offline action-ranking diagnostic", "",
                  f"Replacing only the predicted Edge cost in the existing local-versus-edge ranking changes the preferred action in **{len(changed)}/{len(ranking)} episodes**. Among changed preferences, {aligned}/{len(changed)} match the lower-cost realized Local/Edge counterfactual (ties are not counted as matches). Across all episodes, {all_aligned}/{len(ranking)-ties} non-tied candidate preferences match the realized lower-cost alternative. This is hindsight diagnosis only; no new action was executed.",
                  "", "## Component error", "",
                  "Component signed errors and mean absolute errors, calibration-bin counts, and scenario-level action rankings are in the companion CSV files. The prediction comparison CSV retains the source scenario, seed, profile, channel, observation, query-cost, baseline prediction, candidate prediction, and existing realized counterfactual fields.",
                  "", "## Limitations", "",
                  "The queried subset is policy-selected and is not representative of all decisions or all tasks. The candidate conditions on the saved Gaussian posterior and uses 128 Monte Carlo trajectories, so episode-level Monte Carlo error remains. Sprint 8 outcome provenance is inherited, including its disclosed duplicate execution attempt for one of the 619 unique missing Edge branches; the accepted final 619-row artifact and previously verified outcomes are used as-is. The prototype does not establish causal policy improvement, real-world validity, or benefit from querying.",
                  "", "## Recommendation", ""])
    overall_base = aggregate[("overall", "all", "frozen_snr")]
    overall_cand = aggregate[("overall", "all", "slot_aware")]
    brier_better = overall_cand["brier_score"] < overall_base["brier_score"]
    mae_better = overall_cand["edge_objective_mae"] < overall_base["edge_objective_mae"]
    subgroup_brier = all(aggregate[(typ, val, "slot_aware")]["brier_score"] <= aggregate[(typ, val, "frozen_snr")]["brier_score"] + 0.02
                         for typ, val, _ in groups[1:])
    if brier_better and mae_better and subgroup_brier:
        verdict = "GO TO POLICY A/B"
        why = "Both overall Brier score and Edge-objective MAE improve, with no evaluated subgroup Brier regression above 0.02. A controlled policy evaluation is justified, but no policy benefit is established here."
    elif brier_better and mae_better:
        verdict = "REVISE"
        why = "Overall predictive losses improve but at least one subgroup calibration result warrants a targeted correction/check before policy evaluation."
    elif brier_better or mae_better:
        verdict = "REVISE"
        why = "Evidence is mixed because the candidate does not improve both overall deadline-probability and objective prediction errors."
    else:
        verdict = "STOP"
        why = "The candidate does not improve either overall Brier score or Edge-objective MAE over the accepted frozen-SNR baseline."
    lines.append(f"**{verdict}.** {why}")
    return "\n".join(lines) + "\n"


def main() -> int:
    start_wall = datetime.now(timezone.utc)
    start = time.perf_counter()
    generated = json.loads(GEN_META.read_text(encoding="utf-8"))
    predictions = read_unique(PRED_CSV)
    baseline = read_unique(S8_CSV)
    if len(predictions) != 2132 or set(predictions) != set(baseline):
        raise ValueError("Candidate prediction IDs do not exactly match the accepted 2,132-case comparison.")
    joined: list[dict[str, Any]] = []
    for sid, s8 in baseline.items():
        pred = predictions[sid]
        if int(pred["predictive_trajectories"]) != 128:
            raise ValueError(f"Unexpected trajectory count for {sid}.")
        actual_success = int(s8["actual_edge_deadline_met"] == "True")
        actual_objective = value(s8, "actual_edge_objective")
        components = {
            "deadline_penalty": value(s8, "actual_edge_deadline_penalty"),
            "latency": value(s8, "actual_edge_latency_contribution"),
            "energy": value(s8, "actual_edge_energy_contribution"),
            "communication": value(s8, "actual_edge_communication_contribution"),
        }
        basepred = predict_fields(s8, "frozen_snr")
        candpred = predict_fields(pred, "slot_aware")
        r: dict[str, Any] = {
            "scenario_id": sid,
            "seed": int(s8["seed"]), "task_index": int(s8["task_index"]),
            "profile": s8["profile"], "channel": s8["channel"],
            "observation_age": s8["observation_age"],
            "observation_quality": s8["observation_quality"],
            "query_cost": s8["query_cost"], "selected_action": s8["selected_action"],
            "actual_success": actual_success, "actual_completed": int(s8["actual_edge_completed"] == "True"),
            "actual_edge_status": s8["actual_edge_status"],
            "actual_objective": actual_objective,
            "actual_local_objective": value(s8, "actual_local_objective"),
            "predicted_local_objective": value(s8, "predicted_local_total_objective"),
            "baseline_probability": basepred["success_probability"],
            "baseline_objective": basepred["objective"],
            "candidate_probability": candpred["success_probability"],
            "candidate_objective": candpred["objective"],
            "candidate_completion_probability": float(pred["slot_aware_edge_completion_probability"]),
            "candidate_expected_latency_s": float(pred["slot_aware_expected_latency_s"]),
            "candidate_expected_device_energy_j": float(pred["slot_aware_expected_device_energy_j"]),
            "candidate_expected_communication_bytes": float(pred["slot_aware_expected_communication_bytes"]),
            "predictive_trajectories": 128,
            "actual_latency": value(s8, "actual_edge_latency_contribution"),
            "actual_energy": value(s8, "actual_edge_energy_contribution"),
            "actual_communication": value(s8, "actual_edge_communication_contribution"),
            "actual_deadline_penalty": components["deadline_penalty"],
        }
        for comp in ("deadline_penalty", "latency", "energy", "communication"):
            r[f"baseline_{comp}"] = basepred[comp]
            r[f"candidate_{comp}"] = candpred[comp]
            r[f"actual_{comp}"] = components[comp]
        joined.append(r)

    # Persist scenario-level candidate/reference/outcome comparison before summaries.
    comparison_fields = list(joined[0])
    with (OUT / "prediction_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=comparison_fields)
        w.writeheader()
        w.writerows(joined)

    calibration = calibration_rows(joined)
    paired = paired_seed_differences(joined)
    ranking = action_ranking(joined)
    write_csv(OUT / "calibration_comparison.csv", calibration)
    write_csv(OUT / "action_ranking_diagnostic.csv", ranking)
    report = build_report(joined, calibration, paired, ranking)
    (OUT / "sprint9_report.md").write_text(report, encoding="utf-8")
    elapsed = time.perf_counter() - start
    finish_wall = datetime.now(timezone.utc)
    tracked = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=True).stdout.strip()
    if tracked != "51312105a350894a51c723aa2955798ba58910aa":
        raise ValueError(f"Source commit mismatch: {tracked}")
    artifact_names = ["slot_aware_predictor.py", "evaluate_predictor.py", "candidate_predictions.csv",
                      "prediction_comparison.csv", "calibration_comparison.csv",
                      "action_ranking_diagnostic.csv", "sprint9_report.md", "prediction_generation_metadata.json"]
    artifact_hashes = {name: sha256(OUT / name) for name in artifact_names}
    meta = {
        "phase": "sprint9_slot_aware_prediction_evaluation",
        "source_commit": tracked,
        "working_tree_status_note": "Pre-existing untracked Sprint 1-8 result directories were present; tracked source files were unchanged.",
        "commands": [
            {"command": "python results/slot_aware_prediction_sprint9/slot_aware_predictor.py", "exit_status": 0,
             "elapsed_seconds": generated["prediction_elapsed_seconds"]},
            {"command": "python results/slot_aware_prediction_sprint9/evaluate_predictor.py", "exit_status": 0,
             "elapsed_seconds": elapsed},
        ],
        "start_time_utc": start_wall.isoformat(), "finish_time_utc": finish_wall.isoformat(),
        "evaluation_elapsed_seconds": elapsed,
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "input_hashes": {
            "sprint8_edge_prediction_comparison.csv": sha256(S8_CSV),
            "sprint3_raw_policy_results.csv": sha256(S3_RAW),
            "sprint3_pilot_config.toml": sha256(S3_CONFIG),
            "stage7_experiment.toml": sha256(S7_CONFIG),
            "default.toml": sha256(BASE_CONFIG),
            "generation_metadata": sha256(GEN_META),
        },
        "predictive_trajectories_per_episode": 128,
        "episode_count": len(joined), "total_predictive_trajectories": 128 * len(joined),
        "seed_clusters_for_paired_loss": len({r["seed"] for r in joined}),
        "paired_statistics": paired,
        "sprint8_actual_outcomes_reused": len(joined), "new_task_executions": 0,
        "candidate_seed_derivation": generated["seed_derivation"],
        "predictive_model_validation": generated["validation_checks"],
        "outputs": artifact_hashes,
        "source_provenance_note": "Sprint 8 accepted final unique 619-branch artifact reused; Sprint 8 metadata disclosed one duplicate execution attempt across failed/completed runs. No outcomes rerun in Sprint 9.",
    }
    (OUT / "execution_metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Compared episodes: {len(joined)}")
    for item in calibration:
        if item["group_type"] == "overall" and item["row_type"] == "aggregate":
            print(f"{item['predictor']}: Brier={item['brier_score']:.6f}; objective MAE={item['edge_objective_mae']:.6f}; bias={item['mean_predicted_minus_realized_objective']:.6f}")
    for item in paired:
        print(f"{item['metric']}: paired mean={item['paired_mean_difference']:.6f}; 95% CI=[{item['ci95_lower_t_df9']:.6f}, {item['ci95_upper_t_df9']:.6f}]")
    print(f"Action preference changes: {sum(bool(r['candidate_changes_preference']) for r in ranking)}")
    print(f"Elapsed seconds: {elapsed:.3f}")
    print(f"Saved outputs under {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
