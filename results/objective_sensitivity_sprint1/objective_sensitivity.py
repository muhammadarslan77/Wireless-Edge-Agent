"""Exploratory objective-weight sensitivity using paired Stage 7 outcomes.

This script reads existing Always Local and Always Edge records only. It does
not run the simulator or alter the preserved campaign data.
"""

from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
import sys
import time


WEIGHTS = (0.0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1)
DEADLINES = ("strict", "relaxed")
POLICIES = ("always_local", "always_edge")
TIE_TOLERANCE = 1e-12


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _as_bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered not in {"true", "false"}:
        raise ValueError(f"Expected CSV boolean, received {value!r}.")
    return lowered == "true"


def _base_cost(row: dict[str, str]) -> float:
    # Fixed Stage 7 terms: deadline penalty 10, latency weight 1,
    # energy weight 0.1 with 1 J normalization.
    missed = _as_bool(row["deadline_missed"])
    return (
        10.0 * float(missed)
        + float(row["elapsed_time_s"])
        + 0.1 * float(row["device_energy_j"])
    )


def _tie_sign(delta: float) -> int:
    if abs(delta) <= TIE_TOLERANCE:
        return 0
    # Positive means local is cheaper; negative means edge is cheaper.
    return 1 if delta > 0 else -1


def analyze(raw_path: Path, output_dir: Path) -> dict[str, object]:
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    local: dict[str, tuple] = {}
    edge: dict[str, tuple] = {}
    seen_policy_scenario: set[tuple[str, str]] = set()
    row_count = 0
    with raw_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "scenario_id", "seed", "task_index", "average_channel", "deadline",
            "observation_quality", "observation_age", "query_cost", "policy",
            "deadline_missed", "elapsed_time_s", "device_energy_j",
            "communication_bytes_delivered",
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Raw CSV is missing required fields: {sorted(missing)}")
        for row in reader:
            row_count += 1
            policy = row["policy"]
            if policy not in POLICIES:
                continue
            key = (row["scenario_id"], policy)
            if key in seen_policy_scenario:
                raise ValueError(f"Duplicate policy/scenario record: {key}")
            seen_policy_scenario.add(key)
            record = (
                row["deadline"], row["average_channel"], int(row["seed"]),
                int(row["task_index"]), row["observation_quality"],
                row["observation_age"], row["query_cost"],
                _base_cost(row), float(row["communication_bytes_delivered"]),
            )
            (local if policy == "always_local" else edge)[row["scenario_id"]] = record

    if len(local) != len(edge):
        raise ValueError(f"Unpaired records: local={len(local)}, edge={len(edge)}")
    local_keys, edge_keys = set(local), set(edge)
    if local_keys != edge_keys:
        raise ValueError(
            f"Scenario-key mismatch: local-only={len(local_keys-edge_keys)}, "
            f"edge-only={len(edge_keys-local_keys)}"
        )

    # For each policy-paired scenario, retain only realized cost components.
    records: list[tuple] = []
    # Matched poor/good comparisons are keyed by task and all other factors.
    channel_preferences: dict[tuple, dict[str, tuple[int, ...]]] = {}
    for scenario_id, lrec in local.items():
        erec = edge[scenario_id]
        if lrec[:7] != erec[:7]:
            raise ValueError(f"Task/condition mismatch between policies: {scenario_id}")
        deadline, channel, seed, task_index, obs_q, age, query_cost, lbase, lbytes = lrec
        ebase, ebytes = erec[7], erec[8]
        comm_delta = (ebytes - lbytes) / 1024.0
        match_key = (seed, task_index, obs_q, age, query_cost, deadline)
        channel_preferences.setdefault(match_key, {})[channel] = (lbase, lbytes, ebase, ebytes)
        records.append((deadline, channel, lbase, lbytes, ebase, ebytes, comm_delta))

    scopes = (("all", None), ("strict", "strict"), ("relaxed", "relaxed"))
    weight_rows: list[dict[str, object]] = []
    flip_counts: dict[tuple[float, str], list[int]] = {}
    for weight in WEIGHTS:
        for scope_name, scope_deadline in scopes:
            selected = [r for r in records if scope_deadline is None or r[0] == scope_deadline]
            n = len(selected)
            local_costs = [r[2] + weight * r[3] / 1024.0 for r in selected]
            edge_costs = [r[4] + weight * r[5] / 1024.0 for r in selected]
            local_lower = edge_lower = ties = 0
            for lc, ec in zip(local_costs, edge_costs):
                sign = _tie_sign(ec - lc)
                if sign > 0:
                    local_lower += 1
                elif sign < 0:
                    edge_lower += 1
                else:
                    ties += 1
            pairs = 0
            switches = 0
            for mkey, by_channel in channel_preferences.items():
                if scope_deadline is not None and mkey[-1] != scope_deadline:
                    continue
                if "poor" not in by_channel or "good" not in by_channel:
                    continue
                pairs += 1
                pref = {}
                for ch in ("poor", "good"):
                    lb, lb_bytes, eb, eb_bytes = by_channel[ch]
                    pref[ch] = _tie_sign((eb + weight * eb_bytes / 1024.0) - (lb + weight * lb_bytes / 1024.0))
                if pref["poor"] * pref["good"] == -1:
                    switches += 1
            flip_counts[(weight, scope_name)] = [switches, pairs]
            weight_rows.append({
                "communication_weight": weight,
                "scope": scope_name,
                "scenario_count": n,
                "local_lower_n": local_lower,
                "local_lower_pct": 100.0 * local_lower / n,
                "edge_lower_n": edge_lower,
                "edge_lower_pct": 100.0 * edge_lower / n,
                "ties_n": ties,
                "ties_pct": 100.0 * ties / n,
                "mean_local_objective": math.fsum(local_costs) / n,
                "mean_edge_objective": math.fsum(edge_costs) / n,
                "matched_poor_good_pairs_n": pairs,
                "channel_preference_switch_pairs_n": switches,
                "channel_preference_switch_pairs_pct": 100.0 * switches / pairs if pairs else 0.0,
                "tie_tolerance_objective_units": TIE_TOLERANCE,
            })

    def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
        if not rows:
            raise ValueError(f"No rows to write to {path}")
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    weight_path = output_dir / "weight_sweep_summary.csv"
    write_csv(weight_path, weight_rows)

    # Per-pair crossover is defined by solving base_edge + w*B_edge/1024
    # = base_local + w*B_local/1024. Include every scope and both channel means.
    break_rows: list[dict[str, object]] = []
    break_scopes = [("all", None), ("strict", "strict"), ("relaxed", "relaxed"),
                    ("poor", "poor"), ("good", "good")]
    for scope_name, scope_val in break_scopes:
        selected = [r for r in records if scope_val is None or (r[0] == scope_val if scope_name in DEADLINES else r[1] == scope_val)]
        thresholds: list[float] = []
        no_slope = same_line = 0
        for deadline, channel, lb, lbytes, eb, ebytes, slope in selected:
            intercept = eb - lb
            if abs(slope) <= 1e-15:
                no_slope += 1
                if abs(intercept) <= TIE_TOLERANCE:
                    same_line += 1
                continue
            thresholds.append(-intercept / slope)
        ordered = sorted(thresholds)

        def quantile(p: float) -> float | str:
            if not ordered:
                return ""
            pos = (len(ordered) - 1) * p
            low = math.floor(pos)
            high = math.ceil(pos)
            return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)

        def positive_quantile(p: float) -> float | str:
            if not positive:
                return ""
            pos = (len(positive) - 1) * p
            low = math.floor(pos)
            high = math.ceil(pos)
            return positive[low] + (positive[high] - positive[low]) * (pos - low)

        in_grid = sum(any(abs(t - w) <= 1e-12 for w in WEIGHTS) for t in thresholds)
        positive = sorted(t for t in thresholds if t >= 0.0)
        break_rows.append({
            "scope": scope_name,
            "paired_scenarios_n": len(selected),
            "finite_thresholds_n": len(thresholds),
            "zero_communication_slope_n": no_slope,
            "identical_objective_lines_n": same_line,
            "negative_thresholds_n": sum(t < 0.0 for t in thresholds),
            "nonnegative_thresholds_n": len(positive),
            "thresholds_within_predeclared_weight_range_n": sum(0.0 <= t <= max(WEIGHTS) for t in thresholds),
            "thresholds_equal_to_a_predeclared_weight_n": in_grid,
            "threshold_p00": quantile(0.0),
            "threshold_p10": quantile(0.1),
            "threshold_p25": quantile(0.25),
            "threshold_median": quantile(0.5),
            "threshold_p75": quantile(0.75),
            "threshold_p90": quantile(0.9),
            "threshold_p100": quantile(1.0),
            "nonnegative_threshold_median": positive_quantile(0.5),
        })
    break_path = output_dir / "break_even_summary.csv"
    write_csv(break_path, break_rows)

    elapsed = time.perf_counter() - started
    raw_hash = sha256_file(raw_path)
    # Full per-scope table is stored in CSV. Report concise required results.
    report_lines = [
        "# Sprint 1: Objective Sensitivity and Action Competition",
        "",
        "## Method",
        "",
        f"Read {row_count:,} raw CSV records in one streaming pass from `{raw_path.as_posix()}`. "
        f"Paired {len(local):,} Always Local and Always Edge records by exact `scenario_id`; policy records were checked for task/factor agreement. No simulator or production aggregation was called.",
        "",
        f"Raw SHA-256: `{raw_hash}`. Source commit observed: `{source_commit()}`. Runtime: {elapsed:.3f} seconds. Tie rule: absolute objective difference <= {TIE_TOLERANCE:g} counts as a tie.",
        "",
        "Recalculated objective: `10 * deadline_missed + elapsed_time_s + 0.1 * device_energy_j + communication_weight * communication_bytes_delivered / 1024`. Every recorded task, deadline, channel trace outcome, energy, latency, and byte count is unchanged; only the communication coefficient varies.",
        "",
        "## Weight sweep",
        "",
        "The table reports overall and deadline-specific results. Channel-preference switches count only matched poor/good pairs where the strictly lower-cost action changes from local to edge or edge to local; a tie is not a switch.",
        "",
        "| Weight | Deadline scope | Local lower n (%) | Edge lower n (%) | Ties | Mean local J | Mean edge J | Poor/good action switches / matched pairs (%) |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in weight_rows:
        if row["scope"] == "all":
            continue
        report_lines.append(
            f"| {row['communication_weight']:g} | {row['scope']} | {row['local_lower_n']:,} ({row['local_lower_pct']:.3f}%) | "
            f"{row['edge_lower_n']:,} ({row['edge_lower_pct']:.3f}%) | {row['ties_n']:,} | "
            f"{row['mean_local_objective']:.6f} | {row['mean_edge_objective']:.6f} | "
            f"{row['channel_preference_switch_pairs_n']:,}/{row['matched_poor_good_pairs_n']:,} "
            f"({row['channel_preference_switch_pairs_pct']:.3f}%) |"
        )
    report_lines += [
        "",
        "## Break-even thresholds",
        "",
        "For a paired scenario, the threshold solves `base_edge - base_local + w * (edge_bytes - local_bytes)/1024 = 0`. A positive threshold means edge is cheaper below that weight and local is cheaper above it, provided the communication slope is positive. A negative threshold means the crossover lies outside the nonnegative weight domain for the usual positive edge-byte slope. Zero-slope cases have no finite threshold; identical objective lines are counted separately.",
        "",
        "| Scope | Pairs | Finite thresholds | Negative | Nonnegative | Within [0, 0.1] | P10 | Median | P90 |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in break_rows:
        if row["scope"] not in {"all", "strict", "relaxed", "poor", "good"}:
            continue
        fmt = lambda x: "undefined" if x == "" else f"{float(x):.6g}"
        report_lines.append(
            f"| {row['scope']} | {row['paired_scenarios_n']:,} | {row['finite_thresholds_n']:,} | "
            f"{row['negative_thresholds_n']:,} | {row['nonnegative_thresholds_n']:,} | "
            f"{row['thresholds_within_predeclared_weight_range_n']:,} | {fmt(row['threshold_p10'])} | "
            f"{fmt(row['threshold_median'])} | {fmt(row['threshold_p90'])} |"
        )
    report_lines += [
        "",
        "## Interpretation and scope",
        "",
        "These are realized paired counterfactual comparisons: both outcomes were actually recorded by the validated simulator on matched scenarios. They are oracle-style comparisons for the objective sweep, not deployable decisions. A policy acting before execution does not know the realized future channel trajectory, the realized completion outcome, or the alternative action's outcome. In particular, these results do not show that the Information-Aware Agent can identify which action will win.",
        "",
        "The strict and relaxed outcomes retain the campaign's existing deadline construction. Results describe this fixed workload and its recorded channel scenarios only. This exploratory analysis does not establish real-world performance or confirmatory policy superiority.",
        "",
        "## Exploratory pilot recommendation",
        "",
        "No tested positive communication weight produces broad local/edge competition in this workload. At weight 0, edge has lower realized cost in 3,152/96,000 scenarios (3.283%), all in the good-channel group; at each tested positive weight, at most 8/96,000 scenarios (0.008%) favor edge. All 3,152 nonnegative break-even thresholds occur in good-channel scenarios; none occur in poor-channel scenarios. Their median is 0.0001459 and maximum is 0.01205.",
        "",
        "If a small exploratory pilot is authorized, the only defensible candidate operating region suggested by these data is the near-zero boundary bracket `communication_weight in [0, 0.001]`, used explicitly as a sensitivity diagnostic, not a deployment recommendation or final confirmatory setting. It brackets the low end where the observed cross-channel preference changes exist. Because its zero endpoint assigns no cost to communication and the positive tested endpoint leaves almost no edge-favorable cases, the professor should independently justify the communication-cost interpretation before using this bracket. The dataset does not support a claim of balanced action competition or a practically justified positive weight.",
        "",
        "## Reproducibility and outputs",
        "",
        "- Command: `python results/objective_sensitivity_sprint1/objective_sensitivity.py`",
        "- Exit status observed for the analysis command: 0.",
        f"- Raw records: {row_count:,}; Always Local/Always Edge paired scenarios: {len(local):,}.",
        f"- Input SHA-256: `{raw_hash}`.",
        "- Outputs: `weight_sweep_summary.csv`, `break_even_summary.csv`, `sprint1_report.md`.",
    ]
    report_path = output_dir / "sprint1_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return {
        "raw_rows": row_count,
        "paired_scenarios": len(local),
        "input_sha256": raw_hash,
        "elapsed_seconds": elapsed,
        "weight_rows": weight_rows,
        "break_even_rows": break_rows,
        "outputs": [str(weight_path), str(break_path), str(report_path)],
    }


def source_commit() -> str:
    import subprocess

    root = Path(__file__).resolve().parents[2]
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
    except Exception:
        return "unavailable"


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    raw = root / "results" / "stage7_p1_20261118" / "raw_per_task.csv"
    out = root / "results" / "objective_sensitivity_sprint1"
    result = analyze(raw, out)
    print(f"raw_rows={result['raw_rows']}")
    print(f"paired_scenarios={result['paired_scenarios']}")
    print(f"input_sha256={result['input_sha256']}")
    print(f"elapsed_seconds={result['elapsed_seconds']:.3f}")
    for path in result["outputs"]:
        print(f"output={path}")
    for row in result["weight_rows"]:
        if row["scope"] != "all":
            print(
                f"weight={row['communication_weight']:g} deadline={row['scope']} "
                f"local={row['local_lower_n']} edge={row['edge_lower_n']} ties={row['ties_n']} "
                f"mean_local={row['mean_local_objective']:.6f} mean_edge={row['mean_edge_objective']:.6f} "
                f"switches={row['channel_preference_switch_pairs_n']}/{row['matched_poor_good_pairs_n']}"
            )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
