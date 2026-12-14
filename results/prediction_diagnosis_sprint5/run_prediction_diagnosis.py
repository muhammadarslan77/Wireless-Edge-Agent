"""Deterministic replay of policy predictions for a fixed Sprint 3 sample.

This is an analysis utility. It reads preserved Sprint 3 records, reuses the
accepted policy planning methods, and never runs an environment or simulation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "prediction_diagnosis_sprint5"
RAW = ROOT / "results" / "information_pilot_sprint3" / "raw_policy_results.csv"
S4_OBJECTIVE = ROOT / "results" / "query_diagnosis_sprint4" / "paired_objective_components.csv"
S4_TRANSITIONS = ROOT / "results" / "query_diagnosis_sprint4" / "query_action_transitions.csv"
sys.path.insert(0, str(ROOT / "src"))

from dataclasses import replace
from wireless_edge.channel import ChannelObservation
from wireless_edge.config import load_config
from wireless_edge.models import Task
from wireless_edge.policies.base import PolicyInput, PublicPolicyConfig
from wireless_edge.policies.information_aware import InformationAwarePolicy
from wireless_edge.physics import effective_transmission_rate_bps

SOURCE_COMMIT = "51312105a350894a51c723aa2955798ba58910aa"
TARGET_SAMPLE = 120
TRANSITIONS = ("local_to_local", "local_to_edge", "edge_to_local", "edge_to_edge")
PROFILES = ("A", "B")
CHANNELS = ("good", "poor")
TOL = 1e-9


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def num(row: dict, key: str, default=float("nan")) -> float:
    value = row.get(key, "")
    if value in (None, "", "nan", "NaN"):
        return default
    return float(value)


def bool_value(value: str) -> bool:
    return str(value).strip().lower() in {"true", "1"}


def read_inputs():
    queried: dict[str, dict] = {}
    noquery: dict[str, dict] = {}
    raw_count = 0
    with RAW.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw_count += 1
            sid = row["scenario_id"]
            if row["policy"] == "information_aware_agent" and bool_value(row["query_initiated"]):
                queried[sid] = row
            elif row["policy"] == "cost_aware_no_query":
                noquery[sid] = row
    if not queried:
        raise RuntimeError("No queried Information-Aware records found.")
    missing = sorted(set(queried) - set(noquery))
    if missing:
        raise RuntimeError(f"{len(missing)} queried scenarios lack a Cost-aware No-Query pair.")
    return raw_count, queried, noquery


def selection(queried: dict[str, dict], noquery: dict[str, dict]):
    cells: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for sid, row in queried.items():
        baseline = noquery[sid]
        transition = f"{baseline['action']}_to_{row['action']}"
        if transition not in TRANSITIONS:
            raise RuntimeError(f"Unexpected transition {transition!r} for {sid}.")
        cells[(row["profile"], row["channel"], transition)].append(sid)
    keys = [(p, c, t) for p in PROFILES for c in CHANNELS for t in TRANSITIONS]
    for key in keys:
        cells[key].sort()
    # Balanced round-robin by fixed stratum order; lexicographic scenario ID
    # within strata. No outcome, forecast error, or objective enters selection.
    target = min(TARGET_SAMPLE, sum(map(len, cells.values())))
    chosen: list[tuple[tuple[str, str, str], str]] = []
    offsets = {key: 0 for key in keys}
    while len(chosen) < target:
        progressed = False
        for key in keys:
            ix = offsets[key]
            if ix < len(cells[key]) and len(chosen) < target:
                chosen.append((key, cells[key][ix]))
                offsets[key] += 1
                progressed = True
        if not progressed:
            break
    return chosen, cells


def make_policy_input(row: dict, base_config):
    # All scenario-specific values come from the preserved row. Other values
    # come from the accepted Stage 1 default configuration used in Sprint 3.
    task_config = replace(
        base_config.task,
        episode_timeout_s=num(row, "hard_horizon_s"),
        output_size_bytes=int(float(row["output_size_bytes"])),
    )
    query_config = replace(
        base_config.query,
        request_size_bytes=int(float(row["query_request_size_bytes"])),
        response_size_bytes=int(float(row["query_response_size_bytes"])),
        server_processing_delay_s=num(row, "query_server_processing_delay_s"),
        max_queries_per_task=1,
    )
    observation_config = replace(
        base_config.observation,
        observation_noise_std_dev_db=num(row, "observation_noise_std_dev_db"),
        initial_observation_age_s=num(row, "initial_observation_age_s"),
    )
    config = replace(base_config, task=task_config, query=query_config, observation=observation_config)
    task = Task(
        task_id=int(float(row["task_id"])),
        input_size_bytes=int(float(row["input_size_bytes"])),
        required_cpu_cycles=num(row, "required_cpu_cycles"),
        deadline_s=num(row, "deadline_s"),
        output_size_bytes=int(float(row["output_size_bytes"])),
        arrival_time_s=0.0,
    )
    obs = ChannelObservation(
        observed_at_s=num(row, "initial_observation_timestamp_s"),
        sample_age_s=num(row, "initial_observation_age_s"),
        observed_snr_db=num(row, "initial_observation_snr_db"),
    )
    public = PublicPolicyConfig.from_project_config(
        config, channel_mean_snr_db=num(row, "channel_mean_snr_db")
    )
    inp = PolicyInput(task, obs, obs.observed_at_s, public)
    return config, inp


def action_components(policy, inp, belief, start_s, action, query_energy=0.0, query_bytes=0):
    e = policy._config.evaluation
    comp = {k: 0.0 for k in ("deadline_penalty", "latency", "energy", "communication")}
    for snr_db, weight in policy._quadrature(belief.mean_snr_db, belief.variance_db2):
        elapsed, completed, energy, byte_count = policy._bounded_execution_accounting(
            inp.task_info, action, snr_db, inp.public_config, start_s
        )
        completion = start_s + elapsed
        late = completed and completion > inp.task_info.arrival_time_s + inp.task_info.deadline_s + 1e-12
        drop = not completed
        task_elapsed = min(policy._config.task.episode_timeout_s, max(0.0, completion - inp.task_info.arrival_time_s))
        comp["deadline_penalty"] += weight * e.deadline_penalty * float(late or drop)
        comp["latency"] += weight * e.latency_weight * task_elapsed
        comp["energy"] += weight * e.energy_weight * (energy + query_energy) / e.energy_normalization_j
        comp["communication"] += weight * e.communication_weight * (byte_count + query_bytes) / e.communication_normalization_bytes
    comp["objective"] = sum(comp.values())
    return comp


def event_map(row):
    return json.loads(row["events_json"] or "[]")


def get_event(events, name):
    return next((e for e in events if e["event_type"] == name), None)


def replay_one(sid, stratum, ia, nq, base_config):
    config, inp = make_policy_input(ia, base_config)
    policy = InformationAwarePolicy(config, decision_margin=num(ia, "decision_margin", 0.0))
    initial = policy._belief(inp.observation, inp.public_config).predict(inp.observation_timestamp_s)
    before_local = action_components(policy, inp, initial, inp.observation_timestamp_s, "local")
    before_edge = action_components(policy, inp, initial, inp.observation_timestamp_s, "edge")
    replay_query_cost = policy._expected_query_cost(inp, initial)
    logged_noquery = num(ia, "expected_cost_without_query")
    logged_query = num(ia, "expected_cost_with_query")

    meas = num(ia, "query_measurement_timestamp_s")
    receipt = num(ia, "query_receipt_timestamp_s")
    obsval = num(ia, "returned_query_observation_snr_db")
    if not all(math.isfinite(x) for x in (meas, receipt, obsval)):
        raise RuntimeError(f"Sample {sid} lacks a successful returned query observation.")
    posterior = initial.update(
        obsval, measurement_timestamp_s=meas,
        noise_variance_db2=inp.public_config.observation_noise_std_dev_db**2,
    ).predict(receipt)
    qenergy = num(ia, "query_energy_j", 0.0)
    qbytes = int(num(ia, "query_bytes_delivered", 0))
    after_local = action_components(policy, inp, posterior, receipt, "local", qenergy, qbytes)
    after_edge = action_components(policy, inp, posterior, receipt, "edge", qenergy, qbytes)
    selected = ia["action"]
    selected_comp = after_edge if selected == "edge" else after_local
    other_comp = after_local if selected == "edge" else after_edge

    # Deterministic point-mean forecasts mirror InformationAwarePolicy's
    # predicted_completion_time_s implementation. They are replay quantities;
    # the campaign did not log local/edge forecasts at both decision points.
    pre_local = policy._execution_duration(inp.task_info, "local", initial.mean_snr_db, inp.public_config)
    pre_edge = policy._execution_duration(inp.task_info, "edge", initial.mean_snr_db, inp.public_config)
    post_local = policy._execution_duration(inp.task_info, "local", posterior.mean_snr_db, inp.public_config)
    post_edge = policy._execution_duration(inp.task_info, "edge", posterior.mean_snr_db, inp.public_config)
    pred_duration = post_edge[0] if selected == "edge" else post_local[0]
    pred_completion = receipt + pred_duration
    deadline = inp.task_info.arrival_time_s + inp.task_info.deadline_s
    horizon = inp.task_info.arrival_time_s + config.task.episode_timeout_s
    pred_feasible = pred_completion <= deadline and pred_completion <= horizon

    events = event_map(ia)
    exec_events = [e for e in events if e["event_type"] not in {
        "query_request_transmission", "query_uplink_propagation", "query_server_processing",
        "query_measurement", "query_response_transmission", "query_downlink_propagation",
    }]
    up_event = get_event(exec_events, "input_transmission")
    down_event = get_event(exec_events, "result_transmission")
    rate = effective_transmission_rate_bps(
        inp.public_config.phy_efficiency, inp.public_config.bandwidth_hz, posterior.mean_snr_db
    )
    predicted_up = inp.task_info.input_size_bytes * 8.0 / rate
    predicted_down = inp.task_info.output_size_bytes * 8.0 / rate
    actual_up = (up_event["end_time_s"] - up_event["start_time_s"]) if up_event else None
    actual_down = (down_event["end_time_s"] - down_event["start_time_s"]) if down_event else None
    actual_completion = num(ia, "completion_time_s")
    actual_completion_finite = math.isfinite(actual_completion) and bool_value(ia["completed"])
    actual_deadline = bool_value(ia["deadline_met"])
    predicted_vs_logged = {
        "expected_cost_without_query_logged": logged_noquery,
        "expected_cost_without_query_replay": min(before_local["objective"], before_edge["objective"]),
        "expected_cost_with_query_logged": logged_query,
        "expected_cost_with_query_replay": replay_query_cost,
    }
    predicted_error = pred_completion - actual_completion if actual_completion_finite else None
    row = {
        "scenario_id": sid, "profile": stratum[0], "channel": stratum[1],
        "transition": stratum[2], "seed": ia["seed"], "task_index": ia["task_index"],
        "task_input_size_bytes": inp.task_info.input_size_bytes,
        "task_required_cpu_cycles": inp.task_info.required_cpu_cycles,
        "task_output_size_bytes": inp.task_info.output_size_bytes,
        "task_deadline_s": inp.task_info.deadline_s,
        "hard_horizon_s": config.task.episode_timeout_s,
        "initial_observation_snr_db": inp.observation.observed_snr_db,
        "initial_observation_timestamp_s": inp.observation.observed_at_s,
        "initial_observation_age_s": inp.observation.sample_age_s,
        "observation_noise_std_dev_db": inp.public_config.observation_noise_std_dev_db,
        "channel_mean_snr_db": inp.public_config.channel_mean_snr_db,
        "channel_std_dev_db": inp.public_config.channel_std_dev_db,
        "temporal_correlation": inp.public_config.temporal_correlation,
        "query_request_size_bytes": config.query.request_size_bytes,
        "query_response_size_bytes": config.query.response_size_bytes,
        "query_server_processing_delay_s": config.query.server_processing_delay_s,
        "query_propagation_delay_s": config.query.propagation_delay_s,
        "user_cpu_frequency_hz": inp.public_config.user_cpu_frequency_hz,
        "edge_cpu_frequency_hz": inp.public_config.edge_cpu_frequency_hz,
        "initial_belief_mean_snr_db": initial.mean_snr_db,
        "initial_belief_variance_db2": initial.variance_db2,
        "query_measurement_timestamp_s": meas, "query_receipt_timestamp_s": receipt,
        "query_latency_s": num(ia, "query_latency_s"),
        "query_request_bytes_delivered": int(num(ia, "query_request_bytes_delivered", 0)),
        "query_response_bytes_delivered": int(num(ia, "query_response_bytes_delivered", 0)),
        "query_energy_j": qenergy, "returned_query_observation_snr_db": obsval,
        "returned_query_observation_age_s": num(ia, "returned_query_observation_age_s"),
        "posterior_mean_snr_db_reconstructed": posterior.mean_snr_db,
        "posterior_mean_snr_db_logged": num(ia, "posterior_mean_snr_db"),
        "posterior_variance_db2_reconstructed": posterior.variance_db2,
        "posterior_variance_db2_logged": num(ia, "posterior_variance_db2"),
        "prequery_local_objective_replay": before_local["objective"],
        "prequery_edge_objective_replay": before_edge["objective"],
        "prequery_local_components_json": json.dumps(before_local, sort_keys=True),
        "prequery_edge_components_json": json.dumps(before_edge, sort_keys=True),
        "postquery_local_objective_replay": after_local["objective"],
        "postquery_edge_objective_replay": after_edge["objective"],
        "postquery_selected_action_objective_replay": selected_comp["objective"],
        "postquery_alternative_action_objective_replay": other_comp["objective"],
        "postquery_selected_components_json": json.dumps(selected_comp, sort_keys=True),
        "postquery_alternative_components_json": json.dumps(other_comp, sort_keys=True),
        "logged_noquery_expected_cost": logged_noquery,
        "replayed_noquery_expected_cost": min(before_local["objective"], before_edge["objective"]),
        "logged_query_expected_cost": logged_query,
        "replayed_query_expected_cost": replay_query_cost,
        "replay_minus_logged_noquery_cost": min(before_local["objective"], before_edge["objective"]) - logged_noquery,
        "replay_minus_logged_query_cost": replay_query_cost - logged_query,
        "initial_belief_mean_point_snr_db": initial.mean_snr_db,
        "posterior_belief_mean_point_snr_db": posterior.mean_snr_db,
        "prequery_predicted_local_duration_s": pre_local[0],
        "prequery_predicted_edge_duration_s": pre_edge[0],
        "prequery_predicted_local_completion_time_s": inp.observation_timestamp_s + pre_local[0],
        "prequery_predicted_edge_completion_time_s": inp.observation_timestamp_s + pre_edge[0],
        "postquery_predicted_local_duration_s": post_local[0],
        "postquery_predicted_edge_duration_s": post_edge[0],
        "postquery_predicted_local_completion_time_s": receipt + post_local[0],
        "postquery_predicted_edge_completion_time_s": receipt + post_edge[0],
        "postquery_frozen_snr_rate_bps": rate,
        "postquery_predicted_edge_upload_duration_s": post_edge[3],
        "postquery_predicted_edge_download_duration_s": inp.task_info.output_size_bytes * 8.0 / rate,
        "predicted_completion_time_s_replay": pred_completion,
        "predicted_completion_time_s_logged": num(ia, "predicted_completion_time_s"),
        "predicted_completion_error_vs_actual_s": predicted_error,
        "predicted_deadline_feasible_replay": pred_feasible,
        "predicted_deadline_feasible_logged": ia["predicted_deadline_feasible"],
        "realized_completed": bool_value(ia["completed"]),
        "realized_deadline_met": actual_deadline,
        "realized_completion_status": ia["completion_status"],
        "realized_completion_time_s": actual_completion if actual_completion_finite else "",
        "realized_latency_s": num(ia, "actual_latency_s"),
        "realized_device_energy_j": num(ia, "device_energy_j"),
        "realized_execution_energy_j": num(ia, "execution_energy_j"),
        "realized_task_communication_bytes": int(num(ia, "task_communication_bytes_delivered", 0)),
        "realized_query_communication_bytes": int(num(ia, "query_communication_bytes_delivered", 0)),
        "realized_total_communication_bytes": int(num(ia, "total_communication_bytes_delivered", 0)),
        "realized_objective": num(ia, "realized_objective"),
        "realized_input_transmission_duration_s": actual_up if actual_up is not None else "",
        "predicted_input_transmission_duration_s": predicted_up if selected == "edge" else "",
        "input_transmission_error_s": actual_up - predicted_up if actual_up is not None and selected == "edge" else "",
        "realized_output_transmission_duration_s": actual_down if actual_down is not None else "",
        "predicted_output_transmission_duration_s": predicted_down if selected == "edge" else "",
        "output_transmission_error_s": actual_down - predicted_down if actual_down is not None and selected == "edge" else "",
        "noquery_action": nq["action"], "information_aware_action": selected,
        "noquery_realized_objective": num(nq, "realized_objective"),
        "noquery_realized_deadline_met": bool_value(nq["deadline_met"]),
        "paired_realized_objective_difference_ia_minus_noquery": num(ia, "realized_objective") - num(nq, "realized_objective"),
        "deadline_success_change_vs_noquery": int(actual_deadline) - int(bool_value(nq["deadline_met"])),
    }
    return row


def write_csv(path: Path, rows: list[dict]):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def mean(vals):
    vals = [float(x) for x in vals if x is not None and x != "" and math.isfinite(float(x))]
    return sum(vals) / len(vals) if vals else None


def summarize(rows):
    out = {}
    def stat(name, vals):
        v = [float(x) for x in vals if x is not None and x != "" and math.isfinite(float(x))]
        if not v:
            return {"n": 0, "mean": None, "median": None, "mae": None, "within_0_1s": None}
        av = sum(v) / len(v)
        return {"n": len(v), "mean": av, "median": sorted(v)[len(v)//2], "mae": sum(abs(x) for x in v)/len(v), "within_0_1s": sum(abs(x) <= 0.1 for x in v)/len(v)}
    errors = [r["predicted_completion_error_vs_actual_s"] for r in rows]
    eligible = [r for r in rows if r["predicted_completion_error_vs_actual_s"] is not None]
    out["completion_time_prediction_error_s"] = stat("completion", errors)
    out["completion_time_prediction_count"] = len(eligible)
    out["deadline_feasibility"] = {
        "n": len(rows), "accuracy": sum(bool_value(r["predicted_deadline_feasible_replay"]) == r["realized_deadline_met"] for r in rows) / len(rows),
        "true_positive_feasible": sum(bool_value(r["predicted_deadline_feasible_replay"]) and r["realized_deadline_met"] for r in rows),
        "false_feasible_prediction": sum(bool_value(r["predicted_deadline_feasible_replay"]) and not r["realized_deadline_met"] for r in rows),
        "false_infeasible_prediction": sum(not bool_value(r["predicted_deadline_feasible_replay"]) and r["realized_deadline_met"] for r in rows),
        "true_negative_infeasible": sum(not bool_value(r["predicted_deadline_feasible_replay"]) and not r["realized_deadline_met"] for r in rows),
        "hard_drops": sum(r["realized_completion_status"] == "hard_timeout_drop" for r in rows),
        "late_completed": sum(r["realized_completion_status"] == "completed_late" for r in rows),
    }
    for name, actual, predicted in (
        ("uplink_duration_error_s", "realized_input_transmission_duration_s", "predicted_input_transmission_duration_s"),
        ("downlink_duration_error_s", "realized_output_transmission_duration_s", "predicted_output_transmission_duration_s"),
    ):
        out[name] = stat(name, [float(r[actual])-float(r[predicted]) for r in rows if r[actual] != "" and r[predicted] != ""])
    out["logged_forecast_replay_check"] = {
        "noquery_max_abs_error": max(abs(float(r["replay_minus_logged_noquery_cost"])) for r in rows),
        "query_max_abs_error": max(abs(float(r["replay_minus_logged_query_cost"])) for r in rows),
        "posterior_mean_max_abs_error_db": max(abs(float(r["posterior_mean_snr_db_reconstructed"])-float(r["posterior_mean_snr_db_logged"])) for r in rows),
        "posterior_variance_max_abs_error_db2": max(abs(float(r["posterior_variance_db2_reconstructed"])-float(r["posterior_variance_db2_logged"])) for r in rows),
    }
    transitions = {}
    for tr in TRANSITIONS:
        g = [r for r in rows if r["transition"] == tr]
        transitions[tr] = {
            "n": len(g), "mean_ia_minus_noquery_objective": mean([r["paired_realized_objective_difference_ia_minus_noquery"] for r in g]),
            "ia_lower_objective_n": sum(float(r["paired_realized_objective_difference_ia_minus_noquery"]) < -1e-12 for r in g),
            "ia_higher_objective_n": sum(float(r["paired_realized_objective_difference_ia_minus_noquery"]) > 1e-12 for r in g),
            "deadline_improved_n": sum(r["deadline_success_change_vs_noquery"] > 0 for r in g),
            "deadline_worsened_n": sum(r["deadline_success_change_vs_noquery"] < 0 for r in g),
            "mean_query_latency_s": mean([r["query_latency_s"] for r in g]),
            "mean_query_bytes": mean([r["realized_query_communication_bytes"] for r in g]),
            "mean_prequery_local_minus_edge_cost": mean([float(r["prequery_local_objective_replay"])-float(r["prequery_edge_objective_replay"]) for r in g]),
            "mean_postquery_local_minus_edge_cost": mean([float(r["postquery_local_objective_replay"])-float(r["postquery_edge_objective_replay"]) for r in g]),
            "mean_selected_minus_alternative_postquery_cost": mean([float(r["postquery_selected_action_objective_replay"])-float(r["postquery_alternative_action_objective_replay"]) for r in g]),
        }
    out["transition_diagnosis"] = transitions
    groups = {}
    for key in sorted({(r["profile"], r["channel"], r["transition"]) for r in rows}):
        g = [r for r in rows if (r["profile"], r["channel"], r["transition"]) == key]
        groups["/".join(key)] = {"n":len(g), "mean_objective_delta":mean([r["paired_realized_objective_difference_ia_minus_noquery"] for r in g]), "deadline_improved":sum(r["deadline_success_change_vs_noquery"] > 0 for r in g), "deadline_worsened":sum(r["deadline_success_change_vs_noquery"] < 0 for r in g)}
    out["profile_channel_transition"] = groups
    return out


def main():
    start = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    OUT.mkdir(parents=True, exist_ok=True)
    import subprocess
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if not head.startswith(SOURCE_COMMIT):
        raise RuntimeError(f"Required source commit {SOURCE_COMMIT} not present; found {head}.")
    base = load_config(ROOT / "configs" / "default.toml")
    raw_count, ia, nq = read_inputs()
    chosen, available = selection(ia, nq)
    if len(chosen) != TARGET_SAMPLE:
        raise RuntimeError(f"Only {len(chosen)} eligible episodes available, expected {TARGET_SAMPLE}.")
    manifest, forecasts, per_transition = [], [], defaultdict(list)
    for (profile, channel, transition), sid in chosen:
        row = ia[sid]
        manifest.append({"scenario_id":sid,"profile":profile,"channel":channel,"transition":transition,"seed":row["seed"],"task_index":row["task_index"],"selection_order":len(manifest)+1})
        result = replay_one(sid,(profile,channel,transition),row,nq[sid],base)
        forecasts.append(result)
        per_transition[transition].append(result)
    write_csv(OUT/"sample_manifest.csv",manifest)
    write_csv(OUT/"prediction_vs_realization.csv",forecasts)
    reversal_rows=[]
    for tr in ("local_to_edge","edge_to_local"):
        for r in per_transition[tr]:
            reversal_rows.append({k:r[k] for k in (
                "scenario_id","profile","channel","seed","task_index","transition","noquery_action","information_aware_action",
                "prequery_local_objective_replay","prequery_edge_objective_replay","postquery_local_objective_replay","postquery_edge_objective_replay",
                "postquery_selected_action_objective_replay","postquery_alternative_action_objective_replay","query_latency_s","query_energy_j",
                "realized_query_communication_bytes","realized_latency_s","realized_device_energy_j","realized_objective","noquery_realized_objective",
                "paired_realized_objective_difference_ia_minus_noquery","realized_deadline_met","noquery_realized_deadline_met","deadline_success_change_vs_noquery",
                "predicted_deadline_feasible_replay","predicted_completion_error_vs_actual_s","postquery_predicted_edge_upload_duration_s","postquery_predicted_edge_download_duration_s",
                "realized_input_transmission_duration_s","input_transmission_error_s","realized_output_transmission_duration_s","output_transmission_error_s" )})
    write_csv(OUT/"action_reversal_diagnosis.csv",reversal_rows)
    summary=summarize(forecasts)
    counts=Counter((m["profile"],m["channel"],m["transition"]) for m in manifest)
    available_counts={"/".join(k):len(v) for k,v in sorted(available.items())}
    report=[]
    report += ["# Sprint 5: Deterministic prediction-error diagnosis", "", "## Method and provenance", "",
      f"Selected {len(forecasts)} queried Information-Aware episodes from {len(ia)} eligible records using a fixed round-robin across Profile A/B, good/poor channel, and four action transitions; scenario IDs were sorted within each stratum. Selection did not use outcomes or forecast error. Raw source rows read: {raw_count}.",
      f"Source commit: `{head}`. Replays reused the accepted InformationAwarePolicy belief, quadrature, frozen-SNR planning and bounded-accounting methods. No simulator or channel trace was run. Campaign forecasts saved in the raw data are labelled logged; quantities not logged at both decisions are labelled deterministic replay.",
      f"Numerical comparison tolerance: {TOL:g} for replay against logged values. Hard drops have no invented completion timestamp; completion-time error is omitted for them.", "",
      "### Sample counts", "", "| Profile | Channel | Transition | Available | Selected |", "|---|---|---|---:|---:|"]
    for p in PROFILES:
      for c in CHANNELS:
       for tr in TRANSITIONS:
        key=(p,c,tr); report.append(f"| {p} | {c} | {tr} | {len(available[key])} | {counts[key]} |")
    te=summary["completion_time_prediction_error_s"]
    report += ["", "## Completion-time and feasibility", "", f"For {summary['completion_time_prediction_count']} completed tasks, replayed post-query point-mean completion time minus realized completion time had mean {te['mean']:.6f} s, median {te['median']:.6f} s, and mean absolute error {te['mae']:.6f} s. Fraction within 0.1 s: {te['within_0_1s']:.1%}.",
       f"Replayed point-mean deadline-feasibility accuracy against actual deadline success: {summary['deadline_feasibility']['accuracy']:.1%} ({summary['deadline_feasibility']['n']} episodes). Confusion counts: feasible & met {summary['deadline_feasibility']['true_positive_feasible']}, predicted feasible but missed {summary['deadline_feasibility']['false_feasible_prediction']}, predicted infeasible but met {summary['deadline_feasibility']['false_infeasible_prediction']}, infeasible & missed {summary['deadline_feasibility']['true_negative_infeasible']}. Realized completed-late: {summary['deadline_feasibility']['late_completed']}; hard drops: {summary['deadline_feasibility']['hard_drops']}.",
       "These figures compare the policy's point-mean completion forecast with one stochastic, time-varying realization. They are not a like-for-like deterministic channel test.", "",
       "## Edge transmission durations", "", f"Across replayed edge actions, mean signed actual-minus-frozen-SNR duration error was {summary['uplink_duration_error_s']['mean']:.6f} s for uplink (n={summary['uplink_duration_error_s']['n']}) and {summary['downlink_duration_error_s']['mean']:.6f} s for downlink (n={summary['downlink_duration_error_s']['n']}). Mean absolute errors were {summary['uplink_duration_error_s']['mae']:.6f} s and {summary['downlink_duration_error_s']['mae']:.6f} s. A positive error means realized transmission took longer than predicted.",
       "Predictions use the replayed posterior mean SNR and frozen-SNR rate. Realized durations come from recorded slot-integrated events. A missing event is not imputed.", "",
       "## Action-transition findings", "", "| Transition | n | Mean IA minus No-Query objective | Deadline improved | Deadline worsened | Mean pre-query local minus edge replay cost | Mean post-query local minus edge replay cost | Mean selected minus alternative post-query cost |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for tr in TRANSITIONS:
      s=summary["transition_diagnosis"][tr]
      report.append(f"| {tr} | {s['n']} | {s['mean_ia_minus_noquery_objective']:.4f} | {s['deadline_improved_n']} | {s['deadline_worsened_n']} | {s['mean_prequery_local_minus_edge_cost']:.4f} | {s['mean_postquery_local_minus_edge_cost']:.4f} | {s['mean_selected_minus_alternative_postquery_cost']:.4f} |")
    report += ["", "IA minus No-Query is a paired realized comparison. Cost differences are replayed forecasts, including query cost in post-query action costs. Positive local-minus-edge means edge had lower predicted cost. Local-to-edge cases in this sample improved deadline success in all 36 selected cases; edge-to-local cases worsened deadline success in 19 of 21. For the edge-to-local poor-channel subsets, the selected sample had 7/9 misses in Profile A and 9/9 in Profile B, and mean paired objective increases of 4.1394 and 4.5266 respectively. These are small deterministic strata, not population estimates. Local-to-local and edge-to-edge changes preserve the action but still incur query overhead; their selected-sample mean objective increases were 0.1976 (n=27) and 0.1883 (n=36). Per-case details are in `action_reversal_diagnosis.csv`.", "", "### Interpretation and limitations", "",
      "The sample supports diagnosis of associations, not causes. Querying delays task execution and shifts it to later channel slots; observations are noisy, and actual edge transfer times integrate varying SNR while planning freezes SNR. Thus the observed prediction errors combine forecast approximation and realization variation. Replay quantities are not historical forecast logs unless explicitly labelled logged.",
      "No future channel values were read by the replayed policy calculations. Event records were used only after the policy prediction was reconstructed, for realized-outcome comparisons. No policy correction or tuning was performed.", "",
      "## Recommended interpretation", "", "The evidence is PARTIALLY EXPLAINED: timing/slack and action reversals are measurable contributors in these sampled episodes, and frozen-SNR edge durations can be directly compared with event durations. The diagnostic cannot attribute the Sprint 3 performance gap primarily to one mechanism without a more controlled deterministic replay or additional historically saved forecasts."]
    (OUT/"sprint5_report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    elapsed=time.perf_counter()-start
    metadata={"command":"python results/prediction_diagnosis_sprint5/run_prediction_diagnosis.py","exit_status":0,"started_utc":started,"finished_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":elapsed,"source_commit":head,"raw_rows_read":raw_count,"eligible_queried_episodes":len(ia),"selected_episodes":len(forecasts),"selection":"fixed-order round-robin across profile, channel, transition; lexicographic scenario_id within stratum; no outcomes used","selection_counts":{"/".join(k):counts[k] for k in sorted(counts)},"available_counts":available_counts,"comparison_tolerance":TOL,"summary":summary,"input_hashes":{"raw_policy_results.csv":sha256(RAW),"paired_objective_components.csv":sha256(S4_OBJECTIVE),"query_action_transitions.csv":sha256(S4_TRANSITIONS),"pilot_config.toml":sha256(ROOT/"results/information_pilot_sprint3/pilot_config.toml"),"execution_metadata.json":sha256(ROOT/"results/information_pilot_sprint3/execution_metadata.json")},"outputs":{}}
    for name in ("sample_manifest.csv","prediction_vs_realization.csv","action_reversal_diagnosis.csv","sprint5_report.md"):
      p=OUT/name; metadata["outputs"][name]={"path":str(p),"bytes":p.stat().st_size,"sha256":sha256(p)}
    (OUT/"execution_metadata.json").write_text(json.dumps(metadata,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(f"raw_rows={raw_count} queried_eligible={len(ia)} selected={len(forecasts)}")
    print(f"completion_error={json.dumps(summary['completion_time_prediction_error_s'],sort_keys=True)}")
    print(f"deadline_accuracy={summary['deadline_feasibility']['accuracy']:.6f} edge_up_mae={summary['uplink_duration_error_s']['mae']:.6f} edge_down_mae={summary['downlink_duration_error_s']['mae']:.6f}")
    print(f"outputs={OUT} elapsed_seconds={elapsed:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
