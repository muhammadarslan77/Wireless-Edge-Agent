"""Paired post-query local/edge counterfactual for the fixed Sprint 5 sample."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "post_query_counterfactual_sprint6"
MANIFEST = ROOT / "results" / "prediction_diagnosis_sprint5" / "sample_manifest.csv"
PREDICTIONS = ROOT / "results" / "prediction_diagnosis_sprint5" / "prediction_vs_realization.csv"
RAW = ROOT / "results" / "information_pilot_sprint3" / "raw_policy_results.csv"
PILOT_CONFIG = ROOT / "results" / "information_pilot_sprint3" / "pilot_config.toml"
CAMPAIGN_META = ROOT / "results" / "information_pilot_sprint3" / "execution_metadata.json"
BASE_CONFIG = ROOT / "configs" / "default.toml"
SOURCE_COMMIT = "51312105a350894a51c723aa2955798ba58910aa"
TOL = 1e-9
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from wireless_edge.channel import generate_channel_trace
from wireless_edge.config import load_config
from wireless_edge.environment import EpisodeEnvironment
from wireless_edge.models import Task
from wireless_edge.policies.information_aware import InformationAwarePolicy
from wireless_edge.query_tool import QueryTool
from wireless_edge.verification import verify_episode


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def number(row, key):
    val = row.get(key, "")
    return float(val) if val not in (None, "", "nan", "NaN") else math.nan


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        raise RuntimeError(f"Refusing to create empty output {path}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def as_bool(value):
    return str(value).strip().lower() in ("true", "1")


def close(a, b, tol=TOL):
    return math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a)-float(b)) <= tol


def build_episode_inputs(raw, base, prehistory_s):
    config = replace(
        base,
        task=replace(base.task, episode_timeout_s=number(raw, "hard_horizon_s"),
                     output_size_bytes=int(float(raw["output_size_bytes"]))),
        query=replace(base.query,
                      request_size_bytes=int(float(raw["query_request_size_bytes"])),
                      response_size_bytes=int(float(raw["query_response_size_bytes"])),
                      server_processing_delay_s=number(raw, "query_server_processing_delay_s"),
                      max_queries_per_task=1),
        observation=replace(base.observation,
                            observation_noise_std_dev_db=number(raw, "observation_noise_std_dev_db"),
                            initial_observation_age_s=number(raw, "initial_observation_age_s")),
    )
    task = Task(
        task_id=int(float(raw["task_id"])),
        input_size_bytes=int(float(raw["input_size_bytes"])),
        required_cpu_cycles=number(raw, "required_cpu_cycles"),
        deadline_s=number(raw, "deadline_s"),
        output_size_bytes=int(float(raw["output_size_bytes"])),
        arrival_time_s=0.0,
    )
    trace = generate_channel_trace(
        seed=int(raw["channel_seed"]), horizon_s=config.task.episode_timeout_s,
        mean_snr_db=number(raw, "channel_mean_snr_db"),
        sigma_db=config.wireless.channel_std_dev_db,
        temporal_correlation=config.wireless.temporal_correlation,
        slot_duration_s=config.wireless.channel_slot_duration_s,
        prehistory_s=prehistory_s,
    )
    return config, task, trace


def execute_branch(scenario_id, action, raw, config, task, trace):
    env = EpisodeEnvironment(
        episode_id=f"{scenario_id}__sprint6-{action}", task=task, config=config,
        channel_trace=trace, observation_seed=int(raw["observation_seed"]),
    )
    initial = env.observe_channel()
    query = QueryTool(env.query_port).query()
    start_s = env.simulation_time_s
    result = env.execute(action)
    verification = verify_episode(task=task, config=config, channel_trace=trace, result=result)
    if not verification.verified:
        raise RuntimeError(f"branch verifier failed {scenario_id}/{action}: {'; '.join(verification.errors)}")
    e = config.evaluation
    objective = (
        e.deadline_penalty * float(not result.deadline_met)
        + e.latency_weight * result.elapsed_time_s
        + e.energy_weight * result.device_energy_j / e.energy_normalization_j
        + e.communication_weight * verification.communication_overhead_bytes / e.communication_normalization_bytes
    )
    return {
        "action": action, "initial_observation": initial, "query": query,
        "action_start_s": start_s, "result": result,
        "verification": verification, "objective": objective,
    }


def validate_query_and_selected(branch, raw, replay_row, policy, config):
    q = branch["query"]
    errors = []
    initial = branch["initial_observation"]
    for label, actual, expected in (
        ("initial observed SNR", initial.observed_snr_db, number(raw,"initial_observation_snr_db")),
        ("measurement timestamp", q.measurement_timestamp_s, number(raw,"query_measurement_timestamp_s")),
        ("receipt timestamp", q.response_receipt_timestamp_s, number(raw,"query_receipt_timestamp_s")),
        ("query latency", q.actual_query_latency_s, number(raw,"query_latency_s")),
        ("query energy", q.query_energy_j, number(raw,"query_energy_j")),
        ("posterior mean", policy._belief(initial, branch["public"]).update(
            q.observation.observed_snr_db,
            measurement_timestamp_s=q.measurement_timestamp_s,
            noise_variance_db2=config.observation.observation_noise_std_dev_db**2,
        ).predict(q.response_receipt_timestamp_s).mean_snr_db,
         number(replay_row,"posterior_mean_snr_db_reconstructed")),
        ("posterior variance", policy._belief(initial, branch["public"]).update(
            q.observation.observed_snr_db,
            measurement_timestamp_s=q.measurement_timestamp_s,
            noise_variance_db2=config.observation.observation_noise_std_dev_db**2,
        ).predict(q.response_receipt_timestamp_s).variance_db2,
         number(replay_row,"posterior_variance_db2_reconstructed")),
    ):
        if actual is None or not close(actual, expected):
            errors.append(f"{label}: replay={actual!r}, saved={expected!r}")
    if not q.completed or q.observation is None or q.measurement_timestamp_s is None:
        errors.append("query did not return a timestamped observation")
    if q.request_bytes != int(float(raw["query_request_bytes_delivered"])):
        errors.append("delivered request bytes differ")
    if q.response_bytes != int(float(raw["query_response_bytes_delivered"])):
        errors.append("delivered response bytes differ")
    if q.observation is not None:
        if not close(q.observation.observed_snr_db, number(raw,"returned_query_observation_snr_db")):
            errors.append("returned query observation differs")
        if not close(q.observation.sample_age_s, number(raw,"returned_query_observation_age_s")):
            errors.append("returned observation age differs")
    if errors:
        raise RuntimeError("query/posterior reconstruction mismatch: " + "; ".join(errors))


def historical_match(branch, raw):
    r=branch["result"]; v=branch["verification"]; q=branch["query"]
    checks={
        "completed": r.completed == as_bool(raw["completed"]),
        "deadline_met": r.deadline_met == as_bool(raw["deadline_met"]),
        "completion_status": r.completion_status == raw["completion_status"],
        "latency": close(r.elapsed_time_s, number(raw,"actual_latency_s")),
        "device_energy": close(r.device_energy_j, number(raw,"device_energy_j")),
        "execution_energy": close(r.device_energy_j-q.query_energy_j, number(raw,"execution_energy_j")),
        "query_bytes": q.request_bytes+q.response_bytes == int(float(raw["query_bytes_delivered"])),
        "task_bytes": v.communication_overhead_bytes-(q.request_bytes+q.response_bytes) == int(float(raw["task_communication_bytes_delivered"])),
        "total_bytes": v.communication_overhead_bytes == int(float(raw["total_communication_bytes_delivered"])),
        "objective": close(branch["objective"], number(raw,"realized_objective")),
    }
    if r.completion_time_s is None:
        checks["completion_time"] = not math.isfinite(number(raw,"completion_time_s"))
    else:
        checks["completion_time"] = close(r.completion_time_s, number(raw,"completion_time_s"))
    return checks


def branch_event_signature(branch):
    return [{
        "event_type":e.event_type,"start_time_s":e.start_time_s,"end_time_s":e.end_time_s,
        "payload_bytes":e.payload_bytes,"delivered_bytes":e.delivered_bytes,"energy_j":e.energy_j,
        "status":e.completion_status,"measurement_time_s":e.measurement_time_s,
    } for e in branch["result"].events]


def same_query_history(left, right):
    ql, qr = left["query"], right["query"]
    scalars=("measurement_timestamp_s","response_receipt_timestamp_s","actual_query_latency_s","query_energy_j")
    if not ql.completed or not qr.completed:
        return False
    if any(not close(getattr(ql,k),getattr(qr,k),0.0) for k in scalars):
        return False
    if (ql.request_bytes,ql.response_bytes)!=(qr.request_bytes,qr.response_bytes):
        return False
    if ql.observation != qr.observation:
        return False
    def sig(q):
        return tuple((e.event_type,e.start_time_s,e.end_time_s,e.payload_bytes,e.delivered_bytes,e.energy_j,e.completion_status,e.measurement_time_s) for e in q.query_events)
    return sig(ql)==sig(qr)


def run_one(manifest, raw, replay, base, prehistory):
    sid=manifest["scenario_id"]
    config,task,trace=build_episode_inputs(raw,base,prehistory)
    ia_action=raw["action"]
    local=execute_branch(sid,"local",raw,config,task,trace)
    edge=execute_branch(sid,"edge",raw,config,task,trace)
    selected=local if ia_action=="local" else edge
    policy=InformationAwarePolicy(config,decision_margin=number(raw,"decision_margin"))
    # Verify initial/query/posterior reconstruction independently on both branches.
    for b in (local,edge):
        b["public"]=__import__("wireless_edge.policies.base",fromlist=["PublicPolicyConfig"]).PublicPolicyConfig.from_project_config(
            config,channel_mean_snr_db=number(raw,"channel_mean_snr_db"))
        validate_query_and_selected(b,raw,replay,policy,config)
        if not close(b["action_start_s"],number(raw,"query_receipt_timestamp_s")):
            raise RuntimeError(f"{sid}/{b['action']}: action start did not match saved receipt time")
    if not same_query_history(local,edge):
        raise RuntimeError(f"{sid}: local and edge branches do not share identical query history")
    checks=historical_match(selected,raw)
    failed=[k for k,v in checks.items() if not v]
    if failed:
        raise RuntimeError(f"historical reproduction failed for {sid} action={ia_action}: {failed}; checks={checks}")

    p_local=number(replay,"postquery_local_objective_replay")
    p_edge=number(replay,"postquery_edge_objective_replay")
    r_local=local["objective"]; r_edge=edge["objective"]
    tie=abs(r_local-r_edge)<=1e-12
    realized_preferred="tie" if tie else "local" if r_local<r_edge else "edge"
    predicted_preferred="tie" if abs(p_local-p_edge)<=1e-12 else "local" if p_local<p_edge else "edge"
    selected_cost=local["objective"] if ia_action=="local" else edge["objective"]
    alt_cost=edge["objective"] if ia_action=="local" else local["objective"]
    predicted_local_feasible=number(replay,"postquery_predicted_local_completion_time_s") <= min(task.deadline_s,config.task.episode_timeout_s)
    predicted_edge_feasible=number(replay,"postquery_predicted_edge_completion_time_s") <= min(task.deadline_s,config.task.episode_timeout_s)
    row={
      "scenario_id":sid,"profile":manifest["profile"],"channel":manifest["channel"],"transition":manifest["transition"],"seed":manifest["seed"],"task_index":manifest["task_index"],
      "noquery_original_action":replay["noquery_action"],"information_aware_selected_action":ia_action,
      "query_receipt_action_start_s":local["action_start_s"],"query_elapsed_s":local["query"].actual_query_latency_s,"query_energy_j":local["query"].query_energy_j,
      "query_request_bytes":local["query"].request_bytes,"query_response_bytes":local["query"].response_bytes,"query_total_delivered_bytes":local["query"].request_bytes+local["query"].response_bytes,
      "posterior_snr_mean_db":number(replay,"posterior_mean_snr_db_reconstructed"),"posterior_variance_db2":number(replay,"posterior_variance_db2_reconstructed"),
      "predicted_local_cost_including_query":p_local,"predicted_edge_cost_including_query":p_edge,"predicted_local_minus_edge_cost_gap":p_local-p_edge,
      "predicted_preferred_action":predicted_preferred,"predicted_local_deadline_feasible":predicted_local_feasible,"predicted_edge_deadline_feasible":predicted_edge_feasible,
      "realized_local_cost_including_query":r_local,"realized_edge_cost_including_query":r_edge,"realized_local_minus_edge_cost_gap":r_local-r_edge,
      "realized_lower_cost_action":realized_preferred,"predicted_and_realized_preference_agree":(predicted_preferred==realized_preferred),
      "local_completion_status":local["result"].completion_status,"local_completed":local["result"].completed,"local_deadline_met":local["result"].deadline_met,
      "local_completion_time_s":local["result"].completion_time_s if local["result"].completion_time_s is not None else "","local_latency_s":local["result"].elapsed_time_s,
      "local_device_energy_j":local["result"].device_energy_j,"local_communication_bytes":local["verification"].communication_overhead_bytes,
      "edge_completion_status":edge["result"].completion_status,"edge_completed":edge["result"].completed,"edge_deadline_met":edge["result"].deadline_met,
      "edge_completion_time_s":edge["result"].completion_time_s if edge["result"].completion_time_s is not None else "","edge_latency_s":edge["result"].elapsed_time_s,
      "edge_device_energy_j":edge["result"].device_energy_j,"edge_communication_bytes":edge["verification"].communication_overhead_bytes,
      "selected_action_cost_penalty_vs_realized_best":max(0.0,selected_cost-min(r_local,r_edge)),"selected_action_was_higher_cost":selected_cost>min(r_local,r_edge)+1e-12,
      "selected_action_realized_cost":selected_cost,"alternative_action_realized_cost":alt_cost,"selected_minus_alternative_realized_cost":selected_cost-alt_cost,
      "selected_deadline_prediction_mistake": (predicted_local_feasible != local["result"].deadline_met) if ia_action=="local" else (predicted_edge_feasible != edge["result"].deadline_met),
      "branch_verifier_local":local["verification"].verified,"branch_verifier_edge":edge["verification"].verified,
      "historical_selected_branch_reproduction":all(checks.values()),"historical_selected_branch_checks_json":json.dumps(checks,sort_keys=True),
      "historical_selected_branch_cost_residual":selected_cost-number(raw,"realized_objective"),
      "local_events_json":json.dumps(branch_event_signature(local),separators=(",",":")),"edge_events_json":json.dumps(branch_event_signature(edge),separators=(",",":")),
    }
    return row


def mean(values):
    vals=[float(x) for x in values if x not in (None,"") and math.isfinite(float(x))]
    return sum(vals)/len(vals) if vals else None


def summarize(rows, key_names):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in key_names)].append(row)
    out=[]
    for key,rs in sorted(groups.items(),key=lambda x:tuple(map(str,x[0]))):
        n=len(rs); selected_correct=sum(not r["selected_action_was_higher_cost"] and r["realized_lower_cost_action"]!="tie" for r in rs)
        mistake=[r for r in rs if r["selected_action_was_higher_cost"]]
        out.append({
          **dict(zip(key_names,key)),"n":n,"selected_action_lower_cost_n":selected_correct,"selected_action_lower_cost_pct":100*selected_correct/n,
          "ties_n":sum(r["realized_lower_cost_action"]=="tie" for r in rs),
          "edge_lower_cost_n":sum(r["realized_lower_cost_action"]=="edge" for r in rs),"local_lower_cost_n":sum(r["realized_lower_cost_action"]=="local" for r in rs),
          "action_selection_mistakes_n":len(mistake),"action_selection_mistake_pct":100*len(mistake)/n,
          "mean_penalty_when_selected_higher_cost":mean([r["selected_action_cost_penalty_vs_realized_best"] for r in mistake]),
          "mean_regret_all_cases":mean([r["selected_action_cost_penalty_vs_realized_best"] for r in rs]),
          "mean_predicted_local_minus_edge_gap":mean([r["predicted_local_minus_edge_cost_gap"] for r in rs]),
          "mean_realized_local_minus_edge_gap":mean([r["realized_local_minus_edge_cost_gap"] for r in rs]),
          "preference_agreement_n":sum(r["predicted_and_realized_preference_agree"] for r in rs),
          "preference_agreement_pct":100*sum(r["predicted_and_realized_preference_agree"] for r in rs)/n,
          "selected_deadline_prediction_mistakes_n":sum(r["selected_deadline_prediction_mistake"] for r in rs),
          "local_deadline_success_n":sum(r["local_deadline_met"] for r in rs),"edge_deadline_success_n":sum(r["edge_deadline_met"] for r in rs),
          "mean_query_elapsed_s":mean([r["query_elapsed_s"] for r in rs]),
          "mean_shared_query_cost_objective_units":mean([r["query_energy_j"]*0.1 + r["query_total_delivered_bytes"]*0.1/1024 + r["query_elapsed_s"] for r in rs]),
        })
    return out


def main():
    t0=time.perf_counter(); started=datetime.now(timezone.utc).isoformat(); OUT.mkdir(parents=True,exist_ok=True)
    head=subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
    if not head.startswith(SOURCE_COMMIT): raise RuntimeError(f"Expected source commit {SOURCE_COMMIT}, found {head}")
    pilot=__import__("tomllib").loads(PILOT_CONFIG.read_text(encoding="utf-8"))
    prehistory=float(pilot["pilot"]["channel_pre_history_s"])
    manifest=read_csv(MANIFEST); predictions={r["scenario_id"]:r for r in read_csv(PREDICTIONS)}
    raw_by_id={}
    wanted={r["scenario_id"] for r in manifest}
    with RAW.open("r",newline="",encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["scenario_id"] in wanted and row["policy"]=="information_aware_agent": raw_by_id[row["scenario_id"]]=row
    if len(manifest)!=120 or len(predictions)<120 or len(raw_by_id)!=120: raise RuntimeError(f"Required inputs incomplete: manifest={len(manifest)}, prediction rows={len(predictions)}, raw IA={len(raw_by_id)}")
    base=load_config(BASE_CONFIG)
    rows=[]
    # Validation is performed for each selected historical action before the
    # summaries or report are written. Any failure aborts interpretation.
    for m in manifest:
        sid=m["scenario_id"]
        if sid not in predictions or sid not in raw_by_id: raise RuntimeError(f"Missing selected input {sid}")
        rows.append(run_one(m,raw_by_id[sid],predictions[sid],base,prehistory))
    if not all(r["historical_selected_branch_reproduction"] for r in rows): raise RuntimeError("At least one historical selected branch failed reproduction")
    write_csv(OUT/"paired_post_query_actions.csv",rows)
    summaries=[]
    for keys in (("overall",),("profile",), ("channel",), ("transition",), ("profile","channel"), ("profile","transition"), ("channel","transition")):
        source_rows = [{"overall":"all", **row} for row in rows] if keys == ("overall",) else rows
        for r in summarize(source_rows,keys): summaries.append({"grouping":"/".join(keys),**r})
    write_csv(OUT/"action_selection_summary.csv",summaries)
    overall=summarize([{"overall":"all",**r} for r in rows],("overall",))[0]
    # Campaign-level paired realized IA minus No-Query differences from the
    # selected sample are included only as context; these are not branch deltas.
    correct=overall["selected_action_lower_cost_n"]; mistakes=overall["action_selection_mistakes_n"]; n=len(rows)
    local_to_edge=[r for r in rows if r["transition"]=="local_to_edge"]
    edge_to_local=[r for r in rows if r["transition"]=="edge_to_local"]
    report=[
      "# Sprint 6: Controlled post-query action counterfactual", "",
      "## Design and validation", "",
      f"The fixed Sprint 5 sample contained {n} queried episodes. For each episode, two independent EpisodeEnvironment instances used the same task, regenerated seeded channel trace, observation RNG seed, query configuration, query transaction, and absolute receipt/action start time. One branch executed Local and the other Edge. Both branches include the same query transaction and are independently checked with the existing verify_episode mechanism.",
      f"Source commit: `{head}`. Historical selected-action reproduction passed for {sum(r['historical_selected_branch_reproduction'] for r in rows)}/{n} episodes. Every branch verifier passed: local {sum(r['branch_verifier_local'] for r in rows)}/{n}, edge {sum(r['branch_verifier_edge'] for r in rows)}/{n}. Timestamp, query accounting, posterior, and selected-branch outcome comparisons use absolute tolerance {TOL:g} where numeric; integer and status fields require exact equality.",
      "No policy is given the trace. The script constructs each trace for the simulator; policy replay state comes from the public observation and query result. All query and task event details are retained in the per-episode output.", "",
      "## Overall same-state action comparison", "",
      f"Selected action was strictly lower-cost in {correct}/{n} cases ({overall['selected_action_lower_cost_pct']:.1f}%). Realized cost ties: {overall['ties_n']}. Edge was lower-cost in {overall['edge_lower_cost_n']} cases; Local in {overall['local_lower_cost_n']} cases. The selected action was higher-cost in {mistakes}/{n} cases ({overall['action_selection_mistake_pct']:.1f}%). Mean penalty among those mistakes was {overall['mean_penalty_when_selected_higher_cost']:.4f} objective units; mean regret across all cases was {overall['mean_regret_all_cases']:.4f}.",
      f"Mean predicted local-minus-edge cost gap was {overall['mean_predicted_local_minus_edge_gap']:.4f}; mean realized gap was {overall['mean_realized_local_minus_edge_gap']:.4f}. Positive gaps favor Edge. Predicted and realized preferred action agreed in {overall['preference_agreement_n']}/{n} cases ({overall['preference_agreement_pct']:.1f}%).",
      f"The selected action's deadline-feasibility prediction was wrong in {overall['selected_deadline_prediction_mistakes_n']}/{n} cases. This count is distinct from action-ranking errors. Local met the deadline in {overall['local_deadline_success_n']}/{n}; Edge met it in {overall['edge_deadline_success_n']}/{n}.", "",
      "## Profile, channel, and transition breakdown", "",
      "The complete breakdown is in `action_selection_summary.csv`. The fixed stratified sample is diagnostic and must not be interpreted as an unbiased population estimate.", "",
      "### Edge-to-Local reversals", "",
      f"In {len(edge_to_local)} Edge-to-Local cases, Edge had lower realized cost in {sum(r['realized_lower_cost_action']=='edge' for r in edge_to_local)} cases. This is the direct same-query, same-start-time comparison requested; it avoids comparing an after-query local action against an unqueried edge execution.", "",
      "### Local-to-Edge reversals", "",
      f"In {len(local_to_edge)} Local-to-Edge cases, Local had lower realized cost in {sum(r['realized_lower_cost_action']=='local' for r in local_to_edge)} cases. The full counts, costs, and deadline outcomes by profile/channel are reported in the summary CSV.", "",
      "## Query overhead versus action ranking", "",
      f"Query elapsed time averaged {overall['mean_query_elapsed_s']:.6f} s. Both action branches include the same query time, energy, and delivered query bytes, so these costs cancel in the local-versus-edge branch difference. They remain in each branch's total realized objective. This experiment therefore isolates post-query action ranking; it does not estimate query benefit against a no-query branch.",
      f"Action-ranking errors occurred in {mistakes} sampled episodes. A same-action shared query overhead cannot explain a local-versus-edge cost gap within a paired branch, though query overhead remains part of both total costs and may still explain the broader Information-Aware versus No-Query gap. The evidence indicates {'action ranking matters in this sample' if mistakes else 'action ranking was correct in this sample'}; it does not by itself establish whether ranking errors dominate the broader query-associated losses.", "",
      "## Limitations", "",
      "These are 120 fixed, stratified episodes, not a random sample. The queried task branches are real simulator executions, not forecasts; no new policy decision was made. Query histories were deterministically replayed from saved seeds and checked against the historical selected branch before the alternative-action results were interpreted. Results do not establish causal effects beyond this controlled same-state comparison and do not justify policy tuning.",
    ]
    (OUT/"sprint6_report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    elapsed=time.perf_counter()-t0
    input_paths=[MANIFEST,PREDICTIONS,RAW,PILOT_CONFIG,CAMPAIGN_META,BASE_CONFIG]
    metadata={
      "command":"python results/post_query_counterfactual_sprint6/run_post_query_counterfactual.py","exit_status":0,
      "started_utc":started,"finished_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":elapsed,
      "source_commit":head,"sample_count":len(rows),"local_branches":len(rows),"edge_branches":len(rows),
      "historical_selected_branch_reproduction_passes":sum(r["historical_selected_branch_reproduction"] for r in rows),
      "historical_selected_branch_reproduction_failures":sum(not r["historical_selected_branch_reproduction"] for r in rows),
      "local_verifier_passes":sum(r["branch_verifier_local"] for r in rows),"edge_verifier_passes":sum(r["branch_verifier_edge"] for r in rows),
      "comparison_tolerance":TOL,"summary_overall":overall,
      "stratum_counts":{r["transition"]+"/"+r["profile"]+"/"+r["channel"]:r["n"] for r in summarize(rows,("transition","profile","channel"))},
      "input_hashes":{p.name:sha256(p) for p in input_paths},"outputs":{},
    }
    for name in ("paired_post_query_actions.csv","action_selection_summary.csv","sprint6_report.md"):
        p=OUT/name;metadata["outputs"][name]={"path":str(p),"bytes":p.stat().st_size,"sha256":sha256(p)}
    (OUT/"execution_metadata.json").write_text(json.dumps(metadata,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(f"episodes={len(rows)} local_branches={len(rows)} edge_branches={len(rows)}")
    print(f"historical_reproduction={metadata['historical_selected_branch_reproduction_passes']}/{len(rows)} verifier_local={metadata['local_verifier_passes']}/{len(rows)} verifier_edge={metadata['edge_verifier_passes']}/{len(rows)}")
    print(f"selected_lower_cost={correct}/{n} ({overall['selected_action_lower_cost_pct']:.2f}%) action_mistakes={mistakes}/{n} mean_regret={overall['mean_regret_all_cases']:.6f}")
    print(f"outputs={OUT} elapsed_seconds={elapsed:.3f}")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
