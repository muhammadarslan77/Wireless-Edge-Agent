"""Execute only the 619 missing post-query Edge branches for Sprint 8."""
from __future__ import annotations
import csv, hashlib, json, math, subprocess, sys, time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results"/"edge_prediction_validation_sprint8"
RAW=ROOT/"results"/"information_pilot_sprint3"/"raw_policy_results.csv"
PILOT=ROOT/"results"/"information_pilot_sprint3"/"pilot_config.toml"
META=ROOT/"results"/"information_pilot_sprint3"/"execution_metadata.json"
BASE=ROOT/"configs"/"default.toml"
EXPECTED="51312105a350894a51c723aa2955798ba58910aa"
TOL=1e-9
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import tomllib
from wireless_edge.belief import GaussianChannelBelief
from wireless_edge.channel import generate_channel_trace
from wireless_edge.config import load_config
from wireless_edge.environment import EpisodeEnvironment
from wireless_edge.models import Task
from wireless_edge.policies.base import PublicPolicyConfig
from wireless_edge.policies.information_aware import InformationAwarePolicy
from wireless_edge.query_tool import QueryTool
from wireless_edge.verification import verify_episode

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def f(r,k):
    x=r.get(k,"");return float(x) if x not in (None,"","nan","NaN") else math.nan
def close(a,b):return math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a)-float(b))<=TOL
def write_csv(p,rows):
    if not rows:raise RuntimeError("no missing Edge branches to save")
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w",newline="",encoding="utf-8") as out:
        w=csv.DictWriter(out,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)

def make_config_task_trace(row,base,prehistory):
    config=replace(base,
      task=replace(base.task,episode_timeout_s=f(row,"hard_horizon_s"),output_size_bytes=int(f(row,"output_size_bytes"))),
      query=replace(base.query,request_size_bytes=int(f(row,"query_request_size_bytes")),response_size_bytes=int(f(row,"query_response_size_bytes")),
        server_processing_delay_s=f(row,"query_server_processing_delay_s"),max_queries_per_task=1),
      observation=replace(base.observation,observation_noise_std_dev_db=f(row,"observation_noise_std_dev_db"),initial_observation_age_s=f(row,"initial_observation_age_s")))
    task=Task(task_id=int(row["task_id"]),input_size_bytes=int(f(row,"input_size_bytes")),required_cpu_cycles=f(row,"required_cpu_cycles"),
      deadline_s=f(row,"deadline_s"),output_size_bytes=int(f(row,"output_size_bytes")),arrival_time_s=0.0)
    trace=generate_channel_trace(seed=int(row["channel_seed"]),horizon_s=config.task.episode_timeout_s,
      mean_snr_db=f(row,"channel_mean_snr_db"),sigma_db=config.wireless.channel_std_dev_db,
      temporal_correlation=config.wireless.temporal_correlation,slot_duration_s=config.wireless.channel_slot_duration_s,prehistory_s=prehistory)
    return config,task,trace

def main():
    t0=time.perf_counter();started=datetime.now(timezone.utc).isoformat();OUT.mkdir(parents=True,exist_ok=True)
    head=subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
    if not head.startswith(EXPECTED):raise RuntimeError(f"expected commit {EXPECTED}, found {head}")
    pilot=tomllib.loads(PILOT.read_text(encoding="utf-8"))["pilot"]
    prehistory=float(pilot["channel_pre_history_s"])
    queried={};selected_edge=selected_local=0
    with RAW.open("r",newline="",encoding="utf-8") as stream:
      for r in csv.DictReader(stream):
        if r["policy"]!="information_aware_agent" or r["query_initiated"].lower()!="true":continue
        queried[r["scenario_id"]]=r
        if r["action"]=="edge":selected_edge+=1
        elif r["action"]=="local":selected_local+=1
        else:raise RuntimeError(f"invalid IA action {r['action']} for {r['scenario_id']}")
    if (len(queried),selected_edge,selected_local)!=(2132,1513,619):
        raise RuntimeError(f"queried population mismatch: {len(queried)} total, {selected_edge} Edge, {selected_local} Local")
    base=load_config(BASE);outputs=[];verified=0
    for sid,row in queried.items():
      if row["action"]!="local":continue
      config,task,trace=make_config_task_trace(row,base,prehistory)
      env=EpisodeEnvironment(episode_id=f"{sid}__sprint8-edge-counterfactual",task=task,config=config,channel_trace=trace,observation_seed=int(row["observation_seed"]))
      initial=env.observe_channel()
      if not close(initial.observed_snr_db,f(row,"initial_observation_snr_db")) or not close(initial.observed_at_s,f(row,"initial_observation_timestamp_s")) or not close(initial.sample_age_s,f(row,"initial_observation_age_s")):
        raise RuntimeError(f"initial observation mismatch {sid}")
      public=PublicPolicyConfig.from_project_config(config,channel_mean_snr_db=f(row,"channel_mean_snr_db"))
      q=QueryTool(env.query_port).query()
      # All timed query-state checks happen before any missing execution is accepted.
      checks={
       "query_completed":q.completed and row["query_completed"].lower()=="true",
       "measurement_timestamp":q.measurement_timestamp_s is not None and close(q.measurement_timestamp_s,f(row,"query_measurement_timestamp_s")),
       "receipt_timestamp":close(q.response_receipt_timestamp_s,f(row,"query_receipt_timestamp_s")),
       "latency":close(q.actual_query_latency_s,f(row,"query_latency_s")),
       "request_bytes":q.request_bytes==int(f(row,"query_request_bytes_delivered")),
       "response_bytes":q.response_bytes==int(f(row,"query_response_bytes_delivered")),
       "query_energy":close(q.query_energy_j,f(row,"query_energy_j")),
       "observation_present":q.observation is not None,
      }
      if q.observation is not None:
       checks["observation_snr"]=close(q.observation.observed_snr_db,f(row,"returned_query_observation_snr_db"))
       checks["observation_age"]=close(q.observation.sample_age_s,f(row,"returned_query_observation_age_s"))
       checks["observation_timestamp"]=close(q.observation.observed_at_s,f(row,"returned_query_observation_timestamp_s"))
       belief=InformationAwarePolicy(config)._belief(initial,public).update(q.observation.observed_snr_db,
        measurement_timestamp_s=q.measurement_timestamp_s,noise_variance_db2=config.observation.observation_noise_std_dev_db**2).predict(q.response_receipt_timestamp_s)
       checks["posterior_mean"]=close(belief.mean_snr_db,f(row,"posterior_mean_snr_db"))
       checks["posterior_variance"]=close(belief.variance_db2,f(row,"posterior_variance_db2"))
      saved_events=[ev for ev in json.loads(row["events_json"]) if ev["event_type"].startswith("query_")]
      replay_events=list(q.query_events)
      checks["query_event_count"]=len(saved_events)==len(replay_events)
      if len(saved_events)==len(replay_events):
       event_fields=("event_type","start_time_s","end_time_s","payload_bytes","delivered_bytes","energy_j","completion_status","measurement_time_s")
       checks["ordered_query_events"]=all(
        all((str(a)==str(b) if name in ("event_type","completion_status","payload_bytes","delivered_bytes") else
             (a is None and b is None) or (a is not None and b is not None and close(a,b)))
            for name,a,b in ((name,saved.get(name),getattr(replay,name)) for name in event_fields))
        for saved,replay in zip(saved_events,replay_events))
      else:checks["ordered_query_events"]=False
      if not all(checks.values()):raise RuntimeError(f"query/posterior mismatch for {sid}: {checks}")
      action_start=env.simulation_time_s
      if not close(action_start,f(row,"query_receipt_timestamp_s")):raise RuntimeError(f"post-query action start mismatch {sid}")
      result=env.execute("edge")
      vr=verify_episode(task=task,config=config,channel_trace=trace,result=result)
      if not vr.verified:raise RuntimeError(f"independent verifier failed {sid}: {'; '.join(vr.errors)}")
      verified+=1;e=config.evaluation
      obj=e.deadline_penalty*float(not result.deadline_met)+e.latency_weight*result.elapsed_time_s+e.energy_weight*result.device_energy_j/e.energy_normalization_j+e.communication_weight*vr.communication_overhead_bytes/e.communication_normalization_bytes
      output={"scenario_id":sid,"profile":row["profile"],"channel":row["channel"],"observation_age":row["observation_age"],"observation_quality":row["observation_quality"],"query_cost":row["query_cost"],"seed":row["seed"],"task_index":row["task_index"],
       "historical_selected_action":"local","counterfactual_action":"edge","query_measurement_timestamp_s":q.measurement_timestamp_s,"query_receipt_action_start_s":action_start,
       "query_elapsed_s":q.actual_query_latency_s,"query_energy_j":q.query_energy_j,"query_request_bytes":q.request_bytes,"query_response_bytes":q.response_bytes,"query_total_delivered_bytes":q.request_bytes+q.response_bytes,
       "posterior_mean_snr_db":belief.mean_snr_db,"posterior_variance_db2":belief.variance_db2,
       "completed":result.completed,"deadline_met":result.deadline_met,"completion_status":result.completion_status,"completion_time_s":result.completion_time_s if result.completion_time_s is not None else "",
       "latency_s":result.elapsed_time_s,"device_energy_j":result.device_energy_j,"task_communication_bytes":vr.communication_overhead_bytes-(q.request_bytes+q.response_bytes),
       "total_communication_bytes":vr.communication_overhead_bytes,"objective":obj,"verifier_passed":vr.verified,"verification_errors":"; ".join(vr.errors),
       "query_state_checks_json":json.dumps(checks,sort_keys=True),"events_json":json.dumps([{
        "event_type":ev.event_type,"start_time_s":ev.start_time_s,"end_time_s":ev.end_time_s,"payload_bytes":ev.payload_bytes,"delivered_bytes":ev.delivered_bytes,
        "energy_j":ev.energy_j,"completion_status":ev.completion_status,"measurement_time_s":ev.measurement_time_s} for ev in result.events],separators=(",",":"))}
      outputs.append(output)
    if len(outputs)!=619 or verified!=619:raise RuntimeError(f"expected 619 verified branches, got {len(outputs)} and {verified}")
    # This artifact is durably written before the separate analysis command runs.
    outpath=OUT/"missing_edge_counterfactuals.csv";write_csv(outpath,outputs)
    elapsed=time.perf_counter()-t0
    input_paths=[RAW,PILOT,META,BASE]
    metadata={"source_commit":head,"phase":"missing_edge_branches","command":"python results/edge_prediction_validation_sprint8/run_missing_edge_branches.py","exit_status":0,
      "started_utc":started,"finished_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":elapsed,"queried_total":len(queried),"existing_edge_outcomes_reused":selected_edge,
      "local_selected_episodes":selected_local,"missing_edge_counterfactuals_executed":len(outputs),"independent_verifier_passes":verified,"independent_verifier_failures":0,
      "query_state_mismatch_count":0,"numeric_tolerance":TOL,"output_path":str(outpath),"output_bytes":outpath.stat().st_size,"output_sha256":sha(outpath),
      "input_hashes":{p.name:sha(p) for p in input_paths},"analysis_completed":False}
    (OUT/"execution_metadata.json").write_text(json.dumps(metadata,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(f"queried={len(queried)} reused_edge={selected_edge} missing_edge_run={len(outputs)} verifier_passes={verified} query_mismatches=0")
    print(f"output={outpath} sha256={sha(outpath)} elapsed_seconds={elapsed:.3f}")
    return 0

if __name__=="__main__":raise SystemExit(main())
