"""Held-out Sprint 15 simulation. Independent worker processes, single checkpoint writer."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import tomllib

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
import numpy as np
from wireless_edge import load_config
from wireless_edge.channel import generate_channel_trace
from wireless_edge.environment import EpisodeEnvironment
from wireless_edge.experiments.scenarios import FactorialCondition, QueryCostLevel, apply_condition_config
from wireless_edge.metrics import TaskOutcome, aggregate_metrics
from wireless_edge.models import Task
from wireless_edge.policies.base import PolicyInput, PublicPolicyConfig
from wireless_edge.policies.baselines import AlwaysLocalPolicy, AlwaysEdgePolicy
from wireless_edge.policies.information_aware import InformationAwarePolicy
from wireless_edge.query_tool import QueryTool
from wireless_edge.verification import verify_episode
from results.slot_aware_optimization_sprint11.optimized_slot_aware_agent import OptimizedSlotAwareInformationAwarePolicy as SlotQuery
from results.slot_aware_query_ablation_sprint13.slot_aware_no_query import SlotAwareNoQueryPolicy as SlotNoQuery, TRAJECTORIES

C = tomllib.loads((OUT/"pilot_config.toml").read_text())
BASE = load_config(ROOT/C["base_config"])
LEVELS = {k:QueryCostLevel(**v) for k,v in tomllib.loads((ROOT/C["factor_config"]).read_text())["query_cost"].items()}
POLICIES = C["baseline_names"]
CELLS = list(itertools.product(C["seeds"], C["cycles"], C["means_db"], C["costs"], C["qualities"], C["ages"]))
RAW = OUT/"raw_policy_results.csv"
MAN = OUT/"progress_manifest.json"
META = OUT/"execution_metadata.json"
CMD = "python results/competitive_query_pilot_sprint15/run_competitive_pilot.py"

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def stamp():
    return datetime.now(timezone.utc).isoformat()

def atomic(path, writer):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)

def save_json(path, value):
    atomic(path,lambda f:json.dump(value,f,indent=2,allow_nan=False))

def save_csv(path, rows):
    def write(f):
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    atomic(path,write)

def context(index):
    seed,p,snr,cost,quality,age=CELLS[index]
    stream=[15,seed,list(C["cycles"]).index(p),C["costs"].index(cost),C["qualities"].index(quality),C["ages"].index(age)]
    ch,obs=(int(np.random.SeedSequence([*stream,purpose]).generate_state(1)[0]) for purpose in (1,2))
    sid=f"s15-{seed}-{p}-{snr}dB-{cost}-{quality}-{age}"
    task=Task(index,C["input_bytes"],C["cycles"][p],C["deadline_s"],C["output_bytes"],0.)
    # apply_condition_config uses only observation and query factors. Numeric SNR
    # explicitly enters both the public configuration and the generated trace.
    cfg=apply_condition_config(BASE,FactorialCondition("good" if snr==15 else "poor",quality,age,cost,"strict"),LEVELS)
    w=cfg.wireless
    trace=generate_channel_trace(seed=ch,horizon_s=C["horizon_s"],mean_snr_db=float(snr),sigma_db=w.channel_std_dev_db,
        temporal_correlation=w.temporal_correlation,slot_duration_s=w.channel_slot_duration_s,prehistory_s=C["prehistory_s"])
    common=dict(cell=index,scenario_id=sid,seed=seed,profile=p,mean_db=snr,query_cost=cost,quality=quality,
        age=age,channel_seed=ch,observation_seed=obs,input_bytes=task.input_size_bytes,cycles=task.required_cpu_cycles,
        output_bytes=task.output_size_bytes,deadline_s=task.deadline_s)
    return common,task,cfg,trace

def run_cell(index):
    common,task,cfg,trace=context(index)
    sid=common["scenario_id"]
    impls=(AlwaysLocalPolicy(),AlwaysEdgePolicy(),InformationAwarePolicy(cfg,decision_margin=C["margin"]),
        SlotNoQuery(cfg,scenario_id=sid,decision_margin=C["margin"]),SlotQuery(cfg,scenario_id=sid,decision_margin=C["margin"]))
    public=PublicPolicyConfig.from_project_config(cfg,channel_mean_snr_db=float(common["mean_db"]))
    rows=[]
    for name,policy in zip(POLICIES,impls,strict=True):
        env=EpisodeEnvironment(episode_id=f"{sid}-{name}",task=task,config=cfg,channel_trace=trace,observation_seed=common["observation_seed"])
        obs=env.observe_channel()
        inp=PolicyInput(task,obs,obs.observed_at_s,public)
        args=(inp,QueryTool(env.query_port)) if name in (POLICIES[2],POLICIES[4]) else (inp,)
        start=time.perf_counter()
        decision=policy.decide(*args)
        runtime=time.perf_counter()-start
        result=env.execute(decision.action)
        v=verify_episode(task=task,config=cfg,channel_trace=trace,result=result)
        metrics=aggregate_metrics([TaskOutcome(task,result)],cfg.evaluation)
        q=getattr(decision,"query_result",None)
        total_energy=v.reconstructed_device_energy_j+(q.query_energy_j if q else 0.)
        obj=10*(not v.deadline_met)+v.reconstructed_elapsed_time_s+0.1*total_energy+0.1*v.communication_overhead_bytes/1024
        if not v.verified or abs(metrics.objective_value-obj)>1e-9:
            raise ValueError((sid,name,v.errors,obj,metrics.objective_value))
        qb=q.request_bytes+q.response_bytes if q else 0
        rows.append(dict(common,policy=name,initial_snr_db=obs.observed_snr_db,initial_observation_age_s=obs.sample_age_s,
            observation_timestamp_s=obs.observed_at_s,query=int(q is not None),query_status=("success" if q.completed else "timeout") if q else "none",
            query_latency_s=q.actual_query_latency_s if q else 0., query_energy_j=q.query_energy_j if q else 0.,
            measurement_s=q.measurement_timestamp_s if q else None,receipt_s=q.response_receipt_timestamp_s if q else None,
            returned_snr_db=q.observation.observed_snr_db if q and q.observation else None,
            action=decision.action,deadline_success=int(v.deadline_met),completion=int(result.completed),hard_drop=int(v.dropped),
            latency_s=result.elapsed_time_s,energy_j=result.device_energy_j,query_bytes=qb,task_bytes=v.communication_overhead_bytes-qb,
            total_bytes=v.communication_overhead_bytes,objective=metrics.objective_value,
            expected_noquery=getattr(decision,"expected_cost_without_query",None),expected_query=getattr(decision,"expected_cost_with_query",None),
            decision_s=runtime,states=getattr(policy,"predictive_state_evaluations",0),
            trajectories=getattr(policy,"predictive_trajectory_evaluations",0),verified=int(v.verified)))
    a,b=rows[-2:]
    if len({r["initial_snr_db"] for r in rows})!=1 or a["expected_noquery"]!=b["expected_noquery"] or a["query"] or a["trajectories"]!=128 or b["trajectories"]!=128*b["states"]:
        raise ValueError(f"Pairing or initial predictor mismatch: {sid}")
    if not b["query"] and (a["action"]!=b["action"] or a["objective"]!=b["objective"]):
        raise ValueError(f"Unqueried divergence: {sid}")
    return rows

def preflight():
    old=json.loads((ROOT/"results/slot_aware_query_ablation_sprint13/execution_metadata.json").read_text())
    evidence=json.loads((ROOT/"results/slot_aware_optimization_sprint11/correctness_results.json").read_text())
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    targets={key:Path(inspect.getfile(cls)) for key,cls in [("no_query_policy_sha256",SlotNoQuery),("sprint11_candidate_sha256",SlotQuery)]}
    targets.update(base_config_sha256=ROOT/C["base_config"],stage7_config_sha256=ROOT/C["factor_config"])
    hashes={key:digest(path) for key,path in targets.items()}
    if head!=C["commit"] or subprocess.run(["git","diff","--quiet","HEAD","--","src"],cwd=ROOT).returncode or any(old[k]!=v for k,v in hashes.items()):
        raise ValueError("Implementation or configuration mismatch")
    a,t,c,tr=context(0)
    other=context(0)
    if len(CELLS)!=240 or len(set(CELLS))!=240 or c.task.episode_timeout_s!=10 or t.output_size_bytes!=10000 or not evidence["passed"] or old["new_verifier_passes"]!=160:
        raise ValueError("Pilot configuration or verifier evidence mismatch")
    if tr!=other[3] or a!=other[0] or TRAJECTORIES!=128 or SlotQuery._action_cost is not SlotNoQuery._action_cost or SlotQuery._belief is not SlotNoQuery._belief or SlotQuery._stream_id is not SlotNoQuery._stream_id:
        raise ValueError("Prediction or pairing preflight failed")
    if "query_tool" in inspect.signature(SlotNoQuery.decide).parameters or "query_tool" not in inspect.signature(SlotQuery.decide).parameters:
        raise ValueError("Unexpected query interface")
    return dict(commit=head,hashes=hashes,simulator_tree=subprocess.check_output(["git","rev-parse","HEAD:src/wireless_edge"],text=True).strip(),
        predictor_sources={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/"results/slot_aware_policy_sprint10/slot_aware_agent.py",ROOT/"results/slot_aware_prediction_sprint9/slot_aware_predictor.py")},
        prior_verifier_passes=old["new_verifier_passes"],prior_predictor_checks=evidence["passed"],config_hash=digest(OUT/"pilot_config.toml"))

def simulate():
    check=preflight()
    lock=OUT/".running"
    # Windows releases this advisory lock even if the coordinator crashes.
    import msvcrt
    with lock.open("a+b") as guard:
        guard.seek(0)
        msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        coordinate(check)
    lock.unlink(missing_ok=True)

def coordinate(check):
    old=json.loads(MAN.read_text()) if MAN.exists() else {}
    if old and old["preflight"]!=check:
        raise ValueError("Checkpoint input fingerprint mismatch")
    rows=list(csv.DictReader(RAW.open(newline=""))) if RAW.exists() else []
    if rows and not old:
        raise ValueError("Missing manifest")
    done={int(r["cell"]) for r in rows}
    if len(rows)!=5*len(done) or any(i not in range(240) or {r["policy"] for r in rows if int(r["cell"])==i}!=set(POLICIES) for i in done) or any(int(r["verified"])!=1 for r in rows):
        raise ValueError("Incomplete or unexpected checkpoint")
    manifest=dict(preflight=check,start=old.get("start",stamp()),completed_cells=sorted(done),simulation_command=CMD+" --simulate",workers=C["workers"],
        simulation_runner_hash=digest(Path(__file__)),initial_runner_hash=old.get("simulation_runner_hash"),
        recovery="Initial coordinator stopped before publishing the combined CSV because a supplementary closure check omitted query energy. 19 complete worker checkpoints were recovered. Uncheckpointed computations were repeated with identical seeds. Timing spans two attempts.")
    save_json(MAN,manifest)
    def worker(i):
        proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--cell",str(i)],capture_output=True,text=True)
        if proc.returncode:
            raise RuntimeError(f"Cell {i}: {proc.stderr}")
        return json.loads(proc.stdout)
    with ThreadPoolExecutor(max_workers=C["workers"]) as pool:
        futures=[pool.submit(worker,i) for i in range(240) if i not in done]
        for f in as_completed(futures):
            try:
                batch=f.result()
            except Exception:
                for pending in futures:
                    pending.cancel()
                raise
            rows.extend(batch)
            done.add(batch[0]["cell"])
            save_csv(RAW,rows)
            manifest.update(completed_cells=sorted(done),rows=len(rows),last_checkpoint=stamp())
            save_json(MAN,manifest)
            if len(done)%24==0:
                print(f"{len(done)}/240 cells recorded",flush=True)
    manifest.update(status="complete",finish=old.get("finish",stamp()),raw_sha256=digest(RAW),verified=len(rows))
    save_json(MAN,manifest)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cell",type=int,help=argparse.SUPPRESS)
    mode.add_argument("--simulate",action="store_true")
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--analyze",action="store_true")
    args=parser.parse_args()
    if args.cell is not None:
        import traceback
        spool=OUT/"checkpoints"
        spool.mkdir(exist_ok=True)
        try:
            path=spool/f"{args.cell:03d}.json"
            if path.exists():
                batch=json.loads(path.read_text())
            else:
                batch=run_cell(args.cell)
                save_json(path,batch)
            print(json.dumps(batch,allow_nan=False))
        except Exception:
            (spool/f"{args.cell:03d}.err").write_text(traceback.format_exc())
            raise
    elif args.preflight:
        print(json.dumps(preflight(),indent=2))
    elif args.simulate:
        simulate()
    else:
        from summarize_competitive_pilot import analyze
        analyze()

