"""Analyze recorded outcomes only. Differences are Query minus No-Query; advantages use the opposite sign."""
import csv
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
from statistics import mean
import sys
import time
import tomllib

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SRC=OUT.parent/"competitive_query_pilot_sprint15"
TOL=1e-9
Q="Slot-Aware Query"
N="Slot-Aware No-Query"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(name):
    with (SRC/name).open(newline="",encoding="utf8") as f:
        return list(csv.DictReader(f))

def save(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def check(x,y,label):
    if not math.isclose(x,y,rel_tol=0.,abs_tol=TOL):
        raise ValueError((label,x,y))
    return abs(x-y)

def main():
    start=time.perf_counter()
    meta=json.loads((SRC/"execution_metadata.json").read_text())
    names=["raw_policy_results.csv","paired_query_comparison.csv","query_transition_analysis.csv","pilot_config.toml","run_competitive_pilot.py","summarize_competitive_pilot.py"]
    hashes={name:sha(SRC/name) for name in names}
    if any(meta["sha256"][k]!=v for k,v in hashes.items()):
        raise ValueError("Accepted Sprint 15 input hash mismatch")
    conf=tomllib.loads((SRC/"pilot_config.toml").read_text())
    e=tomllib.loads((ROOT/conf["base_config"]).read_text())["evaluation"]
    wD,wL=e["deadline_penalty"],e["latency_weight"]
    wE=e["energy_weight"]/e["energy_normalization_j"]
    wB=e["communication_weight"]/e["communication_normalization_bytes"]
    raw=defaultdict(dict)
    for r in read(names[0]):
        group=raw[r["scenario_id"]]
        if r["policy"] in group or int(r["verified"])!=1:
            raise ValueError("Duplicate or unverified row")
        group[r["policy"]]=r
    paired=read(names[1])
    if len(paired)!=240 or len(raw)!=240 or {r["scenario_id"] for r in paired}!=set(raw) or any(set(g)!=set(conf["baseline_names"]) for g in raw.values()):
        raise ValueError("Incomplete pairing")
    episodes=[]
    residuals=[]
    for p in paired:
        sid=p["scenario_id"]
        g=raw[sid]
        q,n=g[Q],g[N]
        delta=lambda k:float(q[k])-float(n[k])
        check(delta("objective"),float(p["delta_objective"]),sid)
        if q["query"]!=p["query"] or n["query"]!="0" or q["action"]!=p["to_action"] or n["action"]!=p["from_action"]:
            raise ValueError(sid)
        if not int(q["query"]):
            check(delta("objective"),0,sid)
            continue
        row={k:q[k] for k in ("scenario_id","seed","profile","mean_db","quality","age","query_cost","initial_snr_db","initial_observation_age_s","query_status","observation_timestamp_s","measurement_s","receipt_s","returned_snr_db")}
        row.update(from_action=n["action"],to_action=q["action"],expected_query=float(q["expected_query"]),expected_noquery=float(q["expected_noquery"]),
                   predicted_advantage=float(q["expected_noquery"])-float(q["expected_query"]),query_latency_s=float(q["query_latency_s"]),
                   query_energy_j=float(q["query_energy_j"]),signaling_bytes=int(q["query_bytes"]),ablation_objective=float(n["objective"]),agent_objective=float(q["objective"]),
                   delta_objective=delta("objective"),realized_advantage=-delta("objective"),delta_deadline_success=delta("deadline_success"),
                   delta_latency_s=delta("latency_s"),delta_energy_j=delta("energy_j"),delta_task_bytes=delta("task_bytes"),delta_total_bytes=delta("total_bytes"))
        for r in (q,n):
            check(int(r["query_bytes"])+int(r["task_bytes"]),int(r["total_bytes"]),sid)
            residuals.append(check(wD*(1-int(r["deadline_success"]))+wL*float(r["latency_s"])+wE*float(r["energy_j"])+wB*int(r["total_bytes"]),float(r["objective"]),sid))
        row.update(penalty=-wD*row["delta_deadline_success"],latency=wL*row["delta_latency_s"],energy=wE*row["delta_energy_j"],
                   communication=wB*row["delta_total_bytes"],signaling=wB*row["signaling_bytes"],task_communication=wB*row["delta_task_bytes"])
        row["decomposition_error"]=check(row["delta_objective"],sum(row[k] for k in ("penalty","latency","energy","signaling","task_communication")),sid)
        residuals.append(row["decomposition_error"])
        # Both immediate fixed-action alternatives actually ran in Sprint 15.
        fixed=g["Always "+q["action"].title()]
        check(float(n["objective"]),float(g["Always "+n["action"].title()]["objective"]),sid)
        row["immediate_action_change_cost"]=float(fixed["objective"])-float(n["objective"])
        row["direct_query_cost"]=wL*row["query_latency_s"]+wE*row["query_energy_j"]+row["signaling"]
        row["post_receipt_execution_duration_s"]=float(q["latency_s"])-row["query_latency_s"]
        row["execution_duration_delta_same_final_action_s"]=row["post_receipt_execution_duration_s"]-float(fixed["latency_s"])
        row["execution_energy_delta_same_final_action_j"]=float(q["energy_j"])-row["query_energy_j"]-float(fixed["energy_j"])
        row["execution_timing_cost_excl_penalty"]=wL*row["execution_duration_delta_same_final_action_s"]+wE*row["execution_energy_delta_same_final_action_j"]+wB*(int(q["task_bytes"])-int(fixed["task_bytes"]))
        row["same_final_action_deadline_cost"]=wD*(int(fixed["deadline_success"])-int(q["deadline_success"]))
        residuals.append(check(row["delta_objective"],sum(row[k] for k in ("immediate_action_change_cost","direct_query_cost","execution_timing_cost_excl_penalty","same_final_action_deadline_cost")),sid))
        row["immediate_final_action_latency_s"]=float(fixed["latency_s"])
        row["immediate_deadline_slack_s"]=float(q["deadline_s"])-float(fixed["latency_s"])
        episodes.append(row)
    if len(episodes)!=62:
        raise ValueError("Queried subset mismatch")
    summary=[]
    reference={(r["from_action"],r["to_action"]):r for r in read(names[2])}
    for a,b in (("local","local"),("local","edge"),("edge","local"),("edge","edge"),("same","same"),("changed","changed"),("all","all")):
        if a in ("local","edge"):
            rs=[r for r in episodes if (r["from_action"],r["to_action"])==(a,b)]
        elif a=="all":
            rs=episodes
        else:
            rs=[r for r in episodes if (r["from_action"]==r["to_action"])==(a=="same")]
        z=dict(group=f"{a}-{b}",n=len(rs),wins=sum(r["delta_objective"] < -1e-12 for r in rs),losses=sum(r["delta_objective"]>1e-12 for r in rs),
               deadline_gains=sum(r["delta_deadline_success"]>0 for r in rs),deadline_losses=sum(r["delta_deadline_success"]<0 for r in rs))
        for k in ("expected_noquery","expected_query","predicted_advantage","realized_advantage","delta_objective","penalty","latency","energy","communication","signaling","task_communication","direct_query_cost","execution_timing_cost_excl_penalty","same_final_action_deadline_cost","immediate_action_change_cost","query_latency_s","query_energy_j","signaling_bytes"):
            z["mean_"+k]=mean(r[k] for r in rs)
            z["sum_"+k]=math.fsum(r[k] for r in rs)
        if (a,b) in reference:
            for k in ("n","wins","losses","deadline_gains","deadline_losses","mean_delta_objective"):
                check(z[k],float(reference[a,b][k]),k)
        summary.append(z)
    save("query_episode_decomposition.csv",episodes)
    save("transition_summary.csv",summary)
    paths=[Path(__file__),OUT/"transition_summary.csv",OUT/"query_episode_decomposition.csv",OUT/"research_closure_memo.md"]
    record=dict(command="python results/query_value_closure_sprint16/analyze_query_value.py",utc=datetime.now(timezone.utc).isoformat(),elapsed_s=time.perf_counter()-start,
                python=platform.python_version(),source_commit=conf["commit"],inputs_sha256=hashes,base_config_sha256=sha(ROOT/conf["base_config"]),
                sprint15_metadata_sha256=sha(SRC/"execution_metadata.json"),outputs_sha256={p.name:sha(p) for p in paths if p.exists()},
                rows=62,matched_cells=240,source_records=1200,new_executions=0,absolute_tolerance=TOL,max_abs_closure_error=max(residuals),exit_code=0)
    (OUT/"execution_metadata.json").write_text(json.dumps(record,indent=2)+"\n")
    print(f"62 queried episodes; {len(summary)} summary rows; max closure residual {max(residuals):.3g}")

if __name__=="__main__":
    main()

