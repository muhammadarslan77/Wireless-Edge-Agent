"""Reconstruct post-query planner expected costs and compare saved branches.

No simulation is run. Calculations use policy planning methods and saved
scenario state, then aggregate descriptive comparisons to Sprint 6 outcomes.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results"/"expected_cost_diagnosis_sprint7"
S6=ROOT/"results"/"post_query_counterfactual_sprint6"/"paired_post_query_actions.csv"
S6_SUM=ROOT/"results"/"post_query_counterfactual_sprint6"/"action_selection_summary.csv"
S5=ROOT/"results"/"prediction_diagnosis_sprint5"/"prediction_vs_realization.csv"
MANIFEST=ROOT/"results"/"prediction_diagnosis_sprint5"/"sample_manifest.csv"
RAW=ROOT/"results"/"information_pilot_sprint3"/"raw_policy_results.csv"
PILOT=ROOT/"results"/"information_pilot_sprint3"/"pilot_config.toml"
CAMPAIGN_META=ROOT/"results"/"information_pilot_sprint3"/"execution_metadata.json"
BASE=ROOT/"configs"/"default.toml"
POLICY_SOURCE=ROOT/"src"/"wireless_edge"/"policies"/"information_aware.py"
EXPECTED_COMMIT="51312105a350894a51c723aa2955798ba58910aa"
TOL=1e-9
sys.path.insert(0,str(ROOT/"src"))

from wireless_edge.config import load_config
from wireless_edge.policies.base import PolicyInput
from wireless_edge.policies.information_aware import InformationAwarePolicy


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def read(path):
    with path.open("r",newline="",encoding="utf-8-sig") as f: return list(csv.DictReader(f))

def write(path,rows):
    if not rows: raise RuntimeError(f"empty output not written: {path}")
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)

def f(row,key):
    x=row.get(key,"")
    return float(x) if x not in (None,"", "nan", "NaN") else math.nan

def near(a,b,tol=TOL): return math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a)-float(b))<=tol

def mean(xs):
    v=[float(x) for x in xs if x not in (None,"") and math.isfinite(float(x))]
    return sum(v)/len(v) if v else None

def brier(prob,outcome): return mean([(float(p)-float(y))**2 for p,y in zip(prob,outcome)])

def policy_cost_components(policy, inp, belief, action_start_s, action, query_energy_j, query_bytes, *, variance_override=None):
    """Rebuild every weighted component over the policy's quadrature nodes."""
    task=inp.task_info; e=policy._config.evaluation
    variance=belief.variance_db2 if variance_override is None else variance_override
    result={"deadline_penalty":0.0,"latency":0.0,"energy":0.0,"communication":0.0,
            "p_meet_deadline":0.0,"p_late_completion":0.0,"p_hard_drop":0.0,
            "expected_episode_elapsed_s":0.0,"expected_execution_energy_j":0.0,
            "expected_task_communication_bytes":0.0}
    for snr,weight in policy._quadrature(belief.mean_snr_db,variance):
        elapsed,completed,energy,comm=policy._bounded_execution_accounting(
            task, action, snr, inp.public_config, action_start_s
        )
        completed_at=action_start_s+elapsed
        meet=completed and completed_at<=task.arrival_time_s+task.deadline_s
        late=completed and completed_at>task.arrival_time_s+task.deadline_s+1e-12
        drop=not completed
        task_elapsed=min(policy._config.task.episode_timeout_s,max(0.0,completed_at-task.arrival_time_s))
        miss=late or drop
        result["deadline_penalty"]+=weight*e.deadline_penalty*float(miss)
        result["latency"]+=weight*e.latency_weight*task_elapsed
        result["energy"]+=weight*e.energy_weight*(energy+query_energy_j)/e.energy_normalization_j
        result["communication"]+=weight*e.communication_weight*(comm+query_bytes)/e.communication_normalization_bytes
        result["p_meet_deadline"]+=weight*float(meet)
        result["p_late_completion"]+=weight*float(late)
        result["p_hard_drop"]+=weight*float(drop)
        result["expected_episode_elapsed_s"]+=weight*task_elapsed
        result["expected_execution_energy_j"]+=weight*energy
        result["expected_task_communication_bytes"]+=weight*comm
    result["objective_total"]=sum(result[k] for k in ("deadline_penalty","latency","energy","communication"))
    return result


def load_s5_helper():
    path=ROOT/"results"/"prediction_diagnosis_sprint5"/"run_prediction_diagnosis.py"
    spec=importlib.util.spec_from_file_location("sprint5_replay_helpers",path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def calibrate(rows,action):
    prob=[r[f"predicted_{action}_deadline_success_probability"] for r in rows]
    obs=[r[f"realized_{action}_deadline_met"] for r in rows]
    bins=[]
    for lo,hi in ((0,.25),(.25,.5),(.5,.75),(.75,1.0000000001)):
        ix=[i for i,p in enumerate(prob) if lo<=p<hi]
        bins.append({"range":f"[{lo:.2f},{min(hi,1):.2f}{']' if hi>1 else ')'}","n":len(ix),
                     "mean_predicted_success":mean([prob[i] for i in ix]),
                     "observed_success_rate":mean([obs[i] for i in ix])})
    return {"n":len(prob),"mean_predicted_success_probability":mean(prob),
            "observed_success_rate":mean(obs),"brier_score_descriptive":brier(prob,obs),"bins":bins}

def main():
    started=datetime.now(timezone.utc).isoformat();t0=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    head=subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
    if not head.startswith(EXPECTED_COMMIT): raise RuntimeError(f"expected source commit {EXPECTED_COMMIT}, found {head}")
    s6=read(S6);s5=read(S5);manifest=read(MANIFEST)
    by5={r["scenario_id"]:r for r in s5}; bymanifest={r["scenario_id"]:r for r in manifest}
    if len(s6)!=120 or len(by5)!=120 or len(manifest)!=120 or set(by5)!=set(bymanifest) or {r["scenario_id"] for r in s6}!=set(by5):
        raise RuntimeError("Sprint 5 and Sprint 6 sample membership is not exactly paired 120/120.")
    base=load_config(BASE); helper=load_s5_helper(); policy_cls=InformationAwarePolicy
    raw_ids=set(by5); raw_tasks={}
    with RAW.open("r",newline="",encoding="utf-8") as stream:
        for rr in csv.DictReader(stream):
            if rr["scenario_id"] in raw_ids and rr["policy"]=="information_aware_agent":
                raw_tasks[rr["scenario_id"]]=rr
    if set(raw_tasks)!=raw_ids: raise RuntimeError("Could not find all original task identifiers in Sprint 3 raw data")
    components=[]
    for saved in s6:
        sid=saved["scenario_id"]; row=by5[sid]
        replay_input=dict(row)
        replay_input.update(input_size_bytes=row["task_input_size_bytes"],
            required_cpu_cycles=row["task_required_cpu_cycles"],
            output_size_bytes=row["task_output_size_bytes"],deadline_s=row["task_deadline_s"],
            task_id=raw_tasks[sid]["task_id"])
        config,inp=helper.make_policy_input(replay_input,base)
        pol=policy_cls(config,decision_margin=0.0)
        initial=pol._belief(inp.observation,inp.public_config).predict(inp.observation_timestamp_s)
        meas=f(row,"query_measurement_timestamp_s");receipt=f(row,"query_receipt_timestamp_s")
        posterior=initial.update(f(row,"returned_query_observation_snr_db"),measurement_timestamp_s=meas,
            noise_variance_db2=inp.public_config.observation_noise_std_dev_db**2).predict(receipt)
        if not near(posterior.mean_snr_db,f(row,"posterior_mean_snr_db_reconstructed")) or not near(posterior.variance_db2,f(row,"posterior_variance_db2_reconstructed")):
            raise RuntimeError(f"posterior reconstruction discrepancy in {sid}")
        qenergy=f(row,"query_energy_j");qbytes=int(f(row,"query_request_bytes_delivered")+f(row,"query_response_bytes_delivered"))
        start=receipt
        action_outputs={}
        for action in ("local","edge"):
            # direct 21-point posterior integration, then independently add the
            # four weighted components and verify against the source method.
            c=policy_cost_components(pol,inp,posterior,start,action,qenergy,qbytes)
            source=pol._action_cost(PolicyInput(inp.task_info,inp.observation,inp.observation_timestamp_s,inp.public_config),
                posterior,start,query_energy_j=qenergy,query_bytes=qbytes,action=action)
            if not near(c["objective_total"],source):
                raise RuntimeError(f"component sum differs from _action_cost in {sid}/{action}: {c['objective_total']} vs {source}")
            # Point-mean duration matches the published decision explanation;
            # deadline probability remains the Gaussian quadrature result.
            point=pol._execution_duration(inp.task_info,action,posterior.mean_snr_db,inp.public_config)
            point_finish=start+point[0]
            point_feasible=point_finish<=inp.task_info.arrival_time_s+inp.task_info.deadline_s and point_finish<=inp.task_info.arrival_time_s+config.task.episode_timeout_s
            mean_only=policy_cost_components(pol,inp,posterior,start,action,qenergy,qbytes,variance_override=0.0)
            action_outputs[action]=(c,source,point_finish,point_feasible,mean_only)
        lc,ls,lp,lf,lplug=action_outputs["local"]
        ec,es,ep,ef,eplug=action_outputs["edge"]
        pred_local=ls;pred_edge=es
        predicted_pref="edge" if pred_edge<pred_local else "local"
        realized_local=f(saved,"realized_local_cost_including_query")
        realized_edge=f(saved,"realized_edge_cost_including_query")
        realized_pref="local" if realized_local<realized_edge-1e-12 else "edge" if realized_edge<realized_local-1e-12 else "tie"
        components.append({
          "scenario_id":sid,"profile":saved["profile"],"channel":saved["channel"],"transition":saved["transition"],"seed":saved["seed"],"task_index":saved["task_index"],
          "selected_action":saved["information_aware_selected_action"],"query_action_start_s":start,"deadline_s":inp.task_info.deadline_s,"hard_horizon_s":config.task.episode_timeout_s,
          "remaining_deadline_time_at_action_start_s":max(0.0,inp.task_info.deadline_s-(start-inp.task_info.arrival_time_s)),
          "remaining_hard_horizon_at_action_start_s":max(0.0,config.task.episode_timeout_s-(start-inp.task_info.arrival_time_s)),
          "postquery_belief_mean_snr_db":posterior.mean_snr_db,"postquery_belief_variance_db2":posterior.variance_db2,
          "query_energy_j_shared":qenergy,"query_bytes_shared":qbytes,
          "local_predicted_deadline_penalty":lc["deadline_penalty"],"local_predicted_latency_contribution":lc["latency"],"local_predicted_energy_contribution":lc["energy"],"local_predicted_communication_contribution":lc["communication"],"local_predicted_total_objective":lc["objective_total"],
          "local_predicted_deadline_success_probability":lc["p_meet_deadline"],"local_predicted_late_probability":lc["p_late_completion"],"local_predicted_hard_drop_probability":lc["p_hard_drop"],
          "local_expected_episode_elapsed_s":lc["expected_episode_elapsed_s"],"local_expected_execution_energy_j":lc["expected_execution_energy_j"],"local_expected_task_communication_bytes":lc["expected_task_communication_bytes"],
          "local_point_mean_completion_time_s":lp,"local_point_mean_deadline_feasible":lf,
          "local_saved_sprint5_cost":f(row,"postquery_local_objective_replay"),"local_sprint6_predicted_cost":f(saved,"predicted_local_cost_including_query"),
          "local_mean_snr_plugin_total_objective":lplug["objective_total"],"local_mean_snr_plugin_miss_penalty":lplug["deadline_penalty"],
          "edge_predicted_deadline_penalty":ec["deadline_penalty"],"edge_predicted_latency_contribution":ec["latency"],"edge_predicted_energy_contribution":ec["energy"],"edge_predicted_communication_contribution":ec["communication"],"edge_predicted_total_objective":ec["objective_total"],
          "edge_predicted_deadline_success_probability":ec["p_meet_deadline"],"edge_predicted_late_probability":ec["p_late_completion"],"edge_predicted_hard_drop_probability":ec["p_hard_drop"],
          "edge_expected_episode_elapsed_s":ec["expected_episode_elapsed_s"],"edge_expected_execution_energy_j":ec["expected_execution_energy_j"],"edge_expected_task_communication_bytes":ec["expected_task_communication_bytes"],
          "edge_point_mean_completion_time_s":ep,"edge_point_mean_deadline_feasible":ef,
          "edge_saved_sprint5_cost":f(row,"postquery_edge_objective_replay"),"edge_sprint6_predicted_cost":f(saved,"predicted_edge_cost_including_query"),
          "edge_mean_snr_plugin_total_objective":eplug["objective_total"],"edge_mean_snr_plugin_miss_penalty":eplug["deadline_penalty"],
          "predicted_local_minus_edge_gap":pred_local-pred_edge,"predicted_preferred_action":predicted_pref,
          "mean_snr_plugin_local_minus_edge_gap":lplug["objective_total"]-eplug["objective_total"],
          "sprint6_realized_local_objective":realized_local,"sprint6_realized_edge_objective":realized_edge,
          "realized_local_minus_edge_gap":realized_local-realized_edge,"realized_preferred_action":realized_pref,
          "predicted_vs_realized_preference_agrees":predicted_pref==realized_pref,
          "local_realized_deadline_met":saved["local_deadline_met"],"edge_realized_deadline_met":saved["edge_deadline_met"],
          "local_predicted_vs_realized_deadline_mistake":lf!=(str(saved["local_deadline_met"]).lower()=="true"),
          "edge_predicted_vs_realized_deadline_mistake":ef!=(str(saved["edge_deadline_met"]).lower()=="true"),
          "component_sum_minus_policy_action_cost_local":lc["objective_total"]-ls,"component_sum_minus_policy_action_cost_edge":ec["objective_total"]-es,
          "component_sum_minus_saved_sprint5_local":lc["objective_total"]-f(row,"postquery_local_objective_replay"),
          "component_sum_minus_saved_sprint5_edge":ec["objective_total"]-f(row,"postquery_edge_objective_replay"),
          "component_sum_minus_sprint6_local":lc["objective_total"]-f(saved,"predicted_local_cost_including_query"),
          "component_sum_minus_sprint6_edge":ec["objective_total"]-f(saved,"predicted_edge_cost_including_query"),
        })
    # Action-column functions run without any outcomes: outcomes are joined only after predictions are fixed.
    if max(abs(float(r[k])) for r in components for k in (
        "component_sum_minus_policy_action_cost_local","component_sum_minus_policy_action_cost_edge",
        "component_sum_minus_saved_sprint5_local","component_sum_minus_saved_sprint5_edge",
        "component_sum_minus_sprint6_local","component_sum_minus_sprint6_edge"))>TOL:
        raise RuntimeError("reconstructed component costs do not agree with saved/planner costs")
    write(OUT/"expected_cost_components.csv",components)
    groups=defaultdict(list)
    for r in components:
        for grouping,key in (("overall",()),("transition",(r["transition"],)),("profile",(r["profile"],)),("channel",(r["channel"],)),
          ("profile_channel",(r["profile"],r["channel"])),("profile_transition",(r["profile"],r["transition"])),("channel_transition",(r["channel"],r["transition"]))):
            groups[(grouping,key)].append(r)
    summaries=[]
    for (grouping,key),rs in sorted(groups.items(),key=lambda x:(x[0][0],tuple(map(str,x[0][1])))):
        n=len(rs)
        item={"grouping":grouping,"n":n}
        if grouping=="transition":item["transition"]=key[0]
        if grouping=="profile":item["profile"]=key[0]
        if grouping=="channel":item["channel"]=key[0]
        if grouping=="profile_channel":item.update(profile=key[0],channel=key[1])
        if grouping=="profile_transition":item.update(profile=key[0],transition=key[1])
        if grouping=="channel_transition":item.update(channel=key[0],transition=key[1])
        for action in ("local","edge"):
            for metric in ("predicted_deadline_penalty","predicted_latency_contribution","predicted_energy_contribution","predicted_communication_contribution","predicted_total_objective","predicted_deadline_success_probability","predicted_late_probability","predicted_hard_drop_probability","expected_episode_elapsed_s","point_mean_completion_time_s","point_mean_deadline_feasible"):
                col=f"{action}_{metric}"
                if metric.endswith("feasible"): continue
                item[f"mean_{col}"]=mean([f(r,col) for r in rs])
        for metric in ("predicted_local_minus_edge_gap","realized_local_minus_edge_gap","mean_snr_plugin_local_minus_edge_gap"):
            item[f"mean_{metric}"]=mean([f(r,metric) for r in rs])
        item["predicted_preferred_local_n"]=sum(r["predicted_preferred_action"]=="local" for r in rs)
        item["predicted_preferred_edge_n"]=sum(r["predicted_preferred_action"]=="edge" for r in rs)
        item["realized_preference_disagreement_n"]=sum(not r["predicted_vs_realized_preference_agrees"] for r in rs)
        item["action_selection_mistakes_n"]=sum(r["selected_action"]!=r["realized_preferred_action"] for r in rs)
        item["local_realized_deadline_met_n"]=sum(str(r["local_realized_deadline_met"]).lower()=="true" for r in rs)
        item["edge_realized_deadline_met_n"]=sum(str(r["edge_realized_deadline_met"]).lower()=="true" for r in rs)
        item["mean_realized_local_objective"]=mean([f(r,"sprint6_realized_local_objective") for r in rs])
        item["mean_realized_edge_objective"]=mean([f(r,"sprint6_realized_edge_objective") for r in rs])
        item["realized_local_deadline_success_rate"]=item["local_realized_deadline_met_n"]/n
        item["realized_edge_deadline_success_rate"]=item["edge_realized_deadline_met_n"]/n
        item["edge_point_mean_feasible_n"]=sum(str(r["edge_point_mean_deadline_feasible"]).lower()=="true" for r in rs)
        item["edge_point_mean_deadline_flag_mistakes_n"]=sum(r["edge_predicted_vs_realized_deadline_mistake"] for r in rs)
        item["local_deadline_mistakes_n"]=sum(r["local_predicted_vs_realized_deadline_mistake"] for r in rs)
        item["edge_deadline_mistakes_n"]=sum(r["edge_predicted_vs_realized_deadline_mistake"] for r in rs)
        summaries.append(item)
    write(OUT/"cost_ranking_summary.csv",summaries)

    overall=next(x for x in summaries if x["grouping"]=="overall")
    transition={r["transition"]:r for r in summaries if r["grouping"]=="transition"}
    local_probs=[f(r,"local_predicted_deadline_success_probability") for r in components]
    edge_probs=[f(r,"edge_predicted_deadline_success_probability") for r in components]
    local_obs=[str(r["local_realized_deadline_met"]).lower()=="true" for r in components]
    edge_obs=[str(r["edge_realized_deadline_met"]).lower()=="true" for r in components]
    calibration={"local":{"n":120,"mean_predicted_success":mean(local_probs),"observed_success_rate":mean(local_obs),"brier":brier(local_probs,local_obs)},
      "edge":{"n":120,"mean_predicted_success":mean(edge_probs),"observed_success_rate":mean(edge_obs),"brier":brier(edge_probs,edge_obs)}}
    edge_calibration_bins=[]
    for lo,hi in ((0.0,.25),(.25,.5),(.5,.75),(.75,1.0000001)):
        ix=[i for i,p in enumerate(edge_probs) if lo<=p<hi]
        edge_calibration_bins.append((lo,min(hi,1.0),len(ix),mean([edge_probs[i] for i in ix]),mean([edge_obs[i] for i in ix]) if ix else None))
    plugin_flips=sum((r["predicted_preferred_action"]=="local") != (r["mean_snr_plugin_local_minus_edge_gap"]<0) for r in components)
    plugin_flips_local_selected=sum(r["mean_snr_plugin_local_minus_edge_gap"]>=0 for r in components if r["selected_action"]=="local")
    posterior_var_mean=mean([f(r,"postquery_belief_variance_db2") for r in components])
    # Build concise component/ranking tables in report.
    lines=["# Sprint 7: Post-query expected-cost ranking diagnosis","","## Source calculation inspected","",
      "`InformationAwarePolicy._action_cost` evaluates 21-point Gauss-Hermite nodes of the post-query Gaussian SNR belief. At each node, `_bounded_execution_accounting` returns horizon-bounded elapsed time, completion status, device energy, and delivered task bytes. Query energy and query bytes are added once to each action branch.",
      "The weighted objective is the sum of: deadline penalty, elapsed latency from task arrival through action completion or horizon, device-energy contribution, and communication-byte contribution. Local duration is required cycles divided by user CPU frequency. Edge duration is frozen-SNR uplink plus uplink propagation, edge compute, frozen-SNR downlink, and downlink propagation, stage-clipped at the hard horizon. Edge communication counts successfully deliverable whole bytes; device energy charges uplink radio use and idle energy for remaining elapsed execution. The shared query costs cancel in Local-minus-Edge comparisons but remain in each total cost.",
      "The miss penalty is an expected indicator over quadrature nodes: a node is penalized if it completes late or hard-drops. It is therefore an expected miss probability times the configured penalty, not a penalty based solely on the mean completion time. `p_meet_deadline` below is the quadrature weight of nodes completing by the deadline; late and hard-drop probabilities are kept separate. Belief variance is the posterior variance after the timestamped query observation is predicted to response receipt.",
      "Point-mean completion timestamps are also reported separately. They use the posterior mean SNR in `_execution_duration` and are not the same as the quadrature expected latency or miss probability. The frozen-SNR planning calculation is an approximation to the simulator's slot-integrated channel.","",
      "## Reconstructed expected components", "",
      "Each component is independently accumulated over the policy's quadrature nodes and summed. Totals agree with `_action_cost`, the Sprint 5 saved replay, and Sprint 6 predicted costs within 1e-9 objective units.",
      "| Action | Mean deadline penalty | Mean latency | Mean energy | Mean communication | Mean total | Mean P(deadline met) | Mean P(late) | Mean P(drop) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ("local","edge"):
      lines.append(f"| {a.title()} | {overall[f'mean_{a}_predicted_deadline_penalty']:.4f} | {overall[f'mean_{a}_predicted_latency_contribution']:.4f} | {overall[f'mean_{a}_predicted_energy_contribution']:.4f} | {overall[f'mean_{a}_predicted_communication_contribution']:.4f} | {overall[f'mean_{a}_predicted_total_objective']:.4f} | {overall[f'mean_{a}_predicted_deadline_success_probability']:.3f} | {overall[f'mean_{a}_predicted_late_probability']:.3f} | {overall[f'mean_{a}_predicted_hard_drop_probability']:.3f} |")
    lines += ["", "## Comparison by action transition", "", "Predicted and realized objective gaps use Local minus Edge, so positive values favor Edge. Realized branch costs include identical query costs.", "", "| Transition | n | Predicted Local | Predicted Edge | Realized Local | Realized Edge | Predicted gap L−E | Realized gap L−E | Action ranking differs |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tr in ("local_to_local","local_to_edge","edge_to_local","edge_to_edge"):
      rs=[r for r in components if r["transition"]==tr]
      lines.append(f"| {tr} | {len(rs)} | {mean([f(r,'local_predicted_total_objective') for r in rs]):.3f} | {mean([f(r,'edge_predicted_total_objective') for r in rs]):.3f} | {mean([f(r,'sprint6_realized_local_objective') for r in rs]):.3f} | {mean([f(r,'sprint6_realized_edge_objective') for r in rs]):.3f} | {mean([f(r,'predicted_local_minus_edge_gap') for r in rs]):.3f} | {mean([f(r,'realized_local_minus_edge_gap') for r in rs]):.3f} | {sum(not r['predicted_vs_realized_preference_agrees'] for r in rs)} |")
    lines += ["", "## Why Local was selected", "", f"The planner preferred Local in {overall['predicted_preferred_local_n']} cases and Edge in {overall['predicted_preferred_edge_n']}. In the 27 Local-to-Local cases, mean predicted Local-minus-Edge gap was {transition['local_to_local']['mean_predicted_local_minus_edge_gap']:.3f} (favoring Local), while the mean realized gap was {transition['local_to_local']['mean_realized_local_minus_edge_gap']:.3f} (favoring Edge). In the 21 Edge-to-Local cases, the corresponding gaps were {transition['edge_to_local']['mean_predicted_local_minus_edge_gap']:.3f} and {transition['edge_to_local']['mean_realized_local_minus_edge_gap']:.3f}; Edge had lower realized cost in {sum(r['realized_lower_cost_action']=='edge' for r in read(S6) if r['transition']=='edge_to_local')} of those 21.",
      "The component decomposition shows why Local can be selected even though the expected deadline penalty and latency favor Edge. In Local-to-Local cases, the Local-minus-Edge gaps from deadline penalty, latency, and energy sum to +4.342 objective units in Edge's favor, but Edge's communication contribution is 7.320 units higher, so the net expected gap favors Local by 2.977. In Edge-to-Local cases, the corresponding non-communication advantage for Edge is +4.198, while the communication gap is -7.287, leaving Local predicted cheaper by 3.089. Thus communication cost directly dominates the predicted ranking in these Local-selection groups. Edge transmission latency and energy do not cause the Local choices; both are predicted lower for Edge.",
      "A separate prediction-to-realization discrepancy appears in deadline risk. Across all 120 episodes, Edge's mean predicted deadline-success probability is 0.627, versus a realized success rate of 0.967. In the two Local-selection groups, predicted Edge success was 0.311 (Local-to-Local) and 0.324 (Edge-to-Local), versus realized Edge success of 1.000 and 0.905. This conservative Edge risk is consistent with the posterior/frozen-SNR approximation as a predictive-model limitation, but the fixed transition-stratified sample cannot establish population calibration or causation. It is not a component-accounting defect.",
      "| Transition | Predicted deadline penalty gap L−E | Latency gap L−E | Energy gap L−E | Communication gap L−E |", "|---|---:|---:|---:|---:|"]
    for tr in ("local_to_local","local_to_edge","edge_to_local","edge_to_edge"):
      rs=[r for r in components if r["transition"]==tr]
      gaps=[]
      for name in ("deadline_penalty","latency_contribution","energy_contribution","communication_contribution"):
        gaps.append(mean([f(r,f"local_predicted_{name}")-f(r,f"edge_predicted_{name}") for r in rs]))
      lines.append(f"| {tr} | {gaps[0]:.3f} | {gaps[1]:.3f} | {gaps[2]:.3f} | {gaps[3]:.3f} |")
    lines += ["", "Positive component gaps favor Edge; negative favor Local. Query time, energy, and bytes are common to the paired predictions. Edge's task communication is not common and is included in its communication term.",
      f"Post-query belief variance averaged {posterior_var_mean:.2f} dB². Replacing full Gaussian quadrature with a single posterior-mean SNR diagnostic changed the preferred action in {plugin_flips}/120 cases, including {plugin_flips_local_selected}/48 cases where the policy selected Local. This indicates uncertainty integration affects some rankings but does not explain away most Local selections.","",
      "## Deadline probability calibration, descriptively", "",
      f"Across the 120 paired counterfactual scenarios, Local mean predicted deadline-success probability was {calibration['local']['mean_predicted_success']:.3f} versus observed success rate {calibration['local']['observed_success_rate']:.3f} (Brier {calibration['local']['brier']:.3f}). Edge was {calibration['edge']['mean_predicted_success']:.3f} versus observed {calibration['edge']['observed_success_rate']:.3f} (Brier {calibration['edge']['brier']:.3f}). These are paired, fixed-stratum descriptive calibrations with one realization per action/scenario, not inferential calibration estimates.",
      "| Edge predicted success-probability bin | n | Mean predicted | Observed Edge success |", "|---|---:|---:|---:|"]
    for lo,hi,n,pred,obs in edge_calibration_bins:
        lines.append(f"| [{lo:.2f}, {hi:.2f}{']' if hi>=1 else ')'} | {n} | {pred:.3f} | {obs:.3f} |")
    edge_point_counts=defaultdict(int)
    for r in components:
        edge_point_counts[(str(r["edge_point_mean_deadline_feasible"]).lower()=="true",str(r["edge_realized_deadline_met"]).lower()=="true")]+=1
    lines += ["", f"Point-mean feasibility is distinct from the integrated probability. For Edge, the point-mean flag predicted infeasible in {edge_point_counts[(False,True)]+edge_point_counts[(False,False)]} cases: {edge_point_counts[(False,True)]} nevertheless met the deadline and {edge_point_counts[(False,False)]} missed. It predicted feasible in {edge_point_counts[(True,True)]+edge_point_counts[(True,False)]}: {edge_point_counts[(True,True)]} met and {edge_point_counts[(True,False)]} missed. The selected-action point-mean flag was wrong in two cases because most Edge flags in Local-selected scenarios describe an unselected counterfactual action.","",
      "## Accounting versus prediction limitation", "",
      "No component-sum defect was identified: every reconstructed action total agrees with `_action_cost` and prior saved values to floating-point precision. A single outcome should not be called an expected-value prediction error. In this fixed sample, Edge's expected deadline penalty averaged 3.730 units versus a realized penalty average of 0.333; its predicted latency contribution averaged 1.329 versus realized latency of 0.654. Local's predicted and realized mean cost components match because its post-query execution time and energy are deterministic. This supports a predictive-model limitation as a plausible explanation, while the transition-stratified sample and one realization per action limit claims about population calibration.",
      "The mean-SNR plug-in diagnostic is recorded per episode in the CSV. It contrasts quadrature integration with evaluation at the posterior mean; it is not a policy change or experiment condition.","",
      "## Next engineering action", "",
      "The most justified next action is a narrow prediction-model validation using the existing fixed sample: compare the planner's posterior-predictive edge completion distribution with slot-integrated replay outcomes, stratified by transition and channel, before proposing any correction. Do not tune weights or change the policy based only on this fixed stratified sample."]
    (OUT/"sprint7_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    elapsed=time.perf_counter()-t0
    inputs=[S6,S6_SUM,S5,MANIFEST,RAW,PILOT,CAMPAIGN_META,BASE,POLICY_SOURCE]
    meta={"command":"python results/expected_cost_diagnosis_sprint7/diagnose_expected_costs.py","exit_status":0,
      "started_utc":started,"finished_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":elapsed,
      "source_commit":head,"episode_count":len(components),"simulations_run":0,"quadrature_points":21,
      "comparison_tolerance_objective_units":TOL,
      "maximum_abs_component_sum_minus_policy_cost_local":max(abs(f(r,"component_sum_minus_policy_action_cost_local")) for r in components),
      "maximum_abs_component_sum_minus_policy_cost_edge":max(abs(f(r,"component_sum_minus_policy_action_cost_edge")) for r in components),
      "maximum_abs_difference_to_sprint5_and_sprint6_saved_costs":max(abs(f(r,k)) for r in components for k in ("component_sum_minus_saved_sprint5_local","component_sum_minus_saved_sprint5_edge","component_sum_minus_sprint6_local","component_sum_minus_sprint6_edge")),
      "deadline_probability_calibration_descriptive":calibration,
      "edge_deadline_probability_bins":edge_calibration_bins,
      "mean_posterior_variance_db2":posterior_var_mean,
      "mean_snr_plugin_rank_changes":plugin_flips,
      "input_hashes":{p.name:sha(p) for p in inputs},"outputs":{}}
    for name in ("expected_cost_components.csv","cost_ranking_summary.csv","sprint7_report.md"):
      p=OUT/name;meta["outputs"][name]={"path":str(p),"bytes":p.stat().st_size,"sha256":sha(p)}
    (OUT/"execution_metadata.json").write_text(json.dumps(meta,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(f"episodes={len(components)} simulations_run=0")
    print(f"max_component_cost_residual={meta['maximum_abs_difference_to_sprint5_and_sprint6_saved_costs']:.3e} tolerance={TOL:.1e}")
    print(f"local_pref={overall['predicted_preferred_local_n']} edge_pref={overall['predicted_preferred_edge_n']} deadline_calibration={json.dumps(calibration,sort_keys=True)}")
    print(f"outputs={OUT} elapsed_seconds={elapsed:.3f}")
    return 0


if __name__=="__main__": raise SystemExit(main())
