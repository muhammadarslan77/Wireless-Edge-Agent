"""Analyze all queried Sprint 3 episodes without executing simulations."""
from __future__ import annotations
import csv,hashlib,importlib.util,json,math,subprocess,sys,time
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/"results"/"edge_prediction_validation_sprint8"
RAW=ROOT/"results"/"information_pilot_sprint3"/"raw_policy_results.csv"
MISSING=OUT/"missing_edge_counterfactuals.csv"; BRANCH_META=OUT/"execution_metadata.json"
S5=ROOT/"results"/"prediction_diagnosis_sprint5"/"run_prediction_diagnosis.py"
S5_CSV=ROOT/"results"/"prediction_diagnosis_sprint5"/"prediction_vs_realization.csv"
S7=ROOT/"results"/"expected_cost_diagnosis_sprint7"/"diagnose_expected_costs.py"
S6=ROOT/"results"/"post_query_counterfactual_sprint6"/"paired_post_query_actions.csv"
BASE=ROOT/"configs"/"default.toml"; POLICY_SOURCE=ROOT/"src"/"wireless_edge"/"policies"/"information_aware.py"
EXPECTED="51312105a350894a51c723aa2955798ba58910aa"; TOL=1e-9; RANK_TOL=1e-12
sys.path.insert(0,str(ROOT/"src"))
from wireless_edge.config import load_config
from wireless_edge.policies.information_aware import InformationAwarePolicy

def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def read(p):
 with p.open("r",newline="",encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def write(p,rows):
 if not rows:raise RuntimeError(f"empty output not written {p}")
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with p.open("w",newline="",encoding="utf-8") as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
def f(r,k):
 x=r.get(k,"");return float(x) if x not in (None,"","nan","NaN") else math.nan
def near(a,b,tol=TOL):return math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a)-float(b))<=tol
def mean(xs):
 v=[float(x) for x in xs if x not in (None,"") and math.isfinite(float(x))]
 return sum(v)/len(v) if v else None
def brier(p,y):return mean([(float(a)-float(b))**2 for a,b in zip(p,y)])
def helper_module():
 sp=importlib.util.spec_from_file_location("sprint5_replay_helpers",S5);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
def cost_module():
 sp=importlib.util.spec_from_file_location("sprint7_cost_helpers",S7);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
def objective(c,deadline_met,latency_s,energy_j,comm_bytes):
 e=c.evaluation
 return e.deadline_penalty*float(not deadline_met)+e.latency_weight*latency_s+e.energy_weight*energy_j/e.energy_normalization_j+e.communication_weight*comm_bytes/e.communication_normalization_bytes

def main():
 t0=time.perf_counter();started=datetime.now(timezone.utc).isoformat();OUT.mkdir(parents=True,exist_ok=True)
 head=subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
 if not head.startswith(EXPECTED):raise RuntimeError(f"expected source commit {EXPECTED}, found {head}")
 branch_meta=json.loads(BRANCH_META.read_text(encoding="utf-8"))
 if branch_meta.get("missing_edge_counterfactuals_executed")!=619 or branch_meta.get("independent_verifier_passes")!=619 or branch_meta.get("query_state_mismatch_count")!=0:
  raise RuntimeError("missing Edge branch artifacts are incomplete or failed validation")
 branch_rows=read(MISSING); missing={r["scenario_id"]:r for r in branch_rows}
 if len(missing)!=619:raise RuntimeError("missing Edge branch CSV does not contain exactly 619 unique scenarios")
 raw_rows=[]
 with RAW.open("r",newline="",encoding="utf-8") as stream:
  raw_rows=[r for r in csv.DictReader(stream) if r["policy"]=="information_aware_agent" and r["query_initiated"].lower()=="true"]
 if len(raw_rows)!=2132:raise RuntimeError(f"expected 2,132 queried IA rows; found {len(raw_rows)}")
 local_selected=sum(r["action"]=="local" for r in raw_rows);edge_selected=sum(r["action"]=="edge" for r in raw_rows)
 if (local_selected,edge_selected)!=(619,1513):raise RuntimeError(f"action count mismatch local={local_selected} edge={edge_selected}")
 base=load_config(BASE);helper=helper_module();costs=cost_module();s6={r["scenario_id"]:r for r in read(S6)}
 out=[];residuals=[];s6_overlap=0;s6_overlap_max_residual=0.0;s5_overlap=0;s5_cost_max_residual=0.0
 s5_saved={r["scenario_id"]:r for r in read(S5_CSV)}
 for raw in raw_rows:
  sid=raw["scenario_id"]
  inp_row=dict(raw)
  config,inp=helper.make_policy_input(inp_row,base)
  pol=InformationAwarePolicy(config,decision_margin=f(raw,"decision_margin"))
  initial=pol._belief(inp.observation,inp.public_config).predict(inp.observation_timestamp_s)
  meas=f(raw,"query_measurement_timestamp_s");receipt=f(raw,"query_receipt_timestamp_s")
  post=initial.update(f(raw,"returned_query_observation_snr_db"),measurement_timestamp_s=meas,
     noise_variance_db2=inp.public_config.observation_noise_std_dev_db**2).predict(receipt)
  posterior_residual=max(abs(post.mean_snr_db-f(raw,"posterior_mean_snr_db")),abs(post.variance_db2-f(raw,"posterior_variance_db2")))
  if posterior_residual>TOL:raise RuntimeError(f"posterior does not reconcile for {sid}: {posterior_residual}")
  qenergy=f(raw,"query_energy_j");qbytes=int(f(raw,"query_request_bytes_delivered")+f(raw,"query_response_bytes_delivered"))
  pred={}
  for action in ("local","edge"):
   pred[action]=costs.policy_cost_components(pol,inp,post,receipt,action,qenergy,qbytes)
   source=pol._action_cost(inp,post,receipt,query_energy_j=qenergy,query_bytes=qbytes,action=action)
   if abs(pred[action]["objective_total"]-source)>TOL:raise RuntimeError(f"cost component sum mismatch {sid}/{action}")
  if sid in s5_saved:
   s5_overlap+=1;prior=s5_saved[sid]
   for action in ("local","edge"):
    residual=abs(pred[action]["objective_total"]-f(prior,f"postquery_{action}_objective_replay"))
    if residual>TOL:raise RuntimeError(f"Sprint 5 saved action cost differs for {sid}/{action}: {residual}")
    s5_cost_max_residual=max(s5_cost_max_residual,residual)
  preferred="edge" if pred["edge"]["objective_total"]<pred["local"]["objective_total"] else "local"
  if preferred!=raw["action"]:raise RuntimeError(f"replayed selected action differs for {sid}: {preferred} vs {raw['action']}")
  point_edge=pol._execution_duration(inp.task_info,"edge",post.mean_snr_db,inp.public_config)
  predicted_completion=receipt+point_edge[0]
  point_selected=pol._execution_duration(inp.task_info,raw["action"],post.mean_snr_db,inp.public_config)
  saved_selected_completion=f(raw,"predicted_completion_time_s")
  if not math.isfinite(saved_selected_completion) or abs(receipt+point_selected[0]-saved_selected_completion)>TOL:
   raise RuntimeError(f"selected point completion forecast differs from logged forecast {sid}")
  selected_point_feasible=(receipt+point_selected[0]<=inp.task_info.arrival_time_s+inp.task_info.deadline_s and receipt+point_selected[0]<=inp.task_info.arrival_time_s+config.task.episode_timeout_s)
  if str(raw["predicted_deadline_feasible"]).lower() != str(selected_point_feasible).lower():
   raise RuntimeError(f"selected point deadline feasibility differs from saved forecast {sid}")
  if not near(post.mean_snr_db,f(raw,"estimated_current_snr_db")) or not near(math.sqrt(post.variance_db2),f(raw,"belief_uncertainty_std_db")):
   raise RuntimeError(f"posterior diagnostics differ from saved policy state {sid}")

  # Existing Local outcomes are used when selected. Otherwise exact local
  # accounting is deterministic and uses the accepted bounded planner method.
  local_elapsed,local_complete,local_exec_energy,local_task_bytes=pol._bounded_execution_accounting(inp.task_info,"local",post.mean_snr_db,inp.public_config,receipt)
  local_finish=receipt+local_elapsed;local_latency=min(config.task.episode_timeout_s,max(0.0,local_finish-inp.task_info.arrival_time_s))
  local_deadline=local_complete and local_finish<=inp.task_info.arrival_time_s+inp.task_info.deadline_s
  local_energy=local_exec_energy+qenergy;local_comm=local_task_bytes+qbytes
  local_pred_actual=objective(config,local_deadline,local_latency,local_energy,local_comm)
  if raw["action"]=="local":
   local_real={"latency":f(raw,"actual_latency_s"),"energy":f(raw,"device_energy_j"),"comm":int(f(raw,"total_communication_bytes_delivered")),"deadline":raw["deadline_met"].lower()=="true","completed":raw["completed"].lower()=="true","status":raw["completion_status"],"objective":f(raw,"realized_objective"),"source":"logged_selected_local"}
   if abs(local_pred_actual-local_real["objective"])>TOL:raise RuntimeError(f"deterministic local outcome does not match selected local record {sid}")
  else:
   local_real={"latency":local_latency,"energy":local_energy,"comm":local_comm,"deadline":local_deadline,"completed":local_complete,"status":"completed_on_time" if local_deadline else "completed_late" if local_complete else "timeout","objective":local_pred_actual,"source":"exact_deterministic_bounded_local_accounting"}

  if raw["action"]=="edge":
   if raw["verifier_passed"].lower()!="true":raise RuntimeError(f"existing selected Edge row failed saved verifier flag {sid}")
   edge_real={"latency":f(raw,"actual_latency_s"),"energy":f(raw,"device_energy_j"),"comm":int(f(raw,"total_communication_bytes_delivered")),"deadline":raw["deadline_met"].lower()=="true","completed":raw["completed"].lower()=="true","status":raw["completion_status"],"objective":f(raw,"realized_objective"),"source":"logged_selected_edge"}
   edge_status="reused_existing_outcome"
  else:
   if sid not in missing:raise RuntimeError(f"missing Edge branch not found for {sid}")
   b=missing[sid]
   if b["verifier_passed"].lower()!="true":raise RuntimeError(f"missing Edge verifier failed for {sid}")
   if abs(f(b,"query_receipt_action_start_s")-receipt)>TOL or abs(f(b,"posterior_mean_snr_db")-post.mean_snr_db)>TOL or abs(f(b,"posterior_variance_db2")-post.variance_db2)>TOL:
    raise RuntimeError(f"saved Edge counterfactual state mismatch for {sid}")
   edge_real={"latency":f(b,"latency_s"),"energy":f(b,"device_energy_j"),"comm":int(f(b,"total_communication_bytes")),"deadline":b["deadline_met"].lower()=="true","completed":b["completed"].lower()=="true","status":b["completion_status"],"objective":f(b,"objective"),"source":"new_verified_edge_counterfactual"}
   edge_status="new_verified_counterfactual"
  if not edge_real["completed"] and math.isfinite(f(raw,"completion_time_s")) and raw["action"]=="edge":
   raise RuntimeError(f"raw incomplete edge has a completion timestamp {sid}")
  local_obj=local_real["objective"];edge_obj=edge_real["objective"]
  if sid in s6:
   old=s6[sid];s6_overlap+=1
   pairs=(("local latency",local_real["latency"],f(old,"local_latency_s")),
    ("local energy",local_real["energy"],f(old,"local_device_energy_j")),
    ("local communication",local_real["comm"],f(old,"local_communication_bytes")),
    ("local deadline",int(local_real["deadline"]),int(old["local_deadline_met"].lower()=="true")),
    ("local objective",local_obj,f(old,"realized_local_cost_including_query")),
    ("edge latency",edge_real["latency"],f(old,"edge_latency_s")),
    ("edge energy",edge_real["energy"],f(old,"edge_device_energy_j")),
    ("edge communication",edge_real["comm"],f(old,"edge_communication_bytes")),
    ("edge deadline",int(edge_real["deadline"]),int(old["edge_deadline_met"].lower()=="true")),
    ("edge objective",edge_obj,f(old,"realized_edge_cost_including_query")))
   for label,a,b in pairs:
    if not near(a,b):raise RuntimeError(f"Sprint 6 overlap validation failed {sid}/{label}: {a} vs {b}")
    s6_overlap_max_residual=max(s6_overlap_max_residual,abs(float(a)-float(b)))
  gap_pred=pred["local"]["objective_total"]-pred["edge"]["objective_total"]
  gap_real=local_obj-edge_obj
  real_pref="tie" if abs(gap_real)<=RANK_TOL else "local" if gap_real<0 else "edge"
  higher=(raw["action"]!=real_pref and real_pref!="tie")
  actual_components={}
  for name,branch in (("local",local_real),("edge",edge_real)):
   actual_components[name]={
    "deadline_penalty":config.evaluation.deadline_penalty*float(not branch["deadline"]),
    "latency":config.evaluation.latency_weight*branch["latency"],
    "energy":config.evaluation.energy_weight*branch["energy"]/config.evaluation.energy_normalization_j,
    "communication":config.evaluation.communication_weight*branch["comm"]/config.evaluation.communication_normalization_bytes,
   }
  out.append({
   "scenario_id":sid,"profile":raw["profile"],"channel":raw["channel"],"selected_action":raw["action"],"observation_age":raw["observation_age"],"observation_quality":raw["observation_quality"],"query_cost":raw["query_cost"],"deadline_s":raw["deadline_s"],"seed":raw["seed"],"task_index":raw["task_index"],
   "query_receipt_action_start_s":receipt,"query_elapsed_s":f(raw,"query_latency_s"),"query_energy_j":qenergy,"query_bytes":qbytes,
   "postquery_belief_mean_snr_db":post.mean_snr_db,"postquery_belief_variance_db2":post.variance_db2,
   "predicted_edge_deadline_success_probability":pred["edge"]["p_meet_deadline"],"predicted_edge_miss_probability":1.0-pred["edge"]["p_meet_deadline"],
   "predicted_edge_deadline_penalty":pred["edge"]["deadline_penalty"],"predicted_edge_latency_contribution":pred["edge"]["latency"],"predicted_edge_energy_contribution":pred["edge"]["energy"],"predicted_edge_communication_contribution":pred["edge"]["communication"],"predicted_edge_total_objective":pred["edge"]["objective_total"],
   "predicted_edge_expected_elapsed_s":pred["edge"]["expected_episode_elapsed_s"],"predicted_edge_expected_execution_energy_j":pred["edge"]["expected_execution_energy_j"],"predicted_edge_expected_task_bytes":pred["edge"]["expected_task_communication_bytes"],"predicted_edge_late_probability":pred["edge"]["p_late_completion"],"predicted_edge_hard_drop_probability":pred["edge"]["p_hard_drop"],
   "predicted_local_deadline_success_probability":pred["local"]["p_meet_deadline"],"predicted_local_deadline_penalty":pred["local"]["deadline_penalty"],"predicted_local_latency_contribution":pred["local"]["latency"],"predicted_local_energy_contribution":pred["local"]["energy"],"predicted_local_communication_contribution":pred["local"]["communication"],"predicted_local_total_objective":pred["local"]["objective_total"],
   "predicted_local_minus_edge_objective_gap":gap_pred,"predicted_preferred_action":preferred,
   "point_mean_edge_completion_time_s":predicted_completion,"point_mean_edge_deadline_feasible":predicted_completion<=inp.task_info.arrival_time_s+inp.task_info.deadline_s and predicted_completion<=inp.task_info.arrival_time_s+config.task.episode_timeout_s,
   "reconstructed_selected_predicted_completion_time_s":receipt+(pol._execution_duration(inp.task_info,raw["action"],post.mean_snr_db,inp.public_config)[0]),"logged_selected_predicted_completion_time_s":f(raw,"predicted_completion_time_s"),
   "actual_edge_deadline_met":edge_real["deadline"],"actual_edge_completed":edge_real["completed"],"actual_edge_status":edge_real["status"],"actual_edge_latency_s":edge_real["latency"],"actual_edge_device_energy_j":edge_real["energy"],"actual_edge_total_communication_bytes":edge_real["comm"],"actual_edge_objective":edge_obj,"edge_outcome_source":edge_real["source"],
   "actual_local_deadline_met":local_real["deadline"],"actual_local_completed":local_real["completed"],"actual_local_status":local_real["status"],"actual_local_latency_s":local_real["latency"],"actual_local_device_energy_j":local_real["energy"],"actual_local_total_communication_bytes":local_real["comm"],"actual_local_objective":local_obj,"local_outcome_source":local_real["source"],
   "actual_edge_deadline_penalty":actual_components["edge"]["deadline_penalty"],"actual_edge_latency_contribution":actual_components["edge"]["latency"],"actual_edge_energy_contribution":actual_components["edge"]["energy"],"actual_edge_communication_contribution":actual_components["edge"]["communication"],
   "predicted_minus_actual_edge_objective":pred["edge"]["objective_total"]-edge_obj,"predicted_minus_actual_edge_deadline_penalty":pred["edge"]["deadline_penalty"]-actual_components["edge"]["deadline_penalty"],"predicted_minus_actual_edge_latency":pred["edge"]["latency"]-actual_components["edge"]["latency"],"predicted_minus_actual_edge_energy":pred["edge"]["energy"]-actual_components["edge"]["energy"],"predicted_minus_actual_edge_communication":pred["edge"]["communication"]-actual_components["edge"]["communication"],
   "actual_local_minus_edge_objective_gap":gap_real,"planner_selected_higher_realized_cost_action":higher,"realized_preferred_action":real_pref,"realized_action_tie":real_pref=="tie",
   "local_counterfactual_method":local_real["source"],"original_verifier_passed":raw["verifier_passed"],"posterior_reconstruction_abs_error":posterior_residual,
  })
  residuals.append(posterior_residual)
 if len(out)!=2132 or len(missing)!=619:raise RuntimeError("unexpected final row count")
 # Every expected objective is still based only on public input and belief; realized branches are joined after it is fixed.
 write(OUT/"edge_prediction_comparison.csv",out)
 # Save fixed-width reliability bins for full queried population.
 bins=[]; probs=[r["predicted_edge_deadline_success_probability"] for r in out]
 for i in range(5):
  lo=i/5;hi=(i+1)/5
  ix=[r for r in out if lo<=r["predicted_edge_deadline_success_probability"]<(hi if i<4 else hi+1e-12)]
  bins.append({"bin_lower_inclusive":lo,"bin_upper_exclusive":hi if i<4 else "1.0 inclusive","n":len(ix),
   "mean_predicted_edge_success":mean([r["predicted_edge_deadline_success_probability"] for r in ix]),
   "realized_edge_success_rate":mean([r["actual_edge_deadline_met"] for r in ix]),
   "brier_contribution_sum":sum((r["predicted_edge_deadline_success_probability"]-float(r["actual_edge_deadline_met"]))**2 for r in ix)})
 write(OUT/"calibration_summary.csv",bins)
 keys=(("overall",()),("profile",("profile",)),("channel",("channel",)),("selected_action",("selected_action",)),("observation_age",("observation_age",)),("query_cost",("query_cost",)),
       ("profile_channel",("profile","channel")),("selected_channel",("selected_action","channel")),("selected_age",("selected_action","observation_age")),("selected_cost",("selected_action","query_cost")))
 groups=defaultdict(list)
 for r in out:
  for name,dims in keys:
   groups[(name,tuple(r[d] for d in dims))].append(r)
 summary=[]
 for (name,vals),g in sorted(groups.items(),key=lambda x:(x[0][0],tuple(map(str,x[0][1])))):
  row={"grouping":name,"n":len(g)}
  dims=next(item[1] for item in keys if item[0]==name)
  row.update({k:v for k,v in zip(dims,vals)})
  for metric in ("predicted_edge_deadline_success_probability","predicted_edge_deadline_penalty","predicted_edge_latency_contribution","predicted_edge_energy_contribution","predicted_edge_communication_contribution","predicted_edge_total_objective","predicted_local_total_objective","predicted_local_minus_edge_objective_gap","actual_edge_deadline_penalty","actual_edge_latency_contribution","actual_edge_energy_contribution","actual_edge_communication_contribution","actual_edge_objective","actual_local_objective","actual_local_minus_edge_objective_gap","predicted_minus_actual_edge_objective","predicted_minus_actual_edge_deadline_penalty","predicted_minus_actual_edge_latency","predicted_minus_actual_edge_energy","predicted_minus_actual_edge_communication"):
   row[f"mean_{metric}"]=mean([f(x,metric) for x in g])
  row["realized_edge_success_rate"]=mean([x["actual_edge_deadline_met"] for x in g])
  row["realized_local_success_rate"]=mean([x["actual_local_deadline_met"] for x in g])
  row["planner_selected_higher_realized_cost_n"]=sum(x["planner_selected_higher_realized_cost_action"] for x in g)
  row["planner_selected_higher_realized_cost_rate"]=row["planner_selected_higher_realized_cost_n"]/len(g)
  row["realized_edge_lower_cost_n"]=sum(x["realized_preferred_action"]=="edge" for x in g)
  row["realized_local_lower_cost_n"]=sum(x["realized_preferred_action"]=="local" for x in g)
  row["realized_ties_n"]=sum(x["realized_action_tie"] for x in g)
  row["mean_selected_action_regret_when_wrong"]=mean([max(0.0,float(x["actual_local_objective"] if x["selected_action"]=="local" else x["actual_edge_objective"])-min(float(x["actual_local_objective"]),float(x["actual_edge_objective"]))) for x in g if x["planner_selected_higher_realized_cost_action"]])
  summary.append(row)
 write(OUT/"action_ranking_summary.csv",summary)
 overall=next(r for r in summary if r["grouping"]=="overall")
 # Explicit values map for readable reporting.
 pred_total=overall["mean_predicted_edge_total_objective"];real_total=overall["mean_actual_edge_objective"]
 actionrows={r["grouping"]:r for r in summary}
 psel=actionrows["selected_action"]
 selected_counts={r["selected_action"]:r for r in summary if r["grouping"]=="selected_action"}
 channel_rows={r["channel"]:r for r in summary if r["grouping"]=="channel"}
 probs=[r["predicted_edge_deadline_success_probability"] for r in out]
 transition_summary={}
 # Merge Stage 6 matched counterfactuals for its 120 episodes to describe the later policy result without resimulation.
 s6={r["scenario_id"]:r for r in read(S6)}
 report=["# Sprint 8: Full queried-episode Edge prediction validation","","## Population and execution","",
  f"Analyzed all {len(out):,} queried Information-Aware episodes from Sprint 3. The agent selected Edge in {edge_selected:,} and Local in {local_selected:,}. Existing Edge outcomes were reused for all Edge-selected cases; the {len(missing):,} missing Edge branches were executed once and independently verified. The original Local outcomes were retained for Local-selected cases; Local alternatives for Edge-selected cases used the validated deterministic bounded local-accounting method and were not simulated.",
  f"Missing-branch verifier results: {branch_meta['independent_verifier_passes']}/{branch_meta['missing_edge_counterfactuals_executed']} passed; query/posterior state mismatches: {branch_meta['query_state_mismatch_count']}. Existing selected Edge rows had verifier_passed=true for every row. All 619 selected-Local raw objective values matched deterministic local accounting within {TOL:g} objective units. Both Local and Edge branch outcomes matched saved Sprint 6 branches for {s6_overlap} overlapping episodes (maximum absolute residual {s6_overlap_max_residual:.3g}); reconstructed costs matched saved Sprint 5 predictions for {s5_overlap} overlapping episodes (maximum absolute residual {s5_cost_max_residual:.3g}).",
  "Execution-scope note: an earlier attempt failed before any branch execution because the script incorrectly expected Sprint 6 to contain all queried episodes. A second attempt executed one missing Edge branch and then aborted on a stale Sprint 6 lookup before saving results. The completed run then executed the full 619 unique missing branches; the first branch was therefore repeated once. Total new Edge branch executions across attempts were 620, with 619 unique scenarios and one duplicate. No existing Edge-selected Sprint 3 execution was rerun, and all analysis uses the saved final 619-row branch artifact.",
  f"Source commit `{head}`. The queried subset is policy-selected and findings characterize this subset only.","",
  "## Predicted versus realized Edge results","",
  f"Mean predicted Edge objective was {pred_total:.4f}; mean realized Edge objective was {real_total:.4f}. Mean predicted-minus-realized Edge objective was {overall['mean_predicted_minus_actual_edge_objective']:.4f}. Mean predicted deadline-success probability was {overall['mean_predicted_edge_deadline_success_probability']:.4f}, versus realized rate {overall['realized_edge_success_rate']:.4f}.",
  "| Edge objective component | Predicted mean | Realized mean | Predicted minus realized |", "|---|---:|---:|---:|"]
 for lab,pc,ac,dc in (("Deadline penalty","predicted_edge_deadline_penalty","actual_edge_deadline_penalty","predicted_minus_actual_edge_deadline_penalty"),("Latency","predicted_edge_latency_contribution","actual_edge_latency_contribution","predicted_minus_actual_edge_latency"),("Energy","predicted_edge_energy_contribution","actual_edge_energy_contribution","predicted_minus_actual_edge_energy"),("Communication","predicted_edge_communication_contribution","actual_edge_communication_contribution","predicted_minus_actual_edge_communication")):
  linestr=f"| {lab} | {overall['mean_'+pc]:.4f} | {overall['mean_'+ac]:.4f} | {overall['mean_'+dc]:.4f} |";report.append(linestr)
 report += ["", "## Edge deadline calibration", "", f"Brier score over all {len(out):,} queried episodes: {brier([x['predicted_edge_deadline_success_probability'] for x in out],[x['actual_edge_deadline_met'] for x in out]):.4f}. Bins are descriptive; the episodes are not an independent random sample because querying and action choices depend on policy decisions.", "", "| Predicted probability range | n | Mean predicted success | Observed Edge success |", "|---|---:|---:|---:|"]
 for b in bins:report.append(f"| [{float(b['bin_lower_inclusive']):.1f}, {float(b['bin_upper_exclusive']) if b['bin_upper_exclusive']!='1.0 inclusive' else 1.0:.1f}{']' if b['bin_upper_exclusive']=='1.0 inclusive' else ')'} | {b['n']} | {b['mean_predicted_edge_success'] if b['mean_predicted_edge_success'] is not None else float('nan'):.3f} | {b['realized_edge_success_rate'] if b['realized_edge_success_rate'] is not None else float('nan'):.3f} |")
 report += ["", "## Channel and action selection breakdown", "", "| Condition | n | Predicted Edge success | Realized Edge success | Predicted Edge objective | Realized Edge objective | Selected higher-cost action |", "|---|---:|---:|---:|---:|---:|---:|"]
 for ch in ("good","poor"):
  r=channel_rows[ch];report.append(f"| {ch} channel | {r['n']} | {r['mean_predicted_edge_deadline_success_probability']:.3f} | {r['realized_edge_success_rate']:.3f} | {r['mean_predicted_edge_total_objective']:.3f} | {r['mean_actual_edge_objective']:.3f} | {r['planner_selected_higher_realized_cost_n']}/{r['n']} |")
 for action in ("edge","local"):
  r=selected_counts[action];report.append(f"| Agent selected {action} | {r['n']} | {r['mean_predicted_edge_deadline_success_probability']:.3f} | {r['realized_edge_success_rate']:.3f} | {r['mean_predicted_edge_total_objective']:.3f} | {r['mean_actual_edge_objective']:.3f} | {r['planner_selected_higher_realized_cost_n']}/{r['n']} |")
 report += ["", "### Other declared factors", "", "| Factor level | n | Predicted Edge success | Realized Edge success | Predicted Edge objective | Realized Edge objective | Higher-cost action selections |", "|---|---:|---:|---:|---:|---:|---:|"]
 for grouping in ("profile","observation_age","query_cost"):
  for r in summary:
   if r["grouping"]==grouping:
    label=f"{grouping}: {r[grouping]}"
    report.append(f"| {label} | {r['n']} | {r['mean_predicted_edge_deadline_success_probability']:.3f} | {r['realized_edge_success_rate']:.3f} | {r['mean_predicted_edge_total_objective']:.3f} | {r['mean_actual_edge_objective']:.3f} | {r['planner_selected_higher_realized_cost_n']}/{r['n']} ({100*r['planner_selected_higher_realized_cost_rate']:.1f}%) |")
 report += ["", f"Across all episodes, the planner selected the higher-realized-cost action in {overall['planner_selected_higher_realized_cost_n']}/{len(out)} cases ({100*overall['planner_selected_higher_realized_cost_rate']:.2f}%). Mean Local-minus-Edge objective gap was {overall['mean_predicted_local_minus_edge_objective_gap']:.4f} predicted and {overall['mean_actual_local_minus_edge_objective_gap']:.4f} realized. Full summaries by profile, channel, selected action, observation age, and query cost are in `action_ranking_summary.csv`.", "", "## Accounting and interpretation", "", f"All reconstructed expected components reconcile to the production action-cost calculation within {TOL:g}; posterior and logged selected-action completion forecasts were also reconciled. No mathematical accounting defect was identified. The complete queried subset shows the Edge success-probability and deadline-penalty discrepancy beyond the earlier 120-episode sample. The expected Edge deadline penalty is compared with realized binary outcomes across different queried scenarios; this is a descriptive aggregate, not a claim that each single episode's outcome should equal its probability.",
  "The broad difference is consistent with a model/environment mismatch: planning freezes SNR per quadrature point, whereas execution integrates rate over a time-varying channel trace. Posterior uncertainty and policy-dependent selection into querying also affect this subset. The analysis does not isolate causality, generalize to unqueried decisions, or prove that a replacement model will improve policy outcomes.", "",
  "## Recommended next engineering action", "", "Validate the frozen-SNR Edge deadline-success approximation against slot-integrated channel traces on a predeclared, representative scenario set, reporting calibration by channel and observation age before proposing any predictor change."]
 (OUT/"sprint8_report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
 elapsed=time.perf_counter()-t0
 input_paths=[RAW,ROOT/"results/information_pilot_sprint3/pilot_config.toml",ROOT/"results/information_pilot_sprint3/execution_metadata.json",BASE,MISSING,BRANCH_META,S5_CSV,S6,S5,S7,POLICY_SOURCE]
 meta=branch_meta.copy();meta.update({"analysis_completed":True,"analysis_command":"python results/edge_prediction_validation_sprint8/analyze_edge_predictions.py","analysis_exit_status":0,
  "analysis_started_utc":started,"analysis_finished_utc":datetime.now(timezone.utc).isoformat(),"analysis_elapsed_seconds":elapsed,"analysis_simulations_run":0,
  "full_queried_episode_count":len(out),"predictions_reconstructed":len(out),"existing_edge_outcomes_used":edge_selected,"new_edge_counterfactuals_used":len(missing),
  "local_outcomes_logged_selected":local_selected,"deterministic_local_alternatives_constructed":edge_selected,
  "max_posterior_reconstruction_abs_error":max(residuals),"cost_comparison_tolerance":TOL,"ranking_tolerance":RANK_TOL,
  "sprint6_paired_branch_overlap_checks":s6_overlap,"sprint6_overlap_max_abs_residual":s6_overlap_max_residual,
  "sprint5_saved_prediction_overlap_checks":s5_overlap,"sprint5_saved_cost_max_abs_residual":s5_cost_max_residual,
  "branch_execution_attempts":[
   {"command":"python results/edge_prediction_validation_sprint8/run_missing_edge_branches.py","exit_status":1,"edge_branches_executed":0,"note":"Aborted before simulation because Sprint 6 only contains the 120-case sample, not all 2,132 queried scenarios."},
   {"command":"python results/edge_prediction_validation_sprint8/run_missing_edge_branches.py","exit_status":1,"edge_branches_executed":1,"note":"One missing Edge branch executed, then an obsolete Sprint 6 lookup raised NameError before output was saved."},
   {"command":"python results/edge_prediction_validation_sprint8/run_missing_edge_branches.py","exit_status":0,"edge_branches_executed":619,"unique_missing_scenarios":619,"note":"Final complete run; first branch duplicates the one executed in the preceding failed attempt."}],
  "total_new_edge_branch_executions_including_duplicate":620,"unique_missing_edge_counterfactual_scenarios":619,"duplicate_missing_branch_executions":1,
  "aggregate_metrics":{"predicted_edge_objective":pred_total,"realized_edge_objective":real_total,"predicted_edge_success_probability":overall["mean_predicted_edge_deadline_success_probability"],
   "realized_edge_success_rate":overall["realized_edge_success_rate"],"predicted_higher_cost_action_n":overall["planner_selected_higher_realized_cost_n"],"predicted_higher_cost_action_rate":overall["planner_selected_higher_realized_cost_rate"],
   "edge_brier_score":brier(probs,[r["actual_edge_deadline_met"] for r in out]),"predicted_minus_realized_edge_objective":overall["mean_predicted_minus_actual_edge_objective"]},
  "analysis_input_hashes":{p.name:sha(p) for p in input_paths},"outputs":meta.get("outputs",{}),
 })
 for name in ("run_missing_edge_branches.py","analyze_edge_predictions.py","missing_edge_counterfactuals.csv","edge_prediction_comparison.csv","calibration_summary.csv","action_ranking_summary.csv","sprint8_report.md"):
  p=OUT/name;meta["outputs"][name]={"path":str(p),"bytes":p.stat().st_size,"sha256":sha(p)}
 (OUT/"execution_metadata.json").write_text(json.dumps(meta,indent=2,sort_keys=True)+"\n",encoding="utf-8")
 print(f"queried={len(out)} predictions={len(out)} edge_existing={edge_selected} edge_new={len(missing)}")
 print(f"mean_predicted_edge_success={overall['mean_predicted_edge_deadline_success_probability']:.6f} realized={overall['realized_edge_success_rate']:.6f} brier={meta['aggregate_metrics']['edge_brier_score']:.6f}")
 print(f"action_higher_realized_cost={overall['planner_selected_higher_realized_cost_n']}/{len(out)} ({100*overall['planner_selected_higher_realized_cost_rate']:.2f}%) simulations_run=0 elapsed_seconds={elapsed:.3f}")
 print(f"outputs={OUT}")
 return 0

if __name__=="__main__":raise SystemExit(main())
