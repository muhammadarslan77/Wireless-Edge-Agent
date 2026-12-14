"""Locked forecast generation, followed by independently verified physical labels."""
from __future__ import annotations
import argparse
import csv
import hashlib
import inspect
import itertools
import json
import math
import platform
import statistics as st
import subprocess
import sys
import time
import tomllib
from dataclasses import replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from wireless_edge import load_config
from wireless_edge.channel import generate_channel_trace
from wireless_edge.environment import EpisodeEnvironment
from wireless_edge.experiments.scenarios import OBSERVATION_AGE_S, OBSERVATION_NOISE_DB
from wireless_edge.metrics import TaskOutcome, aggregate_metrics
from wireless_edge.models import Task
from wireless_edge.policies.base import PolicyInput, PublicPolicyConfig
from wireless_edge.policies.information_aware import InformationAwarePolicy
from wireless_edge.verification import verify_episode
from results.expected_cost_diagnosis_sprint7.diagnose_expected_costs import policy_cost_components
from results.slot_aware_query_ablation_sprint13.slot_aware_no_query import SlotAwareNoQueryPolicy, TRAJECTORIES

C = tomllib.loads((OUT / "benchmark_config.toml").read_text())
BASE = load_config(ROOT / C["base_config"])
S14 = ROOT / "results/workload_competition_sprint14"
S15 = ROOT / "results/competitive_query_pilot_sprint15"
META = OUT / "execution_metadata.json"
PARTS = ("deadline_penalty", "latency", "energy", "communication")
METHODS = ("frozen", "slot", "base")
CONDITIONS = list(itertools.product(C["qualities"], C["ages"]))
CELLS = list(itertools.product(C["seeds"], C["cycles"], C["means_db"], range(C["repetitions"])))


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    path = OUT / name
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def metadata(m):
    tmp = META.with_suffix(".partial")
    tmp.write_text(json.dumps(m, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(META)


def fingerprint():
    old = json.loads((S15 / "execution_metadata.json").read_text())["simulation"]["preflight"]
    paths = {**old["predictor_sources"],
             C["base_config"]: old["hashes"]["base_config_sha256"],
             "results/slot_aware_optimization_sprint11/optimized_slot_aware_agent.py": old["hashes"]["sprint11_candidate_sha256"],
             "results/slot_aware_query_ablation_sprint13/slot_aware_no_query.py": old["hashes"]["no_query_policy_sha256"],
             "results/workload_competition_sprint14/raw_paired_results.csv":
                 json.loads((S14 / "execution_metadata.json").read_text())["sha256"]["raw_paired_results.csv"]}
    for rel, expected in paths.items():
        if digest(ROOT / rel.replace("\\", "/")) != expected:
            raise ValueError(f"Historical source or discovery data changed: {rel}")
    head = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    subprocess.run(["git","diff","--quiet","HEAD","--","src"], cwd=ROOT, check=True)
    assert head == C["commit"] and BASE.task.episode_timeout_s == C["horizon_s"]
    assert TRAJECTORIES == C["predictive_paths"] == 128
    files = [OUT / "benchmark_config.toml", Path(inspect.getfile(policy_cost_components)),
             *sorted((ROOT / "src/wireless_edge").rglob("*.py"))]
    return {**paths, **{p.relative_to(ROOT).as_posix():digest(p) for p in files}}


def freeze_rates():
    rows = read_csv(S14 / "raw_paired_results.csv")
    rates = {}
    table = []
    for profile, cycles in C["cycles"].items():
        for mean in C["means_db"]:
            group = [r for r in rows if int(r["input_kib"])*1024 == C["input_bytes"]
                     and int(r["billion_cycles"])*10**9 == cycles
                     and float(r["deadline_s"]) == C["deadline_s"] and int(r["mean_snr_db"]) == mean]
            keys = {(int(r["seed"]),int(r["repetition"])) for r in group}
            assert len(group) == 50 and keys == set(itertools.product(range(201,206),range(10)))
            assert all(r["edge_verified"] == "1" for r in group)
            wins = sum(int(r["edge_deadline_success"]) for r in group)
            rate = (wins + 1) / (len(group) + 2)
            rates[profile,mean] = rate
            table.append(dict(profile=profile,mean_db=mean,successes=wins,n=len(group),probability=rate))
    save("discovery_base_rates.csv",table)
    return rates


def scenario(cell, index):
    seed, profile, mean, rep = cell
    prefix = [18, seed, list(C["cycles"]).index(profile), mean, rep]
    ch, obs = [int(np.random.SeedSequence(prefix+[p]).generate_state(1, dtype=np.uint64)[0]) for p in (1,2)]
    task = Task(index, C["input_bytes"], C["cycles"][profile], C["deadline_s"], C["output_bytes"], 0.)
    w = BASE.wireless
    trace = generate_channel_trace(seed=ch, horizon_s=C["horizon_s"], mean_snr_db=mean,
        sigma_db=w.channel_std_dev_db, temporal_correlation=w.temporal_correlation,
        slot_duration_s=w.channel_slot_duration_s, prehistory_s=C["prehistory_s"])
    common = dict(scenario_id=f"s18-{seed}-{profile}-{mean}-{rep}",seed=seed,profile=profile,
                  mean_db=mean,repetition=rep,channel_seed=ch,observation_seed=obs)
    return common,task,trace


def observe(common, task, trace, quality, age):
    observation = replace(BASE.observation, initial_observation_age_s=OBSERVATION_AGE_S[age],
                          observation_noise_std_dev_db=OBSERVATION_NOISE_DB[quality])
    cfg = replace(BASE, observation=observation)
    env = EpisodeEnvironment(episode_id=common["scenario_id"],task=task,config=cfg,
                             channel_trace=trace,observation_seed=common["observation_seed"])
    obs = env.observe_channel()
    assert obs.observed_at_s == task.arrival_time_s == 0 and obs.sample_age_s == OBSERVATION_AGE_S[age]
    public = PublicPolicyConfig.from_project_config(cfg,channel_mean_snr_db=float(common["mean_db"]))
    return cfg, PolicyInput(task,obs,obs.observed_at_s,public)


def forecast(cfg, inp, decision_id):
    """Only public task, observation, model parameters and a stream namespace enter."""
    now = inp.task_info.arrival_time_s
    row = {}
    start = time.perf_counter()
    frozen = InformationAwarePolicy(cfg, quadrature_points=C["quadrature_nodes"])
    belief = frozen._belief(inp.observation,inp.public_config).predict(now)
    parts = policy_cost_components(frozen,inp,belief,now,"edge",0.,0)
    row.update({f"frozen_{k}": parts[k] for k in PARTS})
    row["frozen_p"] = min(1., max(0., parts["p_meet_deadline"]))
    assert abs(row["frozen_p"] - parts["p_meet_deadline"]) < 1e-14
    row["frozen_edge"] = parts["objective_total"]
    row["frozen_local"] = frozen._action_cost(inp,belief,now,action="local")
    row["frozen_s"] = time.perf_counter()-start
    start = time.perf_counter()
    slot = SlotAwareNoQueryPolicy(cfg,scenario_id=decision_id)
    sb = slot._belief(inp.observation,inp.public_config).predict(now)
    paths = slot._batch_edge(inp,sb,now)
    row["slot_p"] = float(np.mean(paths["deadline_success"]))
    row["slot_edge"] = slot._action_cost(inp,sb,now,action="edge")
    row["slot_local"] = slot._action_cost(inp,sb,now,action="local")
    row.update({f"slot_{k}":float(np.mean(paths["objective_"+k])) for k in PARTS})
    row["slot_s"] = time.perf_counter()-start
    assert belief == sb and abs(row["slot_local"]-row["frozen_local"]) < 1e-10
    assert slot.predictive_trajectory_evaluations == len(paths["objective"]) == 128
    assert abs(sum(row["slot_"+k] for k in PARTS)-row["slot_edge"]) < 1e-10
    return dict(row,belief_mean_db=belief.mean_snr_db,belief_variance_db2=belief.variance_db2,
                trajectory_count=128,predictive_stream=slot._stream_id(sb,now))


def physical(common,task,trace,cfg,action):
    env = EpisodeEnvironment(episode_id=common["scenario_id"],task=task,config=cfg,
                             channel_trace=trace,observation_seed=common["observation_seed"])
    env.observe_channel()
    result = env.execute(action)
    check = verify_episode(task=task,config=cfg,channel_trace=trace,result=result)
    if not check.verified:
        raise ValueError((common,action,check.errors))
    assert not any("query" in e.event_type for e in result.events) and result.start_time_s == task.arrival_time_s
    obj = aggregate_metrics([TaskOutcome(task,result)],cfg.evaluation).objective_value
    e = cfg.evaluation
    parts = dict(deadline_penalty=e.deadline_penalty*(not check.deadline_met),
                 latency=e.latency_weight*result.elapsed_time_s,
                 energy=e.energy_weight*result.device_energy_j/e.energy_normalization_j,
                 communication=e.communication_weight*check.communication_overhead_bytes/e.communication_normalization_bytes)
    assert abs(obj - sum(parts.values())) < 1e-9
    return dict(action=action,success=int(check.deadline_met),elapsed_s=result.elapsed_time_s,
                energy_j=result.device_energy_j,bytes=check.communication_overhead_bytes,
                hard_drop=int(check.dropped),verified=1,objective=obj,**parts)


def preflight():
    common,t,tr = scenario((C["invariance_fixture_seed"],"A",5,0),0)
    reference = {}
    for q,a in CONDITIONS:
        cfg, inp = observe(common,t,tr,q,a)
        for action in ("local","edge"):
            result = physical(common,t,tr,cfg,action)
            assert reference.setdefault(action,result) == result
    sid = "s18-replay-fixture"
    r = forecast(cfg,inp,sid)
    replay = forecast(cfg,inp,sid)
    assert {k:v for k,v in r.items() if k not in ("slot_s","frozen_s")} == {
        k:v for k,v in replay.items() if k not in ("slot_s","frozen_s")}
    f = InformationAwarePolicy(cfg)
    belief = f._belief(inp.observation,inp.public_config).predict(0.)
    assert abs(r["frozen_edge"]-f._action_cost(inp,belief,0.,action="edge")) < 1e-10
    s = SlotAwareNoQueryPolicy(cfg,scenario_id=sid).decide(inp)
    assert s.action == ("edge" if r["slot_edge"] < r["slot_local"] else "local") and not s.query_decision
    assert json.loads((ROOT/"results/slot_aware_optimization_sprint11/correctness_results.json").read_text())["passed"]


def run():
    if META.exists() or any((OUT/name).exists() for name in ("initial_predictions.csv","physical_outcomes.csv")):
        raise FileExistsError("Existing campaign. Use --report for saved forecasts and outcomes.")
    hashes = fingerprint()
    rates = freeze_rates()
    m = dict(start_utc=stamp(),base_rates_frozen_utc=stamp(),commit=C["commit"],input_hashes=hashes,
             python=sys.version,packages={p:version(p) for p in ("numpy","pytest","matplotlib")},
             host=platform.platform(),processor=platform.processor(),generation_script_sha256=digest(Path(__file__)),
             commands=["python results/initial_observation_benchmark_sprint18/run_initial_benchmark.py --run"],
             base_rates_sha256=digest(OUT/"discovery_base_rates.csv"))
    preflight()
    m.update(fixture_executions=8,fixture_verifier_passes=8,fixture_replay=True,fixture_invariance=True)
    metadata(m)
    forecasts = []
    signatures = {}
    for i,cell in enumerate(CELLS):
        common,task,trace = scenario(cell,i)
        signatures[cell] = hashlib.sha256(np.asarray(trace.snr_db_values,dtype="<f8").tobytes()).digest()
        for quality,age in CONDITIONS:
            cfg, inp = observe(common,task,trace,quality,age)
            sid = f"{common['scenario_id']}-{quality}-{age}"
            vals = forecast(cfg,inp,sid)
            start = time.perf_counter()
            prob = rates[common["profile"],common["mean_db"]]
            lookup_s = time.perf_counter()-start
            obs = inp.observation
            forecasts.append(dict(common,decision_id=sid,quality=quality,age=age,
                noise_sd_db=OBSERVATION_NOISE_DB[quality],arrival_s=task.arrival_time_s,
                observed_at_s=obs.observed_at_s,measurement_s=obs.observed_at_s-obs.sample_age_s,
                sample_age_s=obs.sample_age_s,observation_db=obs.observed_snr_db,
                base_p=prob,base_s=lookup_s,**vals))
        if (i+1)%240==0:
            print(f"Forecasts {len(forecasts)}/4800",flush=True)
    assert len({r["decision_id"] for r in forecasts}) == 4800 and len(signatures)==1200
    save("initial_predictions.csv",forecasts)
    m.update(predictions_sealed_utc=stamp(),predictions_sha256=digest(OUT/"initial_predictions.csv"))
    metadata(m)
    labels = []
    for i,cell in enumerate(CELLS):
        common,task,trace = scenario(cell,i)
        assert hashlib.sha256(np.asarray(trace.snr_db_values,dtype="<f8").tobytes()).digest() == signatures[cell]
        for action in ("edge","local"):
            labels.append(dict(common,**physical(common,task,trace,BASE,action)))
    assert len(labels)==2400
    save("physical_outcomes.csv",labels)
    m.update(labels_sealed_utc=stamp(),physical_sha256=digest(OUT/"physical_outcomes.csv"),
             scenarios=1200,predictions=4800,physical_executions=2400,verifier_passes=2400,
             verifier_failures=0,query_transactions=0,run_exit_code=0)
    metadata(m)
    print("Sealed 4800 forecasts and 2400 verified fixed-action outcomes.",flush=True)


def paired_summary(differences, seeds):
    by_seed = {seed:st.mean(d for d,s in zip(differences,seeds,strict=True) if s==seed)
               for seed in sorted(set(seeds))}
    center = st.mean(by_seed.values())
    result = dict(pooled=st.mean(differences),seed_mean=center)
    if len(by_seed)==10:
        half = C["t975_df9"]*st.stdev(by_seed.values())/math.sqrt(len(by_seed))
        result.update(ci_low=center-half,ci_high=center+half)
    return result


def md_table(rows, columns):
    def fmt(value):
        return f"{value:.6f}" if isinstance(value,float) else str(value)
    return "\n".join(["| "+" | ".join(label for _,label in columns)+" |",
                      "|"+"|".join("---" for _ in columns)+"|",
                      *["| "+" | ".join(fmt(r[k]) for k,_ in columns)+" |" for r in rows]])


def report():
    m = json.loads(META.read_text())
    assert fingerprint()==m["input_hashes"]
    for name,key in [("initial_predictions.csv","predictions_sha256"),("physical_outcomes.csv","physical_sha256"),
                     ("discovery_base_rates.csv","base_rates_sha256")]:
        assert digest(OUT/name)==m[key]
    preds=read_csv(OUT/"initial_predictions.csv")
    labels=read_csv(OUT/"physical_outcomes.csv")
    by_key={(r["scenario_id"],r["action"]):r for r in labels}
    assert len(labels)==len(by_key)==2400 and all(r["verified"]=="1" for r in labels)
    assert len({r["predictive_stream"] for r in preds})==len(preds)==4800
    expected=set(itertools.product(CELLS,CONDITIONS))
    evidence=[]
    for p in preds:
        cell=(int(p["seed"]),p["profile"],int(p["mean_db"]),int(p["repetition"]))
        expected.remove((cell,(p["quality"],p["age"])))
        actions={a:by_key[p["scenario_id"],a] for a in ("local","edge")}
        edge=actions["edge"]
        assert all(all(p[k]==r[k] for k in ("channel_seed","observation_seed","profile","seed","mean_db","repetition")) for r in actions.values())
        y=int(edge["success"])
        row=dict(seed=cell[0],profile=cell[1],channel=cell[2],condition=p["quality"]+"/"+p["age"],y=y)
        for method in METHODS:
            prob=float(p[method+"_p"])
            assert 0<=prob<=1
            row.update({method+"_loss":(prob-y)**2,method+"_p":prob,method+"_s":float(p[method+"_s"])})
        for method in ("frozen","slot"):
            err=float(p[method+"_edge"])-float(edge["objective"])
            row[method+"_bias"]=err
            row[method+"_mae"]=abs(err)
            for k in PARTS:
                row[method+"_"+k]=float(p[method+"_"+k])-float(edge[k])
            assert abs(err-sum(row[method+"_"+k] for k in PARTS))<1e-9
        for name in ("frozen","slot","always_local","always_edge"):
            if name.startswith("always_"):
                act=name.removeprefix("always_")
            else:
                act="edge" if float(p[name+"_edge"]) < float(p[name+"_local"]) else "local"
            row[name+"_action"]=act
            row[name+"_cost"]=float(actions[act]["objective"])
            row[name+"_success"]=int(actions[act]["success"])
        evidence.append(row)
    assert not expected
    def avg(rows,key):
        return st.mean(r[key] for r in rows)
    groups=[("all","all",evidence)]
    for dim in ("profile","channel","condition","seed"):
        for key in sorted({r[dim] for r in evidence}):
            groups.append((dim,key,[r for r in evidence if r[dim]==key]))
    scores=[]
    for dim,key,g in groups:
        item=dict(scope=dim,group=key,n=len(g),seeds=len({r["seed"] for r in g}),edge_success=avg(g,"y"))
        for method in METHODS:
            item[method]=avg(g,method+"_loss")
        for comparator in ("frozen","base"):
            ds=[r["slot_loss"]-r[comparator+"_loss"] for r in g]
            stats=paired_summary(ds,[r["seed"] for r in g])
            item.update({"slot_minus_"+comparator+"_"+k:v for k,v in stats.items()})
        scores.append(item)
    save("primary_brier_comparison.csv",scores)
    bins=[]
    bounds=C["calibration_edges"]
    for method in METHODS:
        for lo,hi in zip(bounds,bounds[1:]):
            group=[r for r in evidence if lo<=r[method+"_p"] and (r[method+"_p"]<hi or hi==1)]
            bins.append(dict(method=method,lower=lo,upper=hi,n=len(group),
                mean_probability=avg(group,method+"_p") if group else "",
                observed_success=avg(group,"y") if group else ""))
        assert sum(r["n"] for r in bins if r["method"]==method)==4800
    save("calibration_summary.csv",bins)
    runtimes=[]
    for method in METHODS:
        times=[r[method+"_s"]*1000 for r in evidence]
        runtimes.append(dict(method=method,n=len(times),mean_ms=st.mean(times),median_ms=st.median(times),
            p95_ms=float(np.percentile(times,95)),max_ms=max(times)))
    save("runtime_summary.csv",runtimes)
    outcomes=[]
    policies=("slot","frozen","always_edge","always_local")
    for method in policies:
        nlocal=sum(r[method+"_action"]=="local" for r in evidence)
        item=dict(kind="policy",method=method,n=len(evidence),mean_objective=avg(evidence,method+"_cost"),
                  deadline_success=avg(evidence,method+"_success"),local=nlocal,edge=len(evidence)-nlocal)
        if method in ("slot","frozen"):
            item.update(edge_objective_mae=avg(evidence,method+"_mae"),edge_objective_bias=avg(evidence,method+"_bias"),
                        prediction_mean_ms=1000*avg(evidence,method+"_s"))
            item.update({k+"_bias":avg(evidence,method+"_"+k) for k in PARTS})
        outcomes.append(item)
    for left,right in itertools.combinations(policies,2):
        ds=[r[left+"_cost"]-r[right+"_cost"] for r in evidence]
        outcomes.append(dict(kind="paired_left_minus_right",method=left,reference=right,n=len(ds),
            action_disagreements=sum(r[left+"_action"]!=r[right+"_action"] for r in evidence),
            lower_cost=sum(d < -1e-12 for d in ds),higher_cost=sum(d > 1e-12 for d in ds),
            tied_cost=sum(abs(d)<=1e-12 for d in ds),
            **paired_summary(ds,[r["seed"] for r in evidence])))
    save("secondary_decision_comparison.csv",outcomes)
    write_report(scores,bins,runtimes,outcomes)
    m["commands"].append("python results/initial_observation_benchmark_sprint18/run_initial_benchmark.py --report")
    m.update(report_utc=stamp(),report_exit_code=0,report_script_sha256=digest(Path(__file__)),
        preflight_attempts="First --run exited 1 on non-evaluation seed 400 after 8 verified fixture executions: public channel mean needed float for existing .hex() cache key. Wrapper corrected, 0 held-out records executed on that attempt. Successful preflight repeated 8 checks.",
        output_hashes={p.name:digest(p) for p in sorted(OUT.iterdir()) if p.is_file() and p!=META})
    metadata(m)
    print("Primary:",scores[0])
    print("Verified and scored 4800 forecasts against 1200 paired scenarios.")


def write_report(scores,bins,runtimes,outcomes):
    primary=scores[0]
    def interval(ref):
        p="slot_minus_"+ref
        return (f"{primary[p+'_seed_mean']:+.6f} "
                f"(95% paired seed interval [{primary[p+'_ci_low']:+.6f}, {primary[p+'_ci_high']:+.6f}])")
    tablecols=[("scope","Scope"),("group","Group"),("n","Decisions"),("frozen","Frozen Brier"),
               ("slot","Slot Brier"),("base","Base Brier"),("slot_minus_frozen_seed_mean","Slot − Frozen"),
               ("slot_minus_base_seed_mean","Slot − Base")]
    a=outcomes[4]
    assert a["method"]=="slot" and a["reference"]=="frozen"
    text=[
        "# Initial-observation Edge prediction benchmark",
        "## Primary endpoint",
        f"Slot minus Frozen Brier was {interval('frozen')}. Slot minus the discovery-only base rate was {interval('base')}. Negative differences favor Slot. The intervals describe variation across ten seed means. Cells and prediction paths are not independent replicates.",
        md_table([r for r in scores if r["scope"]!="seed"],tablecols),
        "### Per-seed scores",
        md_table([r for r in scores if r["scope"]=="seed"],tablecols),
        "## Population and information available",
        "Seeds 401 through 410 cover two prespecified synthetic profiles, three channel means and 20 realizations per combination. The four observations per realization share the same task, physical trace and standardized measurement noise. Accuracy scales that noise; age changes the sampled slot. Both profiles have 65,536 input bytes, 10,000 output bytes and a 0.75 s deadline. Profile A needs four billion cycles and B needs two billion. The episode horizon is 10 s. Scoring weights profiles, channel means and observation conditions equally within each seed.",
        "The two belief-based forecasts used the public initial observation and its actual age at arrival (0 s). Fresh measurements were sampled at 0 s and outdated ones at −0.5 s. All predictions were sealed before any held-out physical outcome was generated. The original simulator and independent verifier supplied the immediate Edge and Local outcomes. No query capability was passed. The physical result was identical across four settings for each action in a separate fixture. Full labels were executed once per action per underlying scenario; the regenerated trace digest matched the forecast phase in all scenarios.",
        "The base rate assumes public knowledge of the configured channel mean and workload. It uses only Sprint 14 discovery labels, with Laplace smoothing. No observation or held-out label contributes. Discovery counts and frozen probabilities follow.",
        md_table(read_csv(OUT/"discovery_base_rates.csv"),[("profile","Profile"),("mean_db","Mean dB"),("successes","Successes"),("n","Discovery n"),("probability","Frozen probability")]),
        "## Reliability",
        "Bins are left-closed and right-open, with 1 included in the last bin. Empty bins have undefined means. Counts are initial decisions, so each underlying physical label appears four times per method.",
        md_table(bins,[("method","Method"),("lower","Lower"),("upper","Upper"),("n","Count"),("mean_probability","Predicted"),("observed_success","Observed")]),
        "## Secondary outcomes",
        "Edge cost errors below use predicted minus realized weighted objective units. Realized policy scores use the physical outcome for the chosen action. The objective charges deadline misses, elapsed time, modeled energy and delivered bytes. Operational host decision time is excluded.",
        md_table(outcomes[:2],[("method","Forecast"),("edge_objective_mae","MAE"),("edge_objective_bias","Bias"),("deadline_penalty_bias","Penalty bias"),("latency_bias","Latency bias"),("energy_bias","Energy bias"),("communication_bias","Communication bias")]),
        md_table(outcomes[:4],[("method","Policy"),("mean_objective","Mean realized objective"),("deadline_success","Deadline success"),("local","Local"),("edge","Edge")]),
        md_table(outcomes[4:],[("method","Left"),("reference","Right"),("action_disagreements","Different actions"),("pooled","Cost Δ"),("ci_low","Seed CI low"),("ci_high","Seed CI high")]),
        f"Slot and Frozen disagreed on {a['action_disagreements']} of 4,800 decisions. Slot had lower realized cost in {a['lower_cost']}, higher cost in {a['higher_cost']} and tied in {a['tied_cost']}. The policy comparison is secondary. No additional policy executions were required.",
        "## Runtime and interpretation limits",
        md_table(runtimes,[("method","Method"),("mean_ms","Mean ms"),("median_ms","Median ms"),("p95_ms","P95 ms"),("max_ms","Max ms")]),
        "Sequential wall times include belief construction, both expected action costs and diagnostic component extraction for Frozen and Slot. Base time measures an in-memory lookup and includes timer overhead. Trace generation, simulation, CSV I/O and verification are excluded. Timings characterize this host and implementation.",
        "Frozen uses the existing Gaussian quadrature and bounded transfer accounting. Slot averages the unchanged 128 synthetic path outcomes and uses Sprint 11's execution-only energy calculation carrying the Sprint 10 correction. Its deviations evolve around the initial posterior mean m. The simulator evolves deviations around the configured channel mean μ and its conditional expected future SNR is μ + ρᵏ(m−μ). Thus the tested estimator varies within a trajectory but does not revert its conditional mean toward μ. Independent prediction streams have finite Monte Carlo error. The benchmark does not identify the causal contribution of this approximation.",
        "Workloads were selected for action competition on discovery data. Neither local execution profile can meet this deadline. Results concern the declared synthetic mixture and simulated single-user dynamics. Real-world forecasting, hardware energy, embedded runtime, query value and general offloading superiority remain unestablished.",
        "## Reproduction",
        "From the repository root, the commands were `python results/initial_observation_benchmark_sprint18/run_initial_benchmark.py --run` then `python results/initial_observation_benchmark_sprint18/run_initial_benchmark.py --report`. For an independent reproduction, copy the script and TOML to a fresh sibling directory under results and use that directory in the commands. The --report phase never invokes forecast or physical execution. See execution_metadata.json for phase timestamps, hashes, versions, fixture counts and the initial preflight failure. Generation and reporting exited successfully. The output hash list excludes the self-referential metadata file.",
        "## Research decision",
        "Slot improved Brier relative to Frozen at each channel mean and on both profiles. It improved in three of the four observation conditions. The noisy/fresh difference slightly favored Frozen. The discovery-only base rate scored better than Slot at every channel mean and in all four observation conditions. The simpler baseline has access to the configured channel mean. Lower objective and more deadline successes relative to Frozen show that the tested no-query choices benefited on average, although half the changed actions raised cost. Always Edge met the most deadlines.",
        "The next milestone is a supervisor-reviewed results section documenting this baseline comparison and the distinct cost-versus-deadline tradeoff. Use the sealed records. This benchmark does not establish incremental forecast value over the contextual base rate or evaluate a base-rate offloading decision.",
        "**REVISE — Existing evidence does not establish a sufficient initial-observation prediction advantage.**"
    ]
    (OUT/"sprint18_report.md").write_text("\n\n".join(text)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["generate","report"],nargs="?")
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--report",action="store_true")
    args = parser.parse_args()
    if args.run or args.mode == "generate":
        run()
    elif args.report or args.mode == "report":
        report()
    else:
        parser.error("Choose --run or --report")
