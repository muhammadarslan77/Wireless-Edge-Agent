"""Freeze six discovery decisions, then score sealed outcomes with no simulator imports."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import statistics as st
import subprocess
import time
import tomllib
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
D = OUT.parent / "workload_competition_sprint14"
H = OUT.parent / "initial_observation_benchmark_sprint18"
META = OUT / "execution_metadata.json"
RULE = OUT / "discovery_cost_policy.csv"
COMMAND = "python results/decision_baseline_sprint19/analyze_discovery_cost_policy.py"
POLICIES = ("discovery", "slot", "frozen", "always_edge", "always_local")


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


def log(m):
    tmp = META.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(META)


def verified_inputs(folder, names, manifest):
    hashes = {}
    for name in names:
        value = digest(folder/name)
        if value != manifest[name]:
            raise ValueError(f"Changed accepted input: {folder/name}")
        hashes[str((folder/name).relative_to(ROOT))] = value
    return hashes


def freeze():
    start = time.perf_counter()
    if RULE.exists() or META.exists():
        raise FileExistsError("The discovery rule has already been frozen.")
    prior = json.loads((D/"execution_metadata.json").read_text())
    hashes = verified_inputs(D, ["competition_config.toml", "raw_paired_results.csv"], prior["sha256"])
    cfg = tomllib.loads((D/"competition_config.toml").read_text())
    expected = set(itertools.product(cfg["seeds"], range(cfg["realizations"])))
    discovery = rows(D/"raw_paired_results.csv")
    assert len({r["scenario_id"] for r in discovery}) == len(discovery) == 4050
    result = []
    for profile, cycles in (("A",4), ("B",2)):
        for db in (0,5,15):
            g = [r for r in discovery if int(r["input_kib"]) == 64 and int(r["billion_cycles"]) == cycles
                 and Decimal(r["deadline_s"]) == Decimal("0.75") and int(r["mean_snr_db"]) == db]
            assert {(int(r["seed"]),int(r["repetition"])) for r in g} == expected and len(g)==len(expected)==50
            assert all(r["local_verified"]==r["edge_verified"]=="1" for r in g)
            costs = {a:sum(Decimal(r[a+"_objective"]) for r in g) for a in ("local","edge")}
            action = "local" if costs["local"] < costs["edge"] else "edge"
            result.append(dict(profile=profile, mean_db=db, n_scenarios=len(g),
                mean_local_objective=costs["local"]/len(g),mean_edge_objective=costs["edge"]/len(g),
                local_deadline_success=st.mean(int(r["local_deadline_success"]) for r in g),
                edge_deadline_success=st.mean(int(r["edge_deadline_success"]) for r in g), action=action))
    save(RULE,result)
    log(dict(rule_frozen_utc=stamp(),rule_sha256=digest(RULE),input_sha256=hashes,
             analysis_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
             python=platform.python_version(), freeze_seconds=time.perf_counter()-start,
             commands=[COMMAND+" --freeze"],freeze_exit_code=0))
    print("Frozen 6 context actions from 300 unique paired discovery scenarios.")


def summarize(group, policy):
    diffs = [r[policy]["objective"]-r["discovery"]["objective"] for r in group]
    runtimes = [r["timing"][policy] for r in group if policy in r["timing"]]
    wins = sum(x < -1e-12 for x in diffs)
    losses = sum(x > 1e-12 for x in diffs)
    return dict(method=policy,n_decisions=len(group),n_physical_pairs=len({r["sid"] for r in group}),
        mean_objective=st.mean(r[policy]["objective"] for r in group),
        deadline_success=st.mean(r[policy]["success"] for r in group),
        local=sum(r[policy]["action"]=="local" for r in group),edge=sum(r[policy]["action"]=="edge" for r in group),
        mean_latency_s=st.mean(r[policy]["elapsed_s"] for r in group),
        mean_device_energy_j=st.mean(r[policy]["energy_j"] for r in group),
        mean_delivered_bytes=st.mean(r[policy]["bytes"] for r in group),
        different_from_discovery=sum(r[policy]["action"]!=r["discovery"]["action"] for r in group),
        objective_minus_discovery=st.mean(diffs),wins_vs_discovery=wins,losses_vs_discovery=losses,
        ties_vs_discovery=len(group)-wins-losses,
        mean_computation_ms=st.mean(runtimes)*1000 if runtimes else "")


def score():
    start = time.perf_counter()
    m = json.loads(META.read_text())
    assert m["rule_sha256"]==digest(RULE)
    lookup = {(r["profile"],int(r["mean_db"])):r["action"] for r in rows(RULE)}
    prior = json.loads((H/"execution_metadata.json").read_text())
    names = ["benchmark_config.toml","initial_predictions.csv","physical_outcomes.csv",
             "secondary_decision_comparison.csv","primary_brier_comparison.csv"]
    m["input_sha256"].update(verified_inputs(H,names,prior["output_hashes"]))
    m["input_sha256"].update({str(p.relative_to(ROOT)):digest(p) for p in (D/"execution_metadata.json",H/"execution_metadata.json")})
    cfg = tomllib.loads((H/names[0]).read_text())
    assert cfg["commit"]==m["analysis_commit"]==prior["commit"] and prior["verifier_passes"]==2400
    expected = set(itertools.product(cfg["seeds"],cfg["cycles"],cfg["means_db"],range(cfg["repetitions"]),
                                     cfg["qualities"],cfg["ages"]))
    physical = {}
    identification = ("seed","profile","mean_db","repetition","channel_seed","observation_seed")
    physical_ids = {}
    for r in rows(H/"physical_outcomes.csv"):
        sid,action = r["scenario_id"],r["action"]
        assert (sid,action) not in physical and r["verified"]=="1"
        ids = tuple(r[k] for k in identification)
        assert physical_ids.setdefault(sid,ids)==ids
        physical[sid,action] = dict(action=action,**{k:float(r[k]) for k in ("objective","elapsed_s","energy_j","bytes","success")})
    assert len(physical)==2400 and len(physical_ids)==1200
    records = []
    for p in rows(H/"initial_predictions.csv"):
        sid,profile,db,seed = p["scenario_id"],p["profile"],int(p["mean_db"]),int(p["seed"])
        expected.remove((seed,profile,db,int(p["repetition"]),p["quality"],p["age"]))
        assert tuple(p[k] for k in identification)==physical_ids[sid]
        before = time.perf_counter_ns()
        chosen = lookup[profile,db]
        lookup_s = (time.perf_counter_ns()-before)*1e-9
        actions = dict(discovery=chosen,always_local="local",always_edge="edge")
        for method in ("slot","frozen"):
            actions[method] = "edge" if float(p[method+"_edge"]) < float(p[method+"_local"]) else "local"
        records.append(dict(sid=sid,seed=seed,profile=profile,db=db,
                    timing=dict(discovery=lookup_s,slot=float(p["slot_s"]),frozen=float(p["frozen_s"])),
                    **{k:physical[sid,a] for k,a in actions.items()}))
    assert not expected and len(records)==4800
    groups = defaultdict(list)
    for r in records:
        for key in [("overall","all"),("profile",r["profile"]),("channel",r["db"]),
                    ("profile_channel",f"{r['profile']}/{r['db']}")]:
            groups[key].append(r)
    summary = [dict(scope=scope,group=key,**summarize(group,method))
               for (scope,key),group in groups.items() for method in POLICIES]
    overall = {r["method"]:r for r in summary if r["scope"]=="overall"}
    for old in rows(H/"secondary_decision_comparison.csv"):
        if old["kind"]=="policy":
            for field in ("mean_objective","deadline_success","local","edge"):
                assert math.isclose(overall[old["method"]][field],float(old[field]),rel_tol=0,abs_tol=1e-10)
    save(OUT/"heldout_decision_comparison.csv",summary)
    paired=[]
    for seed in cfg["seeds"]:
        g=[r for r in records if r["seed"]==seed]
        s=summarize(g,"slot")
        paired.append(dict(seed=seed,n=len(g),physical_pairs=s["n_physical_pairs"],slot_objective=s["mean_objective"],
            discovery_objective=st.mean(r["discovery"]["objective"] for r in g),delta=s["objective_minus_discovery"],
            wins=s["wins_vs_discovery"],losses=s["losses_vs_discovery"],ties=s["ties_vs_discovery"],
            sd_seed="",se="",df="",t975="",ci_lower="",ci_upper=""))
    ds=[r["delta"] for r in paired]
    mean,sd = st.mean(ds),st.stdev(ds)
    se = sd/math.sqrt(len(ds))
    crit=cfg["t975_df9"]
    assert len(ds)==10 and abs(mean-overall["slot"]["objective_minus_discovery"])<1e-12
    paired.append(dict(seed="all",n=len(records),physical_pairs=len(physical_ids),
        slot_objective=overall["slot"]["mean_objective"],discovery_objective=overall["discovery"]["mean_objective"],
        delta=mean,wins=sum(r["wins"] for r in paired),losses=sum(r["losses"] for r in paired),
        ties=sum(r["ties"] for r in paired),sd_seed=sd,se=se,df=9,t975=crit,ci_lower=mean-crit*se,ci_upper=mean+crit*se))
    save(OUT/"paired_seed_statistics.csv",paired)
    forecast=next(r for r in rows(H/"primary_brier_comparison.csv") if r["scope"]=="all")
    m.update(scored_utc=stamp(),score_seconds=time.perf_counter()-start,score_exit_code=0,
        decisions=len(records),physical_pairs=len(physical_ids),new_simulations=0,new_forecasts=0,
        sprint18_brier={k:float(forecast[k]) for k in ("base","slot","frozen")},
        analysis_sha256=digest(Path(__file__)),objective_win_tolerance=1e-12,
        computation_time="Discovery: timed dictionary lookup including timer overhead. Slot and Frozen: sealed Sprint 18 prediction times. Always policies: unmeasured fixed actions. All timings excluded from objective.")
    m["commands"].append(COMMAND+" --score")
    m["output_sha256"]={p.name:digest(p) for p in (RULE,OUT/"heldout_decision_comparison.csv",OUT/"paired_seed_statistics.csv")}
    log(m)
    print(json.dumps(paired[-1],indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--freeze",action="store_true")
    modes.add_argument("--score",action="store_true")
    args=parser.parse_args()
    if args.freeze:
        freeze()
    else:
        score()
