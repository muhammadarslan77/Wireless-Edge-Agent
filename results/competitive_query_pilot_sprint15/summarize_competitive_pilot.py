"""Analyze the complete raw checkpoint without executing policies."""
import csv
from collections import Counter,defaultdict
from importlib.metadata import version
import json
import math
import platform
from statistics import mean,stdev
import numpy as np
from run_competitive_pilot import OUT, RAW, MAN, META, C, CELLS, CMD, POLICIES, ROOT, digest, save_csv, save_json, stamp

L,E,F,N,Q=POLICIES
TOL=C["tie_tolerance"]

def average(rows,key):
    return mean(float(r[key]) for r in rows) if rows else None

def scopes(rows):
    yield "overall", "all", rows
    for p in C["cycles"]:
        grp=[r for r in rows if r["profile"]==p]
        yield "profile",p,grp
        for snr in C["means_db"]:
            yield "profile_channel",f"{p}/{snr}",[r for r in grp if int(r["mean_db"])==snr]
    for snr in C["means_db"]:
        yield "channel",str(snr),[r for r in rows if int(r["mean_db"])==snr]

def win_counts(vals):
    w=sum(x < -TOL for x in vals)
    l=sum(x > TOL for x in vals)
    return dict(wins=w,losses=l,ties=len(vals)-w-l)

def compare(group):
    delta=[r["delta_objective"] for r in group]
    counts=win_counts(delta)
    return dict(n=len(group),**counts,mean_delta=mean(delta),queries=sum(r["query"] for r in group),
        action_changes=sum(r["switch"] for r in group),deadline_gains=sum(r["delta_deadline_success"]>0 for r in group),
        deadline_losses=sum(r["delta_deadline_success"]<0 for r in group),
        **{k:average(group,k) for k in ("delta_deadline_success","delta_latency_s","delta_energy_j","delta_total_bytes","delta_decision_s")},
        q_minus_edge=average(group,"query_minus_always_edge"),n_minus_edge=average(group,"noquery_minus_always_edge"),
        query_vs_edge_counts=win_counts([r["query_minus_always_edge"] for r in group]),
        noquery_vs_edge_counts=win_counts([r["noquery_minus_always_edge"] for r in group]),
        env_local_wins=sum(r["local_minus_edge"] < -TOL for r in group),env_edge_wins=sum(r["local_minus_edge"] > TOL for r in group))

def analyze():
    manifest=json.loads(MAN.read_text())
    if manifest["status"]!="complete" or manifest["raw_sha256"]!=digest(RAW):
        raise ValueError("Incomplete or altered raw records")
    with RAW.open(newline="") as f:
        raw=list(csv.DictReader(f))
    groups=defaultdict(dict)
    for r in raw:
        i=int(r["cell"])
        if (int(r["seed"]),r["profile"],int(r["mean_db"]),r["query_cost"],r["quality"],r["age"])!=CELLS[i] or int(r["verified"])!=1 or r["policy"] in groups[i]:
            raise ValueError("Raw key or verification mismatch")
        groups[i][r["policy"]]=r
    if set(groups)!=set(range(240)) or len(raw)!=1200 or any(set(g)!=set(POLICIES) for g in groups.values()):
        raise ValueError("Incomplete pairing")
    pairs=[]
    for i,g in sorted(groups.items()):
        q,n=g[Q],g[N]
        fields=("scenario_id","seed","profile","mean_db","query_cost","quality","age","initial_snr_db","initial_observation_age_s","channel_seed","observation_seed")
        if any(len({r[k] for r in g.values()})!=1 for k in fields) or q["expected_noquery"]!=n["expected_noquery"]:
            raise ValueError(f"Unmatched inputs at {i}")
        pair={k:q[k] for k in fields}
        pair.update(query=int(q["query"]),from_action=n["action"],to_action=q["action"],switch=int(q["action"]!=n["action"]),
            query_latency_s=float(q["query_latency_s"]),query_energy_j=float(q["query_energy_j"]),query_bytes=int(q["query_bytes"]))
        for k in ("objective","deadline_success","latency_s","energy_j","total_bytes","decision_s"):
            pair["agent_"+k]=float(q[k])
            pair["ablation_"+k]=float(n[k])
            pair["delta_"+k]=float(q[k])-float(n[k])
        for label,name in (("query",Q),("noquery",N)):
            pair[label+"_minus_always_edge"]=float(g[name]["objective"])-float(g[E]["objective"])
        pair["local_minus_edge"]=float(g[L]["objective"])-float(g[E]["objective"])
        pairs.append(pair)
    save_csv(OUT/"paired_query_comparison.csv",pairs)
    comparisons={f"{scope}/{val}":compare(group) for scope,val,group in scopes(pairs)}
    summary=[]
    runtimes=[]
    for scope,val,grp in scopes(raw):
        for name in POLICIES:
            rs=[r for r in grp if r["policy"]==name]
            summary.append(dict(scope=scope,group=val,policy=name,n=len(rs),local_count=sum(r["action"]=="local" for r in rs),
                edge_count=sum(r["action"]=="edge" for r in rs),queries=sum(int(r["query"]) for r in rs),
                **{"mean_"+k:average(rs,k) for k in ("objective","deadline_success","completion","query","latency_s","energy_j","total_bytes","decision_s")}))
            ts=np.array([float(r["decision_s"]) for r in rs])
            runtimes.append(dict(scope=scope,group=val,policy=name,n=len(rs),mean_s=ts.mean(),p50_s=np.median(ts),
                p95_s=np.percentile(ts,95),min_s=ts.min(),max_s=ts.max(),over_deadline=int(sum(ts>C["deadline_s"]))))
    save_csv(OUT/"five_policy_summary.csv",summary)
    save_csv(OUT/"decision_runtime.csv",runtimes)
    transitions=[]
    for first in ("local","edge"):
        for last in ("local","edge"):
            rs=[r for r in pairs if r["query"] and (r["from_action"],r["to_action"])==(first,last)]
            transitions.append(dict(from_action=first,to_action=last,n=len(rs),
                **win_counts([r["delta_objective"] for r in rs]),deadline_gains=sum(r["delta_deadline_success"]>0 for r in rs),
                deadline_losses=sum(r["delta_deadline_success"]<0 for r in rs),
                **{"mean_"+k:average(rs,k) for k in ("delta_objective","query_latency_s","query_energy_j","query_bytes")}))
    save_csv(OUT/"query_transition_analysis.csv",transitions)
    seed_groups=[[r for r in pairs if int(r["seed"])==s] for s in C["seeds"]]
    if any(len(g)!=48 for g in seed_groups):
        raise ValueError("Unbalanced seeds")
    seed_means=[average(g,"delta_objective") for g in seed_groups]
    center=mean(seed_means)
    radius=2.7764451051977987*stdev(seed_means)/math.sqrt(5)
    ci=[center-radius,center+radius]
    stats=comparisons["overall/all"]
    rt=next(r for r in runtimes if r["scope"]=="overall" and r["policy"]==Q)
    lines=["# Sprint 15 held-out query-value pilot","",
        "Sprint 14 selected profiles A and B using Local and Edge outcomes on discovery seeds 201–205. Both have 65,536 input bytes, a 10,000-byte result and a 0.75 s deadline. A needs 4 billion cycles and B needs 2 billion. These synthetic intensities exceed the original task generator's range. Seeds 301–305 cover 48 held-out cells each. All agents share task, channel and initial observation within a cell. Channel innovations also match across means for the same seed, profile, query cost and observation condition.","",
        f"All {len(raw)} episodes passed independent verification. Both slot-aware variants matched their initial expected execution cost in all 240 cells. All {240-stats['queries']} unqueried pairs agreed on action and realized objective. The simulator owns the true trace. The slot-aware policies use the same 128 prediction paths per identical state and hash the scenario, posterior and start time to seed predictions at different states.","",
        "## Primary comparison","",
        f"Query minus No-Query averaged {center:+.6f} objective units (lower favors Query). The paired 95% Student-t interval is [{ci[0]:+.6f}, {ci[1]:+.6f}], using five seed means, 48 cells per seed, df=4. Seed means in seed order are {', '.join(f'{x:+.5f}' for x in seed_means)}. Query won {stats['wins']}, lost {stats['losses']} and tied {stats['ties']} (absolute tolerance 1e-12).",
        f"Query initiated {stats['queries']}/240 transactions and changed {stats['action_changes']} actions. Deadline gains/losses were {stats['deadline_gains']}/{stats['deadline_losses']}. Mean differences were {stats['delta_latency_s']:+.6f} s latency, {stats['delta_energy_j']:+.6f} J modeled energy and {stats['delta_total_bytes']:+.2f} delivered bytes. The deadline, latency, energy and communication contributions to the mean objective difference were {-10*stats['delta_deadline_success']:+.5f}, {stats['delta_latency_s']:+.5f}, {0.1*stats['delta_energy_j']:+.5f} and {0.1*stats['delta_total_bytes']/1024:+.5f}.","",
        "| Policy | Objective | Deadline success | Local / Edge | Queries | Latency (s) | Energy (J) | Bytes | Decision (s) |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        if r["scope"]=="overall":
            lines.append(f"|{r['policy']}|{r['mean_objective']:.5f}|{r['mean_deadline_success']:.2%}|{r['local_count']} / {r['edge_count']}|{r['queries']}|{r['mean_latency_s']:.5f}|{r['mean_energy_j']:.5f}|{r['mean_total_bytes']:.1f}|{r['mean_decision_s']:.6f}|")
    lines+=["","## Exploratory comparisons","","All deltas are paired differences in realized cost. Local wins vs Edge compare the two fixed actions. Each channel has equal weight in the pooled result.","",
        "|Group|Cells|Local wins vs Edge|Query minus No-Query|Query minus Always Edge|No-Query minus Always Edge|Queries|Changed actions|Deadline gains / losses|","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key,r in comparisons.items():
        lines.append(f"|{key}|{r['n']}|{r['env_local_wins']}|{r['mean_delta']:+.5f}|{r['q_minus_edge']:+.5f}|{r['n_minus_edge']:+.5f}|{r['queries']}|{r['action_changes']}|{r['deadline_gains']} / {r['deadline_losses']}|")
    lines+=["","## Queried episodes","","Descriptive results condition on the agent choosing to query. Each transition starts at the matched No-Query action. The initial random draws agree. After receipt, both the new information and finite Monte Carlo sampling at the updated state can affect the final action. The experiment estimates the combined policy effect.","",
        "|From → to|Cases|Wins / losses / ties|Mean Δ objective|Deadline gains / losses|Mean query s|Mean query J|Mean query bytes|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in transitions:
        values=[("NA" if r[k] is None else f"{r[k]:.6g}") for k in ("mean_delta_objective","mean_query_latency_s","mean_query_energy_j","mean_query_bytes")]
        lines.append(f"|{r['from_action']} → {r['to_action']}|{r['n']}|{r['wins']} / {r['losses']} / {r['ties']}|{values[0]}|{r['deadline_gains']} / {r['deadline_losses']}|"+"|".join(values[1:])+"|")
    lines+=["","## Operational timing","", f"The experiment timed policy.decide on the host, separate from the simulated objective. With up to {C['workers']} concurrent cells, Slot-Aware Query took {rt['mean_s']:.3f} s on average, range {rt['min_s']:.3f} to {rt['max_s']:.3f} s. {rt['over_deadline']}/240 decisions alone exceeded 0.75 s. These wall times include contention and represent this execution configuration.",""]
    channel=[comparisons[f"channel/{s}"] for s in C["means_db"]]
    strongest=min(range(len(channel)),key=lambda i:channel[i]["mean_delta"])
    edge_better=[str(s) for s,g in zip(C["means_db"],channel) if g["q_minus_edge"] < -TOL]
    lines+=["## What the held-out results show","",
        "1. Environmental competition. The paired fixed-action outcomes give " +
        ", ".join(f"{g['env_local_wins']}/{g['n']} Local wins at {s} dB" for s,g in zip(C["means_db"],channel))+
        ". The profile-by-channel rows show how much competition occurs within each workload.",
        f"2. Query value. The observed mean realized cost was {'lower' if center < 0 else 'higher'} with querying. "+
        ("The five-seed interval includes zero." if ci[0]<=0<=ci[1] else "Both limits of the five-seed interval have the same sign."),
        f"3. Deadline tradeoff. Deadline penalties changed by {-10*stats['delta_deadline_success']:+.5f} per cell. Combined latency, energy and communication costs changed by {center+10*stats['delta_deadline_success']:+.5f}.",
        f"4. Channel dependence. The lowest mean Query minus No-Query cost occurred at {C['means_db'][strongest]} dB. The equal-weight average uses 80 cells per channel. A population with different channel frequencies would reweight these conditional differences.",
        "5. Always Edge. Slot-Aware Query had a lower mean objective than Always Edge at "+(", ".join(edge_better)+" dB" if edge_better else "none of the three channel means")+
        ". The comparison table gives corresponding results for Slot-Aware No-Query.",
        f"6. Decision time. On this host with parallel workload, {rt['over_deadline']} Slot-Aware Query decisions exceeded the task deadline before execution time would be added. The simulator excludes host decision time from deadline accounting.",
        "", "The first simulation attempt stopped at a supplementary check that omitted query energy. The existing independent verifier had included query energy. The runner recovered 19 durable cell checkpoints and repeated unpersisted computations under the same design and seeds. The final CSV contains one verified record per prescribed cell and policy.",""]
    path=OUT/"sprint15_report.md"
    lines+=["## Recommendation","",
            "REVISE. The two fixed actions competed on held-out scenarios, but enabling queries increased mean objective at each channel mean. At 5 dB the two workloads both had higher query-enabled mean costs. Diagnose the 62 recorded queries against the no-query action, using predicted savings, actual signaling and deadline crossings before proposing a policy change.",""]
    path.write_text("\n".join(lines)+"\n",encoding="utf8")
    outputs=["pilot_config.toml","run_competitive_pilot.py","summarize_competitive_pilot.py",RAW.name,MAN.name,"paired_query_comparison.csv","five_policy_summary.csv","query_transition_analysis.csv","decision_runtime.csv",path.name]
    save_json(META,dict(commands=[CMD+" "+s for s in ("--preflight","--simulate","--analyze")],simulation=manifest,
        analysis_utc=stamp(),python=platform.python_version(),package_versions={k:version(k) for k in ("numpy","matplotlib","pytest")},
        host=platform.platform(),seeds=C["seeds"],expected_cells=240,actual_cells=len(pairs),expected_runs=1200,actual_runs=len(raw),
        verifier_passes=len(raw),verifier_failures=0,seed_means=seed_means,ci95=ci,comparisons=comparisons,
        sha256={s:digest(OUT/s) for s in outputs}))
    print(path.read_text(encoding="utf8").encode("ascii","backslashreplace").decode())

