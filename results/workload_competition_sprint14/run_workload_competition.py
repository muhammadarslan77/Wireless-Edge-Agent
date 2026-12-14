"""Sprint 14 fixed grid. Run from the project root with Python 3.11+."""
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import product, combinations
import json
from pathlib import Path
import platform
import subprocess
import sys
import tomllib

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from results.workload_feasibility_sprint2 import run_pilot as sim
from wireless_edge.metrics import TaskOutcome, aggregate_metrics

CFG = OUT / "competition_config.toml"
C = tomllib.loads(CFG.read_text("utf-8"))
RAW = OUT / "raw_paired_results.csv"
GROUP = ("input_kib", "billion_cycles", "deadline_s")
CHANNELS = C["mean_snr_db"]
COMMAND = "python results/workload_competition_sprint14/run_workload_competition.py"


def preference(gap):
    if abs(gap) <= C["tie_tolerance"]:
        return "tie"
    return "local" if gap < 0 else "edge"


def rows(config):
    w = config.wireless
    for i, (payload, cycles) in enumerate(product(C["input_kib"], C["billion_cycles"])):
        for seed, rep in product(C["seeds"], range(C["realizations"])):
            ch = sim.derive_seed(seed, i, rep, C["channel_purpose"])
            obs = sim.derive_seed(seed, i, rep, C["observation_purpose"])
            for snr in CHANNELS:
                trace = sim.generate_channel_trace(seed=ch, horizon_s=config.task.episode_timeout_s,
                    mean_snr_db=snr, sigma_db=w.channel_std_dev_db, temporal_correlation=w.temporal_correlation,
                    slot_duration_s=w.channel_slot_duration_s, prehistory_s=C["prehistory_s"])
                for dl in C["deadline_s"]:
                    sid = f"{payload}KiB-{cycles}G-{dl}s-{snr}dB-{seed}-{rep}"
                    task = sim.Task(seed*10000+i*100+rep, payload*1024, cycles*1e9, dl, config.task.output_size_bytes, 0.)
                    row = dict(scenario_id=sid, task_id=task.task_id, input_kib=payload, billion_cycles=cycles,
                               deadline_s=dl, mean_snr_db=snr, seed=seed, repetition=rep, channel_seed=ch, observation_seed=obs)
                    for action, policy in zip(("local","edge"), sim.POLICY_IMPLS, strict=True):
                        result, v = sim.run_one(task=task, trace=trace, config=config, mean_snr_db=snr,
                            observation_seed=obs, scenario_id=sid, policy=policy)
                        obj = aggregate_metrics([TaskOutcome(task,result)],config.evaluation).objective_value
                        independently = (10*int(not v.deadline_met) + v.reconstructed_elapsed_time_s
                            + 0.1*v.reconstructed_device_energy_j + 0.1*v.communication_overhead_bytes/1024)
                        residual = abs(obj-independently)
                        if result.action != action or not v.verified or not residual <= 1e-9:
                            raise ValueError((sid, action, v.errors, residual))
                        metrics = dict(deadline_success=int(v.deadline_met), hard_drop=int(v.dropped),
                            latency_s=result.elapsed_time_s, energy_j=result.device_energy_j,
                            delivered_bytes=v.communication_overhead_bytes, objective=obj, closure_error=residual,
                            verified=int(v.verified))
                        row.update({f"{action}_{k}": val for k,val in metrics.items()})
                    gap = row["local_objective"]-row["edge_objective"]
                    penalty = 10*(row["edge_deadline_success"]-row["local_deadline_success"])
                    yield dict(row, gap=gap, preference=preference(gap), both_miss=int(
                        not (row["local_deadline_success"] or row["edge_deadline_success"])),
                        penalty_gap=penalty, other_gap=gap-penalty,
                        penalty_changes_winner=int(preference(gap)!=preference(gap-penalty)))


def write_csv(path, records):
    iterator = iter(records)
    first = next(iterator)
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(iterator)


def aggregate(group):
    def values(field):
        return np.array([float(r[field]) for r in group])
    counts = Counter(r["preference"] for r in group)
    stats = {"n":len(group)}
    for action in ("local","edge","tie"):
        stats[action+"_wins" if action!="tie" else "ties"] = counts[action]
        stats[action+"_fraction"] = counts[action]/len(group)
    for action in ("local","edge"):
        for metric in ("deadline_success","latency_s","energy_j","delivered_bytes","objective"):
            key = action+"_"+metric
            stats["mean_"+key] = values(key).mean()
        stats[action+"_drops"] = int(values(action+"_hard_drop").sum())
    for key in ("gap","penalty_gap","other_gap"):
        stats["mean_"+key] = values(key).mean()
    for q in (0,5,25,50,75,95,100):
        stats[f"gap_p{q}"] = np.percentile(values("gap"), q)
    stats["edge_minus_local_deadline_rate"] = stats["mean_edge_deadline_success"]-stats["mean_local_deadline_success"]
    stats["both_miss_count"] = int(values("both_miss").sum())
    stats["penalty_changes_winner_count"] = int(values("penalty_changes_winner").sum())
    return stats


def analyze():
    with RAW.open(newline="") as f:
        data = list(csv.DictReader(f))
    expected = set(product(C["input_kib"],C["billion_cycles"],C["deadline_s"],CHANNELS,C["seeds"],range(C["realizations"])))
    groups = defaultdict(dict)
    switches, summaries, profiles = [], [], []
    if len(data)!=4050 or len({r["scenario_id"] for r in data})!=4050:
        raise ValueError("Scenario IDs or record count failed")
    for r in data:
        p = (int(r["input_kib"]),int(r["billion_cycles"]),float(r["deadline_s"]))
        k = (int(r["mean_snr_db"]),int(r["seed"]),int(r["repetition"]))
        expected.remove(p+k)
        groups[p][k] = r
    if expected:
        raise ValueError("Incomplete design")
    for p,g in sorted(groups.items()):
        fields = dict(zip(GROUP,p))
        channel_stats = {}
        for snr in CHANNELS:
            channel_stats[snr] = aggregate([r for (s,_,_),r in g.items() if s==snr])
            summaries.append(dict(fields, mean_snr_db=snr, **channel_stats[snr]))
        pool = aggregate(list(g.values()))
        summaries.append(dict(fields, mean_snr_db="pooled", **pool))
        spread = max(s["edge_fraction"] for s in channel_stats.values()) - min(s["edge_fraction"] for s in channel_stats.values())
        for a,b in combinations(CHANNELS,2):
            transitions = Counter()
            for seed,rep in product(C["seeds"],range(C["realizations"])):
                left,right = g[a,seed,rep],g[b,seed,rep]
                if any(left[k]!=right[k] for k in ("channel_seed","task_id","observation_seed")):
                    raise ValueError("Mismatched cross-channel realization")
                transitions[left["preference"],right["preference"]] += 1
            switches.append(dict(fields, from_db=a,to_db=b,n_pairs=sum(transitions.values()),
                switches=sum(n for (x,y),n in transitions.items() if x!=y),
                **{x+"_to_"+y:transitions[x,y] for x,y in product(("local","edge","tie"),repeat=2)}))
        eligible = (min(pool["local_wins"],pool["edge_wins"])>0 and
                    max(pool["local_fraction"],pool["edge_fraction"])<=C["max_win_fraction"] and
                    spread+1e-15>=C["min_edge_share_range"])
        profiles.append((p,channel_stats,pool,spread,eligible))
    write_csv(OUT/"channel_preference_switches.csv",switches)
    ranked = sorted((x for x in profiles if x[-1]),key=lambda x:(-min(x[2]["local_wins"],x[2]["edge_wins"]),-round(x[3],12),x[0]))
    selected = [x[0] for x in ranked[:2]]
    for row in summaries:
        row["selected_profile"] = tuple(row[k] for k in GROUP) in selected
    write_csv(OUT/"competition_summary.csv",summaries)
    return data,profiles,switches,selected


def main():
    commit = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    if commit!=C["commit"] or subprocess.run(["git","diff","--quiet","HEAD","--","src",C["base"]],cwd=ROOT).returncode:
        raise ValueError("Source baseline mismatch")
    start = datetime.now(timezone.utc)
    config = sim.load_config(ROOT/C["base"])
    write_csv(RAW,rows(config))
    data,profiles,switches,selected = analyze()
    total = aggregate(data)
    report = ["# Sprint 14 workload competition", "", C["selection"], "",
        "Each channel has 50 realizations per profile. The same channel innovations are shared across means and deadlines for each input size, cycle count, seed and repetition. Positive gaps (Local minus Edge) favor Edge. Fractions include ties in the denominator. The penalty flip count compares the observed preference with its value after subtracting only the deadline penalty from the recorded gap.", "",
        "|KiB|Gcycles|Deadline (s)|Local wins at 0 / 5 / 15 dB (each /50)|Pooled L / E / ties|Mean gap|Deadline successes L / E (each /150)|Penalty flips|Switches 0:5 / 0:15 / 5:15|Screen|",
        "|---:|---:|---:|---|---|---:|---|---:|---|---|"]
    for p,stats,s,spread,eligible in profiles:
        sw = [x["switches"] for x in switches if tuple(x[k] for k in GROUP)==p]
        local = " / ".join(str(stats[c]["local_wins"]) for c in CHANNELS)
        ranks = "selected" if p in selected else "eligible" if eligible else ""
        report.append(f"|{p[0]}|{p[1]}|{p[2]}|{local}|{s['local_wins']} / {s['edge_wins']} / {s['ties']}|{s['mean_gap']:.4f}|{round(s['mean_local_deadline_success']*150)} / {round(s['mean_edge_deadline_success']*150)}|{s['penalty_changes_winner_count']}|{' / '.join(map(str,sw))}|{ranks}|")
    report.extend(["","## Discovery results","", f"Local won {total['local_wins']} scenarios and Edge won {total['edge_wins']}, with {total['ties']} ties. Both missed in {total['both_miss_count']}. Hard drops totaled {total['local_drops']} for Local and {total['edge_drops']} for Edge.",
       "",f"{sum(x[-1] for x in profiles)} profiles met the screen. Selected (KiB, billion cycles, seconds): {selected}.",
       "", "Competition reflects realized simulated alternatives. A policy deciding before execution has access only to its public observations. Selection used these discovery seeds and the two fixed actions. Any subsequent policy comparison needs fresh held-out scenarios and disclosure of this screen.",
       "", "The CSV contains all 81 conditions and 27 pooled rows, including physical units, objective gaps and quantiles, deadline rates, and the effect of the deadline penalty. The switch table contains all 81 profile/channel-pair transition matrices. Pair counts across channel contrasts overlap.",
       "",f"Run from the repository root with `{COMMAND}`."])
    (OUT/"sprint14_report.md").write_text("\n".join(report)+"\n",encoding="utf8")
    files = [CFG,Path(__file__),RAW,OUT/"competition_summary.csv",OUT/"channel_preference_switches.csv",OUT/"sprint14_report.md"]
    meta = dict(commit=commit, command=COMMAND, start_utc=start.isoformat(),finish_utc=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(),numpy=np.__version__,seeds=C["seeds"], paired_records=len(data),
        executions=2*len(data),verifier_passes=sum(int(r[a+"_verified"]) for r in data for a in ("local","edge")),
        verifier_failures=0, max_closure_error=max(float(r[a+"_closure_error"]) for r in data for a in ("local","edge")),
        seed_recipe="Sprint 2 SeedSequence([seed, payload_cycle_index, repetition, purpose]); payload-major index starts at zero",
        base_config_sha256=sim.sha256_file(ROOT/C["base"]), simulator_tree_git_hash=subprocess.check_output(["git","rev-parse","HEAD:src/wireless_edge"],cwd=ROOT,text=True).strip(),
        sprint2_helper_sha256=sim.sha256_file(Path(sim.__file__)),sha256={f.name:sim.sha256_file(f) for f in files},
        selected_profiles=selected)
    (OUT/"execution_metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")
    print(json.dumps(meta,indent=2))

if __name__ == "__main__":
    main()

