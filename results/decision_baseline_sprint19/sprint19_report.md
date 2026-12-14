# Sprint 19 | Final decision-baseline comparison

**Finding.** Discovery-Cost No-Query achieved both lower cost and higher deadline success than Slot-Aware No-Query. The ranking against Frozen-SNR survives, but it cannot justify the proposed contribution once the simple contextual control is included.

### Frozen discovery rule

Each row uses 50 unique paired Sprint 14 scenarios (five discovery seeds, ten repetitions). The decision minimizes mean realized objective, with an exact cost tie assigned to Edge. All decisions were strict. The table uses the public workload and configured channel mean only. Local missed every discovery deadline on these profiles.

| Profile | Mean channel (dB) | Local cost | Edge cost | Edge deadline success | Frozen action |
|---|---:|---:|---:|---:|---|
| A | 0 | 14.400 | 16.801 | 16% | Local |
| A | 5 | 14.400 | 13.388 | 48% | Edge |
| A | 15 | 14.400 | 8.575 | 94% | Edge |
| B | 0 | 12.200 | 14.871 | 34% | Local |
| B | 5 | 12.200 | 9.586 | 84% | Edge |
| B | 15 | 12.200 | 7.757 | 100% | Edge |

### Held-out decisions

Performance is per initial decision. Time, energy and communication below are simulated physical outcomes. Differences count departures from the frozen discovery action.

| Policy | Mean objective | Deadline success | Local / Edge | Different | Latency (s) | Device energy (J) | Delivered bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Discovery-Cost | 10.8404 | 55.67% | 1,600 / 3,200 | 0 | 1.3840 | 1.0534 | 50,357.3 |
| Slot-Aware | 10.9677 | 54.00% | 1,655 / 3,145 | 587 | 1.4250 | 1.0947 | 49,491.8 |
| Frozen-SNR | 11.0886 | 48.96% | 2,139 / 2,661 | 1,009 | 1.7467 | 1.4841 | 41,875.3 |
| Always Edge | 11.5325 | 65.50% | 0 / 4,800 | 1,600 | 0.6958 | 0.1015 | 75,536.0 |
| Always Local | 13.3000 | 0.00% | 4,800 / 0 | 3,200 | 3.0000 | 3.0000 | 0.0 |

**Primary endpoint.** Slot-Aware minus Discovery-Cost was +0.127260 objective units. The two-sided 95% paired Student-t interval was [+0.052898, +0.201622], with 9 degrees of freedom. Nine of ten seeds favored Discovery-Cost. Slot-Aware had 241 wins, 346 losses and 4,213 ties, using an absolute outcome tolerance of 1e-12. Discovery-Cost gained 1.67 percentage points in deadline success over Slot-Aware. Against Always Edge, its lower objective came with lower deadline success. The objective trades deadline reliability against latency, modeled energy and delivered bytes.

**Exploratory variation.** Positive differences favor Discovery-Cost. Mean objective differences were +0.0622 and +0.1924 for profiles A and B. They were +0.1913, +0.0927 and +0.0977 at 0, 5 and 15 dB. The profile/channel intersection matters: at 5 dB Slot-Aware lowered cost on A (−0.1313) and raised it on B (+0.3167). The other four intersections favored Discovery-Cost. These cell comparisons are descriptive. [Full subgroup and policy results](heldout_decision_comparison.csv)

**Forecasting and computational cost.** The accepted Brier scores remain 0.132796 for the discovery-only success rate, 0.158823 for Slot-Aware and 0.176909 for Frozen-SNR. Discovery-Cost estimates action costs and returns an action. The success-rate baseline supplies the probability forecast. The recorded mean prediction times were 13.749 ms for Slot-Aware and 0.435 ms for Frozen-SNR. Sprint 19 measured only retrieval of the prepared cost decision (0.000107 ms per decision including timer overhead). Offline table construction and I/O are excluded from this lookup timing. The fixed actions require no prediction and their dispatch times were unmeasured. Host computation time is separate from simulated episode latency.

### Reproducibility and scope

Two commands ran from the repository root, each with exit code 0.

```text
python results/decision_baseline_sprint19/analyze_discovery_cost_policy.py --freeze
python results/decision_baseline_sprint19/analyze_discovery_cost_policy.py --score
```

The freeze phase read only discovery data and its configuration and provenance. The score phase verified the frozen rule digest, checked sealed input digests, matched scenario and seed identifiers, and reproduced the original four policy means, deadline rates and action counts. All 1,200 scenario pairs and all 4,800 decisions were included. Each of ten held-out seeds contributed 480 equally weighted decisions covering two workloads, three channel means, twenty realizations and four observations. The four observations share physical outcomes. Only seed means enter the primary standard error. Source commit, timings and hashes are in [execution metadata](execution_metadata.json). No simulations or forecasts were run.

### Paper direction

The incremental complexity of the observation-dependent policy has no demonstrated payoff over this discovery control on the declared mixture. The head-to-head improvement over Frozen-SNR and the cost-versus-reliability tradeoff remain valid descriptive findings. Neither supplies a positive prediction or decision advantage over the applicable contextual baseline that warrants a novelty-validation effort for the current paper thesis. Both task profiles were selected for competition in simulation, use an unattainable local deadline, and share a known mean-channel context between discovery and evaluation. This decision does not extend to other workloads or to deployments where that context must be estimated.

**STOP — The simple contextual baseline explains or outperforms the purported advantage, and the present paper direction is not justified.**
