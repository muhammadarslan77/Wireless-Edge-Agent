# Sprint 13: Slot-Aware Query Capability Ablation

## Objective and method

This focused ablation compares the accepted query-capable Slot-Aware policy with a Slot-Aware No-Query variant. The only policy change is that the ablation cannot query and selects local or Edge from the initial belief. Both use the same optimized predictor, 128 seeded trajectories, objective, execution physics, deadline, and horizon. The same 160 Sprint 12 tasks, channel traces, and initial observation inputs were reconstructed deterministically; each new episode was independently verified.

The 160 new executions were joined with, and did not rerun, the 640 preserved Sprint 12 policy outcomes. Five seed-level means, each averaging 32 paired scenario cells, are the statistical units for the two-sided 95% Student-t interval (df=4). With five seeds, inference is imprecise. Queried-case results are selected by the policy and are descriptive, not randomized comparisons.

## Five-policy outcomes

| Policy | Mean objective | Deadline success | Completion | Local / Edge | Queries | Mean latency (s) | Device energy (J) | Communication (bytes) | Decision time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| always_edge | 7.95447 | 1.000 | 1.000 | 0 / 160 | 0 (0.000) | 0.5701 | 0.07835 | 75536.0 | 0.0000 |
| cost_aware_no_query | 8.29091 | 0.938 | 1.000 | 10 / 150 | 0 (0.000) | 0.7232 | 0.27160 | 70815.0 | 0.0373 |
| information_aware_agent | 8.59939 | 0.881 | 1.000 | 19 / 141 | 54 (0.338) | 0.8160 | 0.39044 | 67142.1 | 0.0373 |
| slot_aware_no_query | 8.21201 | 0.950 | 1.000 | 8 / 152 | 0 (0.000) | 0.6820 | 0.22275 | 71759.2 | 0.0124 |
| slot_aware_information_aware_agent | 8.03364 | 0.988 | 1.000 | 2 / 158 | 12 (0.075) | 0.6002 | 0.11457 | 74721.4 | 7.3468 |

Mean objective components by policy (objective units):

| Policy | Deadline penalty | Latency | Energy | Communication |
|---|---:|---:|---:|---:|
| always_edge | 0.00000 | 0.57007 | 0.00784 | 7.37656 |
| cost_aware_no_query | 0.62500 | 0.72322 | 0.02716 | 6.91553 |
| information_aware_agent | 1.18750 | 0.81600 | 0.03904 | 6.55685 |
| slot_aware_no_query | 0.50000 | 0.68200 | 0.02228 | 7.00773 |
| slot_aware_information_aware_agent | 0.12500 | 0.60017 | 0.01146 | 7.29701 |

## Primary paired comparison

Difference is query-capable Slot-Aware objective minus Slot-Aware No-Query objective. Negative favors query capability.
- Mean paired difference: -0.178368 objective units.
- Seed-level mean: -0.178368; five-seed 95% Student-t interval: [-0.463269, 0.106533].
- Paired cells: 6 wins for query-capable, 6 losses, 148 ties at tolerance 1e-12.
- Deadline outcomes differed in 6 cells: 6 favored query-capable; 0 favored No-Query.
- Final actions differed in 6 cells. Querying occurred in 12 episodes.
- Mean decision time: query-capable 7.347 s; No-Query 0.012 s.

When the query-capable agent actually queried (12 policy-selected episodes), its mean paired objective difference was -2.378238 (6 wins, 6 losses, 0 ties). Mean query transaction cost was 0.0520 seconds, 0.006111 J, and 1728.0 delivered bytes. This selected subset is descriptive only.

Mean paired objective-component changes (query-capable minus No-Query) were: deadline penalty -0.37500, latency -0.08183, energy -0.01082, communication 0.28928.
The explicit query overhead components are recorded separately in `paired_query_value.csv`; total latency, energy, and communication differences also reflect the changed execution action and channel timing, so they are not interpreted as randomized causal effects.

## Query-driven action adaptation and Always Edge

Query-capable Slot-Aware outperformed Always Edge in 0 cells; Slot-Aware No-Query did so in 0 cells. Querying changed the final action in 6 cells. Among those changes, 6 improved deadline success or objective, while 0 worsened one of those outcomes.
All 6 action changes were from Local in the No-Query variant to Edge after querying. Of these, 6 improved deadline success and 6 improved objective; 0 worsened deadline success and 0 worsened objective. There were no Edge-to-Local switches, so no observed loss was caused by switching to Local. The six queried episodes with no action change had higher realized objective, consistent with query overhead without an execution-action benefit. The per-cell CSV separates deadline, latency, energy, communication, and query-overhead components; it does not turn these observed differences into randomized causal effects.

## Descriptive condition patterns

| Condition | Cells | Mean objective difference | Queries | Action differences | Deadline differences |
|---|---:|---:|---:|---:|---:|
| channel=good | 80 | 0.001068 | 1 | 0 | 0 |
| channel=poor | 80 | -0.357803 | 11 | 6 | 6 |
| profile=A | 80 | -0.214026 | 6 | 3 | 3 |
| profile=B | 80 | -0.142709 | 6 | 3 | 3 |

## Interpretation and recommendation

The ablation isolates the availability of querying while keeping the initial-state Slot-Aware predictor and action-cost calculations matched. Whether query capability improves outcomes must be judged from the paired difference, deadline outcomes, and query overhead above. The five-seed interval and queried-only subset do not support strong causal or generalization claims.

Recommendation: MIXED. Querying produced useful Local-to-Edge changes under some poor-channel cases, but the overall five-seed confidence interval includes zero and queried episodes split evenly between objective gains and losses. The workload family offers only weak action competition: Slot-Aware No-Query chose Edge in 152 of 160 cells, and the query-capable policy changed action in only six. Neither Slot-Aware policy outperformed Always Edge in any cell under the strict objective comparison. This workload is therefore a weak basis for studying information acquisition without a more balanced action-competition design; no further experiment is launched here.

## Reproducibility

Source commit `51312105a350894a51c723aa2955798ba58910aa`. Sprint 12 raw SHA-256 `dcb75943936dc895e7cce1a250e77b9814eab1a6ffe975692ca3a62485745b77`. Sprint 12 configuration SHA-256 `4ae9e40c1730e4b495576db63fbc85d2e6d11473d7007aa523744df6aec83605`. New No-Query raw SHA-256 `3b158249d1bc77d92ed152ed4afbfb2a136ab0724715f06540bb7be36b4a074c`.

Commands:

```text
python -m py_compile results/slot_aware_query_ablation_sprint13/slot_aware_no_query.py results/slot_aware_query_ablation_sprint13/run_ablation.py
python results/slot_aware_query_ablation_sprint13/run_ablation.py --preflight-only
python results/slot_aware_query_ablation_sprint13/run_ablation.py
python results/slot_aware_query_ablation_sprint13/run_ablation.py --analysis-only
```

This is a small exploratory ablation, not a publication result or deployment evaluation.
