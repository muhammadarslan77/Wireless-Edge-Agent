# Sprint 8: Full queried-episode Edge prediction validation

## Population and execution

Analyzed all 2,132 queried Information-Aware episodes from Sprint 3. The agent selected Edge in 1,513 and Local in 619. Existing Edge outcomes were reused for all Edge-selected cases; the 619 missing Edge branches were executed once and independently verified. The original Local outcomes were retained for Local-selected cases; Local alternatives for Edge-selected cases used the validated deterministic bounded local-accounting method and were not simulated.
Missing-branch verifier results: 619/619 passed; query/posterior state mismatches: 0. Existing selected Edge rows had verifier_passed=true for every row. All 619 selected-Local raw objective values matched deterministic local accounting within 1e-09 objective units. Both Local and Edge branch outcomes matched saved Sprint 6 branches for 120 overlapping episodes (maximum absolute residual 1.78e-15); reconstructed costs matched saved Sprint 5 predictions for 120 overlapping episodes (maximum absolute residual 0).
Execution-scope note: an earlier attempt failed before any branch execution because the script incorrectly expected Sprint 6 to contain all queried episodes. A second attempt executed one missing Edge branch and then aborted on a stale Sprint 6 lookup before saving results. The completed run then executed the full 619 unique missing branches; the first branch was therefore repeated once. Total new Edge branch executions across attempts were 620, with 619 unique scenarios and one duplicate. No existing Edge-selected Sprint 3 execution was rerun, and all analysis uses the saved final 619-row branch artifact.
Source commit `51312105a350894a51c723aa2955798ba58910aa`. The queried subset is policy-selected and findings characterize this subset only.

## Predicted versus realized Edge results

Mean predicted Edge objective was 11.4482; mean realized Edge objective was 9.1007. Mean predicted-minus-realized Edge objective was 2.3475. Mean predicted deadline-success probability was 0.7195, versus realized rate 0.9146.
| Edge objective component | Predicted mean | Realized mean | Predicted minus realized |
|---|---:|---:|---:|
| Deadline penalty | 2.8048 | 0.8537 | 1.9512 |
| Latency | 1.1090 | 0.6967 | 0.4123 |
| Energy | 0.0179 | 0.0100 | 0.0079 |
| Communication | 7.5165 | 7.5403 | -0.0238 |

## Edge deadline calibration

Brier score over all 2,132 queried episodes: 0.1654. Bins are descriptive; the episodes are not an independent random sample because querying and action choices depend on policy decisions.

| Predicted probability range | n | Mean predicted success | Observed Edge success |
|---|---:|---:|---:|
| [0.0, 0.2) | 179 | 0.134 | 0.793 |
| [0.2, 0.4) | 343 | 0.365 | 0.860 |
| [0.4, 0.6) | 0 | nan | nan |
| [0.6, 0.8) | 421 | 0.635 | 0.895 |
| [0.8, 1.0] | 1189 | 0.940 | 0.955 |

## Channel and action selection breakdown

| Condition | n | Predicted Edge success | Realized Edge success | Predicted Edge objective | Realized Edge objective | Selected higher-cost action |
|---|---:|---:|---:|---:|---:|---:|
| good channel | 282 | 0.932 | 1.000 | 8.737 | 7.932 | 12/282 |
| poor channel | 1850 | 0.687 | 0.902 | 11.862 | 9.279 | 615/1850 |
| Agent selected edge | 1513 | 0.875 | 0.937 | 9.532 | 8.839 | 95/1513 |
| Agent selected local | 619 | 0.341 | 0.859 | 16.131 | 9.741 | 532/619 |

### Other declared factors

| Factor level | n | Predicted Edge success | Realized Edge success | Predicted Edge objective | Realized Edge objective | Higher-cost action selections |
|---|---:|---:|---:|---:|---:|---:|
| profile: A | 881 | 0.639 | 0.817 | 12.416 | 10.208 | 312/881 (35.4%) |
| profile: B | 1251 | 0.776 | 0.983 | 10.767 | 8.321 | 315/1251 (25.2%) |
| observation_age: fresh | 532 | 0.579 | 0.891 | 13.168 | 9.394 | 243/532 (45.7%) |
| observation_age: outdated | 1600 | 0.766 | 0.922 | 10.877 | 9.003 | 384/1600 (24.0%) |
| query_cost: high | 841 | 0.724 | 0.897 | 11.550 | 9.455 | 251/841 (29.8%) |
| query_cost: low | 1291 | 0.717 | 0.926 | 11.382 | 8.870 | 376/1291 (29.1%) |

Across all episodes, the planner selected the higher-realized-cost action in 627/2132 cases (29.41%). Mean Local-minus-Edge objective gap was 1.8727 predicted and 4.2203 realized. Full summaries by profile, channel, selected action, observation age, and query cost are in `action_ranking_summary.csv`.

## Accounting and interpretation

All reconstructed expected components reconcile to the production action-cost calculation within 1e-09; posterior and logged selected-action completion forecasts were also reconciled. No mathematical accounting defect was identified. The complete queried subset shows the Edge success-probability and deadline-penalty discrepancy beyond the earlier 120-episode sample. The expected Edge deadline penalty is compared with realized binary outcomes across different queried scenarios; this is a descriptive aggregate, not a claim that each single episode's outcome should equal its probability.
The broad difference is consistent with a model/environment mismatch: planning freezes SNR per quadrature point, whereas execution integrates rate over a time-varying channel trace. Posterior uncertainty and policy-dependent selection into querying also affect this subset. The analysis does not isolate causality, generalize to unqueried decisions, or prove that a replacement model will improve policy outcomes.

## Recommended next engineering action

Validate the frozen-SNR Edge deadline-success approximation against slot-integrated channel traces on a predeclared, representative scenario set, reporting calibration by channel and observation age before proposing any predictor change.
