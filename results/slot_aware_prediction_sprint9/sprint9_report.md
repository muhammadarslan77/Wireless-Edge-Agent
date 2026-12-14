# Sprint 9: Slot-aware Edge prediction prototype

## Scope and safeguards

This is an offline prediction comparison on the 2,132 accepted queried Sprint 3 episodes. No task execution was rerun and the Information-Aware Agent, objective, and environment were not modified. The candidate used only each saved post-query Gaussian belief, the decision timestamp, task/public configuration, and independently seeded synthetic channel trajectories. Historical realized Edge outcomes were joined only after candidate predictions had been saved.

Each episode used 128 predictive trajectories (272,896 total; exact total is recorded in execution_metadata.json). The current latent SNR was sampled from the saved post-query Gaussian belief at the decision time; later 10 ms values followed the existing AR(1) transition with rho=0.9 and stationary standard deviation 8 dB. Edge stages used slot-integrated rate, whole-byte accounting, stage ordering, the 10 s horizon, and existing query resource accounting. The candidate expected objective averages per-trajectory objective costs.

## Predictive comparison

| Group | Predictor | n | Mean predicted Edge success | Realized Edge success | Brier | Fixed-bin ECE | Mean predicted objective | Mean realized objective | Objective bias | Objective MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall | Frozen SNR | 2132 | 0.7195 | 0.9146 | 0.1654 | 0.1951 | 11.4482 | 9.1007 | 2.3475 | 3.2513 |
| Overall | Slot-aware | 2132 | 0.7933 | 0.9146 | 0.1334 | 0.1400 | 10.4000 | 9.1007 | 1.2993 | 2.4005 |
| Good channel | Frozen SNR | 282 | 0.9320 | 1.0000 | 0.0278 | 0.0680 | 8.7366 | 7.9321 | 0.8045 | 0.8345 |
| Good channel | Slot-aware | 282 | 0.9638 | 1.0000 | 0.0136 | 0.0362 | 8.3672 | 7.9321 | 0.4351 | 0.4627 |
| Poor channel | Frozen SNR | 1850 | 0.6871 | 0.9016 | 0.1863 | 0.2145 | 11.8616 | 9.2788 | 2.5828 | 3.6197 |
| Poor channel | Slot-aware | 1850 | 0.7674 | 0.9016 | 0.1516 | 0.1579 | 10.7099 | 9.2788 | 1.4311 | 2.6959 |
| Profile A | Frozen SNR | 881 | 0.6390 | 0.8173 | 0.2302 | 0.2215 | 12.4158 | 10.2076 | 2.2082 | 4.0362 |
| Profile A | Slot-aware | 881 | 0.6945 | 0.8173 | 0.2098 | 0.2024 | 11.5319 | 10.2076 | 1.3243 | 3.4681 |
| Profile B | Frozen SNR | 1251 | 0.7762 | 0.9832 | 0.1197 | 0.2070 | 10.7668 | 8.3212 | 2.4456 | 2.6985 |
| Profile B | Slot-aware | 1251 | 0.8630 | 0.9832 | 0.0796 | 0.1202 | 9.6029 | 8.3212 | 1.2817 | 1.6487 |
| Selected Local | Frozen SNR | 619 | 0.3406 | 0.8595 | 0.3972 | 0.5189 | 16.1311 | 9.7406 | 6.3906 | 6.9260 |
| Selected Local | Slot-aware | 619 | 0.4338 | 0.8595 | 0.3171 | 0.4257 | 14.3500 | 9.7406 | 4.6094 | 5.4545 |
| Selected Edge | Frozen SNR | 1513 | 0.8745 | 0.9372 | 0.0705 | 0.0627 | 9.5324 | 8.8389 | 0.6935 | 1.7479 |
| Selected Edge | Slot-aware | 1513 | 0.9405 | 0.9372 | 0.0582 | 0.0304 | 8.7841 | 8.8389 | -0.0549 | 1.1511 |

## Paired prediction-loss differences

Seed-level means were used as clusters (10 seeds), retaining within-seed repetitions caused by query cost and observation settings. Differences are candidate minus frozen-SNR, so negative values favor the candidate prediction loss. The 95% intervals use a two-sided Student-t critical value with 9 degrees of freedom. These are descriptive predictive comparisons, not policy treatment effects.

| Loss | Seed clusters | Mean paired difference | 95% t interval |
|---|---:|---:|---:|
| brier_score_candidate_minus_frozen_snr | 10 | -0.031863 | [-0.038967, -0.024760] |
| objective_mae_candidate_minus_frozen_snr | 10 | -0.847767 | [-0.942638, -0.752896] |

## Offline action-ranking diagnostic

Replacing only the predicted Edge cost in the existing local-versus-edge ranking changes the preferred action in **258/2132 episodes**. Among changed preferences, 232/258 match the lower-cost realized Local/Edge counterfactual (ties are not counted as matches). Across all episodes, 1711/2132 non-tied candidate preferences match the realized lower-cost alternative. This is hindsight diagnosis only; no new action was executed.

## Component error

Component signed errors and mean absolute errors, calibration-bin counts, and scenario-level action rankings are in the companion CSV files. The prediction comparison CSV retains the source scenario, seed, profile, channel, observation, query-cost, baseline prediction, candidate prediction, and existing realized counterfactual fields.

## Limitations

The queried subset is policy-selected and is not representative of all decisions or all tasks. The candidate conditions on the saved Gaussian posterior and uses 128 Monte Carlo trajectories, so episode-level Monte Carlo error remains. Sprint 8 outcome provenance is inherited, including its disclosed duplicate execution attempt for one of the 619 unique missing Edge branches; the accepted final 619-row artifact and previously verified outcomes are used as-is. The prototype does not establish causal policy improvement, real-world validity, or benefit from querying.

## Recommendation

**GO TO POLICY A/B.** Both overall Brier score and Edge-objective MAE improve, with no evaluated subgroup Brier regression above 0.02. A controlled policy evaluation is justified, but no policy benefit is established here.
