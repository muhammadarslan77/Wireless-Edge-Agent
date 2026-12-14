# Sprint 5: Deterministic prediction-error diagnosis

## Method and provenance

Selected 120 queried Information-Aware episodes from 2132 eligible records using a fixed round-robin across Profile A/B, good/poor channel, and four action transitions; scenario IDs were sorted within each stratum. Selection did not use outcomes or forecast error. Raw source rows read: 32000.
Source commit: `51312105a350894a51c723aa2955798ba58910aa`. Replays reused the accepted InformationAwarePolicy belief, quadrature, frozen-SNR planning and bounded-accounting methods. No simulator or channel trace was run. Campaign forecasts saved in the raw data are labelled logged; quantities not logged at both decisions are labelled deterministic replay.
Numerical comparison tolerance: 1e-09 for replay against logged values. Hard drops have no invented completion timestamp; completion-time error is omitted for them.

### Sample counts

| Profile | Channel | Transition | Available | Selected |
|---|---|---|---:|---:|
| A | good | local_to_local | 4 | 4 |
| A | good | local_to_edge | 10 | 9 |
| A | good | edge_to_local | 0 | 0 |
| A | good | edge_to_edge | 28 | 9 |
| A | poor | local_to_local | 130 | 9 |
| A | poor | local_to_edge | 80 | 9 |
| A | poor | edge_to_local | 177 | 9 |
| A | poor | edge_to_edge | 452 | 9 |
| B | good | local_to_local | 5 | 5 |
| B | good | local_to_edge | 9 | 9 |
| B | good | edge_to_local | 3 | 3 |
| B | good | edge_to_edge | 223 | 9 |
| B | poor | local_to_local | 82 | 9 |
| B | poor | local_to_edge | 73 | 9 |
| B | poor | edge_to_local | 218 | 9 |
| B | poor | edge_to_edge | 638 | 9 |

## Completion-time and feasibility

For 120 completed tasks, replayed post-query point-mean completion time minus realized completion time had mean 0.032599 s, median 0.000000 s, and mean absolute error 0.081499 s. Fraction within 0.1 s: 69.2%.
Replayed point-mean deadline-feasibility accuracy against actual deadline success: 98.3% (120 episodes). Confusion counts: feasible & met 70, predicted feasible but missed 2, predicted infeasible but met 0, infeasible & missed 48. Realized completed-late: 50; hard drops: 0.
These figures compare the policy's point-mean completion forecast with one stochastic, time-varying realization. They are not a like-for-like deterministic channel test.

## Edge transmission durations

Across replayed edge actions, mean signed actual-minus-frozen-SNR duration error was -0.058653 s for uplink (n=72) and 0.004321 s for downlink (n=72). Mean absolute errors were 0.118984 s and 0.030509 s. A positive error means realized transmission took longer than predicted.
Predictions use the replayed posterior mean SNR and frozen-SNR rate. Realized durations come from recorded slot-integrated events. A missing event is not imputed.

## Action-transition findings

| Transition | n | Mean IA minus No-Query objective | Deadline improved | Deadline worsened | Mean pre-query local minus edge replay cost | Mean post-query local minus edge replay cost | Mean selected minus alternative post-query cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| local_to_local | 27 | 0.1976 | 0 | 0 | -4.7176 | -2.9772 | -2.9772 |
| local_to_edge | 36 | -5.0488 | 36 | 0 | -3.9533 | 3.0018 | -3.0018 |
| edge_to_local | 21 | 4.3504 | 0 | 19 | 1.4151 | -3.0887 | -3.0887 |
| edge_to_edge | 36 | 0.1883 | 0 | 0 | 2.1514 | 3.9986 | -3.9986 |

IA minus No-Query is a paired realized comparison. Cost differences are replayed forecasts, including query cost in post-query action costs. Positive local-minus-edge means edge had lower predicted cost. Local-to-edge cases in this sample improved deadline success in all 36 selected cases; edge-to-local cases worsened deadline success in 19 of 21. For the edge-to-local poor-channel subsets, the selected sample had 7/9 misses in Profile A and 9/9 in Profile B, and mean paired objective increases of 4.1394 and 4.5266 respectively. These are small deterministic strata, not population estimates. Local-to-local and edge-to-edge changes preserve the action but still incur query overhead; their selected-sample mean objective increases were 0.1976 (n=27) and 0.1883 (n=36). Per-case details are in `action_reversal_diagnosis.csv`.

### Interpretation and limitations

The sample supports diagnosis of associations, not causes. Querying delays task execution and shifts it to later channel slots; observations are noisy, and actual edge transfer times integrate varying SNR while planning freezes SNR. Thus the observed prediction errors combine forecast approximation and realization variation. Replay quantities are not historical forecast logs unless explicitly labelled logged.
No future channel values were read by the replayed policy calculations. Event records were used only after the policy prediction was reconstructed, for realized-outcome comparisons. No policy correction or tuning was performed.

## Recommended interpretation

The evidence is PARTIALLY EXPLAINED: timing/slack and action reversals are measurable contributors in these sampled episodes, and frozen-SNR edge durations can be directly compared with event durations. The diagnostic cannot attribute the Sprint 3 performance gap primarily to one mechanism without a more controlled deterministic replay or additional historically saved forecasts.
