# Sprint 4: Query Outcome Diagnosis

## Scope and method

Read the three preserved Sprint 3 inputs only; no simulator or policy was run. Command: `python results/query_diagnosis_sprint4/analyze_query_outcomes.py`; exit status 0. Source commit: `51312105a350894a51c723aa2955798ba58910aa`. Paired 6,400 Information-Aware and Cost-aware No-Query episodes.

The source objective is `10 * deadline_miss + elapsed_seconds + 0.1 * device_energy_j + 0.1 * delivered_bytes / 1024` (source definition: `src/wireless_edge/experiments/runner.py:276-282`). Differences below are Information-Aware minus Cost-aware No-Query. Component sums were independently checked against each recorded objective difference; tolerance is 1e-9 objective units.

## Paired objective decomposition

Positive values increase Information-Aware cost. Component rows partition deadline penalty, latency, energy, and communication contributions.

| Group | n | Deadline penalty | Latency | Energy | Communication | Total recomputed | Total recorded | Max closure residual |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| all_episodes | 6,400 | 0.381250 | 0.085751 | 0.009525 | -0.205934 | 0.270592 | 0.270592 | 5.33e-15 |
| profile_A_good | 1,600 | -0.062500 | -0.020106 | -0.002440 | 0.051166 | -0.033880 | -0.033880 | 1.44e-15 |
| profile_A_poor | 1,600 | 0.681250 | 0.213081 | 0.023719 | -0.365407 | 0.552644 | 0.552644 | 3.55e-15 |
| profile_B_good | 1,600 | -0.037500 | -0.002355 | -0.000694 | 0.041725 | 0.001176 | 0.001176 | 1.33e-15 |
| profile_B_poor | 1,600 | 0.943750 | 0.152384 | 0.017514 | -0.551220 | 0.562429 | 0.562429 | 5.33e-15 |
| queried | 2,132 | 1.144465 | 0.257414 | 0.028593 | -0.618189 | 0.812284 | 0.812284 | 5.33e-15 |
| not_queried | 4,268 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0 |
| queried_same_action | 1,562 | 0.262484 | 0.046635 | 0.000540 | 0.158547 | 0.468206 | 0.468206 | 3.55e-15 |
| queried_different_action | 570 | 3.561404 | 0.835023 | 0.105467 | -2.746716 | 1.755178 | 1.755178 | 5.33e-15 |

## Queried action transitions

| No-Query to Information-Aware | Episodes | Mean objective difference | IA lower | Deadline success improved / worsened | Mean query time (s) | Mean query energy (J) | Mean query bytes | Direct query overhead (objective units) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| local_to_local | 221 | 0.218793 | 0 (0.0%) | 0 / 0 | 0.061627 | 0.007175 | 1602.0 | 0.218793 |
| local_to_edge | 172 | -3.788194 | 151 (87.8%) | 151 / 0 | 0.057702 | 0.006843 | 2174.5 | 0.270741 |
| edge_to_local | 398 | 4.150806 | 44 (11.1%) | 0 / 354 | 0.062316 | 0.007173 | 1671.1 | 0.226224 |
| edge_to_edge | 1,341 | 0.509310 | 0 (0.0%) | 0 / 41 | 0.039576 | 0.004317 | 1627.1 | 0.198901 |

## Expected versus realized query advantage

For queried episodes, predicted advantage is expected no-query cost minus expected query cost. Realized advantage is the matched No-Query objective minus Information-Aware objective. Positive means query appears beneficial. The realized quantity is a paired policy outcome, not an observation of an expected value.

Across 2,132 queried episodes, predicted advantage mean/median was 1.061093/1.250283; realized advantage mean/median was -0.812284/-0.139906. Mean prediction-minus-realization gap was 1.873377. Predicted positive but realized negative: 1,937 (90.85%). Pearson correlation was -0.0557.

Full workload/channel/query-cost/observation-age/quality comparisons and predicted-advantage quartiles are in `expected_vs_realized_advantage.csv`.

| Profile | Channel | Query cost | Observation age | Queried n | Mean predicted advantage | Mean realized advantage | Mean gap | Predicted good / realized bad |
|:---|:---|:---|:---|---:|---:|---:|---:|---:|
| A | good | high | fresh | 22 | 1.605 | 0.813 | 0.792 | 18/22 (81.8%) |
| A | good | low | fresh | 20 | 1.086 | 1.816 | -0.730 | 14/20 (70.0%) |
| A | poor | high | fresh | 102 | 0.971 | 1.550 | -0.578 | 61/102 (59.8%) |
| A | poor | high | outdated | 200 | 0.415 | -1.924 | 2.339 | 186/200 (93.0%) |
| A | poor | low | fresh | 137 | 0.609 | 0.252 | 0.357 | 117/137 (85.4%) |
| A | poor | low | outdated | 400 | 0.822 | -1.730 | 2.552 | 376/400 (94.0%) |
| B | good | high | fresh | 20 | 1.313 | 1.193 | 0.120 | 13/20 (65.0%) |
| B | good | low | fresh | 20 | 0.679 | 0.124 | 0.555 | 18/20 (90.0%) |
| B | good | low | outdated | 200 | 0.129 | -0.141 | 0.270 | 200/200 (100.0%) |
| B | poor | high | fresh | 97 | 0.502 | 0.621 | -0.119 | 61/97 (62.9%) |
| B | poor | high | outdated | 400 | 1.467 | -1.547 | 3.015 | 396/400 (99.0%) |
| B | poor | low | fresh | 114 | 0.457 | 0.786 | -0.329 | 79/114 (69.3%) |
| B | poor | low | outdated | 400 | 2.144 | -1.077 | 3.221 | 398/400 (99.5%) |

## Query and deadline diagnosis

All 2,132 initiated queries returned usable observations; none failed. Query event records were checked for sequential request, uplink propagation, server processing, measurement, response, and downlink propagation, and their delivered bytes/energy agreed with query result fields within 1e-09. Mean query latency was 0.047569 s and mean delivered query bytes were 1676.8.

All 2,132 queried tasks completed; 714 were late and 0 were hard drops. Their matched No-Query episodes had 470 deadline misses, so the queried cohort had 244 additional misses. Under the 1-second deadline, query time consumes execution slack: mean query time was 0.047569 s, and it was 0.039576 s for same-edge-action cases. Even when the final action stayed edge, 41/1,341 cases lost deadline success after querying. No-Query local to Information-Aware edge improved deadline success in 151/172 cases; edge to local worsened it in 354/398 cases.

Poor-channel cross-tabs associate losses especially with selecting local: in Profile A, 307 queried IA-local episodes were all late, versus 168 matched No-Query misses; in Profile B, 300 queried IA-local episodes were all late, versus 88 matched No-Query misses. IA edge-action groups had fewer misses than their matched No-Query outcomes in both poor-channel profiles. No hard-timeout drops occurred.

`query_deadline_diagnosis.csv` contains the profile/channel/action cross-tabs. The paired differences do not establish that query latency alone caused a deadline change; query also shifts task execution along the time-varying channel trace.

## Ranked explanations

1. **Query and subsequent execution overhead — ESTABLISHED as a recorded cost component.** Query time, device energy, and signaling bytes are charged once; when the action remains the same, the query adds cost unless it changes some other outcome. The transition table quantifies those same-action cases.
2. **Poor-channel deadline and action outcomes — ESTABLISHED as an association; causal mechanism SUPPORTED BUT NOT PROVEN.** The decomposition identifies deadline-penalty and latency terms, while action/status cross-tabs show whether queried local/edge choices completed late or dropped. The records do not establish why an observation caused a particular choice to be wrong.
3. **Prediction-versus-realization gap — ESTABLISHED descriptively, mechanism UNRESOLVED.** Query was selected when predicted advantage was positive, yet the paired realized advantage was often negative. A realized episode is noisy and cannot prove that expected cost was miscalculated; frozen-SNR planning versus slot-varying transmission and finite quadrature are candidate contributors, not established causes.
4. **VOI calculation/source inconsistency — UNRESOLVED but no accounting closure discrepancy found.** Recomputed realized objective components close to the saved paired differences. That validates realized accounting, not the internal expected-cost model or its calibration.

## Next action

**A. Small deterministic prediction-error replay.** This is the recommended next step because realized accounting closes, while the largest unresolved question is why positive predicted query advantages so often correspond to negative paired realized advantages. Use a predeclared sample and record/reconstruct frozen-SNR predictions against slot-integrated outcomes; do not tune parameters in that diagnostic.

## Provenance and limitations

Input SHA-256 values are in `analysis_metadata.json`. Closure tolerance: 1e-09. The analysis uses saved realized outcomes and supported decision fields only; it does not infer hidden quadrature-node forecasts or claim causal query effects.
