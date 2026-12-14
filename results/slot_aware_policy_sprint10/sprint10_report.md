# Sprint 10: Controlled policy A/B runtime gate

## Decision

**STOP. The full policy A/B campaign was not launched because the required 128-trajectory slot-aware prediction made candidate decisions prohibitively slow in the predeclared smoke benchmark.** This is a computational stop for this implementation and pilot budget, not evidence that the candidate improves or worsens realized policy performance.

## Fixed design and completion status

The fixed design was 2 profiles × 2 channel means × 2 query costs × 4 observation conditions × 5 seeds × 10 repetitions = 1,600 scenario-condition cells, with four policies per cell (6,400 executions). Source commit was `51312105a350894a51c723aa2955798ba58910aa`. The campaign itself completed **0/1,600 cells and 0/6,400 policy executions**. No pilot outcomes were generated, no scenarios were removed, and no full-run policy comparison was calculated.

The smoke validation comprised two predeclared pilot-shaped cells (8 policy executions) plus one previously established Stage 6 positive-query functionality fixture (2 policy executions). All **10/10** smoke executions passed the existing episode verifier. The positive-query fixture is explicitly not a Sprint 10 pilot scenario and is not included in an A/B estimate.

## Isolated candidate implementation

`slot_aware_agent.py` subclasses the unchanged Information-Aware Agent. It retains the production Gaussian belief construction, 21-point Gauss-Hermite query estimator, query transaction planner, decision margin, local accounting, objective weights, and hard-horizon behavior. Its Edge expected costs use 128 deterministic independently seeded AR(1) slot trajectories for each evaluated belief state in the no-query estimate, hypothetical post-query estimates, and final action choice. Query and environment random streams are separate. The actual query and execution still use the existing environment and were independently verified in the smoke cases.

The deterministic 40 dB and −15 dB fixtures preserved the baseline Edge and Local decisions respectively, and candidate/baseline no-query cost, query cost, and query-decision outputs matched. A query-enabled smoke fixture also produced a successful actual query for both the frozen-SNR baseline and candidate; the candidate then selected Local. Both results passed verification.

During the deterministic consistency check, a small energy-accounting issue was identified in the Sprint 9 helper: its Edge energy included pre-action query idle time, while query energy was also added separately. Sprint 10 corrects this only inside the isolated candidate by removing that pre-action idle portion before adding the actual query energy. No production files or saved Sprint 9 artifacts were modified.

## Smoke runtime measurements

| Smoke case | Frozen-SNR decision time (s) | Slot-aware decision time (s) | Candidate predictive states | Candidate trajectories |
|---|---:|---:|---:|---:|
| seed-101__profile-A__task-00__channel-poor__query-low__obs-accurate__age-fresh | 0.040748 | 29.688052 | 442 | 56576 |
| seed-101__profile-A__task-00__channel-poor__query-low__obs-noisy__age-outdated | 0.033169 | 31.108249 | 359 | 45952 |
| smoke-stage6-positive-query-fixture | 0.038055 | 98.960358 | 323 | 41344 |

For the two pilot-shaped smoke cases, candidate decision time averaged **30.398 s** (range 29.688 to 31.108 s), compared with approximately 0.037 s for the frozen-SNR baseline. A direct linear projection for 1,600 candidate decisions is **13.51 hours**, before result execution, verifier, or analysis overhead. The separate positive-query fixture took 98.960 s and evaluated 41,344 trajectories. Runtime depends on posterior states and sampled channel paths, so these projections are indicative rather than a guaranteed full-run duration.

The candidate evaluated 359–442 distinct belief/action-start states in the pilot-shaped smoke cells, with 128 trajectories per state. The full design would require roughly 1600 × 400 × 128 = 81.9 million slot-aware execution trajectories at this scale. The measured runtime exceeds a practical single-campaign budget, so the full experiment was stopped before launch. The trajectory count was not reduced.

## Saved evidence and missing full-run outputs

`smoke_test_results.csv` contains all ten validated smoke executions. `decision_runtime.csv` and `query_and_action_summary.csv` are marked `smoke_validation_only`; they are not full-pilot summaries. The full-pilot `raw_policy_results.csv` and `policy_comparison.csv` were not created because no full-pilot executions occurred. No realized policy-level conclusion can be drawn.

## Limitations and next action

The smoke benchmark covers only a few fixed functional states and cannot establish subgroup runtime distribution or policy performance. The candidate has not completed the four-policy A/B. The next engineering step is to optimize the same 128-trajectory execution estimator with batched/vectorized slot accounting and profile it against the unchanged transmission utility. Preserve the 128-path count, verify numerical equivalence, rerun the smoke benchmark, and seek authorization before launching the full pilot if projected runtime is acceptable.

**STOP**
