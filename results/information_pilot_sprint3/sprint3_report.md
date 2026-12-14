# Sprint 3: Targeted Five-Policy Information-Acquisition Pilot

## Execution and provenance

Command: `python results/information_pilot_sprint3/run_information_pilot.py` (exit status 0). Started 2026-11-25T09:14:53.987367+00:00 and finished 2026-11-25T09:23:00.133049+00:00; runtime 486.15 seconds.
Source commit: `51312105a350894a51c723aa2955798ba58910aa`. Scenario-condition cells: 6,400/6,400; policy executions: 32,000/32,000; independent verification: 32,000 passed, 0 failed.

Sprint 2 paired task/channel seeds were matched for both workload profiles and both channels. Sprint 2 raw records stored the seeds, not channel arrays; this pilot regenerated the traces with the unchanged deterministic generator, commit, and default wireless configuration. Observation and query settings were expanded using the existing Stage 7 definitions. All runs use 65,536 input bytes, 10,000 output bytes, a 1 s deadline, and a 10 s hard horizon.

## Five-policy comparison

Each row aggregates 1,600 episodes across the 2 query costs and 4 observation settings for the indicated workload/channel. Latency is seconds/task, energy is modeled device joules/task, communication is delivered bytes/task, and objective uses the unchanged fixed coefficients.

| Profile | Channel | Policy | Deadline success | Mean latency (s) | Mean energy (J) | Mean communication (bytes) | Mean objective | Local / edge actions | Queries |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| A | good | always_edge | 1.000 | 0.578 | 0.072 | 75536.0 | 7.962 | 0 / 1600 | 0 |
| A | good | always_local | 0.000 | 4.000 | 4.000 | 0.0 | 14.400 | 1600 / 0 | 0 |
| A | good | cost_aware_no_query | 0.991 | 0.608 | 0.106 | 74875.1 | 8.018 | 14 / 1586 | 0 |
| A | good | estimated_completion_time | 1.000 | 0.578 | 0.072 | 75536.0 | 7.962 | 0 / 1600 | 0 |
| A | good | information_aware_agent | 0.998 | 0.587 | 0.082 | 75399.0 | 7.984 | 4 / 1596 | 42 |
| A | poor | always_edge | 0.890 | 0.792 | 0.111 | 75536.0 | 9.279 | 0 / 1600 | 0 |
| A | poor | always_local | 0.000 | 4.000 | 4.000 | 0.0 | 14.400 | 1600 / 0 | 0 |
| A | poor | cost_aware_no_query | 0.771 | 1.230 | 0.649 | 65055.4 | 9.935 | 222 / 1378 | 0 |
| A | poor | estimated_completion_time | 0.881 | 0.823 | 0.150 | 74780.6 | 9.328 | 16 / 1584 | 0 |
| A | poor | information_aware_agent | 0.703 | 1.443 | 0.886 | 61313.6 | 10.488 | 319 / 1281 | 839 |
| B | good | always_edge | 1.000 | 0.376 | 0.052 | 75536.0 | 7.758 | 0 / 1600 | 0 |
| B | good | always_local | 0.000 | 2.000 | 2.000 | 0.0 | 12.200 | 1600 / 0 | 0 |
| B | good | cost_aware_no_query | 0.991 | 0.389 | 0.069 | 74875.1 | 7.796 | 14 / 1586 | 0 |
| B | good | estimated_completion_time | 0.998 | 0.380 | 0.056 | 75347.2 | 7.768 | 4 / 1596 | 0 |
| B | good | information_aware_agent | 0.995 | 0.387 | 0.062 | 75302.3 | 7.797 | 8 / 1592 | 240 |
| B | poor | always_edge | 0.990 | 0.596 | 0.092 | 75536.0 | 8.082 | 0 / 1600 | 0 |
| B | poor | always_local | 0.000 | 2.000 | 2.000 | 0.0 | 12.200 | 1600 / 0 | 0 |
| B | poor | cost_aware_no_query | 0.861 | 0.772 | 0.337 | 65810.7 | 8.620 | 206 / 1394 | 0 |
| B | poor | estimated_completion_time | 0.959 | 0.640 | 0.152 | 73175.5 | 8.214 | 50 / 1550 | 0 |
| B | poor | information_aware_agent | 0.767 | 0.925 | 0.512 | 60166.2 | 9.183 | 351 / 1249 | 1011 |

## Information-Aware versus Cost-aware No-Query

Objective difference direction is Information-Aware Agent minus Cost-aware No-Query. Confidence intervals use ten seed-level mean paired differences (not individual episodes) and a two-sided 95% Student-t interval with 9 degrees of freedom.

| Profile | Channel | Matched episodes | Different actions | Different deadline outcomes | Mean paired objective difference | Seed-level 95% CI |
|:---|:---|---:|---:|---:|---:|:---|
| A | good | 1600 | 10 (0.625%) | 10 (0.625%) | -0.033880 | [-0.059750, -0.008010] |
| A | poor | 1600 | 257 (16.062%) | 231 (14.438%) | 0.552644 | [0.308831, 0.796456] |
| B | good | 1600 | 12 (0.750%) | 12 (0.750%) | 0.001176 | [-0.028806, 0.031159] |
| B | poor | 1600 | 291 (18.188%) | 293 (18.312%) | 0.562429 | [0.391224, 0.733634] |

## Query behavior

Information-Aware Agent queries initiated: 2,132/6,400 (33.312%). Successful: 2132; failed: 0.
Across its 6,400 decisions, expected query-minus-no-query cost margin had mean 0.034168, median 0.121090, minimum -3.771199, maximum 3.879801; negative margins: 2132.
Frequency and margins broken down by workload, channel, query cost, observation accuracy, age, and policy are saved in `query_behavior.csv`. Query success details, receipt/measurement timestamps, returned noisy observations, posterior mean/variance, bytes, energy, and events are in the raw records where available.

Factor marginals for the Information-Aware Agent were: poor channel 1,850/3,200 (57.81%), good channel 282/3,200 (8.81%); Profile A 881/3,200 (27.53%), Profile B 1,251/3,200 (39.09%); low query cost 1,291/3,200 (40.34%), high query cost 841/3,200 (26.28%). By observation setting, accurate/fresh was 234/1,600 (14.63%), accurate/outdated 1,000/1,600 (62.50%), noisy/fresh 298/1,600 (18.63%), and noisy/outdated 600/1,600 (37.50%). The full joint breakdown is in `query_behavior.csv`.

All 2,132 completed queries returned an observation. Mean query latency was 0.047569 s (median 0.032229 s; maximum 0.262277 s); mean device query energy was 0.005350 J/query, 11.406856 J total. Delivered query communication was 1,191,680 request bytes and 2,383,360 response bytes, 3,575,040 bytes total. Low-cost queries averaged 0.027786 s and 0.003044 J (256 request plus 512 response bytes); high-cost queries averaged 0.077938 s and 0.008891 J (1,024 request plus 2,048 response bytes).

The queried episodes ended with 619 local and 1,513 edge actions. In 570/2,132 queried cases (26.74%), that final action differed from the matched Cost-aware No-Query action. Every returned observation was available to the agent; mean observation age at receipt was 0.014802 s. The recorded posterior variance averaged 24.115445 dB² over queried episodes. These fields establish successful query transactions and subsequent decisions, but do not expose per-quadrature counterfactual outcomes.

Among the 2,132 queried episodes, the paired realized objective difference (Information-Aware minus Cost-aware No-Query) was lower for the Information-Aware Agent in 195 cases and higher in 1,937; its mean difference was +0.812284 objective units. This paired contrast includes query time, energy, communication, and any changed action. It does not isolate a causal query effect.

## Environmental opportunity versus selected actions

`environmental_opportunity.csv` compares realized Always Local and Always Edge outcomes retrospectively, then reports how often the two decision policies selected that hindsight-lower-cost action. This is an oracle diagnostic only; it is not information available at decision time.

## Limitations

The two profiles are synthetic, fixed workloads and are not calibrated application tasks. No query is required to occur; actual query counts and expected-cost margins are reported as observed. The current decision objects do not expose per-quadrature hypothetical query outcomes, so those internal counterfactuals are unavailable. This is a small exploratory pilot, not a confirmatory or real-world evaluation.

## Artifacts

See `execution_metadata.json` for versions, exact settings, hashes, timing, and counts. No production source, tests, or prior campaign artifacts were modified.
