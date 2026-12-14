# Sprint 12: Small Controlled Policy A/B Pilot

## Scope

This is an exploratory screening experiment. It compares the optimized 128-trajectory Slot-Aware Information-Aware Agent with the production Frozen-SNR Information-Aware Agent, Cost-aware No-Query, and Always Edge on paired scenarios. It is not a confirmatory evaluation and does not establish real-time deployment feasibility.

The design contains 160 scenario-condition cells and 640 policy executions. Every execution passed the independent episode verifier (640 passes, 0 failures).

## Policy-level results

| Policy | Mean objective | Deadline success | Completion | Local / Edge | Queries | Mean latency (s) | Mean energy (J) | Mean communication (bytes) | Mean decision time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| information_aware_agent | 8.599385 | 0.881 | 1.000 | 19 / 141 | 54 (0.338) | 0.8160 | 0.390440 | 67142.1 | 0.0373 |
| slot_aware_information_aware_agent | 8.033638 | 0.988 | 1.000 | 2 / 158 | 12 (0.075) | 0.6002 | 0.114566 | 74721.4 | 7.3468 |
| cost_aware_no_query | 8.290910 | 0.938 | 1.000 | 10 / 150 | 0 (0.000) | 0.7232 | 0.271600 | 70815.0 | 0.0373 |
| always_edge | 7.954467 | 1.000 | 1.000 | 0 / 160 | 0 (0.000) | 0.5701 | 0.078351 | 75536.0 | 0.0000 |

## Primary paired comparison

The primary difference is Slot-Aware objective minus Frozen-SNR objective. Negative values favor Slot-Aware. The inferential unit is the seed: objective differences were first averaged over the 32 matched cells within each seed, then summarized across five seed means. A two-sided 95% Student-t interval uses df=4. With only five seeds, the interval is imprecise and is descriptive screening evidence.

- Mean of five seed-level paired differences: -0.565747.
- Seed-level 95% t interval: [-0.959712, -0.171782].
- Mean over the 160 paired cells, descriptive only: -0.565747.
- Cell outcomes: 49 Slot-Aware wins, 2 losses, 109 ties, using objective tolerance 1e-12.
- Query decisions differed in 46 cells; final actions differed in 17 cells; deadline outcomes differed in 17 cells (17 Slot-Aware-only successes and 0 Frozen-only successes).
- Mean decision computation time: Frozen-SNR 0.0373 s; Slot-Aware 7.3468 s.

## Baseline comparisons and descriptive subgroups

Across all cells, Slot-Aware minus Cost-aware No-Query mean objective was -0.257272 (8 wins, 4 losses, 148 ties). Slot-Aware minus Always Edge mean objective was 0.079171 (0 wins, 12 losses, 148 ties). These are paired cell-level descriptive comparisons, not inferential tests.

These unadjusted summaries are exploratory. No subgroup significance tests are made.

| Group | n | Slot minus Frozen objective | Slot minus No-Query objective | Slot minus Always Edge objective | Slot queries / Frozen queries |
|---|---:|---:|---:|---:|---:|
| channel=good | 80 | -0.009584 | 0.001068 | 0.001068 | 1 / 7 |
| channel=poor | 80 | -1.121910 | -0.515611 | 0.157274 | 11 / 47 |
| profile=A | 80 | -0.500026 | -0.371834 | 0.095649 | 6 / 21 |
| profile=B | 80 | -0.631468 | -0.142709 | 0.062692 | 6 / 33 |

## Interpretation limits

The realized objective is computed from the simulator outcome; agent decision-computation time is reported separately and is not included in that objective. Identical tasks, channel traces, initial observation seeds, and per-cell configuration were used across policies. The four policy outcomes in a cell are paired. Task cells are not treated as independent replicates for the reported confidence interval.

This pilot uses five seeds and one task for each seed/profile/channel family, then crosses query cost and observation settings. It is a small screening design, not evidence of generalization. No scenario was removed based on results. The candidate's computation time may be operationally material even though it is excluded from the simulated objective.

Simulation began at 2026-11-25T11:48:37.991550+00:00 UTC and finished at 2026-11-25T12:09:36.241635+00:00 UTC (1258.3 seconds elapsed, including recovery after runner checks). The first launch stopped before writing raw records because of a runner schema initialization check. The completed run then durably saved all 640 rows but hit an in-memory Boolean type check after simulation. After correcting that check, the runner resumed from and validated all saved rows without rerunning completed executions. These runner issues did not alter policy code, configuration, or the saved raw policy records.

## Reproducibility

Source commit: `51312105a350894a51c723aa2955798ba58910aa`. Configuration SHA-256: `4ae9e40c1730e4b495576db63fbc85d2e6d11473d7007aa523744df6aec83605`. Raw CSV SHA-256: `dcb75943936dc895e7cce1a250e77b9814eab1a6ffe975692ca3a62485745b77`.

Simulation output was fsync'd incrementally and the progress manifest was atomically updated after each completed cell. If interrupted, rerun `python results/slot_aware_policy_sprint12/run_small_ab.py`; it validates and skips durable policy rows. Use `--analyze-only` only when the raw file is complete.

Commands:

```text
python -m py_compile results/slot_aware_policy_sprint12/run_small_ab.py
python results/slot_aware_policy_sprint12/run_small_ab.py --preflight-only
python results/slot_aware_policy_sprint12/run_small_ab.py
python results/slot_aware_policy_sprint12/run_small_ab.py --analyze-only
```

The machine-readable metadata records exact versions, hashes, counts, verifier results, and timestamps.
