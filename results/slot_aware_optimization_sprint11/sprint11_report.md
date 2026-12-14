# Sprint 11: Slot-Aware Policy Optimization

## Scope and outcome

This sprint optimized the isolated Sprint 10 slot-aware candidate only. The production policy, simulator, objective, configuration, and accepted Stage 7 outputs were not changed. The full policy A/B experiment was not run.

The optimization is numerically consistent with the reference in deterministic fixtures, but it does not meet the engineering target of 2 seconds per pilot-shaped decision. Recommendation: CONDITIONAL GO for a controlled A/B only after the remaining runtime cost is acceptable to the supervisor; do not infer policy benefit from these smoke cases.

## Measured original bottlenecks

Reference timing used the saved, unprofiled Sprint 10 smoke decision runtimes. cProfile was run separately because profiling substantially changes wall time. The profile identifies repeated slot-wise physics work and AR trajectory creation as major costs. On the accurate/fresh case, the reference made 7,122,206 calls to the effective-rate function and AR sampling had 19.46 seconds inclusive time under cProfile. On the positive-query fixture, it made 45,952,853 effective-rate calls; manual transmission accounting had 51.70 seconds inclusive and AR sampling 33.97 seconds inclusive under cProfile. Inclusive profile times overlap and must not be summed.

## Optimizations

- Vectorized AR(1) propagation across trajectories while preserving the same 128 per-state random paths and seed streams.
- Batched slot rate and whole-byte transfer accounting for the frozen-SNR predictive trajectories.
- Batched Edge stage accounting and objective aggregation.
- Kept belief updates, query planning/expectation, decision rule, trajectory count, and simulator execution unchanged.
- Preserved the Sprint 10 post-query idle-energy correction.

## Benchmark results

Times are seconds per policy decision. ‘Original’ is the saved Sprint 10 unprofiled candidate measurement on the same scenario ID. The positive-query fixture is an additional validation case and is not pilot-shaped.

| Case | Original | Optimized | Speedup | Query decision | Action | Verifier |
|---|---:|---:|---:|---|---|---|
| pilot_accurate_fresh | 29.688 | 8.537 | 3.48x | False | edge | True |
| pilot_noisy_outdated | 31.108 | 8.158 | 3.81x | False | edge | True |
| positive_query_fixture | 98.960 | 22.843 | 4.33x | True | local | True |

Optimized decision times ranged from 8.158 to 22.843 seconds. Speedups ranged from 3.48x to 4.33x. Both pilot-shaped decisions remain above the 2-second target. No action or query-decision disagreements occurred against the saved reference decisions. All three optimized episodes passed the independent episode verifier.

Memory consumption was not measured; the benchmark CSV records this field as unavailable. No full A/B campaign was launched.

## Correctness evidence

The saved deterministic comparison checked four fixed belief/action states with 128 trajectories each, including post-query energy accounting and hard-timeout partial uplink/downlink. All per-field mismatch counts were zero; maximum objective residual was 3.56e-15 and other nonzero residuals were at floating-point roundoff scale. Reference and optimized AR paths were bitwise identical. Five scalar transmission fixtures matched delivered bytes, timeout status, and completion time exactly, including partial transfers and a slot boundary. The query, belief, quadrature, and decision interfaces remain inherited from the Sprint 10 reference; future trace access was not passed to the policy.

## Limitations and next step

The candidate remains computationally expensive for the intended pilot runtime target, especially when query expectation is evaluated. The benchmark includes only two pilot-shaped cases and one positive-query validation fixture, not a broad runtime distribution. Timing is machine-dependent. The next action is to profile and optimize the remaining query expectation/action-cost path, then rerun these same correctness checks and smoke cases. Do not launch the controlled A/B until runtime is reviewed and approved.

## Reproduction

Source commit: `51312105a350894a51c723aa2955798ba58910aa`.

Commands executed:

```text
python -m py_compile results/slot_aware_optimization_sprint11/optimized_slot_aware_agent.py results/slot_aware_optimization_sprint11/correctness_checks.py results/slot_aware_optimization_sprint11/profile_and_benchmark.py
python results/slot_aware_optimization_sprint11/correctness_checks.py
python results/slot_aware_optimization_sprint11/profile_and_benchmark.py
python results/slot_aware_optimization_sprint11/profile_and_benchmark.py --report-only
```

The benchmark/profile pass took 374.94 seconds including reference cProfile runs. See `execution_metadata.json`, `correctness_results.json`, `benchmark_results.csv`, and `profile_costs.csv` for hashes and machine-readable details.
