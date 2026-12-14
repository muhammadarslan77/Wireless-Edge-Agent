# Initial-observation Edge prediction benchmark

## Primary endpoint

Slot minus Frozen Brier was -0.018087 (95% paired seed interval [-0.022023, -0.014150]). Slot minus the discovery-only base rate was +0.026027 (95% paired seed interval [+0.014862, +0.037192]). Negative differences favor Slot. The intervals describe variation across ten seed means. Cells and prediction paths are not independent replicates.

| Scope | Group | Decisions | Frozen Brier | Slot Brier | Base Brier | Slot − Frozen | Slot − Base |
|---|---|---|---|---|---|---|---|
| all | all | 4800 | 0.176909 | 0.158823 | 0.132796 | -0.018087 | 0.026027 |
| profile | A | 2400 | 0.178524 | 0.164883 | 0.145671 | -0.013642 | 0.019212 |
| profile | B | 2400 | 0.175294 | 0.152762 | 0.119921 | -0.022531 | 0.032841 |
| channel | 0 | 1600 | 0.241817 | 0.234114 | 0.197678 | -0.007703 | 0.036437 |
| channel | 5 | 1600 | 0.248625 | 0.211409 | 0.182759 | -0.037217 | 0.028650 |
| channel | 15 | 1600 | 0.040285 | 0.030945 | 0.017951 | -0.009340 | 0.012994 |
| condition | accurate/fresh | 1200 | 0.231396 | 0.183755 | 0.132796 | -0.047641 | 0.050959 |
| condition | accurate/outdated | 1200 | 0.146847 | 0.134190 | 0.132796 | -0.012656 | 0.001394 |
| condition | noisy/fresh | 1200 | 0.182547 | 0.183485 | 0.132796 | 0.000938 | 0.050689 |
| condition | noisy/outdated | 1200 | 0.146847 | 0.133860 | 0.132796 | -0.012987 | 0.001064 |

### Per-seed scores

| Scope | Group | Decisions | Frozen Brier | Slot Brier | Base Brier | Slot − Frozen | Slot − Base |
|---|---|---|---|---|---|---|---|
| seed | 401 | 480 | 0.178659 | 0.167036 | 0.126898 | -0.011623 | 0.040138 |
| seed | 402 | 480 | 0.180046 | 0.164810 | 0.134270 | -0.015236 | 0.030540 |
| seed | 403 | 480 | 0.156982 | 0.127645 | 0.107347 | -0.029337 | 0.020298 |
| seed | 404 | 480 | 0.213914 | 0.187628 | 0.132668 | -0.026286 | 0.054960 |
| seed | 405 | 480 | 0.195532 | 0.176509 | 0.155424 | -0.019023 | 0.021085 |
| seed | 406 | 480 | 0.179418 | 0.164289 | 0.130104 | -0.015129 | 0.034185 |
| seed | 407 | 480 | 0.173026 | 0.156047 | 0.133629 | -0.016979 | 0.022418 |
| seed | 408 | 480 | 0.182079 | 0.166521 | 0.138437 | -0.015558 | 0.028084 |
| seed | 409 | 480 | 0.165496 | 0.150544 | 0.141321 | -0.014951 | 0.009223 |
| seed | 410 | 480 | 0.143941 | 0.127196 | 0.127860 | -0.016745 | -0.000664 |

## Population and information available

Seeds 401 through 410 cover two prespecified synthetic profiles, three channel means and 20 realizations per combination. The four observations per realization share the same task, physical trace and standardized measurement noise. Accuracy scales that noise; age changes the sampled slot. Both profiles have 65,536 input bytes, 10,000 output bytes and a 0.75 s deadline. Profile A needs four billion cycles and B needs two billion. The episode horizon is 10 s. Scoring weights profiles, channel means and observation conditions equally within each seed.

The two belief-based forecasts used the public initial observation and its actual age at arrival (0 s). Fresh measurements were sampled at 0 s and outdated ones at −0.5 s. All predictions were sealed before any held-out physical outcome was generated. The original simulator and independent verifier supplied the immediate Edge and Local outcomes. No query capability was passed. The physical result was identical across four settings for each action in a separate fixture. Full labels were executed once per action per underlying scenario; the regenerated trace digest matched the forecast phase in all scenarios.

The base rate assumes public knowledge of the configured channel mean and workload. It uses only Sprint 14 discovery labels, with Laplace smoothing. No observation or held-out label contributes. Discovery counts and frozen probabilities follow.

| Profile | Mean dB | Successes | Discovery n | Frozen probability |
|---|---|---|---|---|
| A | 0 | 8 | 50 | 0.17307692307692307 |
| A | 5 | 24 | 50 | 0.4807692307692308 |
| A | 15 | 47 | 50 | 0.9230769230769231 |
| B | 0 | 17 | 50 | 0.34615384615384615 |
| B | 5 | 42 | 50 | 0.8269230769230769 |
| B | 15 | 50 | 50 | 0.9807692307692307 |

## Reliability

Bins are left-closed and right-open, with 1 included in the last bin. Empty bins have undefined means. Counts are initial decisions, so each underlying physical label appears four times per method.

| Method | Lower | Upper | Count | Predicted | Observed |
|---|---|---|---|---|---|
| frozen | 0.000000 | 0.200000 | 1141 | 0.079100 | 0.286591 |
| frozen | 0.200000 | 0.400000 | 998 | 0.364870 | 0.467936 |
| frozen | 0.400000 | 0.600000 | 0 |  |  |
| frozen | 0.600000 | 0.800000 | 605 | 0.635130 | 0.804959 |
| frozen | 0.800000 | 1.000000 | 2056 | 0.946347 | 0.906128 |
| slot | 0.000000 | 0.200000 | 970 | 0.082386 | 0.242268 |
| slot | 0.200000 | 0.400000 | 399 | 0.334763 | 0.451128 |
| slot | 0.400000 | 0.600000 | 817 | 0.469744 | 0.499388 |
| slot | 0.600000 | 0.800000 | 263 | 0.715245 | 0.707224 |
| slot | 0.800000 | 1.000000 | 2351 | 0.955700 | 0.908124 |
| base | 0.000000 | 0.200000 | 800 | 0.173077 | 0.185000 |
| base | 0.200000 | 0.400000 | 800 | 0.346154 | 0.405000 |
| base | 0.400000 | 0.600000 | 800 | 0.480769 | 0.505000 |
| base | 0.600000 | 0.800000 | 0 |  |  |
| base | 0.800000 | 1.000000 | 2400 | 0.910256 | 0.945000 |

## Secondary outcomes

Edge cost errors below use predicted minus realized weighted objective units. Realized policy scores use the physical outcome for the chosen action. The objective charges deadline misses, elapsed time, modeled energy and delivered bytes. Operational host decision time is excluded.

| Forecast | MAE | Bias | Penalty bias | Latency bias | Energy bias | Communication bias |
|---|---|---|---|---|---|---|
| slot | 2.810641 | 0.327356 | 0.232861 | 0.093270 | 0.001722 | -0.000498 |
| frozen | 3.186284 | 1.281925 | 0.749296 | 0.585868 | 0.011363 | -0.064603 |

| Policy | Mean realized objective | Deadline success | Local | Edge |
|---|---|---|---|---|
| slot | 10.967687 | 0.540000 | 1655 | 3145 |
| frozen | 11.088632 | 0.489583 | 2139 | 2661 |
| always_edge | 11.532529 | 0.655000 | 0 | 4800 |
| always_local | 13.300000 | 0 | 4800 | 0 |

| Left | Right | Different actions | Cost Δ | Seed CI low | Seed CI high |
|---|---|---|---|---|---|
| slot | frozen | 486 | -0.120945 | -0.207019 | -0.034871 |
| slot | always_edge | 1655 | -0.564842 | -0.692174 | -0.437511 |
| slot | always_local | 3145 | -2.332313 | -2.470588 | -2.194038 |
| frozen | always_edge | 2139 | -0.443897 | -0.631228 | -0.256566 |
| frozen | always_local | 2661 | -2.211368 | -2.302335 | -2.120402 |
| always_edge | always_local | 4800 | -1.767471 | -1.970805 | -1.564137 |

Slot and Frozen disagreed on 486 of 4,800 decisions. Slot had lower realized cost in 243, higher cost in 243 and tied in 4314. The policy comparison is secondary. No additional policy executions were required.

## Runtime and interpretation limits

| Method | Mean ms | Median ms | P95 ms | Max ms |
|---|---|---|---|---|
| frozen | 0.435318 | 0.427600 | 0.463300 | 2.905900 |
| slot | 13.748953 | 12.713950 | 22.073430 | 71.765800 |
| base | 0.000579 | 0.000500 | 0.001000 | 0.004500 |

Sequential wall times include belief construction, both expected action costs and diagnostic component extraction for Frozen and Slot. Base time measures an in-memory lookup and includes timer overhead. Trace generation, simulation, CSV I/O and verification are excluded. Timings characterize this host and implementation.

Frozen uses the existing Gaussian quadrature and bounded transfer accounting. Slot averages the unchanged 128 synthetic path outcomes and uses Sprint 11's execution-only energy calculation carrying the Sprint 10 correction. Its deviations evolve around the initial posterior mean m. The simulator evolves deviations around the configured channel mean μ and its conditional expected future SNR is μ + ρᵏ(m−μ). Thus the tested estimator varies within a trajectory but does not revert its conditional mean toward μ. Independent prediction streams have finite Monte Carlo error. The benchmark does not identify the causal contribution of this approximation.

Workloads were selected for action competition on discovery data. Neither local execution profile can meet this deadline. Results concern the declared synthetic mixture and simulated single-user dynamics. Real-world forecasting, hardware energy, embedded runtime, query value and general offloading superiority remain unestablished.

## Reproduction

From the repository root, the commands were `python results/initial_observation_benchmark_sprint18/run_initial_benchmark.py --run` then `python results/initial_observation_benchmark_sprint18/run_initial_benchmark.py --report`. For an independent reproduction, copy the script and TOML to a fresh sibling directory under results and use that directory in the commands. The --report phase never invokes forecast or physical execution. See execution_metadata.json for phase timestamps, hashes, versions, fixture counts and the initial preflight failure. Generation and reporting exited successfully. The output hash list excludes the self-referential metadata file.

## Research decision

Slot improved Brier relative to Frozen at each channel mean and on both profiles. It improved in three of the four observation conditions. The noisy/fresh difference slightly favored Frozen. The discovery-only base rate scored better than Slot at every channel mean and in all four observation conditions. The simpler baseline has access to the configured channel mean. Lower objective and more deadline successes relative to Frozen show that the tested no-query choices benefited on average, although half the changed actions raised cost. Always Edge met the most deadlines.

The next milestone is a supervisor-reviewed results section documenting this baseline comparison and the distinct cost-versus-deadline tradeoff. Use the sealed records. This benchmark does not establish incremental forecast value over the contextual base rate or evaluate a base-rate offloading decision.

**REVISE — Existing evidence does not establish a sufficient initial-observation prediction advantage.**
