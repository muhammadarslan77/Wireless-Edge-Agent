# Communication-Aware Agentic Decision-Making for Wireless Edge Systems

**Technical report — Stage 9 documentation of the implemented project**  
**Experiment date:** 2026-11-11  
**Evidence base:** Stage 5 preliminary comparison, Stage 6 single-seed demonstration, Stage 7 controlled factorial experiment, and Stage 8 audited visualization outputs.

## 1. Introduction and problem definition

Mobile devices may execute a computational task locally or send it to an edge server. Local execution avoids communication but consumes device CPU energy and may be slow. Edge execution can use a faster processor, but requires transmitting task input and receiving a result; transmission time depends on the changing wireless channel. A current channel observation may be old or noisy. A query can obtain a newer measurement, but costs time, energy, and communication.

This project implements a reproducible simulator to study those trade-offs. A task is handled as one independent episode. The system compares local and edge execution and, for the information-aware policy, whether to spend resources on at most one channel query before choosing execution. It does not establish an optimal policy, model a physical radio, or validate energy on hardware.

## 2. System architecture

The project is organized as follows:

- `src/wireless_edge/config.py` loads validated immutable settings from TOML.
- `models.py`, `task_generation.py`, and `physics.py` define the task data, reproducible task sampling, and pure formula helpers.
- `channel.py` generates immutable SNR traces and separate noisy observations.
- `transmission.py`, `computing.py`, and `environment.py` execute local or edge episodes and record structured events.
- `verification.py` independently reconstructs episode accounting from the trace, task, configuration, and event log.
- `policies/` contains the baseline and information-aware decisions. Policies receive public task/configuration/observation data; the environment retains the latent channel.
- `experiments/` generates paired factorial scenarios, runs policies, aggregates metrics, and computes seed-level statistics.
- `visualization/plots.py` audits the raw records against per-seed summaries before generating figures and plotted-value CSVs.

One trace and task realization are reused for all compared policies in a scenario. An observation is seeded and shared across policy runs. Each Stage 7 result is independently verified before it is included.

## 3. Task model

For each episode, input size $S$ is sampled uniformly over integer byte values from 250,000 through 2,000,000 bytes (0.25–2 decimal MB). CPU intensity $c$ is sampled uniformly from 500 through 2,000 cycles/byte. Required cycles are

\[
C = S c \quad [\text{cycles}].
\]

Output size is 10,000 bytes. Arrival time is 0 seconds in the factorial experiments. The hard episode timeout is 10 s. User CPU frequency $f_u$ is $1.0\times10^9$ cycles/s; local processing time and deadline are

\[
T_{local}=\frac{C}{f_u} \quad [\text{s}], \qquad D=\alpha T_{local} \quad [\text{s}].
\]

Strict deadlines use \(\alpha=0.75\); relaxed deadlines use \(\alpha=2.0\). One generated task is executed per episode. NumPy `Generator` instances and derived seeds are explicit; no global random state is used.

## 4. Computing model

The edge CPU frequency is \(f_e=1.0\times10^{10}\) cycles/s. Edge processing time is

\[
T_{edge}=\frac{C}{f_e} \quad [\text{s}].
\]

Local device CPU power is 1.0 W and local device energy is

\[
E_{local}=P_{cpu}T_{local} \quad [\text{J}].
\]

An edge episode includes uplink transmission, 5 ms uplink propagation, edge processing, downlink transmission of the 10,000-byte result, and 5 ms downlink propagation. Thus actual completion time is the sum of those sequential durations, where both transmission durations are integrated over the trace. During edge execution, device energy accounts for uplink transmit energy and device idle power (0.1 W) over the remaining episode time. The model does not include edge CPU energy or device receive power because those parameters are not modeled.

## 5. Wireless channel model

The trace is a stationary Gaussian AR(1) process in SNR dB. Let \(X_k\) be the deviation from scenario mean SNR \(\bar\gamma_{dB}\):

\[
X_{k+1}=\rho X_k+\sigma\sqrt{1-\rho^2}Z_k, \qquad
\gamma_{dB,k}=\bar\gamma_{dB}+X_k,
\]

where \(Z_k\sim\mathcal N(0,1)\). Initialization draws \(X\) from \(\mathcal N(0,\sigma^2)\), preserving stationary variance. The default slot is 0.01 s, \(\sigma=8\) dB, and \(\rho=0.9\). Negative-time samples are generated for stale observations. Poor and good Stage 7 channel means are 5 dB and 15 dB.

SNR conversion and achievable rate are

\[
\gamma_{lin}=10^{\gamma_{dB}/10}, \qquad
R=\eta B\log_2(1+\gamma_{lin}) \quad [\text{bits/s}],
\]

with PHY efficiency \(\eta=0.8\) and bandwidth \(B=1.0\times10^6\) Hz. Transmit power is 0.2 W. Configured noise spectral density is \(3.981071705534986\times10^{-21}\) W/Hz and noise figure is 7 dB. Payload conversion is explicitly 8 bits/byte. Transmission capacity is accumulated per occupied channel slot, with a shorter interval at slot or horizon boundaries; incomplete transfers deliver only complete bytes.

The pure helper for thermal-noise power is

\[
N_{dBm}=-174+10\log_{10}(B_{Hz})+NF_{dB} \quad [\text{dBm}],
\]

where default noise figure is 7 dB. This helper is independently tested. **It is not used to derive the Stage 7 SNR trace.** The experiment supplies mean SNR directly. Similarly, configured path-loss values (reference distance 1 m, reference loss 40 dB, exponent 3.5) are validated but are not currently used to derive mean SNR. Transmit power is 0.2 W; transmission energy is transmitter power multiplied by airtime. For a downlink, that transmitter is the edge, and the energy is not counted as device receive energy.

## 6. Observation model

An observation consists of an observation timestamp, a sample age, and a noisy SNR in dB. If the simulator time is \(t\) and age is \(a\), the measured channel sample is from \(t-a\):

\[
Y=\gamma_{dB}(t-a)+\epsilon, \qquad \epsilon\sim\mathcal N(0,\sigma_{obs}^2).
\]

The base `default.toml` observation noise standard deviation is 2 dB and initial age is 0 s. Stage 7 overrides these with accurate observation noise \(\sigma_{obs}=1\) dB and noisy observation noise \(\sigma_{obs}=6\) dB; fresh age is 0 s and outdated age is 0.5 s. Both initial observation noise and observations returned by a query are modeled as Gaussian. Observations do not expose the true SNR or channel trace.

## 7. Information-query mechanism

The query tool is a restricted capability exposed by the environment. A query performs, in order: request uplink transmission, uplink propagation, server processing, channel measurement, response downlink transmission, and downlink propagation. Query request/response bytes, timestamps, elapsed time, energy, event records, and completion status are returned. The measurement is sampled at the server processing completion timestamp. The policy receives the noisy measurement and timestamps, not latent channel state. The Stage 6 policy makes at most one query per task, even though the general configuration field permits a larger query limit.

The base `default.toml` query uses 256 request bytes, 512 response bytes, 0.01 s server processing, 0.005 s one-way propagation, and a configured maximum of three queries per task. Stage 7 low query cost uses 256 request bytes, 512 response bytes, and 0.01 s server processing. High cost is 1,024 request bytes, 2,048 response bytes, and 0.04 s server processing. The 0.005 s one-way propagation delay is fixed across query-cost conditions. Query transmission uses the same evolving trace and reliable-link mechanism as task transfer.

## 8. Agent decision logic

The Gaussian belief tracks SNR in dB. Let \(\mu\) be the scenario mean, \(\rho\) the per-slot correlation, \(\sigma^2\) stationary channel variance, and \(n\) the number of crossed slot boundaries. Prediction is

\[
m_{k+n}=\mu+\rho^n(m_k-\mu), \qquad
v_{k+n}=\rho^{2n}v_k+\sigma^2(1-\rho^{2n}).
\]

For a measurement \(y\) with variance \(R=\sigma_{obs}^2\), the scalar Gaussian update is

\[
K=\frac{v}{v+R}, \qquad m'=m+K(y-m), \qquad v'=(1-K)v.
\]

At decision time, the policy compares expected weighted cost with no query, \(J_{noquery}\), against expected weighted cost after a query, \(J_{query}\). The query observation is integrated over its Gaussian predictive distribution using 21-point Gauss-Hermite quadrature. Each hypothetical observation is Bayesian-updated and predicted to response receipt; the best local/edge execution is then evaluated. The query duration, signaling bytes, energy, deadline consumption, and post-query execution are included in that planning calculation. A frozen-SNR rate approximation is used for planning transfer times. It is only a prediction; the actual query and task execution use the time-varying trace.

The decision threshold is

\[
\text{query if }J_{query}+\delta<J_{noquery},
\]

where the Stage 7 decision margin is \(\delta=0\). After deciding whether to query, the policy selects the action with lower expected cost under the available belief. It returns expected costs, initial observation and age, belief estimate and uncertainty, query decision/reason, action, predicted completion time, and predicted deadline feasibility. These predictions are logged separately from actual results.

The configured objective for a task is

\[
J=\lambda_D I_{miss}+\lambda_L T
+\lambda_E\frac{E_{device}}{E_0}
+\lambda_C\frac{B_{comm}}{B_0},
\]

where \(I_{miss}=1\) for a deadline miss or dropped task, \(T\) is elapsed episode time (hard-timeout time for a dropped task), \(E_{device}\) is simulated device energy in joules, and \(B_{comm}\) is successfully delivered communication in bytes, including query signaling. Stage 7 values are \(\lambda_D=10\), \(\lambda_L=1\), \(\lambda_E=0.1\), \(\lambda_C=0.1\), \(E_0=1\) J, and \(B_0=1024\) bytes. These are configured weights and normalizers; the objective is a model score, not a physical unit or universal utility.

## 9. Baseline policies

- **Always Local:** always chooses local execution.
- **Always Edge:** always offloads to the edge.
- **Estimated Completion Time (ETC):** estimates current SNR from the latest observation and its age, estimates local and edge completion times, and chooses the lower predicted time. It does not query.
- **Cost-aware No-Query:** uses the Stage 6 expected objective for action choice but is given no query capability.
- **Information-Aware Agent:** evaluates the same cost-aware action objective and can use the restricted one-query interface.

ETC's edge time estimate uses one estimated SNR for both transmissions, plus edge processing and propagation. Actual execution instead uses the changing trace. None of the policies is claimed to be optimal.

## 10. Experimental design

The Stage 7 controlled experiment is a complete \(2^5\) factorial design:

| Factor | Level 1 | Level 2 |
|---|---|---|
| Average channel SNR | Poor: 5 dB | Good: 15 dB |
| Observation noise standard deviation | Accurate: 1 dB | Noisy: 6 dB |
| Observation age | Fresh: 0 s | Outdated: 0.5 s |
| Query cost | Low: 256/512 bytes, 0.01 s server | High: 1,024/2,048 bytes, 0.04 s server |
| Deadline multiplier | Strict: 0.75 | Relaxed: 2.0 |

The base evaluation config has seeds 1–5 and 100 tasks per seed; Stage 7 overrides the seeds to 1–30 while keeping 100 tasks per seed. Its objective weights and normalizers remain \(\lambda_D=10\), \(\lambda_L=1\), \(\lambda_E=0.1\), \(\lambda_C=0.1\), \(E_0=1\) J, and \(B_0=1024\) bytes. The complete run used seeds 1–30 and 100 task draws per seed. It generated 6,000 task/channel scenario families (30 seeds × 100 tasks × two channel means), expanded these to 96,000 scenario-condition cells (16 observation/query/deadline combinations per family), and ran five policies on every cell, for 480,000 policy executions. Task and channel realizations, initial observations, and derived random seeds are paired across policies. Seed-level condition-policy summaries are the statistical unit.

Stage 5 was a smaller preliminary comparison: 10 seeds × 20 tasks × two channel means (−5 dB, 15 dB) × two deadlines = 800 shared tasks per policy, 2,400 policy runs total. Its poor-channel level (−5 dB) is different from Stage 7 (5 dB); these results must not be conflated.

## 11. Mathematical verification

Pure formulas for byte-to-bit conversion, noise power, SNR conversion, rate, local/edge compute time, energy, cycles, and deadline construction have deterministic tests. Simulator tests cover slot integration, partial transfers, byte conservation, propagation, timeout and deadline cases, energy, and channel statistics. `verify_episode` independently reconstructs event ordering, transfer capacity, delivered bytes, compute times, propagation, completion, energy, deadline status, and drops from the task, configuration, trace, and execution records. Stage 7 aborts if an episode does not pass verification. Stage 8 streamed through all 480,000 raw records and reconciled plotted metrics to the per-seed summaries before creating output.

In the reliable-link model, retries and ACK losses are explicitly zero. No packet error rate, retransmission, or congestion behavior is simulated. Channel behavior tests verify reproducibility and statistical mean, variance, and temporal correlation within stochastic tolerances.

## 12. Experimental results

Stage 7 values below are equally averaged over the 32 factorial conditions, first within each seed and then across 30 seed-level means. Latency, deadline-success, energy, communication, and objective confidence intervals are two-sided Student-t 95% intervals across seeds. No p-values or statistical-significance claims are reported.

| Policy | Completion rate | Deadline success (95% CI) | Mean latency, s (95% CI) | Device energy, J/task | Communication, Mbit/task | Objective (95% CI) | Query frequency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always Local | 100.000% | 50.000% (50.000–50.000) | 1.414 (1.379–1.450) | 1.414 | 0.000 | 6.556 (6.517–6.595) | 0% |
| Always Edge | 99.783% | 16.883% (16.387–17.380) | 3.633 (3.561–3.705) | 0.707 | 9.122 | 123.366 (121.145–125.586) | 0% |
| ETC | 99.996% | 49.902% (49.864–49.940) | 1.435 (1.399–1.472) | 1.366 | 0.305 | 10.310 (9.888–10.731) | 0% |
| Cost-aware No-Query | 100.000% | 50.000% (50.000–50.000) | 1.414 (1.379–1.450) | 1.414 | 0.000 | 6.556 (6.517–6.595) | 0% |
| Information-Aware Agent | 100.000% | 50.000% (50.000–50.000) | 1.414 (1.379–1.450) | 1.414 | 0.000 | 6.556 (6.517–6.595) | 0% |

**Interpretation:** Under these configured conditions and objective weights, Always Edge had lower device energy per task but much higher communication and latency, and fewer tasks met their deadlines. ETC was close to local execution but chose edge on some tasks. The information-aware agent selected no query in any Stage 7 task and had the same aggregate metrics as Always Local and Cost-aware No-Query. This run therefore does **not** demonstrate a query benefit or an aggregate advantage for the information-aware agent. The strict deadline is less than local execution time by construction, while the relaxed deadline is twice local execution time; this accounts for the 50% local deadline-success rate when both deadline levels are aggregated equally.

The Stage 5 preliminary aggregate result was: Always Local 50.0% deadline success / 1.411 s mean latency / 1.411 J energy / 0 bits; ETC 50.0% / 1.429 s / 1.342 J / 0.399 Mbit; Always Edge 15.6% / 5.703 s / 1.128 J / 7.449 Mbit. This is a separate 800-scenario run using −5 dB as the poor channel level; it is not the Stage 7 result.

## 13. Figures and interpretation

All figures are simulated measurements, not agent predictions. Bars/tiles show values calculated from the saved per-seed or per-condition summaries; error bars and tile intervals are seed-level 95% confidence intervals. Figure 6's objective is a configured weighted score; lower is better. Each figure's numerical data is saved in a same-named CSV under `results/stage7/visualization_summaries/`.

1. [Figure 1 — Stage 7 baseline-policy comparison (PNG)](../results/stage7/figures/figure1_baseline_comparison.png) · [PDF](../results/stage7/figures/figure1_baseline_comparison.pdf). It shows Always Local, Always Edge, and ETC by channel and deadline; metrics are marginal over observation and query-cost factors.
2. [Figure 2 — All-policy deadline success and latency (PNG)](../results/stage7/figures/figure2_all_policy_deadline_latency.png) · [PDF](../results/stage7/figures/figure2_all_policy_deadline_latency.pdf). Always Edge is much slower and has lower deadline success in the controlled run.
3. [Figure 3 — Energy and communication (PNG)](../results/stage7/figures/figure3_energy_communication.png) · [PDF](../results/stage7/figures/figure3_energy_communication.pdf). Always Edge uses less modeled device energy than local execution, but transfers substantially more data.
4. [Figure 4 — Query frequency by observation condition (PNG)](../results/stage7/figures/figure4_query_frequency_observations.png) · [PDF](../results/stage7/figures/figure4_query_frequency_observations.pdf). All bars are zero because the agent did not query in the Stage 7 run.
5. [Figure 5 — Agent deadline success by factor (PNG)](../results/stage7/figures/figure5_agent_factor_performance.png) · [PDF](../results/stage7/figures/figure5_agent_factor_performance.pdf). It marginalizes over the other four factors; success is zero at the strict deadline and 100% at the relaxed deadline for this agent's all-local behavior.
6. [Figure 6 — Agent objective over all 32 conditions (PNG)](../results/stage7/figures/figure6_agent_objective_factorial.png) · [PDF](../results/stage7/figures/figure6_agent_objective_factorial.pdf). Its variation is primarily across the deadline factor under the observed all-local behavior.

The first plot is generated from the Stage 7 raw/per-seed dataset, marginalizing its observation and query-cost factors. Stage 5's separate preliminary outputs are under `results/figures/` and `results/summaries/`.

## 14. Failure cases and observed examples

The following paired Stage 7 scenario is an actual recorded case:

| Scenario | Policy/action | Completion | Deadline | Device energy | Delivered communication |
|---|---|---:|---:|---:|---:|
| `seed-0007__task-0081__channel-poor__ch-poor__obs-noisy__age-fresh__query-low__deadline-relaxed` | Always Local / local | 0.479045 s, completed on time | 0.958089 s | 0.479045 J | 0 bits |
| Same scenario | Always Edge / edge | 1.456252 s, completed late | 0.958089 s | 0.281586 J | 4,239,664 bits |

This was a 519,958-byte task requiring 479,044,574.904 CPU cycles in a poor 5 dB mean channel with a fresh, noisy (6 dB standard deviation) observation and a relaxed deadline. ETC, Cost-aware No-Query, and the Information-Aware Agent also selected local execution for this scenario. This is one observed example where local execution met the deadline and edge offloading did not. It is not a universal result for all channel/task conditions.

One actual no-query decision was recorded for the matching strict-deadline scenario `seed-0007__task-0081__channel-poor__ch-poor__obs-noisy__age-fresh__query-low__deadline-strict`: the agent estimated \(J_{noquery}=10.526949\) and \(J_{query}=10.626005\), so it declined the query and selected local execution. The local task then completed late (0.479045 s against a 0.359283 s deadline). This is evidence that the query was rejected under the configured expected-cost calculation; it does not show that another policy could not do better.

Stage 7 recorded zero information queries across all 96,000 Information-Aware Agent runs. Thus the experiment observed cases where querying was not selected, but it did not observe query arrival that was too late, a query-induced deadline miss, a query benefit over a paired no-query execution, or a decision failure caused by a stale/noisy observation after querying. The experiment did include noisy and outdated initial observations, but because no query was made, it cannot establish how a fresh query response would have changed the decisions. No examples for those unobserved cases are invented here.

In the separate Stage 6 one-seed demonstration previously recorded for project progress, the policy queried with estimated costs \(J_{noquery}=379.33\) and \(J_{query}=335.05\), then selected edge; query latency was 0.000672 s, actual completion was 8.271 s and met the deadline, while the frozen-channel predicted completion was 16.987 s. The event passed the verifier. This is an illustrative single run, not a paired causal comparison, not part of the 480,000-run Stage 7 evaluation, and not evidence that querying generally improves outcomes.

## 15. Limitations

- This is a simulation, not a physical wireless test or hardware energy measurement.
- The link is reliable; packet errors, ACK loss, retries, and retransmission are not implemented.
- The simulator models one user, one task per episode, and no task queue or contention.
- SNR means are set directly. Configured path loss and noise spectral density do not currently produce those SNRs.
- Propagation delay is fixed; mobility, fading beyond the Gaussian AR(1) SNR process, interference, and scheduling are omitted.
- Edge compute energy and device receive power are not included.
- Planning freezes SNR to estimate duration; actual execution uses the time-varying trace. The gap is visible in the prior Stage 6 example, where actual and predicted completion times differed materially.
- The information-aware agent did not query in the controlled run. Its query pathway was demonstrated in a single earlier run, but its effectiveness was not established by the Stage 7 factorial evaluation.
- Only 30 seeds were used. Confidence intervals quantify seed-level variation under this simulator and configuration; they do not imply real-world validity or statistical significance.
- The objective's weights and normalizers are study choices and can change policy behavior.

## 16. Reproducibility

The full Stage 7 configuration is `configs/stage7_experiment.toml`; the exact run configuration and seed list are also saved in `results/stage7/experiment_configuration.json`. Seeds are 1–30. Derived seeds are generated with NumPy `SeedSequence([seed, task_index, channel_index, purpose])`. Stage 8's `results/stage7/visualization_reproducibility.json` records Python 3.13.14, NumPy 2.4.6, Matplotlib 3.11.2, pytest 9.1.1, experiment date 2026-11-11, raw input hash, configuration, plotted files, and the number of audited records. The manifest records no Git commit hash because none was available in the workspace.

Re-run the full factorial study, then regenerate its figures:

```powershell
python scripts/run_stage7_experiment.py --config configs/stage7_experiment.toml
python scripts/generate_stage8_plots.py --results-dir results/stage7
```

The first command rewrites files under `results/stage7/`. The second verifies raw/per-seed consistency and writes figure PNG/PDF files, six figure-summary CSV files, and the reproducibility manifest. The raw CSV is large; plotting audits it as a stream rather than loading it all into memory.

## 17. Future improvements

1. Investigate why the current cost-aware agent never queried across the factorial run. Add controlled diagnostics and paired ablations before claiming value from information acquisition.
2. Evaluate query benefit with paired queried/no-query counterfactuals, including query completion, remaining deadline budget, query response noise, and late/partial query outcomes.
3. Derive SNR from path loss, transmit power, and noise in a separately verified channel model, while preserving paired scenarios.
4. Add packet errors, ACK/retry behavior, multiple users, contention, and queues only after specifying and independently verifying their models.
5. Calibrate simulated device/edge energy using measured hardware or published measurements, and label those values separately from the current simulated energy.
6. Run sensitivity analyses on objective weights, task distributions, channel correlation, and uncertainty; increase seeds and report paired uncertainty without unsupported significance claims.
7. After the query decision is empirically useful and the assumptions are validated, prepare a paper with the simulator, assumptions, baselines, controlled results, and limitations clearly documented.
