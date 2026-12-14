# Research prospectus

**Working title:** *Predicting Edge Offload Deadline Success from an Initial Wireless Channel Observation*

**Problem.** A device must decide whether to offload before it knows the channel during upload and result delivery. A frozen-SNR forecast holds one sampled signal-to-noise ratio through a transfer. A slot-aware forecast integrates rates across correlated synthetic slots. The relevant prediction target is the probability that the entire Edge task finishes on time.

**Primary research question.** In the specified simulator, across all initial decisions on prespecified competitive workloads, does the existing slot-aware forecast from the available observation reduce Edge deadline-probability error relative to the frozen-SNR forecast?

### Candidate contributions

1. **A paired assessment of deadline and cost prediction.** Compare both forecasts at the same information state against the same executed Edge outcome. Historical post-query scores support the hypothesis, including after correcting energy accounting for objective MAE. Initial-observation accuracy is the open primary question. [E5–E6](evidence_matrix.md)
2. **A bounded assessment of decision relevance.** Determine whether more accurate forecasts change no-query offloading choices enough to lower realized objective compared with simple controls. Existing pilots establish that both actions can be useful and that the preferred policy depends on the workload and performance metric. They do not yet isolate a general advantage in action selection. [E8–E11](evidence_matrix.md)

**Strongest competing explanations.** The slot-aware model shares the simulator's temporal structure and rate integration. A largely successful Edge branch in the historical queried subset makes conservative forecasts look poor. Public channel mean and profile alone may account for much of the apparent advantage. A discrete miss penalty magnifies small differences in predicted probability near the action boundary. The implemented sampler also holds its forecast center at the posterior mean. Any benefit is attributable to the tested approximation as a whole until these explanations are distinguished. [E4–E6, E10–E11](evidence_matrix.md) · [Method limits](critical_gaps.md)

### Minimum validation for this scope

| Element | Specification for a supervisor-approved benchmark |
|---|---|
| Population and information | Fresh independent seeds, prespecified workloads and channel weights, every initial decision included. Use only the same public observation, timestamp, task and configuration for both methods. Save both forecasts before opening outcome labels. |
| Essential forecast baselines | The existing cost-aware frozen-SNR distribution integrated over the same belief, plus a discovery-only profile/channel success rate that ignores the current observation. The former tests slot evolution. The latter tests whether the observation improves on the base rate. |
| Essential decision controls | Compare cost-aware Frozen No-Query with Slot-Aware No-Query at the same start time and objective. Include Always Local and Always Edge. Immediate fixed-action outcomes label what would have happened under each action. The hindsight lower cost serves only as a regret reference. |
| Endpoints and uncertainty | Primary endpoint is the paired seed-mean difference in Edge deadline Brier score. Freeze a practical improvement threshold and seed-count precision target before inspecting outcomes. Report calibration with bin counts, corrected Edge objective MAE and host prediction time. For secondary decision relevance, report realized paired cost, deadline success and regret separately. Keep simulation-seed uncertainty separate from prediction-stream variation. |
| Decision rule | Advance a forecasting claim only if the prespecified paired result supports a practically useful improvement over frozen SNR and the simple base-rate comparison supports the observation's relevance. Retain an action-selection claim only if the matched no-query comparisons support it independently. Report an inconclusive or adverse result as such. |

**Unsupported claims.** Current evidence does not establish optimal offloading, superiority to prior literature, value from buying another observation, deadline gains from lower objective, exact Bayesian multi-slot forecasting, hardware energy savings or real-time performance on a target device. The earlier query ablation supplies a boundary on the paper's scope. [E6–E12](evidence_matrix.md)

**Paper-development decision: REVISE.** Develop the simulation methods and historical evidence sections. Treat the initial-observation result as a testable hypothesis pending the single held-out benchmark. No query arm is needed.
