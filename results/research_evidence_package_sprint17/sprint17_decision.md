# Supervisor decision | Sprint 17

**REVISE the paper around Edge deadline prediction from the observation already available at task arrival.** The historical forecast comparison is credible in its own population. The paper's intended decision population has yet to receive an equivalent comparison.

| Claim | Evidence status | Permissible conclusion |
|---|---|---|
| Improved deadline prediction | **Supported on historical post-query states.** | Slot-aware forecasts had lower Brier loss while still underpredicting mean success. Generalization to all initial states is unresolved. [E5–E6](evidence_matrix.md) |
| Improved objective prediction | **Supported descriptively on the same states.** | Algebraically removing excess predicted idle energy preserved the historical MAE improvement. Corrected initial-state performance remains untested. [E6](evidence_matrix.md#historical-energy-rescoring) |
| Improved action selection | **Suggestive, unresolved as a predictor effect.** | Some matched pilots had lower realized cost. Fixed Edge won the earlier pilot on mean cost, and beat the held-out No-Query agent on deadline success. The held-out pilot lacks the matching Frozen No-Query control. [E8–E11](evidence_matrix.md) |
| Value of additional information | **Overall advantage unsupported. Track closed.** | Individual queries helped, but the controlled ablations did not establish a pooled gain. This conclusion is bounded to the tested policies and workloads. [E9, E11–E12](evidence_matrix.md) |
| Computational feasibility | **Offline use demonstrated. Deployment unresolved.** | The benchmarked initial-observation decision was far cheaper than the query-capable policy. The simulator excludes decision time and the host benchmarks do not establish an end-to-end device deadline. [E7, E11](evidence_matrix.md) |

**Single next milestone for approval.** A locked, no-query, held-out benchmark of Edge deadline probabilities at task arrival. Its deliverable is one paired scorecard covering every eligible state, with seed-level uncertainty, a frozen-SNR comparator, a discovery-only base-rate comparator and matched fixed-action outcomes. Report cost and decisions as secondary endpoints. The [prospectus](research_prospectus.md) sets the comparison rules and the [gap assessment](critical_gaps.md) identifies which claims need additional data.

Sprint 17 used saved records, source inspection and deterministic arithmetic. No simulation, policy change or follow-up benchmark was launched.
