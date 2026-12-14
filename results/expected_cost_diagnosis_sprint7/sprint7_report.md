# Sprint 7: Post-query expected-cost ranking diagnosis

## Source calculation inspected

`InformationAwarePolicy._action_cost` evaluates 21-point Gauss-Hermite nodes of the post-query Gaussian SNR belief. At each node, `_bounded_execution_accounting` returns horizon-bounded elapsed time, completion status, device energy, and delivered task bytes. Query energy and query bytes are added once to each action branch.
The weighted objective is the sum of: deadline penalty, elapsed latency from task arrival through action completion or horizon, device-energy contribution, and communication-byte contribution. Local duration is required cycles divided by user CPU frequency. Edge duration is frozen-SNR uplink plus uplink propagation, edge compute, frozen-SNR downlink, and downlink propagation, stage-clipped at the hard horizon. Edge communication counts successfully deliverable whole bytes; device energy charges uplink radio use and idle energy for remaining elapsed execution. The shared query costs cancel in Local-minus-Edge comparisons but remain in each total cost.
The miss penalty is an expected indicator over quadrature nodes: a node is penalized if it completes late or hard-drops. It is therefore an expected miss probability times the configured penalty, not a penalty based solely on the mean completion time. `p_meet_deadline` below is the quadrature weight of nodes completing by the deadline; late and hard-drop probabilities are kept separate. Belief variance is the posterior variance after the timestamped query observation is predicted to response receipt.
Point-mean completion timestamps are also reported separately. They use the posterior mean SNR in `_execution_duration` and are not the same as the quadrature expected latency or miss probability. The frozen-SNR planning calculation is an approximation to the simulator's slot-integrated channel.

## Reconstructed expected components

Each component is independently accumulated over the policy's quadrature nodes and summed. Totals agree with `_action_cost`, the Sprint 5 saved replay, and Sprint 6 predicted costs within 1e-9 objective units.
| Action | Mean deadline penalty | Mean latency | Mean energy | Mean communication | Mean total | Mean P(deadline met) | Mean P(late) | Mean P(drop) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Local | 10.0000 | 3.0207 | 0.2973 | 0.1725 | 13.4905 | 0.000 | 1.000 | 0.000 |
| Edge | 3.7303 | 1.3287 | 0.0219 | 7.5197 | 12.6007 | 0.627 | 0.360 | 0.013 |

## Comparison by action transition

Predicted and realized objective gaps use Local minus Edge, so positive values favor Edge. Realized branch costs include identical query costs.

| Transition | n | Predicted Local | Predicted Edge | Realized Local | Realized Edge | Predicted gap L−E | Realized gap L−E | Action ranking differs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| local_to_local | 27 | 13.457 | 16.434 | 13.457 | 8.210 | -2.977 | 5.247 | 27 |
| local_to_edge | 36 | 13.580 | 10.578 | 13.580 | 8.251 | 3.002 | 5.329 | 0 |
| edge_to_local | 21 | 13.370 | 16.459 | 13.370 | 9.195 | -3.089 | 4.175 | 19 |
| edge_to_edge | 36 | 13.496 | 9.497 | 13.496 | 8.712 | 3.999 | 4.784 | 2 |

## Why Local was selected

The planner preferred Local in 48 cases and Edge in 72. In the 27 Local-to-Local cases, mean predicted Local-minus-Edge gap was -2.977 (favoring Local), while the mean realized gap was 5.247 (favoring Edge). In the 21 Edge-to-Local cases, the corresponding gaps were -3.089 and 4.175; Edge had lower realized cost in 19 of those 21.
The component decomposition shows why Local can be selected even though the expected deadline penalty and latency favor Edge. In Local-to-Local cases, the Local-minus-Edge gaps from deadline penalty, latency, and energy sum to +4.342 objective units in Edge's favor, but Edge's communication contribution is 7.320 units higher, so the net expected gap favors Local by 2.977. In Edge-to-Local cases, the corresponding non-communication advantage for Edge is +4.198, while the communication gap is -7.287, leaving Local predicted cheaper by 3.089. Thus communication cost directly dominates the predicted ranking in these Local-selection groups. Edge transmission latency and energy do not cause the Local choices; both are predicted lower for Edge.
A separate prediction-to-realization discrepancy appears in deadline risk. Across all 120 episodes, Edge's mean predicted deadline-success probability is 0.627, versus a realized success rate of 0.967. In the two Local-selection groups, predicted Edge success was 0.311 (Local-to-Local) and 0.324 (Edge-to-Local), versus realized Edge success of 1.000 and 0.905. This conservative Edge risk is consistent with the posterior/frozen-SNR approximation as a predictive-model limitation, but the fixed transition-stratified sample cannot establish population calibration or causation. It is not a component-accounting defect.
| Transition | Predicted deadline penalty gap L−E | Latency gap L−E | Energy gap L−E | Communication gap L−E |
|---|---:|---:|---:|---:|
| local_to_local | 3.111 | 0.970 | 0.261 | -7.320 |
| local_to_edge | 7.900 | 2.189 | 0.288 | -7.375 |
| edge_to_local | 3.240 | 0.710 | 0.248 | -7.287 |
| edge_to_edge | 8.775 | 2.310 | 0.290 | -7.376 |

Positive component gaps favor Edge; negative favor Local. Query time, energy, and bytes are common to the paired predictions. Edge's task communication is not common and is included in its communication term.
Post-query belief variance averaged 24.62 dB². Replacing full Gaussian quadrature with a single posterior-mean SNR diagnostic changed the preferred action in 7/120 cases, including 7/48 cases where the policy selected Local. This indicates uncertainty integration affects some rankings but does not explain away most Local selections.

## Deadline probability calibration, descriptively

Across the 120 paired counterfactual scenarios, Local mean predicted deadline-success probability was 0.000 versus observed success rate 0.000 (Brier 0.000). Edge was 0.627 versus observed 0.967 (Brier 0.232). These are paired, fixed-stratum descriptive calibrations with one realization per action/scenario, not inferential calibration estimates.
| Edge predicted success-probability bin | n | Mean predicted | Observed Edge success |
|---|---:|---:|---:|
| [0.00, 0.25) | 18 | 0.131 | 1.000 |
| [0.25, 0.50) | 23 | 0.365 | 0.913 |
| [0.50, 0.75) | 30 | 0.635 | 0.967 |
| [0.75, 1.00] | 49 | 0.927 | 0.980 |

Point-mean feasibility is distinct from the integrated probability. For Edge, the point-mean flag predicted infeasible in 41 cases: 39 nevertheless met the deadline and 2 missed. It predicted feasible in 79: 77 met and 2 missed. The selected-action point-mean flag was wrong in two cases because most Edge flags in Local-selected scenarios describe an unselected counterfactual action.

## Accounting versus prediction limitation

No component-sum defect was identified: every reconstructed action total agrees with `_action_cost` and prior saved values to floating-point precision. A single outcome should not be called an expected-value prediction error. In this fixed sample, Edge's expected deadline penalty averaged 3.730 units versus a realized penalty average of 0.333; its predicted latency contribution averaged 1.329 versus realized latency of 0.654. Local's predicted and realized mean cost components match because its post-query execution time and energy are deterministic. This supports a predictive-model limitation as a plausible explanation, while the transition-stratified sample and one realization per action limit claims about population calibration.
The mean-SNR plug-in diagnostic is recorded per episode in the CSV. It contrasts quadrature integration with evaluation at the posterior mean; it is not a policy change or experiment condition.

## Next engineering action

The most justified next action is a narrow prediction-model validation using the existing fixed sample: compare the planner's posterior-predictive edge completion distribution with slot-integrated replay outcomes, stratified by transition and channel, before proposing any correction. Do not tune weights or change the policy based only on this fixed stratified sample.
