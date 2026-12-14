# Sprint 6: Controlled post-query action counterfactual

## Design and validation

The fixed Sprint 5 sample contained 120 queried episodes. For each episode, two independent EpisodeEnvironment instances used the same task, regenerated seeded channel trace, observation RNG seed, query configuration, query transaction, and absolute receipt/action start time. One branch executed Local and the other Edge. Both branches include the same query transaction and are independently checked with the existing verify_episode mechanism.
Source commit: `51312105a350894a51c723aa2955798ba58910aa`. Historical selected-action reproduction passed for 120/120 episodes. Every branch verifier passed: local 120/120, edge 120/120. Timestamp, query accounting, posterior, and selected-branch outcome comparisons use absolute tolerance 1e-09 where numeric; integer and status fields require exact equality.
No policy is given the trace. The script constructs each trace for the simulator; policy replay state comes from the public observation and query result. All query and task event details are retained in the per-episode output.

## Overall same-state action comparison

Selected action was strictly lower-cost in 72/120 cases (60.0%). Realized cost ties: 0. Edge was lower-cost in 116 cases; Local in 4 cases. The selected action was higher-cost in 48/120 cases (40.0%). Mean penalty among those mistakes was 5.1128 objective units; mean regret across all cases was 2.0451.
Mean predicted local-minus-edge cost gap was 0.8898; mean realized gap was 4.9452. Positive gaps favor Edge. Predicted and realized preferred action agreed in 72/120 cases (60.0%).
The selected action's deadline-feasibility prediction was wrong in 2/120 cases. This count is distinct from action-ranking errors. Local met the deadline in 0/120; Edge met it in 116/120.

## Profile, channel, and transition breakdown

The complete breakdown is in `action_selection_summary.csv`. The fixed stratified sample is diagnostic and must not be interpreted as an unbiased population estimate.

### Edge-to-Local reversals

In 21 Edge-to-Local cases, Edge had lower realized cost in 19 cases. This is the direct same-query, same-start-time comparison requested; it avoids comparing an after-query local action against an unqueried edge execution.

### Local-to-Edge reversals

In 36 Local-to-Edge cases, Local had lower realized cost in 0 cases. The full counts, costs, and deadline outcomes by profile/channel are reported in the summary CSV.

## Query overhead versus action ranking

Query elapsed time averaged 0.054010 s. Both action branches include the same query time, energy, and delivered query bytes, so these costs cancel in the local-versus-edge branch difference. They remain in each branch's total realized objective. This experiment therefore isolates post-query action ranking; it does not estimate query benefit against a no-query branch.
Action-ranking errors occurred in 48 sampled episodes. A same-action shared query overhead cannot explain a local-versus-edge cost gap within a paired branch, though query overhead remains part of both total costs and may still explain the broader Information-Aware versus No-Query gap. The evidence indicates action ranking matters in this sample; it does not by itself establish whether ranking errors dominate the broader query-associated losses.

## Limitations

These are 120 fixed, stratified episodes, not a random sample. The queried task branches are real simulator executions, not forecasts; no new policy decision was made. Query histories were deterministically replayed from saved seeds and checked against the historical selected branch before the alternative-action results were interpreted. Results do not establish causal effects beyond this controlled same-state comparison and do not justify policy tuning.
