# Sprint 15 held-out query-value pilot

Sprint 14 selected profiles A and B using Local and Edge outcomes on discovery seeds 201–205. Both have 65,536 input bytes, a 10,000-byte result and a 0.75 s deadline. A needs 4 billion cycles and B needs 2 billion. These synthetic intensities exceed the original task generator's range. Seeds 301–305 cover 48 held-out cells each. All agents share task, channel and initial observation within a cell. Channel innovations also match across means for the same seed, profile, query cost and observation condition.

All 1200 episodes passed independent verification. Both slot-aware variants matched their initial expected execution cost in all 240 cells. All 178 unqueried pairs agreed on action and realized objective. The simulator owns the true trace. The slot-aware policies use the same 128 prediction paths per identical state and hash the scenario, posterior and start time to seed predictions at different states.

## Primary comparison

Query minus No-Query averaged +0.213922 objective units (lower favors Query). The paired 95% Student-t interval is [-0.340933, +0.768776], using five seed means, 48 cells per seed, df=4. Seed means in seed order are +0.59353, +0.78070, +0.04318, -0.13238, -0.21542. Query won 12, lost 50 and tied 178 (absolute tolerance 1e-12).
Query initiated 62/240 transactions and changed 23 actions. Deadline gains/losses were 5/5. Mean differences were +0.021804 s latency, +0.003146 J modeled energy and +1964.07 delivered bytes. The deadline, latency, energy and communication contributions to the mean objective difference were -0.00000, +0.02180, +0.00031 and +0.19180.

| Policy | Objective | Deadline success | Local / Edge | Queries | Latency (s) | Energy (J) | Bytes | Decision (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Always Local|13.30000|0.00%|240 / 0|0|3.00000|3.00000|0.0|0.000006|
|Always Edge|11.86161|62.50%|0 / 240|0|0.72435|0.10701|75536.0|0.000004|
|Frozen-SNR Query|11.14845|49.58%|104 / 136|94|1.72664|1.44474|43373.3|0.044847|
|Slot-Aware No-Query|10.86639|55.00%|86 / 154|0|1.51371|1.19385|48468.9|0.018013|
|Slot-Aware Query|11.08032|55.00%|81 / 159|62|1.53552|1.19700|50433.0|11.080488|

## Exploratory comparisons

All deltas are paired differences in realized cost. Local wins vs Edge compare the two fixed actions. Each channel has equal weight in the pooled result.

|Group|Cells|Local wins vs Edge|Query minus No-Query|Query minus Always Edge|No-Query minus Always Edge|Queries|Changed actions|Deadline gains / losses|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|overall/all|240|90|+0.21392|-0.78130|-0.99522|62|23|5 / 5|
|profile/A|120|57|+0.05556|-0.74496|-0.80052|38|13|3 / 5|
|profile_channel/A/0|40|33|-0.17778|-2.48316|-2.30539|12|3|2 / 0|
|profile_channel/A/5|40|23|+0.05172|-0.35961|-0.41133|20|8|0 / 3|
|profile_channel/A/15|40|1|+0.29274|+0.60790|+0.31516|6|2|1 / 2|
|profile/B|120|33|+0.37228|-0.81764|-1.18992|24|10|2 / 0|
|profile_channel/B/0|40|27|+0.76525|-2.25804|-3.02329|16|8|2 / 0|
|profile_channel/B/5|40|6|+0.34308|-0.20339|-0.54647|7|2|0 / 0|
|profile_channel/B/15|40|0|+0.00852|+0.00852|+0.00000|1|0|0 / 0|
|channel/0|80|60|+0.29374|-2.37060|-2.66434|28|11|4 / 0|
|channel/5|80|29|+0.19740|-0.28150|-0.47890|27|10|0 / 3|
|channel/15|80|1|+0.15063|+0.30821|+0.15758|7|2|1 / 2|

## Queried episodes

Descriptive results condition on the agent choosing to query. Each transition starts at the matched No-Query action. The initial random draws agree. After receipt, both the new information and finite Monte Carlo sampling at the updated state can affect the final action. The experiment estimates the combined policy effect.

|From → to|Cases|Wins / losses / ties|Mean Δ objective|Deadline gains / losses|Mean query s|Mean query J|Mean query bytes|
|---|---:|---:|---:|---:|---:|---:|---:|
|local → local|29|0 / 29 / 0|0.180087|0 / 0|0.0578429|0.00692717|1244.69|
|local → edge|14|5 / 9 / 0|1.95701|5 / 0|0.0526241|0.00653286|1920|
|edge → local|9|7 / 2 / 0|-1.55112|0 / 2|0.0436336|0.00505311|1024|
|edge → edge|10|0 / 10 / 0|3.26807|0 / 3|0.0470337|0.00520778|2150.4|

## Operational timing

The experiment timed policy.decide on the host, separate from the simulated objective. With up to 6 concurrent cells, Slot-Aware Query took 11.080 s on average, range 5.961 to 18.223 s. 240/240 decisions alone exceeded 0.75 s. These wall times include contention and represent this execution configuration.

## What the held-out results show

1. Environmental competition. The paired fixed-action outcomes give 60/80 Local wins at 0 dB, 29/80 Local wins at 5 dB, 1/80 Local wins at 15 dB. The profile-by-channel rows show how much competition occurs within each workload.
2. Query value. The observed mean realized cost was higher with querying. The five-seed interval includes zero.
3. Deadline tradeoff. Deadline penalties changed by -0.00000 per cell. Combined latency, energy and communication costs changed by +0.21392.
4. Channel dependence. The lowest mean Query minus No-Query cost occurred at 15 dB. The equal-weight average uses 80 cells per channel. A population with different channel frequencies would reweight these conditional differences.
5. Always Edge. Slot-Aware Query had a lower mean objective than Always Edge at 0, 5 dB. The comparison table gives corresponding results for Slot-Aware No-Query.
6. Decision time. On this host with parallel workload, 240 Slot-Aware Query decisions exceeded the task deadline before execution time would be added. The simulator excludes host decision time from deadline accounting.

The first simulation attempt stopped at a supplementary check that omitted query energy. The existing independent verifier had included query energy. The runner recovered 19 durable cell checkpoints and repeated unpersisted computations under the same design and seeds. The final CSV contains one verified record per prescribed cell and policy.

## Recommendation

REVISE. The two fixed actions competed on held-out scenarios, but enabling queries increased mean objective at each channel mean. At 5 dB the two workloads both had higher query-enabled mean costs. Diagnose the 62 recorded queries against the no-query action, using predicted savings, actual signaling and deadline crossings before proposing a policy change.

