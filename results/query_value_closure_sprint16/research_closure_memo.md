# Research closure memo | Sprint 16

**Decision. Close the current querying approach.** The competitive workloads provide evidence for choosing between Local and Edge using the initial observation. On the held-out pilot, requesting another observation raised mean cost and left deadline success at 55% for both slot-aware policies. A larger confirmatory campaign for this implementation is unwarranted.

## The 62 recorded decisions

All 62 queries returned an observation. Predicted advantage is expected No-Query cost minus expected Query cost at the decision time. Realized advantage uses the two recorded policy objectives in the same order. Positive advantage favors querying. Component changes below use Query minus No-Query, so positive components are costs. Each entry is a mean within the indicated group, in objective units.

|No-Query → Query action|Cases|Predicted advantage|Realized advantage|Deadline gains / losses|Δ penalty|Δ latency|Δ energy|Δ query signaling|Δ task communication|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Local → Local|29|+0.413|−0.180|0 / 0|0|+0.058|+0.001|+0.122|0|
|Local → Edge|14|+0.525|−1.957|5 / 0|−3.571|−1.790|−0.245|+0.188|+7.377|
|Edge → Local|9|+0.836|+1.551|0 / 2|+2.222|+3.116|+0.387|+0.100|−7.377|
|Edge → Edge|10|+0.663|−3.268|0 / 3|+3.000|+0.057|+0.001|+0.210|0|
|All queried|62|+0.540|−0.828|5 / 5|0|+0.084|+0.001|+0.148|+0.595|

**Accounting finding C.** Correct cost accounting accompanied insufficient realized action benefit. Both recorded objectives, the component differences, and a second decomposition using the recorded immediate fixed actions closed within 3.56 × 10⁻¹⁵ (tolerance 10⁻⁹). Predictions exceeded realized advantages by 1.368 units on average in this policy-selected subset. This is descriptive optimism in these outcomes. It cannot establish bias in the mathematical expectation. The policy selected the subset on positive estimated advantage.

## Where the loss arose

**Unchanged actions.** All 39 lost, totaling **37.9032** objective units. Signaling accounted for **5.6250 (14.8%)**, transaction latency for **2.1478**, and weighted query energy for **0.0253**. Direct query cost therefore totaled **7.7981**. The remaining **30.1051** comprised **0.1051** net difference in subsequent execution latency and weighted energy, plus **30** in deadline penalties. Task bytes were identical. Local execution duration was fixed. For Edge, starting later changed which part of the common time-varying channel the transfer used.

|Unchanged Edge miss, all high-cost queries|Original deadline slack (ms)|Query time (ms)|Increase in post-receipt execution duration (ms)|
|---|---:|---:|---:|
|301, A, 15 dB, accurate/fresh|49.84|59.40|44.92|
|302, A, 5 dB, accurate/fresh|19.47|60.52|99.02|
|302, A, 5 dB, accurate/outdated|32.38|55.51|12.15|

Slack is 0.75 s minus the observed immediate Edge latency. In all three, transaction time exceeded that slack and the later execution took longer. In the second case the post-receipt execution duration itself exceeded 0.75 s. These are identities from recorded timings. They do not allocate the binary penalty uniquely to query delay or to particular channel conditions. The inputs contain no per-slot transfer breakdown for this attribution.

The planner minimizes over Local and Edge for each hypothetical returned observation before averaging. When the initial choice was Local, retaining Local throughout cannot produce a saving on these tasks: Local already misses the deadline, its compute work is fixed, and a query adds time and resources. The 29 Local → Local queries therefore did not realize the anticipated opportunity to choose Edge. For the 10 Edge → Edge cases the saved expectations omit the branch actions and the expected cost of committing to Edge after every possible response. Their expected gain from possible switches cannot be quantified separately from timing and finite-sample prediction effects.

**Changed actions.** Of 14 Local → Edge switches, the five that gained a deadline all lowered objective. The other nine paid for task transfer with no deadline gain and all lost. Of nine Edge → Local switches, seven saved communication with no deadline regression and all won. The other two lost an on-time Edge result and both had higher cost. Across the 23 switches the mean realized cost rose **0.5843**. Comparing the two already-recorded immediate fixed actions, the switch alone favored the new action by **0.4725** on average. Query resources and execution at a later start used up that advantage. The CSV gives this identity per episode using only observed outcomes.

## Evidence across the research program

- **Sprints 1–8.** The original workload strongly favored Local under the original objective. Synthetic compute-intensive profiles exposed cases where Edge was useful. Matched execution and prediction diagnostics then found the frozen-SNR approximation underestimated Edge deadline success in the historical queried subset.
- **Sprints 9–12.** Across 2,132 previously queried episodes, the slot-aware predictor reduced the deadline Brier score from 0.1654 to 0.1334 and Edge objective mean absolute error from 3.2513 to 2.4005. Sprint 11 preserved sampled paths and checked objective components and partial transfers against the reference. Sprint 12 found a −0.566 mean cost difference against Frozen-SNR Query, with a five-seed interval of [−0.960, −0.172]. That comparison changed the predictor while both agents could query.
- **Sprints 13–15.** Isolating query capability gave a −0.178 mean cost difference on the earlier workload, with interval [−0.463, +0.107]. Sprint 14 selected two profiles using only fixed-action competition. On fresh seeds, Local had lower realized cost in 60/80, 29/80 and 1/80 cells at 0, 5 and 15 dB. Sprint 15 thus reproduced competition. Slot-Aware No-Query had the lowest mean cost of five policies (10.8664). Adding queries increased cost by 0.2139, with five-seed interval [−0.3409, +0.7688]. Of 240 paired outcomes, 12 improved, 50 worsened and 178 tied. No queried subset was randomly assigned.

The simulator verifies modeled time, energy and delivered bytes. Predictive accuracy and policy rankings are empirical results conditional on these synthetic tasks, their deadline penalty and the specified channel mixture. The selected tasks exceed the original generator's compute-intensity range and both always miss the deadline locally. The five seeds are the independent units for the primary interval. The 128-path estimator introduces finite-sample variation at changed information states. Query-capable decision time averaged 11.08 s on the concurrent host run, with every decision exceeding the 0.75 s task deadline before execution. The simulator excludes this host time from its objective. Broader query value, real-world performance and operational feasibility remain unestablished.

**Single research direction.** Develop the paper around slot-aware Edge prediction from an already available observation. Use the recorded prediction errors and matched No-Query outcomes as its empirical basis. Report the query ablation as a boundary on that contribution.

**CLOSE CURRENT QUERYING APPROACH — No sufficient justification for continuing this implementation.**

