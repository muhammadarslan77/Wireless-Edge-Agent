# Sprint 14 workload competition

Require positive strict wins for both actions, maximum pooled win fraction <= 0.85 and Edge win-share range across channels >= 0.20. Rank by descending minority win fraction, descending range, then ascending input KiB, cycles and deadline. Retain at most two.

Each channel has 50 realizations per profile. The same channel innovations are shared across means and deadlines for each input size, cycle count, seed and repetition. Positive gaps (Local minus Edge) favor Edge. Fractions include ties in the denominator. The penalty flip count compares the observed preference with its value after subtracting only the deadline penalty from the recorded gap.

|KiB|Gcycles|Deadline (s)|Local wins at 0 / 5 / 15 dB (each /50)|Pooled L / E / ties|Mean gap|Deadline successes L / E (each /150)|Penalty flips|Switches 0:5 / 0:15 / 5:15|Screen|
|---:|---:|---:|---|---|---:|---|---:|---|---|
|16|1|0.75|2 / 0 / 0|2 / 148 / 0|8.1104|0 / 148|148|2 / 2 / 0||
|16|1|1.5|50 / 50 / 50|150 / 0 / 0|-1.7563|150 / 150|0|0 / 0 / 0||
|16|1|3.0|50 / 50 / 50|150 / 0 / 0|-1.7563|150 / 150|0|0 / 0 / 0||
|16|2|0.75|4 / 0 / 0|4 / 146 / 0|8.9823|0 / 146|146|4 / 4 / 0||
|16|2|1.5|0 / 0 / 0|0 / 150 / 0|9.2490|0 / 150|150|0 / 0 / 0||
|16|2|3.0|50 / 50 / 50|150 / 0 / 0|-0.7510|150 / 150|0|0 / 0 / 0||
|16|4|0.75|0 / 0 / 0|0 / 150 / 0|10.0342|0 / 132|0|0 / 0 / 0||
|16|4|1.5|0 / 0 / 0|0 / 150 / 0|11.2342|0 / 150|0|0 / 0 / 0||
|16|4|3.0|0 / 0 / 0|0 / 150 / 0|11.2342|0 / 150|0|0 / 0 / 0||
|32|1|0.75|7 / 1 / 0|8 / 142 / 0|6.0165|0 / 142|142|6 / 7 / 1||
|32|1|1.5|50 / 50 / 50|150 / 0 / 0|-3.4502|150 / 150|0|0 / 0 / 0||
|32|1|3.0|50 / 50 / 50|150 / 0 / 0|-3.4502|150 / 150|0|0 / 0 / 0||
|32|2|0.75|7 / 1 / 0|8 / 142 / 0|7.0642|0 / 142|142|6 / 7 / 1||
|32|2|1.5|0 / 0 / 0|0 / 150 / 0|7.5975|0 / 150|150|0 / 0 / 0||
|32|2|3.0|50 / 50 / 50|150 / 0 / 0|-2.4025|150 / 150|0|0 / 0 / 0||
|32|4|0.75|27 / 10 / 0|37 / 113 / 0|7.0939|0 / 113|113|17 / 27 / 10|eligible|
|32|4|1.5|0 / 0 / 0|0 / 150 / 0|9.5606|0 / 150|150|0 / 0 / 0||
|32|4|3.0|0 / 0 / 0|0 / 150 / 0|9.5606|0 / 150|150|0 / 0 / 0||
|64|1|0.75|24 / 3 / 0|27 / 123 / 0|1.4167|0 / 123|123|21 / 24 / 3|eligible|
|64|1|1.5|50 / 50 / 50|150 / 0 / 0|-6.7833|150 / 150|0|0 / 0 / 0||
|64|1|3.0|50 / 50 / 50|150 / 0 / 0|-6.7833|150 / 150|0|0 / 0 / 0||
|64|2|0.75|33 / 8 / 0|41 / 109 / 0|1.4618|0 / 109|109|25 / 33 / 8|selected|
|64|2|1.5|2 / 0 / 0|2 / 148 / 0|4.0618|0 / 148|148|2 / 2 / 0||
|64|2|3.0|50 / 50 / 50|150 / 0 / 0|-5.8049|150 / 150|0|0 / 0 / 0||
|64|4|0.75|42 / 26 / 3|71 / 79 / 0|1.4787|0 / 79|79|16 / 39 / 23|selected|
|64|4|1.5|3 / 0 / 0|3 / 147 / 0|6.0121|0 / 147|147|3 / 3 / 0||
|64|4|3.0|0 / 0 / 0|0 / 150 / 0|6.2121|0 / 150|150|0 / 0 / 0||

## Discovery results

Local won 1553 scenarios and Edge won 2497, with 0 ties. Both missed in 221. Hard drops totaled 0 for Local and 0 for Edge.

4 profiles met the screen. Selected (KiB, billion cycles, seconds): [(64, 4, 0.75), (64, 2, 0.75)].

Competition reflects realized simulated alternatives. A policy deciding before execution has access only to its public observations. Selection used these discovery seeds and the two fixed actions. Any subsequent policy comparison needs fresh held-out scenarios and disclosure of this screen.

The CSV contains all 81 conditions and 27 pooled rows, including physical units, objective gaps and quantiles, deadline rates, and the effect of the deadline penalty. The switch table contains all 81 profile/channel-pair transition matrices. Pair counts across channel contrasts overlap.

Run from the repository root with `python results/workload_competition_sprint14/run_workload_competition.py`.

## Interpretation of the selected profiles

Both selected workloads use a 64 KiB input and a 0.75 s deadline. For 4 billion cycles, Local won 84%, 52% and 6% at 0, 5 and 15 dB. For 2 billion cycles it won 66%, 16% and 0%. Moving from 0 to 15 dB switched 39/50 and 33/50 matched preferences respectively, all toward Edge. Across all 27 profiles, the 0-to-5, 0-to-15 and 5-to-15 dB comparisons produced 102, 148 and 46 switches out of 1,350 pairs each.

Local met 1,350/4,050 deadlines. Edge met 3,829/4,050. In the selected profiles Local always missed because its modeled computation alone takes 4 or 2 seconds. Edge won precisely when it met the deadline. When both missed, Local had the lower objective. Across 150 pairs per selected profile, the mean gap without deadline penalties was -3.788 for 4 billion cycles and -5.805 for 2 billion cycles. The mean penalty gaps of +5.267 and +7.267 reversed both pooled means.

These compute-intensive synthetic profiles require about 61,035 or 30,518 cycles per input byte, beyond the original generator range of 500 to 2,000. They screen for information about whether an offload can finish on time. Local is a lower-cost fallback on a predicted miss, and cannot serve as an on-time alternative here.

**GO.** Use fresh held-out paired realizations to compare query-enabled and no-query decisions on the two frozen profiles, with this selection procedure disclosed.
