# Sprint 2: Practical Workload-Feasibility Pilot

## Design and execution

This exploratory pilot reused the existing environment, Always Local and Always Edge policies, and independent episode verifier. It did not alter production source or Stage 7 outputs. Task profiles were fixed synthetic combinations of input payload and required cycles, with output size 10,000 bytes. Absolute deadlines were 1 s and 3 s; poor/good mean SNR conditions were 5/15 dB. The existing 10 s hard horizon, channel model, objective, speeds, power model, and transmission behavior were retained.

Scenario-condition records: 7,200 expected and 7,200 produced. Paired policy executions: 14,400. Independent verifier: 14,400 passes, 0 failures.
Seeds: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10; tasks per seed/profile: 20. Runtime: 6.32 s. Source commit: `51312105a350894a51c723aa2955798ba58910aa`.

## Results by workload, channel, and deadline

Completion and deadline success are proportions. Latency is seconds/task, energy is modeled device joules/task, communication is delivered bytes/task, and objective uses the unchanged Stage 7 coefficients. Preference counts compare paired realized local and edge outcomes. Channel-switch counts compare matched poor/good channel realizations for the same workload, seed, task, and deadline; those counts are repeated on both channel rows.

| Input bytes | Cycles | Channel | Deadline (s) | Local complete / deadline | Edge complete / deadline | Mean latency L / E (s) | Energy L / E (J) | Comm L / E (B) | Objective L / E | Favor L / E / ties | Poor-good switches / 200 |
|---:|---:|:---|---:|:---|:---|:---|:---|:---|:---|:---|:---|
| 16,384 | 0.5 billion cycles | good | 1 | 1.000 / 1.000 | 1.000 / 1.000 | 0.500 / 0.123 | 0.500 / 0.016 | 0 / 26384 | 0.550 / 2.701 | 200 / 0 / 0 | 0 (0.0%) |
| 16,384 | 0.5 billion cycles | good | 3 | 1.000 / 1.000 | 1.000 / 1.000 | 0.500 / 0.123 | 0.500 / 0.016 | 0 / 26384 | 0.550 / 2.701 | 200 / 0 / 0 | 0 (0.0%) |
| 16,384 | 0.5 billion cycles | poor | 1 | 1.000 / 1.000 | 1.000 / 1.000 | 0.500 / 0.217 | 0.500 / 0.031 | 0 / 26384 | 0.550 / 2.797 | 200 / 0 / 0 | 0 (0.0%) |
| 16,384 | 0.5 billion cycles | poor | 3 | 1.000 / 1.000 | 1.000 / 1.000 | 0.500 / 0.217 | 0.500 / 0.031 | 0 / 26384 | 0.550 / 2.797 | 200 / 0 / 0 | 0 (0.0%) |
| 16,384 | 2 billion cycles | good | 1 | 1.000 / 0.000 | 1.000 / 1.000 | 2.000 / 0.272 | 2.000 / 0.031 | 0 / 26384 | 12.200 / 2.851 | 0 / 200 / 0 | 0 (0.0%) |
| 16,384 | 2 billion cycles | good | 3 | 1.000 / 1.000 | 1.000 / 1.000 | 2.000 / 0.272 | 2.000 / 0.031 | 0 / 26384 | 2.200 / 2.851 | 200 / 0 / 0 | 0 (0.0%) |
| 16,384 | 2 billion cycles | poor | 1 | 1.000 / 0.000 | 1.000 / 1.000 | 2.000 / 0.369 | 2.000 / 0.046 | 0 / 26384 | 12.200 / 2.950 | 0 / 200 / 0 | 0 (0.0%) |
| 16,384 | 2 billion cycles | poor | 3 | 1.000 / 1.000 | 1.000 / 1.000 | 2.000 / 0.369 | 2.000 / 0.046 | 0 / 26384 | 2.200 / 2.950 | 200 / 0 / 0 | 0 (0.0%) |
| 16,384 | 4 billion cycles | good | 1 | 1.000 / 0.000 | 1.000 / 1.000 | 4.000 / 0.478 | 4.000 / 0.052 | 0 / 26384 | 14.400 / 3.059 | 0 / 200 / 0 | 0 (0.0%) |
| 16,384 | 4 billion cycles | good | 3 | 1.000 / 0.000 | 1.000 / 1.000 | 4.000 / 0.478 | 4.000 / 0.052 | 0 / 26384 | 14.400 / 3.059 | 0 / 200 / 0 | 0 (0.0%) |
| 16,384 | 4 billion cycles | poor | 1 | 1.000 / 0.000 | 1.000 / 1.000 | 4.000 / 0.578 | 4.000 / 0.068 | 0 / 26384 | 14.400 / 3.162 | 0 / 200 / 0 | 0 (0.0%) |
| 16,384 | 4 billion cycles | poor | 3 | 1.000 / 0.000 | 1.000 / 1.000 | 4.000 / 0.578 | 4.000 / 0.068 | 0 / 26384 | 14.400 / 3.162 | 0 / 200 / 0 | 0 (0.0%) |
| 65,536 | 0.5 billion cycles | good | 1 | 1.000 / 1.000 | 1.000 / 1.000 | 0.500 / 0.229 | 0.500 / 0.038 | 0 / 75536 | 0.550 / 7.609 | 200 / 0 / 0 | 0 (0.0%) |
| 65,536 | 0.5 billion cycles | good | 3 | 1.000 / 1.000 | 1.000 / 1.000 | 0.500 / 0.229 | 0.500 / 0.038 | 0 / 75536 | 0.550 / 7.609 | 200 / 0 / 0 | 0 (0.0%) |
| 65,536 | 0.5 billion cycles | poor | 1 | 1.000 / 1.000 | 1.000 / 1.000 | 0.500 / 0.439 | 0.500 / 0.076 | 0 / 75536 | 0.550 / 7.824 | 200 / 0 / 0 | 0 (0.0%) |
| 65,536 | 0.5 billion cycles | poor | 3 | 1.000 / 1.000 | 1.000 / 1.000 | 0.500 / 0.439 | 0.500 / 0.076 | 0 / 75536 | 0.550 / 7.824 | 200 / 0 / 0 | 0 (0.0%) |
| 65,536 | 2 billion cycles | good | 1 | 1.000 / 0.000 | 1.000 / 1.000 | 2.000 / 0.376 | 2.000 / 0.052 | 0 / 75536 | 12.200 / 7.758 | 0 / 200 / 0 | 2 (1.0%) |
| 65,536 | 2 billion cycles | good | 3 | 1.000 / 1.000 | 1.000 / 1.000 | 2.000 / 0.376 | 2.000 / 0.052 | 0 / 75536 | 2.200 / 7.758 | 200 / 0 / 0 | 0 (0.0%) |
| 65,536 | 2 billion cycles | poor | 1 | 1.000 / 0.000 | 1.000 / 0.990 | 2.000 / 0.596 | 2.000 / 0.092 | 0 / 75536 | 12.200 / 8.082 | 2 / 198 / 0 | 2 (1.0%) |
| 65,536 | 2 billion cycles | poor | 3 | 1.000 / 1.000 | 1.000 / 1.000 | 2.000 / 0.596 | 2.000 / 0.092 | 0 / 75536 | 2.200 / 7.982 | 200 / 0 / 0 | 0 (0.0%) |
| 65,536 | 4 billion cycles | good | 1 | 1.000 / 0.000 | 1.000 / 1.000 | 4.000 / 0.578 | 4.000 / 0.072 | 0 / 75536 | 14.400 / 7.962 | 0 / 200 / 0 | 22 (11.0%) |
| 65,536 | 4 billion cycles | good | 3 | 1.000 / 0.000 | 1.000 / 1.000 | 4.000 / 0.578 | 4.000 / 0.072 | 0 / 75536 | 14.400 / 7.962 | 0 / 200 / 0 | 0 (0.0%) |
| 65,536 | 4 billion cycles | poor | 1 | 1.000 / 0.000 | 1.000 / 0.890 | 4.000 / 0.792 | 4.000 / 0.111 | 0 / 75536 | 14.400 / 9.279 | 22 / 178 / 0 | 22 (11.0%) |
| 65,536 | 4 billion cycles | poor | 3 | 1.000 / 0.000 | 1.000 / 1.000 | 4.000 / 0.792 | 4.000 / 0.111 | 0 / 75536 | 14.400 / 8.179 | 0 / 200 / 0 | 0 (0.0%) |
| 262,144 | 0.5 billion cycles | good | 1 | 1.000 / 1.000 | 1.000 / 1.000 | 0.500 / 0.612 | 0.500 / 0.114 | 0 / 272144 | 0.550 / 27.200 | 200 / 0 / 0 | 0 (0.0%) |
| 262,144 | 0.5 billion cycles | good | 3 | 1.000 / 1.000 | 1.000 / 1.000 | 0.500 / 0.612 | 0.500 / 0.114 | 0 / 272144 | 0.550 / 27.200 | 200 / 0 / 0 | 0 (0.0%) |
| 262,144 | 0.5 billion cycles | poor | 1 | 1.000 / 1.000 | 1.000 / 0.230 | 0.500 / 1.259 | 0.500 / 0.241 | 0 / 272144 | 0.550 / 35.559 | 200 / 0 / 0 | 0 (0.0%) |
| 262,144 | 0.5 billion cycles | poor | 3 | 1.000 / 1.000 | 1.000 / 1.000 | 0.500 / 1.259 | 0.500 / 0.241 | 0 / 272144 | 0.550 / 27.859 | 200 / 0 / 0 | 0 (0.0%) |
| 262,144 | 2 billion cycles | good | 1 | 1.000 / 0.000 | 1.000 / 0.950 | 2.000 / 0.755 | 2.000 / 0.127 | 0 / 272144 | 12.200 / 27.845 | 200 / 0 / 0 | 0 (0.0%) |
| 262,144 | 2 billion cycles | good | 3 | 1.000 / 1.000 | 1.000 / 1.000 | 2.000 / 0.755 | 2.000 / 0.127 | 0 / 272144 | 2.200 / 27.345 | 200 / 0 / 0 | 0 (0.0%) |
| 262,144 | 2 billion cycles | poor | 1 | 1.000 / 0.000 | 1.000 / 0.080 | 2.000 / 1.369 | 2.000 / 0.247 | 0 / 272144 | 12.200 / 37.170 | 200 / 0 / 0 | 0 (0.0%) |
| 262,144 | 2 billion cycles | poor | 3 | 1.000 / 1.000 | 1.000 / 1.000 | 2.000 / 1.369 | 2.000 / 0.247 | 0 / 272144 | 2.200 / 27.970 | 200 / 0 / 0 | 0 (0.0%) |
| 262,144 | 4 billion cycles | good | 1 | 1.000 / 0.000 | 1.000 / 0.675 | 4.000 / 0.952 | 4.000 / 0.147 | 0 / 272144 | 14.400 / 30.793 | 200 / 0 / 0 | 0 (0.0%) |
| 262,144 | 4 billion cycles | good | 3 | 1.000 / 0.000 | 1.000 / 1.000 | 4.000 / 0.952 | 4.000 / 0.147 | 0 / 272144 | 14.400 / 27.543 | 200 / 0 / 0 | 0 (0.0%) |
| 262,144 | 4 billion cycles | poor | 1 | 1.000 / 0.000 | 1.000 / 0.020 | 4.000 / 1.549 | 4.000 / 0.262 | 0 / 272144 | 14.400 / 37.952 | 200 / 0 / 0 | 0 (0.0%) |
| 262,144 | 4 billion cycles | poor | 3 | 1.000 / 0.000 | 1.000 / 1.000 | 4.000 / 1.549 | 4.000 / 0.262 | 0 / 272144 | 14.400 / 28.152 | 200 / 0 / 0 | 0 (0.0%) |

## Findings and interpretation

Profiles with at least one strict local-to-edge or edge-to-local preference reversal across matched poor/good channels: 2 of 9. These are 64 KiB with 2 billion cycles and 64 KiB with 4 billion cycles; reversals occurred under the 1 s deadline. Profiles with at least one realized scenario favoring edge at the fixed objective: 4 of 9 (profile indices [1, 2, 4, 5]).

These paired realized outcomes assess whether the environment can produce differing outcomes. They are not forecasts available to a deployed agent: neither action's counterfactual result nor the future channel trace is known before execution. No Information-Aware Agent or query was included, and these results do not imply query value.

The workloads are synthetic fixed-size/fixed-cycle profiles. They are not calibrated applications, and no real-world performance claim is made. Local and edge energy are simulator-modeled device energy, not hardware measurements.

## Reproducibility artifacts

- Command: `python results/workload_feasibility_sprint2/run_pilot.py`
- Configuration: `pilot_config.toml`; base configuration remains `configs/default.toml`.
- Seed derivation, package versions, commit, configuration hashes, run counts, verifier totals, and raw output hash: `execution_metadata.json`.
- Raw paired records: `raw_paired_results.csv`.
- Metrics table: `workload_feasibility_summary.csv`.
- Completed at UTC: 2026-11-25T08:57:00.567732+00:00; exit status: 0.
