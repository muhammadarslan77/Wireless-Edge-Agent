# Communication-Aware Decisions for Wireless Edge Systems

This repository contains a reproducible, single-user simulator for studying when a task should run on a mobile device or be offloaded to an edge server, and whether a fresh channel measurement is worth querying for. The current project includes a mathematical task model, a time-varying SNR trace, a reliable-link execution environment, an independent event-record verifier, three execution baselines, a Gaussian belief/one-query agent, a paired factorial experiment, and figure generation.

The wireless traces and energy values are simulated. This project has not been validated against a physical radio, measured hardware power, or a real-world wireless dataset. The information-aware agent is a research prototype, not an optimal policy.

## Research results

The [initial-observation benchmark](results/initial_observation_benchmark_sprint18/sprint18_report.md) compares Edge deadline forecasts across 1,200 simulated scenarios and four observation conditions. The [offloading comparison](results/decision_baseline_sprint19/sprint19_report.md) evaluates five decision rules on those same scenarios. A simple rule based on workload and mean channel quality achieved the lowest mean cost. Always Edge met the most deadlines.

The [evidence matrix](results/research_evidence_package_sprint17/evidence_matrix.md) connects earlier experiments to their supporting records. The repository includes the Sprint 14 discovery pairs and Sprint 18 forecasts and outcomes used in the final comparison. Some earlier analyses also require locally archived data, including the Stage 7 P1 campaign and the large Sprint 2 and 3 raw tables. Historical scripts may check for their original source commit. See each report for its run context.

## System architecture

```text
TOML configuration ──> task and scenario generation ──> hidden channel trace
                                      │                         │
                                      └─> public observation ──> policy decision
                                                                  │
                                            optional restricted query transaction
                                                                  │
                                                                  v
                                                     episode execution environment
                                                                  │
                              event log <── independent verifier <── episode result
                                                                  │
                                           paired experiment ──> CSV summaries/figures
```

The environment owns the true channel trace. A policy receives task information, a timestamped noisy observation and public model parameters. The information-aware policy can use a restricted query capability; it does not receive the trace or latent SNR. Actual transfers integrate rate over the pre-generated trace. The agent's planning approximation uses a frozen SNR and is kept separate from actual execution results.

## Requirements and installation

- Python 3.11 or newer
- NumPy
- Matplotlib
- pytest for development and tests

From the repository root in PowerShell:

```powershell
python -m pip install -e ".[dev]"
```

The runtime dependencies are listed in `pyproject.toml`; pandas is not required. The implementation and tests have been run in this workspace with Python 3.13.14, NumPy 2.4.6, Matplotlib 3.11.2, and pytest 9.1.1.

## Configuration

`configs/default.toml` contains the simulator's base values. `wireless.path_loss` and `noise_spectral_density_w_per_hz` are validated configuration fields, but the current channel trace is specified directly by its mean SNR in dB; it does not derive the SNR from path loss or noise power.

The experiment configurations are:

- `configs/baseline_experiment.toml`: Stage 5's 10-seed preliminary baseline comparison.
- `configs/stage7_experiment.toml`: recommended complete 30-seed, 100-task-per-seed factorial run.
- `configs/stage7_pilot.toml`: smaller 3-seed, 3-task-per-seed factorial pilot.

The Stage 7 design uses all 32 combinations of five two-level factors: mean SNR (poor 5 dB/good 15 dB), observation noise (accurate 1 dB/noisy 6 dB standard deviation), observation age (fresh 0 s/outdated 0.5 s), query cost (low/high), and deadline (strict/relaxed). These values are documented in `docs/technical_report.md` and in the experiment configuration saved with the results.

## Run one simulator episode

Install the package as above, then use the public Python API. This example generates a task and channel trace with explicit seeds, executes locally, and independently verifies the event log:

```python
import numpy as np

from wireless_edge import load_config
from wireless_edge.channel import generate_channel_trace
from wireless_edge.environment import EpisodeEnvironment
from wireless_edge.task_generation import generate_episode_task
from wireless_edge.verification import verify_episode

config = load_config("configs/default.toml")
mean_snr_db = 15.0
task = generate_episode_task(
    task_id=1,
    rng=np.random.default_rng(21),
    config=config,
    deadline_mode="relaxed",
)
trace = generate_channel_trace(
    seed=22,
    horizon_s=config.task.episode_timeout_s,
    prehistory_s=0.5,
    mean_snr_db=mean_snr_db,
    sigma_db=config.wireless.channel_std_dev_db,
    temporal_correlation=config.wireless.temporal_correlation,
    slot_duration_s=config.wireless.channel_slot_duration_s,
)
environment = EpisodeEnvironment(
    episode_id="example-episode",
    task=task,
    config=config,
    channel_trace=trace,
    observation_seed=23,
)
result = environment.execute("local")  # use "edge" to offload
verification = verify_episode(task=task, config=config, channel_trace=trace, result=result)
print(result.completion_status, verification.verified)
```

The episode environment accepts `local` or `edge`; it does not select a policy by itself. A task is one episode, without queueing.

## Baseline execution

Run the shared-scenario Stage 5 comparison:

```powershell
python scripts/run_baseline_experiment.py --config configs/baseline_experiment.toml
```

It evaluates Always Local, Always Edge, and Estimated Completion Time (ETC) on identical tasks, channel traces, and initial observations. The checked-in configuration has 10 seeds, 20 tasks per seed, two channel means, and two deadline settings: 800 shared scenarios and 2,400 policy runs. Outputs are written to `results/raw/baseline_tasks.csv`, `results/summaries/baseline_summary.csv`, and `results/figures/baseline_comparison.png`.

## Information-aware agent execution

The agent can be run as one policy in a caller-owned episode. This shows the policy/environment boundary; `config`, `task`, `trace`, and `mean_snr_db` are prepared as in the preceding example:

```python
from wireless_edge.environment import EpisodeEnvironment
from wireless_edge.policies.base import PolicyInput, PublicPolicyConfig
from wireless_edge.policies.information_aware import InformationAwarePolicy
from wireless_edge.query_tool import QueryTool
from wireless_edge.verification import verify_episode

environment = EpisodeEnvironment(
    episode_id="agent-episode",
    task=task,
    config=config,
    channel_trace=trace,
    observation_seed=23,
)
view = environment.policy_view()
policy_input = PolicyInput(
    task_info=view.task_info,
    observation=view.observation,
    observation_timestamp_s=view.observation.observed_at_s,
    public_config=PublicPolicyConfig.from_project_config(
        config, channel_mean_snr_db=mean_snr_db
    ),
)
decision = InformationAwarePolicy(config, decision_margin=0.0).decide(
    policy_input, QueryTool(environment.query_port)
)
result = environment.execute(decision.action)
verification = verify_episode(task=task, config=config, channel_trace=trace, result=result)
print(decision.query_decision, decision.action, verification.verified)
```

The policy first compares expected objective values with and without one query, using 21-point Gauss-Hermite quadrature and the configured decision margin. If querying is selected, execution begins after the actual query transaction. It then chooses local or edge execution. The predictions in `decision` are not the actual `result`. The Stage 7 runner is the provided batch entry point for evaluating this agent alongside the baselines.

## Controlled factorial experiment

To run the full configured design:

```powershell
python scripts/run_stage7_experiment.py --config configs/stage7_experiment.toml
```

To run the smaller pilot instead:

```powershell
python scripts/run_stage7_experiment.py --config configs/stage7_pilot.toml
```

The full configuration evaluates 30 seeds × 100 task draws × 2 channel means × 16 observation/query/deadline combinations = 96,000 scenario-condition cells, with five policies per cell (480,000 policy runs). It writes the raw per-task CSV, per-seed summaries, aggregate and paired statistics, random seed manifest, and experiment configuration under `results/stage7/` (or `results/stage7_pilot/` for the pilot). A new run replaces the files at its configured output path.

## Generate Stage 8 figures

After the Stage 7 outputs exist, audit the raw records and generate PNG/PDF figures and numerical CSV summaries:

```powershell
python scripts/generate_stage8_plots.py --results-dir results/stage7
```

The six figures and their separate plotted-value tables are written to `results/stage7/figures/` and `results/stage7/visualization_summaries/`. The script also writes `results/stage7/visualization_reproducibility.json`, which records the environment versions, date, seeds, experiment configuration, input hashes, and audit count. It refuses incomplete or mismatched records rather than filling data.

## Tests

From the repository root:

```powershell
python -m pytest -q
```

Stage 8's focused tests can be run with:

```powershell
python -m pytest -q tests/test_stage8_visualization.py
```

Tests cover mathematical helpers, tasks, channel, transmission, execution, verification, policy decisions, factorial pairing, statistics, plotting data selection, output files, and data-integrity failures. The full suite passed with 77 tests in the Stage 8 workspace validation; Stage 9 reruns the suite after documentation changes.

## Output directories

| Path | Contents |
|---|---|
| `results/raw/` | Stage 5 per-task baseline records |
| `results/summaries/` | Stage 5 grouped metrics |
| `results/figures/` | Stage 5 comparison figure |
| `results/stage7/` | Full factorial raw data, per-seed/aggregate/paired tables, seed manifest, experiment configuration |
| `results/stage7/figures/` | Six Stage 8 figures in PNG and PDF |
| `results/stage7/visualization_summaries/` | CSV values and confidence intervals used in each figure |
| `results/stage7_pilot/` | Outputs from the optional pilot configuration |

## Research status

The Stage 7 factorial run is completed and independently verified. In that run, the information-aware agent selected no queries in any of the 96,000 scenarios and matched Always Local's aggregate metrics. The result does not demonstrate a benefit from querying. The technical report describes this outcome, the observed edge deadline failures, and the assumptions that still need investigation.
