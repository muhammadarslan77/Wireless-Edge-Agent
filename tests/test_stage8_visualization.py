import csv
import json
from pathlib import Path

import pytest

from wireless_edge.experiments.scenarios import full_factorial_conditions
from wireless_edge.visualization.plots import (
    POLICY_ORDER,
    build_visualization_summaries,
    create_stage8_outputs,
    validate_seed_summaries,
)


@pytest.fixture
def miniature_results(tmp_path):
    """A fully paired two-seed factorial dataset for fast plotting tests."""
    results_dir = tmp_path / "stage7"
    results_dir.mkdir()
    conditions = [condition.as_dict() | {"condition_id": condition.condition_id}
                  for condition in full_factorial_conditions()]
    metadata = {
        "seeds": [11, 12],
        "conditions": conditions,
        "policies": list(POLICY_ORDER),
        "tasks_per_seed": 1,
        "scenario_count": 64,
        "policy_run_count": 320,
        "configuration": {"fixture": "synthetic test data only"},
    }
    (results_dir / "experiment_configuration.json").write_text(json.dumps(metadata), encoding="utf-8")

    raw_rows = []
    summary_rows = []
    for seed in metadata["seeds"]:
        for condition in conditions:
            scenario_id = f"s{seed}-{condition['condition_id']}"
            for policy_index, policy in enumerate(POLICY_ORDER):
                action = "edge" if policy == "always_edge" else "local"
                queried = policy == "information_aware_agent" and condition["observation_age"] == "outdated" and condition["query_cost"] == "low"
                completed = True
                deadline_met = (seed + policy_index) % 2 == 0
                latency = 1.0 + policy_index * 0.1 + (seed - 11) * 0.02
                comm_bits = 1000.0 * policy_index
                query_latency = 0.05 if queried else 0.0
                query_bytes = 768.0 if queried else 0.0
                energy = 0.5 + policy_index * 0.1
                objective = latency + energy
                raw_rows.append({
                    "scenario_id": scenario_id, "seed": seed, "condition_id": condition["condition_id"],
                    "policy": policy, "task_id": 1000 + seed, "input_size_bytes": 1000,
                    "required_cpu_cycles": 500000, "deadline_s": 2.0, "channel_rng_seed": 123,
                    "observation_rng_seed": 456, "observation_snr_db": 3.0,
                    "verifier_passed": True, "completed": completed, "deadline_met": deadline_met,
                    "elapsed_time_s": latency, "communication_bits_delivered": comm_bits,
                    "query_performed": queried, "query_latency_s": query_latency,
                    "query_bytes_attempted": query_bytes, "query_bytes_delivered": query_bytes,
                    "device_energy_j": energy, "objective_contribution": objective, "action": action,
                    **{factor: condition[factor] for factor in ("average_channel", "observation_quality", "observation_age", "query_cost", "deadline")},
                })
                summary_rows.append({
                    "seed": seed, **condition, "policy": policy, "task_count": 1,
                    "completion_rate": 1.0, "deadline_success_rate": float(deadline_met),
                    "deadline_miss_rate": float(not deadline_met), "mean_latency_s": latency,
                    "median_latency_s": latency, "p95_latency_s": latency,
                    "communication_bits_per_task": comm_bits,
                    "query_frequency": float(queried), "query_latency_s_per_task": query_latency,
                    "query_bytes_attempted_per_task": query_bytes,
                    "query_bytes_delivered_per_task": query_bytes,
                    "device_energy_j_per_task": energy,
                    "local_execution_frequency": float(action == "local"),
                    "edge_execution_frequency": float(action == "edge"), "objective_value": objective,
                })

    for filename, rows in (("raw_per_task.csv", raw_rows), ("per_seed_summaries.csv", summary_rows)):
        with (results_dir / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return results_dir, summary_rows, metadata


def test_factorial_figure_summaries_and_selection(miniature_results):
    _, seed_rows, metadata = miniature_results
    summaries = build_visualization_summaries(
        seed_rows, conditions=metadata["conditions"], policies=metadata["policies"]
    )
    assert len(summaries["figure1"]) == 3 * 4 * 4
    assert len(summaries["figure2"]) == 5 * 2
    assert len(summaries["figure3"]) == 5 * 2
    assert len(summaries["figure4"]) == 8
    assert len(summaries["figure5"]) == 10
    assert len(summaries["figure6"]) == 32
    local_latency = next(row for row in summaries["figure2"]
                         if row["policy"] == "always_local" and row["metric"] == "mean_latency_s")
    assert local_latency["mean"] == pytest.approx(1.01)
    assert local_latency["n_seeds"] == 2


def test_missing_seed_cell_is_rejected(miniature_results):
    _, rows, metadata = miniature_results
    with pytest.raises(ValueError, match="incomplete factorial"):
        validate_seed_summaries(
            rows[:-1], seeds=metadata["seeds"], conditions=metadata["conditions"],
            policies=metadata["policies"], tasks_per_seed=1,
        )


def test_outputs_and_raw_consistency(miniature_results):
    results_dir, _, _ = miniature_results
    outputs = create_stage8_outputs(results_dir=results_dir, project_root=results_dir.parent)
    assert outputs.audited_raw_rows == 320
    assert len(outputs.figure_files) == 12
    assert all(path.is_file() and path.stat().st_size > 1000 for path in outputs.figure_files)
    assert len(outputs.summary_files) == 6
    assert all(path.is_file() for path in outputs.summary_files)
    manifest = json.loads(outputs.reproducibility_manifest.read_text(encoding="utf-8"))
    assert manifest["raw_rows_audited"] == 320
    assert manifest["random_seeds"] == [11, 12]

    with outputs.summary_files[1].open(newline="", encoding="utf-8") as stream:
        figure2 = list(csv.DictReader(stream))
    local_latency = next(row for row in figure2 if row["policy"] == "always_local" and row["metric"] == "mean_latency_s")
    assert float(local_latency["mean"]) == pytest.approx(1.01)


def test_failed_verifier_record_is_not_plotted(miniature_results):
    results_dir, _, _ = miniature_results
    raw_path = results_dir / "raw_per_task.csv"
    with raw_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
        fields = list(rows[0])
    rows[0]["verifier_passed"] = "False"
    with raw_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="did not pass independent verification"):
        create_stage8_outputs(results_dir=results_dir, project_root=results_dir.parent)
