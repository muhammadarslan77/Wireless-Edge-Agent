from __future__ import annotations

import csv
from pathlib import Path
import shutil

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Pt


ROOT = Path(r"C:\Users\Muhammad Arslan\Documents\ChatGPT\Wireless Edge Agent")
SOURCE = Path(r"C:\Users\Muhammad Arslan\Downloads\MCSL_Weekly_Research_Report_Form.docx")
OUTPUT = ROOT / "reports" / "MCSL_Weekly_Research_Report_2026-11-05.docx"
SUMMARY = ROOT / "results" / "summaries" / "baseline_summary.csv"


def set_cell_lines(cell, lines: list[str], *, font_size: float = 7.5) -> None:
    """Replace only cell paragraph text, keeping table/cell styling intact."""
    paragraphs = list(cell.paragraphs)
    while len(paragraphs) < len(lines):
        paragraphs.append(cell.add_paragraph())
    for index, paragraph in enumerate(paragraphs):
        paragraph.clear()
        if index >= len(lines):
            continue
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.0
        run = paragraph.add_run(lines[index])
        run.font.name = "Arial"
        run.font.size = Pt(font_size)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP


def weighted_overall_metrics() -> dict[str, dict[str, float]]:
    rows_by_policy: dict[str, list[dict[str, str]]] = {}
    with SUMMARY.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            rows_by_policy.setdefault(row["policy"], []).append(row)
    result: dict[str, dict[str, float]] = {}
    for policy, rows in rows_by_policy.items():
        total = sum(int(row["task_count"]) for row in rows)
        result[policy] = {
            "tasks": float(total),
            "completion": sum(int(row["completed_count"]) for row in rows) / total,
            "deadline": sum(int(row["deadline_success_count"]) for row in rows) / total,
            "latency": sum(float(row["mean_latency_s"]) * int(row["task_count"]) for row in rows) / total,
            "energy": sum(float(row["device_energy_j_per_task"]) * int(row["task_count"]) for row in rows) / total,
            "communication_bits": sum(float(row["communication_bits_per_task"]) * int(row["task_count"]) for row in rows) / total,
        }
    return result


def fmt_percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def build() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE, OUTPUT)
    document = Document(OUTPUT)
    metrics = weighted_overall_metrics()

    # Table 0: report identity and meeting details.
    set_cell_lines(document.tables[0].cell(0, 1), ["Muhammad Arslan"], font_size=8.5)
    set_cell_lines(document.tables[0].cell(0, 3), ["Not specified"], font_size=8.5)
    set_cell_lines(document.tables[0].cell(1, 1), ["2026-10-30 to 2026-11-05"], font_size=8.0)
    set_cell_lines(document.tables[0].cell(1, 3), ["2026-11-06 (Fri); time TBD"], font_size=8.0)
    set_cell_lines(document.tables[0].cell(2, 1), ["Prof. Insoo Koo"], font_size=8.5)
    set_cell_lines(
        document.tables[0].cell(2, 3),
        ["Stages 1-6 implemented; evaluation pending"],
        font_size=7.5,
    )

    # Table 1: the current week's implementation and integration work.
    work = document.tables[1]
    set_cell_lines(work.cell(1, 0), ["Stage 6 agent"], font_size=7.5)
    set_cell_lines(
        work.cell(1, 1),
        ["Implemented a Gaussian AR(1) channel belief, timestamped query transaction and cost-aware VOI decision using 21-point Gauss-Hermite quadrature. The agent then selects local or edge execution from its available belief."],
        font_size=7.2,
    )
    set_cell_lines(work.cell(1, 2), ["Not tracked"], font_size=7.2)
    set_cell_lines(work.cell(1, 3), ["Complete"], font_size=7.5)
    set_cell_lines(work.cell(2, 0), ["Integration and verification"], font_size=7.2)
    set_cell_lines(
        work.cell(2, 1),
        ["Integrated query time, propagation, bytes, energy, measurement age and timeouts into episode logs; extended independent verification and added Stage 6 tests. Built on the Stage 1-5 configuration, task/physics, simulator, verifier and three baselines."],
        font_size=7.2,
    )
    set_cell_lines(work.cell(2, 2), ["Not tracked"], font_size=7.2)
    set_cell_lines(work.cell(2, 3), ["Complete"], font_size=7.5)

    # Table 2: compact numeric results from the checked baseline summary CSV.
    local = metrics["always_local"]
    edge = metrics["always_edge"]
    etc = metrics["estimated_completion_time"]
    results = [
        "Stage 5 preliminary comparison: 10 seeds x 20 tasks x 2 channel means x 2 deadlines = 800 shared scenarios per policy (2,400 runs); all runs passed independent verification.",
        f"Always local: {fmt_percent(local['completion'])} complete; {fmt_percent(local['deadline'])} deadline success; {local['latency']:.3f} s mean; {local['energy']:.3f} J/task; {local['communication_bits'] / 1e6:.3f} Mbit/task.",
        f"Always edge: {fmt_percent(edge['completion'])} complete; {fmt_percent(edge['deadline'])} deadline success; {edge['latency']:.3f} s mean; {edge['energy']:.3f} J/task; {edge['communication_bits'] / 1e6:.3f} Mbit/task.",
        f"Estimated completion time: {fmt_percent(etc['completion'])} complete; {fmt_percent(etc['deadline'])} deadline success; {etc['latency']:.3f} s mean; {etc['energy']:.3f} J/task; {etc['communication_bits'] / 1e6:.3f} Mbit/task.",
        "Stage 6 seeded example (illustrative, not an evaluation): query selected; expected objective 379.33 to 335.05; edge selected; query latency 0.000672 s; actual completion 8.271 s, on time and independently verified.",
    ]
    set_cell_lines(document.tables[2].cell(0, 0), results, font_size=7.2)

    # Table 3: software project status, not a manuscript submission claim.
    papers = document.tables[3]
    set_cell_lines(papers.cell(1, 0), ["Communication-Aware Agentic Decision-Making for Wireless Edge Systems"], font_size=7.0)
    set_cell_lines(papers.cell(1, 1), ["TBD"], font_size=7.2)
    set_cell_lines(papers.cell(1, 2), ["Software prototype through Stage 6; manuscript not drafted"], font_size=7.0)
    set_cell_lines(papers.cell(1, 3), ["TBD"], font_size=7.2)

    # Table 4: concrete feedback requested before the larger agent evaluation.
    set_cell_lines(
        document.tables[4].cell(0, 0),
        ["No software blocker. Please confirm the preliminary poor/good mean SNR choices (-5 and 15 dB) and objective weights before the full comparison. The reliable-link model currently omits packet errors/retries, edge CPU energy and device receive power."],
        font_size=7.2,
    )

    # Table 5: next week's planned work and review outputs.
    plan = document.tables[5]
    tasks = [
        ("Run Stage 6 against the three baselines on shared scenarios", "Raw per-task results, summary metrics and comparison figure", "2026-11-12"),
        ("Confirm channel scenarios and objective weights with supervisor", "Documented evaluation settings", "2026-11-12"),
        ("Review limitations and outline the research manuscript", "Agreed model scope and manuscript outline", "2026-11-12"),
    ]
    for row_index, values in enumerate(tasks, start=1):
        for col_index, value in enumerate(values):
            set_cell_lines(plan.cell(row_index, col_index), [value], font_size=7.2)

    # Keep the confidential lab notes and professor feedback/signature areas blank.
    document.save(OUTPUT)
    print(OUTPUT)
    print("Baseline totals:")
    for policy, values in metrics.items():
        print(policy, values)


if __name__ == "__main__":
    build()
