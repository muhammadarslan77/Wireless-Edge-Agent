"""Fill the MCSL report by patching only the retained DOCX document XML."""
from __future__ import annotations

from pathlib import Path
import hashlib
import zipfile

from lxml import etree


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(r"C:\Users\Muhammad Arslan\Downloads\MCSL_Weekly_Research_Report_Form.docx")
OUTPUT = ROOT / "reports" / "MCSL_Weekly_Research_Report_2026-11-05.docx"
SOURCE_SHA256 = "28A0D51A0227F1BD522112B940378F7297D63AE9540D59C704DA1D713BA3DCB8"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML = "http://www.w3.org/XML/1998/namespace"
NS = {"w": W}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def tag(name: str) -> str:
    return f"{{{W}}}{name}"


def table_rows(table):
    return table.findall("./" + tag("tr"))


def row_cells(row):
    return row.findall("./" + tag("tc"))


def cell_paragraphs(cell):
    return cell.findall("./" + tag("p"))


def set_paragraph_text(paragraph, value: str, *, size_half_points: int = 14) -> None:
    """Replace editable paragraph content while retaining its paragraph properties."""
    ppr = paragraph.find(tag("pPr"))
    for child in list(paragraph):
        if child is not ppr:
            paragraph.remove(child)

    run = etree.SubElement(paragraph, tag("r"))
    rpr = etree.SubElement(run, tag("rPr"))
    fonts = etree.SubElement(rpr, tag("rFonts"))
    fonts.set(tag("ascii"), "Arial")
    fonts.set(tag("hAnsi"), "Arial")
    fonts.set(tag("eastAsia"), "Arial")
    size = etree.SubElement(rpr, tag("sz"))
    size.set(tag("val"), str(size_half_points))

    parts = value.split("\n")
    for index, part in enumerate(parts):
        if index:
            etree.SubElement(run, tag("br"))
            run = etree.SubElement(paragraph, tag("r"))
            run.append(etree.fromstring(etree.tostring(rpr)))
        text = etree.SubElement(run, tag("t"))
        if part.startswith(" ") or part.endswith(" "):
            text.set(f"{{{XML}}}space", "preserve")
        text.text = part


def set_cell_text(table, row_index: int, cell_index: int, value: str, *, size_half_points: int = 14) -> None:
    cell = row_cells(table_rows(table)[row_index])[cell_index]
    paragraphs = cell_paragraphs(cell)
    if not paragraphs:
        paragraphs = [etree.SubElement(cell, tag("p"))]
    lines = value.split("\n")
    while len(paragraphs) < len(lines):
        paragraphs.append(etree.SubElement(cell, tag("p")))
    for index, line in enumerate(lines):
        set_paragraph_text(paragraphs[index], line, size_half_points=size_half_points)
    # The result box contains three intentional paragraphs. Any additional source
    # paragraphs in a target slot are preserved as empty layout paragraphs.
    for paragraph in paragraphs[len(lines):]:
        set_paragraph_text(paragraph, "", size_half_points=size_half_points)


def main() -> None:
    if digest(SOURCE) != SOURCE_SHA256:
        raise RuntimeError("The retained report form changed; refusing to edit it.")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(SOURCE, "r") as source_zip:
        original_parts = {info.filename: source_zip.read(info.filename) for info in source_zip.infolist()}
        root = etree.fromstring(original_parts["word/document.xml"])
        tables = root.xpath("./w:body//w:tbl", namespaces=NS)
        if len(tables) != 9:
            raise RuntimeError(f"Expected 9 template tables, found {len(tables)}")

        # Metadata; program and completion percentage are not in the project record.
        set_cell_text(tables[0], 0, 1, "Muhammad Arslan", size_half_points=15)
        set_cell_text(tables[0], 0, 3, "Not specified", size_half_points=15)
        set_cell_text(tables[0], 1, 1, "2026-10-30 to 2026-11-05", size_half_points=15)
        set_cell_text(tables[0], 1, 3, "2026-11-06 (Fri), time TBD", size_half_points=15)
        set_cell_text(tables[0], 2, 3, "Stages 1–6 implemented; Stage 6 comparison pending", size_half_points=14)

        work_rows = (
            (
                "Stages 1–4: project setup, typed configuration, task/physics models, AR(1) channel, local/edge simulator, event records, and independent verifier.",
                "Implemented and checked simulator execution and deterministic accounting; added boundary, channel-statistics, and information-separation verification.",
                "Not tracked",
                "Completed",
            ),
            (
                "Stages 5–6: three baselines; Gaussian channel belief; restricted query transaction; 21-point Gauss–Hermite value-of-information decision.",
                "Ran the reproducible baseline study. Implemented query/no-query and local/edge decisions with explanations; independently verified a seeded end-to-end query example.",
                "Not tracked",
                "Implemented; evaluation pending",
            ),
        )
        for row_index, values in enumerate(work_rows, start=1):
            for cell_index, value in enumerate(values):
                set_cell_text(tables[1], row_index, cell_index, value, size_half_points=14)

        results = (
            "Stage 5 preliminary comparison: 10 seeds × 20 tasks × 2 channel means (−5, 15 dB) × 2 deadline settings = 800 shared tasks per policy (2,400 policy runs). All policies used identical scenarios; independent verification passed.",
            "Deadline success / mean latency / device energy / communication per task: AlwaysLocal 50.0% / 1.411 s / 1.411 J / 0 bits; ETC 50.0% / 1.429 s / 1.342 J / 0.399 Mbit; AlwaysEdge 15.6% / 5.703 s / 1.128 J / 7.449 Mbit. Aggregated across deadline modes and channel means.",
            "Stage 6 example (one seeded case, not an aggregate): queried (J_noquery 379.33; J_query 335.05), then selected edge. Query latency 0.000672 s; actual completion 8.271 s; deadline met; verifier passed. Predicted completion was 16.987 s using the frozen-channel planning approximation.",
        )
        for index, line in enumerate(results):
            # The key-results box already contains three source paragraphs.
            result_cell = row_cells(table_rows(tables[2])[0])[0]
            paragraphs = cell_paragraphs(result_cell)
            if len(paragraphs) != len(results):
                raise RuntimeError("Key-results template no longer has three paragraph slots")
            set_paragraph_text(paragraphs[index], line, size_half_points=14)

        paper = (
            "Communication-Aware Agentic Decision-Making for Wireless Edge Systems",
            "TBD",
            "Software prototype through Stage 6; manuscript not drafted",
            "TBD",
        )
        for cell_index, value in enumerate(paper):
            set_cell_text(tables[3], 1, cell_index, value, size_half_points=14)

        set_cell_text(
            tables[4], 0, 0,
            "Stage 6 has one verified illustrative run; its matched-scenario comparison against the baselines is pending. Planning uses a frozen-channel approximation; the link assumes reliable delivery and does not model packet errors or retransmissions. Please confirm the −5/15 dB channel means and objective weights.",
            size_half_points=14,
        )

        plans = (
            ("Evaluate Stage 6 against all baselines on shared task/channel scenarios.", "Verified raw results, summary metrics, and comparison figure", "2026-11-12"),
            ("Confirm channel means and objective weights with supervisor.", "Agreed evaluation assumptions", "2026-11-12"),
            ("Review model limitations and outline the manuscript.", "Limitations list and draft outline", "2026-11-12"),
        )
        for row_index, values in enumerate(plans, start=1):
            for cell_index, value in enumerate(values):
                set_cell_text(tables[5], row_index, cell_index, value, size_half_points=14)

        # Preserve the confidential lab section, meeting feedback, and signatures blank.
        original_parts["word/document.xml"] = etree.tostring(
            root, xml_declaration=True, encoding="UTF-8", standalone=True
        )
        with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED) as target_zip:
            for info in source_zip.infolist():
                target_zip.writestr(info, original_parts[info.filename])

    if digest(SOURCE) != SOURCE_SHA256:
        raise RuntimeError("The source report form was modified unexpectedly.")
    print(f"Created: {OUTPUT}")
    print(f"Bytes: {OUTPUT.stat().st_size}")
    print(f"Source unchanged: SHA-256 {digest(SOURCE)}")


if __name__ == "__main__":
    main()
