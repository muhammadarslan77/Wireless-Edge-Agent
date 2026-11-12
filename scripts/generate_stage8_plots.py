"""Audit Stage 7 results and generate the Stage 8 PNG/PDF figures."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from wireless_edge.visualization.plots import main


if __name__ == "__main__":
    main()
