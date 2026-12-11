"""Repository paths. Override the data location with the QCAD_DATA environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("QCAD_DATA", ROOT / "data"))
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"
for _p in (RESULTS, FIGURES, TABLES):
    _p.mkdir(exist_ok=True)
