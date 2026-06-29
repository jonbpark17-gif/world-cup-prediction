"""
Smoke test for the pipeline: every stage module imports cleanly (compiles, no
import-time errors). We do NOT execute main() here — completed stages do real
work (downloads, large parquet writes) or require CLI args, which isn't a smoke
test's job. This keeps Stage 0's "every stub is wired up" guarantee while the
pipeline fills in.

Run:  python -m pytest tests/   (or)   python tests/test_smoke.py
"""

import sys
import importlib.util
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
# stages 04/05/07 import sibling modules (team_aliases); running a stage as a
# script puts src/ on sys.path[0], so mirror that here for the importlib loader.
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

STAGES = [
    "01_ingest.py", "02_clean.py", "03_xg_model.py", "04_features.py",
    "05_strength.py", "06_simulate.py", "07_evaluate.py",
]


def _import(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_stages_import():
    for stage in STAGES:
        path = SRC / stage
        assert path.exists(), f"missing stage file: {stage}"
        mod = _import(path)
        assert hasattr(mod, "main"), f"{stage} has no main()"


if __name__ == "__main__":
    test_all_stages_import()
    print("OK — all 7 stage modules import cleanly and expose main().")
