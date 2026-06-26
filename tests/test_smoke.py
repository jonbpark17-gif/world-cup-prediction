"""
Smoke test for the scaffold: every pipeline stub imports and its main() runs
without error. Keeps Stage 0's acceptance criterion enforceable.

Run:  python -m pytest tests/   (or)   python tests/test_smoke.py
"""

import runpy
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
STAGES = [
    "01_ingest.py", "02_clean.py", "03_xg_model.py", "04_features.py",
    "05_strength.py", "06_simulate.py", "07_evaluate.py",
]


def test_all_stubs_run():
    for stage in STAGES:
        path = SRC / stage
        assert path.exists(), f"missing stage file: {stage}"
        # run_path executes the module's __main__ block; raises if it errors
        runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    test_all_stubs_run()
    print("OK — all 7 stubs ran cleanly.")
