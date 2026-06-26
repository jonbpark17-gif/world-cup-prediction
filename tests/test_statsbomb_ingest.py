import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "01_ingest.py"
SPEC = importlib.util.spec_from_file_location("statsbomb_ingest", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_select_international_competitions_filters_catalog():
    catalog = [
        {"competition_id": 1, "competition_name": "FIFA World Cup", "season_name": "2018"},
        {"competition_id": 2, "competition_name": "UEFA Euro", "season_name": "2020"},
        {"competition_id": 3, "competition_name": "La Liga", "season_name": "2021"},
        {"competition_id": 4, "competition_name": "FIFA Confederations Cup", "season_name": "2017"},
        {"competition_id": 5, "competition_name": "Friendly", "season_name": "2019"},
    ]

    selected = MODULE.select_international_competitions(catalog)

    assert [item["competition_id"] for item in selected] == [1, 2, 4]
