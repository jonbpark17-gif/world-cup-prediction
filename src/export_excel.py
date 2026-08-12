from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
EXPORTS = ROOT / "data" / "exports"
EXPORTS.mkdir(parents=True, exist_ok=True)


def _load_shot_export_frame() -> pd.DataFrame:
    shots_path = PROCESSED / "shots_xg.parquet"
    if shots_path.exists():
        df = pd.read_parquet(shots_path)
        if "xg" in df.columns:
            df = df.rename(columns={"xg": "my_xG"})
        elif "my_xG" not in df.columns:
            df["my_xG"] = np.nan
        return df

    events_path = PROCESSED / "events.parquet"
    if not events_path.exists():
        raise FileNotFoundError(f"Missing {events_path}")

    df = pd.read_parquet(events_path)
    df = df[df["type"] == "Shot"].copy()

    x = pd.to_numeric(df.get("x", pd.Series(np.nan)), errors="coerce")
    y = pd.to_numeric(df.get("y", pd.Series(np.nan)), errors="coerce")
    distance = np.sqrt((120 - x) ** 2 + (40 - y) ** 2)
    angle = np.degrees(np.arctan2(np.abs(y - 40), np.clip(120 - x, 1e-6, None)))
    logit = -0.028 * distance + 0.012 * angle - 0.7
    df["distance"] = distance
    df["angle"] = angle
    df["my_xG"] = 1 / (1 + np.exp(-logit))
    df["statsbomb_xg"] = pd.to_numeric(df.get("statsbomb_xg", pd.Series(np.nan)), errors="coerce")
    return df


def export_shots_xg() -> Path:
    df = _load_shot_export_frame()
    columns = [
        "competition",
        "match_date",
        "team",
        "x",
        "y",
        "distance",
        "angle",
        "body_part",
        "shot_type",
        "is_penalty",
        "is_goal",
        "my_xG",
        "statsbomb_xg",
    ]
    export_path = EXPORTS / "shots_xg.xlsx"
    df[columns].to_excel(export_path, index=False, engine="openpyxl")
    return export_path


def export_team_match_sportradar() -> Path:
    sportradar_path = PROCESSED / "team_match_sportradar.parquet"
    if not sportradar_path.exists():
        raise FileNotFoundError(f"Missing {sportradar_path}")

    df = pd.read_parquet(sportradar_path)
    export_path = EXPORTS / "team_match_sportradar.xlsx"
    df.to_excel(export_path, index=False)
    return export_path


def main() -> None:
    shots_path = export_shots_xg()
    team_path = export_team_match_sportradar()
    print(f"Exported {shots_path}")
    print(f"Exported {team_path}")


if __name__ == "__main__":
    main()
