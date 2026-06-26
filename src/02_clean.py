"""
Stage 02 — Clean & normalise  [runs on StatsBomb now]

Turn raw JSON into tidy tables on ONE canonical pitch.

CANONICAL PITCH: StatsBomb 120 x 80 (x along length, y across width; origin at
one corner). StatsBomb open data is ALREADY in this system, so the transform for
this provider is the IDENTITY — we still funnel it through `to_canonical()` so a
second provider just supplies its own transform in the same code path (CLAUDE.md
§4: never let two stages assume different coordinate systems).

Input:
  - data/raw/statsbomb/matches/{comp}/{season}.json   (match metadata)
  - data/raw/statsbomb/events/{match_id}.json          (event streams)
  - data/raw/sportradar/*.json                         (match-level, if present)

Output:
  - data/processed/events.parquet       one row per StatsBomb event (slim schema)
  - data/processed/match_stats.parquet  Sportradar match-level (if raw present)

Done when: schema documented, coordinate ranges sane (x in [0,120], y in
[0,80]), no nulls in key fields, same code path accepts a second provider.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SB_RAW = ROOT / "data" / "raw" / "statsbomb"
SR_RAW = ROOT / "data" / "raw" / "sportradar"
PROCESSED = ROOT / "data" / "processed"

PITCH_X, PITCH_Y = 120.0, 80.0

# Columns kept in events.parquet (drop the rest — passes' freeze frames etc.)
EVENT_COLUMNS = [
    "match_id", "competition", "season", "match_date", "competition_stage",
    "home_team", "away_team", "neutral",
    "event_id", "index", "period", "minute", "second", "type",
    "team", "player", "position", "play_pattern", "possession",
    "x", "y", "end_x", "end_y", "under_pressure", "outcome",
    # shot-only fields (null for non-shots) — stage 03 reads these
    "body_part", "shot_type", "shot_outcome", "is_penalty", "is_goal",
    "statsbomb_xg",
]


# ---------------------------------------------------------------------------
# coordinate normalisation (one place, documented)
# ---------------------------------------------------------------------------
def to_canonical(loc, provider="statsbomb"):
    """Map a provider [x, y] onto the canonical 120x80 pitch.

    StatsBomb is already 120x80 -> identity. A future provider adds its own
    branch here (e.g. Opta 100x100 -> scale by 1.2 and 0.8) so no downstream
    stage ever sees raw provider coordinates.
    """
    if loc is None or (isinstance(loc, float) and np.isnan(loc)):
        return (np.nan, np.nan)
    x, y = loc[0], loc[1]
    if provider == "statsbomb":
        # Identity transform. StatsBomb occasionally records a shot a hair past
        # the goal line (e.g. x=120.1) due to rounding — clip to the boundary
        # so coordinates are guaranteed on-pitch. This is the ONE place such
        # clipping happens.
        x = min(max(float(x), 0.0), PITCH_X)
        y = min(max(float(y), 0.0), PITCH_Y)
        return (x, y)
    raise ValueError(f"no canonical transform defined for provider '{provider}'")


# ---------------------------------------------------------------------------
# StatsBomb events -> events.parquet
# ---------------------------------------------------------------------------
def _nested_name(d, *keys):
    """Safe nested lookup returning the 'name' of a sub-dict, else None."""
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    if isinstance(cur, dict):
        return cur.get("name")
    return cur


def flatten_event(ev, match_meta):
    """One StatsBomb event dict -> one slim row dict."""
    loc = ev.get("location")
    x, y = to_canonical(loc) if loc else (np.nan, np.nan)

    etype = _nested_name(ev, "type")
    shot = ev.get("shot") or {}
    is_shot = etype == "Shot"

    end = shot.get("end_location") if is_shot else (ev.get("carry") or {}).get("end_location") \
        or (ev.get("pass") or {}).get("end_location")
    end_x, end_y = to_canonical(end) if end else (np.nan, np.nan)

    shot_outcome = _nested_name(shot, "outcome") if is_shot else None
    shot_type = _nested_name(shot, "type") if is_shot else None

    return {
        "match_id": match_meta["match_id"],
        "competition": match_meta["competition"],
        "season": match_meta["season"],
        "match_date": match_meta["match_date"],
        "competition_stage": match_meta["competition_stage"],
        "home_team": match_meta["home_team"],
        "away_team": match_meta["away_team"],
        "neutral": match_meta["neutral"],
        "event_id": ev.get("id"),
        "index": ev.get("index"),
        "period": ev.get("period"),
        "minute": ev.get("minute"),
        "second": ev.get("second"),
        "type": etype,
        "team": _nested_name(ev, "team"),
        "player": _nested_name(ev, "player"),
        "position": _nested_name(ev, "position"),
        "play_pattern": _nested_name(ev, "play_pattern"),
        "possession": ev.get("possession"),
        "x": x, "y": y, "end_x": end_x, "end_y": end_y,
        "under_pressure": bool(ev.get("under_pressure", False)),
        "outcome": shot_outcome,  # generic outcome slot (shots for now)
        # shot-specific
        "body_part": _nested_name(shot, "body_part") if is_shot else None,
        "shot_type": shot_type,
        "shot_outcome": shot_outcome,
        "is_penalty": bool(is_shot and shot_type == "Penalty"),
        "is_goal": bool(is_shot and shot_outcome == "Goal"),
        "statsbomb_xg": shot.get("statsbomb_xg") if is_shot else np.nan,
    }


def match_metadata(m):
    """Pull the slim, denormalised match header we attach to every event row."""
    return {
        "match_id": m["match_id"],
        "competition": (m.get("competition") or {}).get("competition_name"),
        "season": (m.get("season") or {}).get("season_name"),
        "match_date": m.get("match_date"),
        "competition_stage": (m.get("competition_stage") or {}).get("name"),
        "home_team": (m.get("home_team") or {}).get("home_team_name"),
        "away_team": (m.get("away_team") or {}).get("away_team_name"),
        # StatsBomb open data has no explicit neutral flag for these tournaments;
        # default False, refined later if a venue/host mapping is added.
        "neutral": False,
    }


def clean_statsbomb():
    match_files = sorted((SB_RAW / "matches").glob("*/*.json"))
    if not match_files:
        print("[02_clean] no StatsBomb matches found — run stage 01 first.")
        return None

    rows = []
    n_matches = 0
    for mf in match_files:
        matches = json.load(open(mf, encoding="utf-8"))
        for m in matches:
            mid = m["match_id"]
            ev_path = SB_RAW / "events" / f"{mid}.json"
            if not ev_path.exists():
                continue
            meta = match_metadata(m)
            events = json.load(open(ev_path, encoding="utf-8"))
            for ev in events:
                rows.append(flatten_event(ev, meta))
            n_matches += 1

    df = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    print(f"[02_clean] StatsBomb: {n_matches} matches -> {len(df):,} events")
    _validate_events(df)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "events.parquet"
    df.to_parquet(out, index=False)
    print(f"           wrote {out}  ({out.stat().st_size/1e6:.1f} MB)")
    return df


def _validate_events(df):
    """Fail loud on coordinate / key-field problems (acceptance criteria)."""
    # key fields never null
    for col in ["match_id", "type", "team", "competition"]:
        n_null = df[col].isna().sum()
        assert n_null == 0, f"{n_null} nulls in key field '{col}'"

    # coordinates in range where present
    xy = df.dropna(subset=["x", "y"])
    assert xy["x"].between(0, PITCH_X).all(), "x out of [0,120]"
    assert xy["y"].between(0, PITCH_Y).all(), "y out of [0,80]"

    shots = df[df["type"] == "Shot"]
    pens = shots["is_penalty"].sum()
    goals = shots["is_goal"].sum()
    print(f"           shots={len(shots):,}  goals={goals:,}  penalties={pens:,}  "
          f"x in [{xy['x'].min():.1f},{xy['x'].max():.1f}] "
          f"y in [{xy['y'].min():.1f},{xy['y'].max():.1f}]")


# ---------------------------------------------------------------------------
# Sportradar match-level -> match_stats.parquet (built, dormant until raw lands)
# ---------------------------------------------------------------------------
def clean_sportradar():
    raw_files = sorted(SR_RAW.glob("*.json"))
    if not raw_files:
        print("[02_clean] no raw Sportradar JSON in data/raw/sportradar/ — "
              "skipping match_stats (see note in stage summary).")
        return None
    # When raw season-summary JSON is cached here, normalise to one row per
    # match with: match_id, competition, date, home/away goals, shots, fouls,
    # cards. Mirrors the flatten() logic in 01_ingest_summaries.py but keeps
    # RAW caching in stage 01 and normalisation here.
    raise NotImplementedError(
        "Sportradar normalisation: wire up once stage 01 caches raw JSON here.")


def main():
    clean_statsbomb()
    clean_sportradar()


if __name__ == "__main__":
    main()
