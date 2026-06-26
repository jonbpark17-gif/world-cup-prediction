"""
Sportradar match-level ingest — Stages 01+02 (backbone).

Sportradar's trial gives NO shot coordinates for these competitions, so we skip
the per-match timeline entirely and use Season Summaries: one call returns up to
100 matches' worth of team/player statistics. Far cheaper on trial quota.

Output: one row PER TEAM PER MATCH (two rows per match) — the team-match table
that the strength model consumes. xG is intentionally absent here; it comes from
the StatsBomb coordinate pipeline and is merged in later.

Usage:
    export SPORTRADAR_KEY=your_trial_key
    python 01_ingest_summaries.py sr:season:127075
    -> writes data/processed/team_match_sportradar.parquet (appends per season)
"""

import os
import sys
import time
import argparse
from pathlib import Path

import requests
import pandas as pd

KEY = os.environ.get("SPORTRADAR_KEY")
if not KEY:
    sys.exit("Set SPORTRADAR_KEY in your environment first.")

ACCESS = "trial"
BASE = f"https://api.sportradar.com/soccer/{ACCESS}/v4/en"
OUT = Path("data/processed/team_match_sportradar.parquet")
DELAY = 1.5
PAGE_SIZE = 100

# team-total stat fields we keep from each match
STAT_FIELDS = [
    "ball_possession", "shots_total", "shots_on_target", "shots_off_target",
    "shots_blocked", "corner_kicks", "fouls", "offsides", "free_kicks",
    "yellow_cards", "red_cards", "yellow_red_cards",
]


def get_json(url, params=None):
    params = dict(params or {}); params["api_key"] = KEY
    for attempt in range(5):
        r = requests.get(url, params=params, timeout=30)
        if r.status_code == 429:
            wait = 5 * (attempt + 1)
            print(f"  429 rate limited, sleeping {wait}s"); time.sleep(wait); continue
        if r.status_code == 403:
            sys.exit("403 Forbidden — trial entitlement issue. Stopping.")
        r.raise_for_status()
        return r.json(), r.headers
    raise RuntimeError(f"Repeated 429s: {url}")


def fetch_summaries(season_id):
    """All match summaries for a season, following pagination."""
    out, start = [], 0
    while True:
        data, headers = get_json(
            f"{BASE}/seasons/{season_id}/summaries.json",
            params={"start": start, "limit": PAGE_SIZE},
        )
        page = data.get("summaries", [])
        out.extend(page)
        total = int(headers.get("X-Max-Results", len(out)))
        start += PAGE_SIZE
        time.sleep(DELAY)
        if start >= total or not page:
            break
    return out


def flatten(summary):
    """One match summary -> two team-match rows (home, away)."""
    ev = summary["sport_event"]
    status = summary.get("sport_event_status", {})
    stats = summary.get("statistics", {}).get("totals", {}).get("competitors", [])
    if not stats or status.get("status") != "closed":
        return []  # skip un-played / un-covered matches

    ctx = ev.get("sport_event_context", {})
    venue = ev.get("venue", {})
    neutral = ev.get("sport_event_conditions", {}).get("ground", {}).get("neutral", False)
    by_qual = {c["qualifier"]: c for c in ev["competitors"]}  # home / away
    score = {"home": status.get("home_score"), "away": status.get("away_score")}

    rows = []
    for team_stat in stats:
        qual = team_stat["qualifier"]           # 'home' or 'away'
        opp = "away" if qual == "home" else "home"
        gf, ga = score[qual], score[opp]
        result = "W" if gf > ga else "L" if gf < ga else "D"
        row = {
            "match_id": ev["id"],
            "date": ev["start_time"][:10],
            "competition": ctx.get("competition", {}).get("name"),
            "season_id": ctx.get("season", {}).get("id"),
            "team_id": team_stat["id"],
            "team": team_stat["name"],
            "opponent": by_qual[opp]["name"],
            "home_away": qual,
            "neutral": neutral,
            "venue": venue.get("name"),
            "goals_for": gf,
            "goals_against": ga,
            "result": result,
            "points": {"W": 3, "D": 1, "L": 0}[result],
        }
        s = team_stat.get("statistics", {})
        for f in STAT_FIELDS:
            row[f] = s.get(f)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("season_id")
    args = ap.parse_args()

    print(f"Fetching summaries for {args.season_id} ...")
    summaries = fetch_summaries(args.season_id)
    print(f"  {len(summaries)} matches returned")

    rows = [r for s in summaries for r in flatten(s)]
    df = pd.DataFrame(rows)
    print(f"  flattened to {len(df)} team-match rows")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        prev = pd.read_parquet(OUT)
        df = pd.concat([prev, df]).drop_duplicates(
            subset=["match_id", "team_id"], keep="last")
    df.to_parquet(OUT, index=False)
    print(f"Saved {len(df)} total rows -> {OUT}")


if __name__ == "__main__":
    main()