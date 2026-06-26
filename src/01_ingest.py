"""
Stage 01 — Ingest  [runs on StatsBomb now]

StatsBomb open data (event-level coordinates) + Sportradar trial (match-level).
This module handles the StatsBomb half. Cache everything to disk so re-runs do
NO network calls (CLAUDE.md §4).

Two-source split (CLAUDE.md §5):
  - StatsBomb open data  -> events JSON   -> data/raw/statsbomb/
  - Sportradar trial     -> match-level   -> data/raw/sportradar/  (01_ingest_summaries.py)
    Sportradar has NO shot coordinates; never assume they exist here.

StatsBomb open data is a public GitHub repo (no key). Layout:
  data/competitions.json
  data/matches/{competition_id}/{season_id}.json
  data/events/{match_id}.json
  data/lineups/{match_id}.json

CLI:
  python src/01_ingest.py list
      Fetch (and cache) competitions.json; print international competitions.
      Network cost: ONE file. Does not download any matches/events.

  python src/01_ingest.py download --competition 43 --season 3
      Download matches + events for one competition/season, cached.

  python src/01_ingest.py download --all-international
      Download every international competition/season found in competitions.json.

Output:
  data/raw/statsbomb/competitions.json
  data/raw/statsbomb/matches/{comp}/{season}.json
  data/raw/statsbomb/events/{match_id}.json

Done when: raw StatsBomb events are on disk and a re-run does no network calls.
"""

import sys
import json
import time
import argparse
from pathlib import Path

import requests

STATSBOMB_BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "statsbomb"
DELAY = 0.3  # be polite to the CDN between event downloads

_session = requests.Session()
_session.headers.update({"User-Agent": "world-cup-model/0.1 (research)"})


def cached_get_json(url, cache_path, force=False):
    """Return JSON from cache if present, else download and cache it."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not force:
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
    r = _session.get(url, timeout=60)
    r.raise_for_status()
    data = r.json()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    time.sleep(DELAY)
    return data


def get_competitions(force=False):
    return cached_get_json(
        f"{STATSBOMB_BASE}/competitions.json",
        RAW / "competitions.json",
        force=force,
    )


def international_rows(competitions):
    """All competition/season rows flagged international."""
    return [c for c in competitions if c.get("competition_international")]


def list_competitions():
    comps = get_competitions()
    intl = international_rows(comps)

    # group seasons under each competition
    by_comp = {}
    for c in intl:
        key = (c["competition_id"], c["competition_name"], c.get("competition_gender", "?"))
        by_comp.setdefault(key, []).append(c)

    print(f"\nStatsBomb open data: {len(comps)} competition-seasons total, "
          f"{len(intl)} international.\n")
    print(f"International competitions ({len(by_comp)}):")
    print("-" * 72)
    for (cid, name, gender), seasons in sorted(by_comp.items(), key=lambda k: k[0][1]):
        seasons_sorted = sorted(seasons, key=lambda s: s["season_name"])
        slabel = ", ".join(f"{s['season_name']}(season {s['season_id']})" for s in seasons_sorted)
        print(f"  [comp {cid:>4}] {name}  ({gender})")
        print(f"             seasons: {slabel}")
    print("-" * 72)
    print("Next: python src/01_ingest.py download --competition <id> --season <id>")
    print("  or: python src/01_ingest.py download --all-international\n")
    return intl


def download_match_events(match_id, force=False):
    return cached_get_json(
        f"{STATSBOMB_BASE}/events/{match_id}.json",
        RAW / "events" / f"{match_id}.json",
        force=force,
    )


def download_competition_season(comp_id, season_id, force=False):
    matches = cached_get_json(
        f"{STATSBOMB_BASE}/matches/{comp_id}/{season_id}.json",
        RAW / "matches" / str(comp_id) / f"{season_id}.json",
        force=force,
    )
    print(f"  comp {comp_id} season {season_id}: {len(matches)} matches")
    for i, m in enumerate(matches, 1):
        mid = m["match_id"]
        download_match_events(mid, force=force)
        if i % 10 == 0 or i == len(matches):
            print(f"    events {i}/{len(matches)}")
    return len(matches)


# Named download sets. "recent-men" = 2018+ men's senior internationals,
# the core training set for the strength model. (competition_id, season_id):
PRESETS = {
    "recent-men": [
        (43, 3),     # FIFA World Cup 2018
        (43, 106),   # FIFA World Cup 2022
        (55, 43),    # UEFA Euro 2020
        (55, 282),   # UEFA Euro 2024
        (223, 282),  # Copa America 2024
        (1267, 107), # AFCON 2023
    ],
}


def download(comp_id=None, season_id=None, all_international=False, preset=None, force=False):
    comps = get_competitions()
    if preset:
        if preset not in PRESETS:
            sys.exit(f"Unknown preset '{preset}'. Known: {', '.join(PRESETS)}")
        targets = PRESETS[preset]
    elif all_international:
        targets = [(c["competition_id"], c["season_id"]) for c in international_rows(comps)]
    elif comp_id is not None and season_id is not None:
        targets = [(comp_id, season_id)]
    else:
        sys.exit("Specify --competition ID --season ID, --preset NAME, or --all-international.")

    total_matches = 0
    for cid, sid in targets:
        total_matches += download_competition_season(cid, sid, force=force)
    print(f"\nDone. {len(targets)} competition-season(s), {total_matches} matches cached "
          f"under {RAW}/")


def main():
    ap = argparse.ArgumentParser(description="StatsBomb open-data ingest (stage 01).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="list international competitions (1 file fetch)")

    dl = sub.add_parser("download", help="download matches + events")
    dl.add_argument("--competition", type=int)
    dl.add_argument("--season", type=int)
    dl.add_argument("--preset", choices=sorted(PRESETS), help="named download set")
    dl.add_argument("--all-international", action="store_true")
    dl.add_argument("--force", action="store_true", help="re-download even if cached")

    args = ap.parse_args()
    if args.cmd == "list":
        list_competitions()
    elif args.cmd == "download":
        download(
            comp_id=args.competition,
            season_id=args.season,
            all_international=args.all_international,
            preset=args.preset,
            force=args.force,
        )


if __name__ == "__main__":
    main()
