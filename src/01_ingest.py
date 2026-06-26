"""
Stage 01 — Ingest  [runs on StatsBomb now]

Pull raw event data from StatsBomb open data and match-level stats from the
Sportradar trial feed. Cache everything to disk so re-runs do NO network calls.

Two-source split (see CLAUDE.md §5):
  - StatsBomb open data  -> event-level (coordinates) -> data/raw/statsbomb/
  - Sportradar trial     -> match-level stats only     -> data/raw/sportradar/
    Sportradar has NO shot coordinates; never assume they exist here.

Input:
  - StatsBomb open-data repo (public GitHub JSON, no key)
  - Sportradar trial REST API (SPORTRADAR_KEY in .env)

Output:
  - data/raw/statsbomb/   raw competitions/matches/events JSON
  - data/raw/sportradar/  raw season-summary JSON

NOTE: a working Sportradar season-summary ingest already exists at the repo
root as `01_ingest_summaries.py`. It currently writes a flattened parquet
directly; fold it in here so stage 01 only caches RAW JSON and stage 02 does
the normalising. Built behind a provider interface so a 3rd source can slot in.

Done when: raw StatsBomb events + Sportradar match files are on disk and a
re-run does no network calls.
"""


def main():
    print("[01_ingest] stub — see docstring for the I/O contract.")
    print("  TODO: StatsBomb competition/match/event download + caching")
    print("  TODO: fold in repo-root 01_ingest_summaries.py (Sportradar)")


if __name__ == "__main__":
    main()
