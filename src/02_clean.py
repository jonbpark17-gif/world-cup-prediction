"""
Stage 02 — Clean & normalise  [runs on StatsBomb now]

Turn raw JSON into tidy tables on ONE canonical pitch.

Canonical pitch: StatsBomb 120 x 80 (CLAUDE.md §4). Convert every provider's
coordinates into this system here, in stage 02, and document the transform.
Never let two stages assume different coordinate systems.

Input:
  - data/raw/statsbomb/   raw events JSON
  - data/raw/sportradar/  raw match-level JSON

Output:
  - data/processed/events.parquet
      StatsBomb events: match, team, player, minute, event type, x, y,
      end_x, end_y, body part, play pattern, outcome, competition, match_date
  - data/processed/match_stats.parquet
      Sportradar match-level: match, competition, date, goals, shots, fouls,
      cards, and other available counting fields (NO coordinates)

Done when: schema documented, coordinate ranges sane (x in [0,120], y in
[0,80]), no nulls in key fields, same code path accepts a second provider.
"""


def main():
    print("[02_clean] stub — see docstring for the I/O contract.")
    print("  TODO: flatten StatsBomb events -> canonical 120x80 -> events.parquet")
    print("  TODO: normalise Sportradar summaries -> match_stats.parquet")


if __name__ == "__main__":
    main()
