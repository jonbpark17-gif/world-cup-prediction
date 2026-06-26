"""
Stage 04 — Team features  [runs on StatsBomb now]

Per-team, per-match rolling features from both sources, aligned by match and
competition.

Input:
  - data/processed/events.parquet
  - data/processed/shots_xg.parquet
  - data/processed/match_stats.parquet

Output:
  - data/processed/team_match_features.parquet
      one row per team per match:
        StatsBomb-derived: xG for/against, shots, shots on target, big chances,
          1st/2nd-half shots
        Sportradar match-level: goals for/against, fouls, cards, etc.

Use ROLLING windows (not whole-history averages) so form is captured. No
leakage from future matches.

Done when: one row per team per match with the features above, no future leakage.
"""


def main():
    print("[04_features] stub — see docstring for the I/O contract.")
    print("  TODO: aggregate to team-match level, rolling windows, no leakage")


if __name__ == "__main__":
    main()
