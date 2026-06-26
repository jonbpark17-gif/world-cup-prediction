"""
Stage 04 — Team features  [runs on StatsBomb + Sportradar]

Per-team, per-match features from BOTH sources, unioned to one table so that
teams seen only in Sportradar qualifiers are still represented.

Two data sources cover (largely) disjoint matches:
  - StatsBomb  : tournament finals (WC/Euro/Copa/AFCON) — has coordinates, xG.
  - Sportradar : 2026 qualifiers — match-level counts, NO coordinates / xG.
They are STACKED (one row per team per match, `source` column), not joined.

Each row carries two kinds of column:
  - current-match observations (goals_for, xg_for, shots, ...) — describe THIS
    match; they are the label side, used to FIT strength downstream.
  - rolling FORM features, suffixed _l5 / _l10 — leakage-free: built with
    shift(1).rolling(window) over the team's PAST matches only.

`secs_between_shots_desc` is DESCRIPTIVE ONLY. Per CLAUDE.md §6/§9 it must never
be used as a cross-competition difficulty signal (fast tempo usually means weak
defending, not a hard league). It is carried for description, nothing more.

Input:
  - data/processed/events.parquet
  - data/processed/shots_xg.parquet
  - data/processed/team_match_sportradar.parquet   (Sportradar team-match table;
        BUILD_PLAN calls this match_stats.parquet — same role)

Output:
  - data/processed/team_match_features.parquet   one row per team per match
"""

from pathlib import Path

import numpy as np
import pandas as pd

from team_aliases import canonical_team, ALIASES

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
EVENTS = PROC / "events.parquet"
SHOTS = PROC / "shots_xg.parquet"
SPORTRADAR = PROC / "team_match_sportradar.parquet"
OUT = PROC / "team_match_features.parquet"

ON_TARGET = {"Goal", "Saved", "Saved to Post", "Saved Off Target"}
BIG_CHANCE_XG = 0.3  # proxy: StatsBomb open data has no explicit big-chance flag

# unified schema for the stacked table (NaN where a source lacks the metric)
RESULT_COLS = ["goals_for", "goals_against", "result", "points"]
SHOOT_COLS = [
    "shots", "shots_on_target", "xg_for", "xg_against", "big_chances",
    "shots_1h", "shots_2h", "secs_between_shots_desc",
]
OTHER_COLS = ["fouls", "yellow_cards", "red_cards", "cards", "corners",
              "offsides", "ball_possession"]

# leakage-free rolling form
ROLL_STATS = ["xg_for", "xg_against", "goals_for", "goals_against", "shots",
              "shots_on_target", "big_chances", "fouls", "points"]
WINDOWS = [5, 10]


def _result_points(gf, ga):
    res = np.where(gf > ga, "W", np.where(gf < ga, "L", "D"))
    pts = np.where(gf > ga, 3, np.where(gf < ga, 0, 1))
    return res, pts


def build_statsbomb() -> pd.DataFrame:
    ev = pd.read_parquet(EVENTS)
    sx = pd.read_parquet(SHOTS)

    # canonical shot table = my xG shots + shot_outcome from events
    outcome = ev.loc[ev.type == "Shot", ["event_id", "shot_outcome"]]
    sh = sx.merge(outcome, on="event_id", how="left")
    sh["abs_sec"] = sh["minute"] * 60 + sh["second"]
    sh["on_target"] = sh["shot_outcome"].isin(ON_TARGET)

    def secs_between(g):
        if len(g) < 2:
            return np.nan
        t = np.sort(g["abs_sec"].to_numpy())
        return float(np.mean(np.diff(t)))

    agg = sh.groupby(["match_id", "team"]).apply(
        lambda g: pd.Series({
            "shots": len(g),
            "shots_on_target": int(g["on_target"].sum()),
            "xg_for": float(g["xg"].sum()),
            "big_chances": int((g["xg"] >= BIG_CHANCE_XG).sum()),
            "shots_1h": int((g["period"] == 1).sum()),
            "shots_2h": int((g["period"] == 2).sum()),
            "goals_from_shots": int(g["is_goal"].sum()),
            "secs_between_shots_desc": secs_between(g),
        }),
        include_groups=False,
    ).reset_index()

    # own goals & fouls straight from the event stream
    og = (ev[ev.type == "Own Goal For"].groupby(["match_id", "team"]).size()
          .rename("own_goals_for").reset_index())
    fouls = (ev[ev.type == "Foul Committed"].groupby(["match_id", "team"]).size()
             .rename("fouls").reset_index())

    # scaffold: both teams of every match, even with zero shots
    meta = ev.groupby("match_id").agg(
        home_team=("home_team", "first"), away_team=("away_team", "first"),
        neutral=("neutral", "first"), competition=("competition", "first"),
        date=("match_date", "first"),
    ).reset_index()
    home = meta.assign(team=meta.home_team, opponent=meta.away_team, home_away="home")
    away = meta.assign(team=meta.away_team, opponent=meta.home_team, home_away="away")
    scaffold = pd.concat([home, away], ignore_index=True)[
        ["match_id", "date", "competition", "team", "opponent", "home_away", "neutral"]
    ]

    df = (scaffold.merge(agg, on=["match_id", "team"], how="left")
                  .merge(og, on=["match_id", "team"], how="left")
                  .merge(fouls, on=["match_id", "team"], how="left"))

    count_cols = ["shots", "shots_on_target", "xg_for", "big_chances", "shots_1h",
                  "shots_2h", "goals_from_shots", "own_goals_for", "fouls"]
    df[count_cols] = df[count_cols].fillna(0)
    df["goals_for"] = df["goals_from_shots"] + df["own_goals_for"]

    # goals_against / xg_against = the opponent's goals_for / xg_for in that match
    opp = df[["match_id", "team", "goals_for", "xg_for"]].rename(
        columns={"team": "opponent", "goals_for": "goals_against",
                 "xg_for": "xg_against"})
    df = df.merge(opp, on=["match_id", "opponent"], how="left")

    df["source"] = "statsbomb"
    df["match_id"] = df["match_id"].astype(str)
    for c in ["yellow_cards", "red_cards", "cards", "corners", "offsides",
              "ball_possession"]:
        df[c] = np.nan
    return df


def load_sportradar() -> pd.DataFrame:
    sr = pd.read_parquet(SPORTRADAR)
    df = pd.DataFrame({
        "source": "sportradar",
        "match_id": sr["match_id"].astype(str),
        "date": sr["date"],
        "competition": sr["competition"],
        "team": sr["team"],
        "opponent": sr["opponent"],
        "home_away": sr["home_away"],
        "neutral": sr["neutral"],
        "goals_for": sr["goals_for"],
        "goals_against": sr["goals_against"],
        "shots": sr["shots_total"],
        "shots_on_target": sr["shots_on_target"],
        "fouls": sr["fouls"],
        "yellow_cards": sr["yellow_cards"],
        "red_cards": sr["red_cards"],
        "corners": sr["corner_kicks"],
        "offsides": sr["offsides"],
        "ball_possession": sr["ball_possession"],
    })
    df["cards"] = df["yellow_cards"].fillna(0) + df["red_cards"].fillna(0)
    for c in ["xg_for", "xg_against", "big_chances", "shots_1h", "shots_2h",
              "secs_between_shots_desc"]:
        df[c] = np.nan
    return df


def add_rolling(df: pd.DataFrame) -> pd.DataFrame:
    """Leakage-free form: mean of each team's PRIOR matches (shift then roll)."""
    df = df.sort_values(["team", "date", "match_id"]).reset_index(drop=True)
    g = df.groupby("team", sort=False)
    for stat in ROLL_STATS:
        for w in WINDOWS:
            df[f"{stat}_l{w}"] = g[stat].transform(
                lambda s: s.shift(1).rolling(w, min_periods=1).mean()
            )
    df["matches_played_prior"] = g.cumcount()  # 0 for a team's first match
    return df


def main():
    sb = build_statsbomb()
    print(f"[04_features] StatsBomb team-match rows: {len(sb)} "
          f"({sb.match_id.nunique()} matches, {sb.team.nunique()} teams)")
    sr = load_sportradar()
    print(f"[04_features] Sportradar team-match rows: {len(sr)} "
          f"({sr.match_id.nunique()} matches, {sr.team.nunique()} teams)")

    cols = (["source", "match_id", "date", "competition", "team", "opponent",
             "home_away", "neutral"] + RESULT_COLS + SHOOT_COLS + OTHER_COLS)

    res, pts = _result_points(sb["goals_for"].to_numpy(), sb["goals_against"].to_numpy())
    sb["result"], sb["points"] = res, pts
    res, pts = _result_points(sr["goals_for"].to_numpy(), sr["goals_against"].to_numpy())
    sr["result"], sr["points"] = res, pts
    sb["cards"] = sb["yellow_cards"]  # all NaN for SB; keep column present

    # --- canonical names: link the same nation across both sources ---
    raw_total = len(set(sb.team) | set(sr.team))
    raw_both = len(set(sb.team) & set(sr.team))
    for d in (sb, sr):
        d["team"] = d["team"].map(canonical_team)
        d["opponent"] = d["opponent"].map(canonical_team)
    canon_total = len(set(sb.team) | set(sr.team))
    canon_both = len(set(sb.team) & set(sr.team))

    print(f"[04_features] alias map ({len(ALIASES)} entries):")
    for raw, canon in sorted(ALIASES.items()):
        print(f"    {raw!r:24} -> {canon!r}")
    print(f"[04_features] unique teams: {raw_total} -> {canon_total} "
          f"(collapsed {raw_total - canon_total})")
    print(f"[04_features] teams in BOTH sources: {raw_both} -> {canon_both}")

    combined = pd.concat([sb[cols], sr[cols]], ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])
    combined = add_rolling(combined)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(OUT, index=False)
    print(f"[04_features] wrote {len(combined)} team-match rows -> {OUT}")
    print(f"  unique teams: {combined.team.nunique()} | "
          f"unique matches: {combined.match_id.nunique()} | "
          f"date span: {combined.date.min().date()} -> {combined.date.max().date()}")

    leak = combined.groupby("team").head(1)["points_l5"].notna().sum()
    print(f"  leakage check: teams whose FIRST match has a non-null form feature: "
          f"{leak} (should be 0)")

    print("\n=== schema ===")
    print(combined.dtypes.to_string())
    print("\n=== sample: a NEWLY-LINKED team (South Korea = SB + Korea Republic) ===")
    show = ["source", "date", "team", "opponent", "home_away", "goals_for",
            "goals_against", "xg_for", "shots", "points",
            "xg_for_l5", "goals_for_l5", "points_l5"]
    samp = combined[combined.team == "South Korea"].sort_values(["date", "match_id"])
    print(samp[show].to_string(index=False, max_rows=14))


if __name__ == "__main__":
    main()
