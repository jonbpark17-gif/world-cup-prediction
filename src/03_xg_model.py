"""
Stage 03 — xG model  [StatsBomb only]

Put an xG value on every StatsBomb shot.

Modelling rules (CLAUDE.md §7):
  - LABELLED training set: historical shots with goal/no-goal outcomes (is_goal).
  - Baseline geometric features: distance, angle, y-coordinate.
  - High-value categoricals: body_part, shot_type, play_pattern.
  - PENALTIES handled separately at a fixed value (PENALTY_XG) — never pushed
    through the distance/angle geometry (it mis-values them badly).
  - Validate on its own (out-of-fold log-loss + calibration curve) before it is
    trusted downstream, and sanity-check against StatsBomb's own statsbomb_xg.

Sportradar is intentionally NOT touched here: it has no shot coordinates, so it
cannot be scored geometrically. A count-based xG proxy for Sportradar is deferred
until after the Stage 07 backtest exists (so it can be justified by RPS).

Canonical pitch (CLAUDE.md §4): StatsBomb 120×80. Shots are oriented to attack
toward x=120; goal mouth spans y=36..44 on the x=120 line.

Input:
  - data/processed/events.parquet  (StatsBomb, cleaned; type == 'Shot')

Output:
  - data/processed/shots_xg.parquet     every shot with an `xg` column
  - data/processed/xg_calibration.png   calibration curve (diagnostic)

Done when: calibration tracks the diagonal, penalties excluded from the
geometric fit, every shot has an xG, and my xG correlates with statsbomb_xg.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless — write PNG, never open a window
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import log_loss
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "data" / "processed" / "events.parquet"
OUT = ROOT / "data" / "processed" / "shots_xg.parquet"
CALIB_PNG = ROOT / "data" / "processed" / "xg_calibration.png"

# Fixed penalty value (CLAUDE.md §7). StatsBomb's own mean on these shots is
# ~0.78; 0.76 is the project's agreed fixed constant. Never geometry-derived.
PENALTY_XG = 0.76

# Goal geometry on the 120×80 pitch.
GOAL_X = 120.0
POST_LEFT_Y = 36.0
POST_RIGHT_Y = 44.0
GOAL_CENTER_Y = 40.0

NUMERIC = ["distance", "angle", "y"]
CATEGORICAL = ["body_part", "shot_type", "play_pattern"]
SEED = 1729


def geometric_features(df: pd.DataFrame) -> pd.DataFrame:
    """Distance to goal centre and the angle subtended by the two posts."""
    df = df.copy()
    dx = GOAL_X - df["x"]
    df["distance"] = np.sqrt(dx**2 + (GOAL_CENTER_Y - df["y"]) ** 2)

    # Angle between the lines from the shot to each post (wider = better view).
    a = np.sqrt(dx**2 + (POST_LEFT_Y - df["y"]) ** 2)   # to left post
    b = np.sqrt(dx**2 + (POST_RIGHT_Y - df["y"]) ** 2)  # to right post
    goal_width = POST_RIGHT_Y - POST_LEFT_Y
    cos_angle = (a**2 + b**2 - goal_width**2) / (2 * a * b)
    df["angle"] = np.arccos(np.clip(cos_angle, -1.0, 1.0))
    return df


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), CATEGORICAL),
        ]
    )
    # L2-regularised logistic regression — the classic xG estimator.
    clf = LogisticRegression(max_iter=1000, C=1.0)
    return Pipeline([("pre", pre), ("clf", clf)])


def calibration_table(y_true, y_prob, n_bins=10):
    """Bin by predicted prob; return (mean_pred, mean_actual, count) per bin."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        rows.append((y_prob[m].mean(), y_true[m].mean(), int(m.sum())))
    return rows


def main():
    print("[03_xg_model] loading shots from", EVENTS)
    ev = pd.read_parquet(EVENTS)
    shots = ev[ev["type"] == "Shot"].copy()
    print(f"  {len(shots)} shots ({int(shots.is_goal.sum())} goals, "
          f"rate {shots.is_goal.mean():.3f})")

    pens = shots[shots["is_penalty"]].copy()
    play = shots[~shots["is_penalty"]].copy()
    print(f"  penalties (fixed {PENALTY_XG}): {len(pens)}  |  "
          f"geometric shots: {len(play)}")

    play = geometric_features(play)
    X = play[NUMERIC + CATEGORICAL]
    y = play["is_goal"].astype(int).to_numpy()

    # ---- Honest out-of-fold validation -------------------------------------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    pipe = build_pipeline()
    oof = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]

    base_rate = y.mean()
    ll_model = log_loss(y, oof)
    ll_base = log_loss(y, np.full_like(oof, base_rate))
    ll_sb = log_loss(y, play["statsbomb_xg"].to_numpy())

    print("\n=== Out-of-fold validation (non-penalty shots) ===")
    print(f"  log-loss  my model      : {ll_model:.4f}")
    print(f"  log-loss  StatsBomb xG   : {ll_sb:.4f}   (reference target)")
    print(f"  log-loss  base rate only : {ll_base:.4f}   (naive baseline)")

    # ---- Correlation vs StatsBomb's xG -------------------------------------
    sb = play["statsbomb_xg"].to_numpy()
    pear = pearsonr(oof, sb)[0]
    spear = spearmanr(oof, sb)[0]
    print(f"\n=== Agreement with statsbomb_xg (OOF, n={len(play)}) ===")
    print(f"  Pearson r  : {pear:.4f}")
    print(f"  Spearman r : {spear:.4f}")
    print(f"  mean my xG : {oof.mean():.4f}   mean SB xG : {sb.mean():.4f}   "
          f"actual goal rate : {base_rate:.4f}")

    # ---- Calibration table + plot ------------------------------------------
    table = calibration_table(y, oof, n_bins=10)
    print("\n=== Calibration (OOF, 10 bins) ===")
    print(f"  {'pred':>6} {'actual':>7} {'n':>6}")
    for mp_, ma_, n_ in table:
        print(f"  {mp_:6.3f} {ma_:7.3f} {n_:6d}")

    mp = [r[0] for r in table]
    ma = [r[1] for r in table]
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    plt.plot(mp, ma, "o-", label="my xG (OOF)")
    plt.xlabel("predicted xG")
    plt.ylabel("observed goal rate")
    plt.title(f"xG calibration — log-loss {ll_model:.4f}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(CALIB_PNG, dpi=110)
    print(f"\n  calibration plot -> {CALIB_PNG}")

    # ---- Fit final (full-data) model and write every shot's xG -------------
    final = build_pipeline().fit(X, y)
    play["xg"] = final.predict_proba(X)[:, 1]
    # Penalties: geometry computed for reference columns only; xG is the fixed
    # constant, never the geometric model.
    pens = geometric_features(pens)
    pens["xg"] = PENALTY_XG

    keep = [
        "match_id", "event_id", "competition", "match_date", "team", "player",
        "period", "minute", "second", "x", "y", "distance", "angle",
        "is_penalty", "shot_type", "body_part", "play_pattern", "is_goal",
        "statsbomb_xg", "xg",
    ]
    out = pd.concat([play, pens], ignore_index=True)[keep].sort_values(
        ["match_id", "period", "minute", "second"]
    ).reset_index(drop=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(f"\n  wrote {len(out)} shots ({int(out.is_penalty.sum())} penalties) -> {OUT}")
    print(f"  total my xG {out.xg.sum():.1f}  vs  actual goals {int(out.is_goal.sum())}"
          f"  vs  StatsBomb xG {out.statsbomb_xg.sum():.1f}")


if __name__ == "__main__":
    main()
