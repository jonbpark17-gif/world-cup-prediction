"""
Stage 07 — Evaluation / backtest  (walk-forward / rolling-origin)

Earn every magic number (CLAUDE.md §2) WITHOUT the optimism of tuning on the
test set. Two backtests live here:

  * walk_forward()  [default] — rolling-origin validation. For each origin T:
        train pool = matches with date < T
        test block = matches in [T, T+horizon)            <- scored, never tuned on
        constants are tuned on an INNER temporal holdout [T-inner, T) carved out
        of the train pool, then the model is refit on the FULL pool (< T) and the
        test block is scored. Average out-of-sample RPS across folds, vs a naive
        FIFA-rank baseline. This is the honest counterpart to the single split.

  * single_split()  [--single] — the original one-shot split at CUTOFF. Kept for
        reference; its Phase-A/B tuner selects constants on the same test block it
        reports, so its skill (+2.4%) is test-set-optimistic by construction.

RPS = Ranked Probability Score on W/D/L (lower is better). The single-match
prediction uses the Stage-6 closed form (DC attack/defense, home term, xG/goals
blend); Elo only drives tournament variance, so its FIFA-prior strength is not
swept here (reported, not tuned).

Input:  data/processed/team_match_features.parquet, data/raw/fifa_ranking_*.csv
Output: console report + data/processed/stage7_walkforward.json
        (--single also writes data/processed/stage7_tuning.json)
"""

import sys
import json
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PROC = ROOT / "data" / "processed"
FEATURES = PROC / "team_match_features.parquet"
FIFA = ROOT / "data" / "raw" / "fifa_ranking_2026-06-11.csv"
WF_OUT = PROC / "stage7_walkforward.json"
SS_OUT = PROC / "stage7_tuning.json"

CUTOFF = pd.Timestamp("2025-01-01")          # single-split boundary
# Rolling-origin schedule: dense, contiguous data is 2024->2026 (see stage notes).
WF_ORIGINS = ["2024-06-01", "2024-12-01", "2025-06-01", "2025-12-01"]
WF_HORIZON_MONTHS = 6                         # test block length
WF_INNER_MONTHS = 6                           # inner validation window for tuning
MIN_INNER_VAL = 20                            # need at least this many inner-val matches to tune


def _load(mod_name, fname):
    spec = importlib.util.spec_from_file_location(mod_name, SRC / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


sys.path.insert(0, str(SRC))
s5 = _load("s5", "05_strength.py")
s6 = _load("s6", "06_simulate.py")
from team_aliases import canonical_team


def default_sp():
    return {"fifa_weight": s5.DC_FIFA_PRIOR_WEIGHT, "prior_gain": s5.DC_PRIOR_GAIN,
            "shrink": s5.SHRINK_STRENGTH, "halflife": s5.DECAY_HALFLIFE_DAYS,
            "elo_fifa": s5.FIFA_PRIOR_STRENGTH, "goals_pseudo": s6.GOALS_RATE_PSEUDO}


def default_pp():
    return {"blend": s6.BLEND_W, "chaos": s6.MATCH_CHAOS,
            "temp": getattr(s6, "WDL_TEMP", 1.0)}


# ----------------------------- fitting on train -----------------------------
def goal_rates(train_feat, mu, pseudo, cap=2.0):
    n = train_feat.groupby("team").size()
    sgf = train_feat.groupby("team")["goals_for"].sum()
    sga = train_feat.groupby("team")["goals_against"].sum()
    gf = (((sgf + pseudo * mu) / (n + pseudo)) / mu).clip(0.3, cap).to_dict()
    ga = (((sga + pseudo * mu) / (n + pseudo)) / mu).clip(0.3, cap).to_dict()
    return gf, ga


def fit_context(train_feat, teams, sp):
    """Refit Elo + Dixon-Coles + goal rates on the training matches only."""
    matches = s5.reconstruct_matches(train_feat)
    eb_pa, eb_pd, _, overall = s5.build_priors(train_feat, teams)
    fa, fd = s5.fifa_ad_prior(teams, gain=sp["prior_gain"])
    w = sp["fifa_weight"]
    pa = (1 - w) * eb_pa + w * fa
    pdf = (1 - w) * eb_pd + w * fd
    pa -= pa.mean(); pdf -= pdf.mean()
    fit = s5.fit_dixon_coles(matches, teams, pa, pdf, overall,
                             halflife_days=sp["halflife"], shrink=sp["shrink"])
    idx = {t: i for i, t in enumerate(teams)}
    init, _ = s5.load_fifa_prior(teams, strength=sp["elo_fifa"])
    elo = s5.compute_elo(matches, teams, fifa_prior=init)
    mu = float(train_feat["goals_for"].mean())
    gf, ga = goal_rates(train_feat, mu, sp["goals_pseudo"])
    return {
        "atk": {t: float(fit["attack"][idx[t]]) for t in teams},
        "def": {t: float(fit["defense"][idx[t]]) for t in teams},
        "elo": elo, "home_adv": fit["home_adv"], "rho": fit["rho"],
        "intercept": fit["intercept"], "mu": mu,
        "gf_rate": {t: gf.get(t, 1.0) for t in teams},
        "ga_rate": {t: ga.get(t, 1.0) for t in teams},
    }


# ----------------------------- scoring --------------------------------------
def rps_wdl(p_home, p_draw, p_away, gh, ga):
    a = [1, 0, 0] if gh > ga else ([0, 1, 0] if gh == ga else [0, 0, 1])
    p = [p_home, p_draw, p_away]
    cp = ca = s = 0.0
    for i in range(2):                  # r-1 = 2 cumulative terms
        cp += p[i]; ca += a[i]; s += (cp - ca) ** 2
    return s / 2.0


def sharpen(p_home, p_draw, p_away, temp):
    """Temperature transform on the W/D/L vector (CLAUDE.md §11 sharpening lever).
    temp<1 sharpens (favourites more confident), temp=1 is identity, temp>1 flattens.
    A post-hoc calibration knob — does NOT touch the goal model, only the final
    probability vector that RPS scores."""
    if temp == 1.0:
        return p_home, p_draw, p_away
    p = np.clip(np.array([p_home, p_draw, p_away], dtype=float), 1e-12, None) ** (1.0 / temp)
    p /= p.sum()
    return float(p[0]), float(p[1]), float(p[2])


def evaluate(ctx, test_matches, blend, chaos, gf_rate=None, ga_rate=None, temp=1.0):
    if gf_rate is not None:
        ctx = {**ctx, "gf_rate": gf_rate, "ga_rate": ga_rate}
    tot = 0.0
    for r in test_matches.itertuples(index=False):
        pred = s6.predict_match(ctx, r.home_team, r.away_team,
                                neutral=bool(r.neutral), blend=blend, chaos=chaos)
        ph, pdw, pa = sharpen(pred["p_home"], pred["p_draw"], pred["p_away"], temp)
        tot += rps_wdl(ph, pdw, pa, r.home_goals, r.away_goals)
    return tot / len(test_matches)


def fifa_baseline_rps(train_matches, test_matches, fifa_pts):
    """Naive baseline: multinomial logit of W/D/L on FIFA points diff + home."""
    mean_pts = float(np.mean(list(fifa_pts.values())))

    def feats(m):
        ph = m["home_team"].map(fifa_pts).fillna(mean_pts)
        pa = m["away_team"].map(fifa_pts).fillna(mean_pts)
        home = (~m["neutral"].astype(bool)).astype(float)
        return np.column_stack([(ph - pa).to_numpy() / 100.0, home.to_numpy()])

    def labels(m):
        return np.where(m["home_goals"] > m["away_goals"], 0,
                        np.where(m["home_goals"] == m["away_goals"], 1, 2))

    clf = LogisticRegression(max_iter=1000)
    clf.fit(feats(train_matches), labels(train_matches))
    proba = clf.predict_proba(feats(test_matches))
    classes = list(clf.classes_)
    y = labels(test_matches)
    tot = 0.0
    for p, cls in zip(proba, y):
        # reorder to [home, draw, away] regardless of class ordering
        ph = p[classes.index(0)] if 0 in classes else 0.0
        pd_ = p[classes.index(1)] if 1 in classes else 0.0
        pa = p[classes.index(2)] if 2 in classes else 0.0
        gh, ga = (1, 0) if cls == 0 else ((0, 0) if cls == 1 else (0, 1))
        tot += rps_wdl(ph, pd_, pa, gh, ga)
    return tot / len(test_matches)


# ----------------------------- tuning ---------------------------------------
PHASE_A = {"goals_pseudo": [3.0, 10.0, 20.0],
           "blend": [0.4, 0.7, 1.0],
           "chaos": [0.0, 0.05],
           # W/D/L sharpening temperature (CLAUDE.md §11). 1.0 = identity (must be
           # in the grid so the tuner can decline to sharpen); <1 sharpens.
           "temp": [1.0, 0.85, 0.7, 0.55]}
PHASE_B = {"fifa_weight": [0.6, 0.85, 0.95],
           "shrink": [8.0, 20.0, 40.0],
           "halflife": [365.0, 540.0, 900.0]}


def tune(fit_feat, val_matches, teams):
    """Pick constants minimising RPS on val_matches, fitting only on fit_feat.

    Phase A sweeps cheap prediction knobs on one fixed fit; Phase B does
    coordinate descent over strength knobs, refitting Dixon-Coles each step.
    """
    sp = default_sp(); pp = default_pp()
    ctx = fit_context(fit_feat, teams, sp)
    mu = ctx["mu"]

    best = {"rps": evaluate(ctx, val_matches, pp["blend"], pp["chaos"], temp=pp["temp"]),
            "blend": pp["blend"], "chaos": pp["chaos"], "goals_pseudo": sp["goals_pseudo"],
            "temp": pp["temp"]}
    for gp in PHASE_A["goals_pseudo"]:
        gf, ga = goal_rates(fit_feat, mu, gp)
        gf = {t: gf.get(t, 1.0) for t in teams}; ga = {t: ga.get(t, 1.0) for t in teams}
        for blend in PHASE_A["blend"]:
            for chaos in PHASE_A["chaos"]:
                for temp in PHASE_A["temp"]:
                    r = evaluate(ctx, val_matches, blend, chaos, gf, ga, temp=temp)
                    if r < best["rps"]:
                        best = {"rps": r, "blend": blend, "chaos": chaos,
                                "goals_pseudo": gp, "temp": temp}
    pp = {"blend": best["blend"], "chaos": best["chaos"], "temp": best["temp"]}
    sp["goals_pseudo"] = best["goals_pseudo"]

    best_rps = best["rps"]
    for key, vals in PHASE_B.items():
        local_best, local_rps = sp[key], best_rps
        for v in vals:
            if v == sp[key]:
                continue
            ctx_t = fit_context(fit_feat, teams, {**sp, key: v})
            r = evaluate(ctx_t, val_matches, pp["blend"], pp["chaos"], temp=pp["temp"])
            if r < local_rps:
                local_rps, local_best = r, v
        sp[key] = local_best; best_rps = local_rps
    return sp, pp


# ----------------------------- walk-forward ---------------------------------
def walk_forward(df, teams, fifa_pts):
    df = df.copy(); df["date"] = pd.to_datetime(df["date"])
    folds = []
    for origin in WF_ORIGINS:
        T = pd.Timestamp(origin)
        T_end = T + pd.DateOffset(months=WF_HORIZON_MONTHS)
        train_feat = df[df["date"] < T]
        test_feat = df[(df["date"] >= T) & (df["date"] < T_end)]
        if len(test_feat) == 0 or len(train_feat) == 0:
            print(f"[wf] origin {T.date()}: skipped (train={len(train_feat)}, "
                  f"test={len(test_feat)})")
            continue

        train_matches = s5.reconstruct_matches(train_feat)
        test_matches = s5.reconstruct_matches(test_feat)
        n_test = len(test_matches)

        base = fifa_baseline_rps(train_matches, test_matches, fifa_pts)

        # model at fixed Stage-5/6 default constants (no per-fold tuning)
        ctx_def = fit_context(train_feat, teams, default_sp())
        dp = default_pp()
        rps_def = evaluate(ctx_def, test_matches, dp["blend"], dp["chaos"])

        # model with constants tuned on the inner holdout [T-inner, T)
        T_inner = T - pd.DateOffset(months=WF_INNER_MONTHS)
        inner_fit = train_feat[train_feat["date"] < T_inner]
        inner_val = s5.reconstruct_matches(
            train_feat[(train_feat["date"] >= T_inner) & (train_feat["date"] < T)])
        if len(inner_val) >= MIN_INNER_VAL and len(inner_fit) > 0:
            sp, pp = tune(inner_fit, inner_val, teams)
            ctx_tuned = fit_context(train_feat, teams, sp)   # refit on FULL pool
            rps_tuned = evaluate(ctx_tuned, test_matches, pp["blend"], pp["chaos"],
                                 temp=pp["temp"])
            tuned_ok = True
        else:
            sp, pp = default_sp(), default_pp()
            rps_tuned = rps_def
            tuned_ok = False

        fold = {
            "origin": str(T.date()), "test_window": f"[{T.date()}, {T_end.date()})",
            "n_train": len(train_matches), "n_inner_val": len(inner_val), "n_test": n_test,
            "rps_baseline": base, "rps_default": rps_def, "rps_tuned": rps_tuned,
            "tuned_constants": {**sp, "blend_w": pp["blend"], "match_chaos": pp["chaos"],
                                "wdl_temp": pp["temp"]},
            "tuned": tuned_ok,
        }
        folds.append(fold)
        print(f"[wf] origin {T.date()}  test n={n_test:4d}  "
              f"baseline={base:.4f}  default={rps_def:.4f}  tuned={rps_tuned:.4f}"
              f"  [temp={pp['temp']}]"
              + ("" if tuned_ok else "  (inner-val too small; tuned=default)"))
    return folds


def _agg(folds, key):
    vals = np.array([f[key] for f in folds])
    ns = np.array([f["n_test"] for f in folds])
    return {"fold_mean": float(vals.mean()),
            "match_weighted": float((vals * ns).sum() / ns.sum())}


def run_walk_forward():
    df = pd.read_parquet(FEATURES)
    df["date"] = pd.to_datetime(df["date"])
    teams = sorted(set(df["team"]) | set(df["opponent"]))
    fifa = pd.read_csv(FIFA)
    fifa_pts = {canonical_team(t): p for t, p in zip(fifa["team"], fifa["points"])}

    print(f"[wf] walk-forward over origins {WF_ORIGINS}, "
          f"{WF_HORIZON_MONTHS}-month blocks, {len(teams)} teams\n")
    folds = walk_forward(df, teams, fifa_pts)
    if not folds:
        sys.exit("no usable folds")

    agg = {k: _agg(folds, k) for k in ["rps_baseline", "rps_default", "rps_tuned"]}
    bw = agg["rps_baseline"]["match_weighted"]
    report = {
        "method": "walk-forward (rolling origin, inner-holdout tuning)",
        "horizon_months": WF_HORIZON_MONTHS, "inner_months": WF_INNER_MONTHS,
        "folds": folds, "aggregate": agg,
        "skill_vs_baseline_pct": {
            "default": (bw - agg["rps_default"]["match_weighted"]) / bw * 100,
            "tuned": (bw - agg["rps_tuned"]["match_weighted"]) / bw * 100,
        },
    }
    WF_OUT.write_text(json.dumps(report, indent=2))

    print("\n================= STAGE 7 WALK-FORWARD RESULT =================")
    print(f"  {len(folds)} folds, out-of-sample RPS (lower is better)\n")
    print(f"  {'aggregate':<18}{'fold-mean':>11}{'match-wt':>11}")
    for k, label in [("rps_baseline", "FIFA baseline"),
                     ("rps_default", "model (default)"),
                     ("rps_tuned", "model (tuned)")]:
        print(f"  {label:<18}{agg[k]['fold_mean']:>11.4f}{agg[k]['match_weighted']:>11.4f}")
    print(f"\n  skill vs baseline (match-weighted):")
    print(f"    model default : {report['skill_vs_baseline_pct']['default']:+.1f}%")
    print(f"    model tuned   : {report['skill_vs_baseline_pct']['tuned']:+.1f}%")
    print(f"\n  report -> {WF_OUT}")
    return report


# ----------------------------- single split (reference) ---------------------
def run_single_split():
    df = pd.read_parquet(FEATURES)
    df["date"] = pd.to_datetime(df["date"])
    teams = sorted(set(df["team"]) | set(df["opponent"]))
    train_feat = df[df["date"] < CUTOFF]
    test_feat = df[df["date"] >= CUTOFF]
    train_matches = s5.reconstruct_matches(train_feat)
    test_matches = s5.reconstruct_matches(test_feat)
    fifa = pd.read_csv(FIFA)
    fifa_pts = {canonical_team(t): p for t, p in zip(fifa["team"], fifa["points"])}
    print(f"[ss] single split at {CUTOFF.date()}: train {len(train_matches)}, "
          f"test {len(test_matches)} (NOTE: tuner sees the test block — optimistic)")

    base = fifa_baseline_rps(train_matches, test_matches, fifa_pts)
    sp, pp = tune(train_feat, test_matches, teams)   # tunes on test => optimistic
    ctx = fit_context(train_feat, teams, sp)
    rps = evaluate(ctx, test_matches, pp["blend"], pp["chaos"])
    report = {"cutoff": str(CUTOFF.date()), "n_train": len(train_matches),
              "n_test": len(test_matches),
              "rps": {"baseline_fifa": base, "model_tuned": rps},
              "chosen": {**sp, "blend_w": pp["blend"], "match_chaos": pp["chaos"]},
              "note": "tuned on the test block — test-set-optimistic by construction."}
    SS_OUT.write_text(json.dumps(report, indent=2))
    print(f"[ss] baseline={base:.4f}  tuned={rps:.4f}  "
          f"({(base-rps)/base*100:+.1f}% vs baseline)  -> {SS_OUT}")
    return report


# ----------------------------- finals (xG) backtest -------------------------
# The qualifier walk-forward never exercises Stage 3: Sportradar has no
# coordinates, so those DC ratings are goals-fit. ONLY StatsBomb finals carry
# xG, so a held-out finals backtest is the one test that measures the xG work.
# Finals are tournament-clustered, so we roll the origin tournament-by-tournament.
FINALS_WINDOWS = [
    ("Euro2020",      "2021-06-01", "2021-08-01"),
    ("WC2022",        "2022-11-01", "2023-01-01"),
    ("AFCON2023",     "2024-01-01", "2024-03-01"),
    ("Copa+Euro2024", "2024-06-01", "2024-08-01"),
]
FINALS_INFORMATIVE_FRAC = 0.6   # >= this share of test teams with prior finals xG


def _score_neutral(ctx, matches, blend, chaos, neutral):
    mm = matches.copy()
    mm["neutral"] = neutral
    return evaluate(ctx, mm, blend, chaos)


def run_finals():
    df = pd.read_parquet(FEATURES)
    df["date"] = pd.to_datetime(df["date"])
    teams = sorted(set(df["team"]) | set(df["opponent"]))
    fifa = pd.read_csv(FIFA)
    fifa_pts = {canonical_team(t): p for t, p in zip(fifa["team"], fifa["points"])}
    finals = df[df["source"] == "statsbomb"]

    print("[fin] held-out finals backtest (exercises Stage 3 xG via xG-fit DC)\n")
    folds = []
    for name, a, b in FINALS_WINDOWS:
        T, T_end = pd.Timestamp(a), pd.Timestamp(b)
        train_feat = df[df["date"] < T]
        test_feat = finals[(finals["date"] >= T) & (finals["date"] < T_end)]
        if len(test_feat) == 0 or len(train_feat) == 0:
            continue
        train_matches = s5.reconstruct_matches(train_feat)
        test_matches = s5.reconstruct_matches(test_feat)
        test_teams = set(test_matches.home_team) | set(test_matches.away_team)
        prior_finals_teams = set(finals[finals["date"] < T]["team"])
        seen_fin = len(test_teams & prior_finals_teams)
        frac = seen_fin / len(test_teams)
        informative = frac >= FINALS_INFORMATIVE_FRAC

        # fair comparison: neutral venue for both model and baseline
        test_neu = test_matches.copy(); test_neu["neutral"] = True
        base = fifa_baseline_rps(train_matches, test_neu, fifa_pts)

        ctx = fit_context(train_feat, teams, default_sp())
        dp = default_pp()
        rps_def = _score_neutral(ctx, test_matches, dp["blend"], dp["chaos"], True)
        rps_dc = _score_neutral(ctx, test_matches, 1.0, 0.0, True)   # pure xG-DC
        rps_rec = evaluate(ctx, test_matches, dp["blend"], dp["chaos"])  # as-recorded venue

        fold = {
            "name": name, "window": f"[{a}, {b})",
            "n_train": len(train_matches), "n_test": len(test_matches),
            "n_test_teams": len(test_teams), "seen_finals": seen_fin,
            "finals_overlap_frac": round(frac, 2), "xg_informative": informative,
            "rps_baseline": base, "rps_default": rps_def, "rps_pure_dc": rps_dc,
            "rps_default_recorded_venue": rps_rec,
        }
        folds.append(fold)
        flag = "xG-informative" if informative else "prior-dominated"
        print(f"[fin] {name:14} test n={len(test_matches):3d}  "
              f"overlap {seen_fin}/{len(test_teams)} ({flag})  "
              f"baseline={base:.4f}  model={rps_def:.4f}  pureDC={rps_dc:.4f}")

    def agg(sel, key):
        s = [f for f in folds if sel(f)]
        if not s:
            return None
        v = np.array([f[key] for f in s]); n = np.array([f["n_test"] for f in s])
        return {"fold_mean": float(v.mean()),
                "match_weighted": float((v * n).sum() / n.sum()),
                "n_folds": len(s), "n_matches": int(n.sum())}

    keys = ["rps_baseline", "rps_default", "rps_pure_dc"]
    aggregate = {
        "all_folds": {k: agg(lambda f: True, k) for k in keys},
        "xg_informative_only": {k: agg(lambda f: f["xg_informative"], k) for k in keys},
    }
    report = {"method": "held-out finals (tournament rolling-origin), neutral venue",
              "folds": folds, "aggregate": aggregate}
    (PROC / "stage7_finals.json").write_text(json.dumps(report, indent=2))

    print("\n================= FINALS BACKTEST (xG model) =================")
    for scope, label in [("all_folds", "ALL 4 folds"),
                         ("xg_informative_only", "xG-INFORMATIVE folds only")]:
        ag = aggregate[scope]
        if ag["rps_baseline"] is None:
            continue
        bw = ag["rps_baseline"]["match_weighted"]
        dw = ag["rps_default"]["match_weighted"]
        cw = ag["rps_pure_dc"]["match_weighted"]
        nf = ag["rps_baseline"]["n_folds"]; nm = ag["rps_baseline"]["n_matches"]
        print(f"\n  {label}  ({nf} folds, {nm} matches) — match-weighted OOS RPS:")
        print(f"    FIFA baseline       : {bw:.4f}")
        print(f"    model (blend={s6.BLEND_W})     : {dw:.4f}   ({(bw-dw)/bw*100:+.1f}%)")
        print(f"    model (pure xG-DC)  : {cw:.4f}   ({(bw-cw)/bw*100:+.1f}%)")
    print(f"\n  report -> {PROC / 'stage7_finals.json'}")
    return report


def main():
    ap = argparse.ArgumentParser(description="Stage 07 backtest")
    ap.add_argument("--single", action="store_true",
                    help="run the reference single-split backtest instead")
    ap.add_argument("--finals", action="store_true",
                    help="run the held-out finals (xG) backtest")
    args = ap.parse_args()
    if args.single:
        run_single_split()
    elif args.finals:
        run_finals()
    else:
        run_walk_forward()


if __name__ == "__main__":
    main()
