"""
Stage 05 — Strength ratings  [StatsBomb + Sportradar]

Three ratings on team_match_features.parquet:

  (1) International Elo, updated chronologically across ALL matches/competitions
      so qualifiers and tournament finals share one cross-competition scale
      (CLAUDE.md §6 — Elo, NOT tempo). Home bonus applies only at non-neutral
      venues. FIFA rank may seed initial Elo as a PRIOR only (pluggable; no rank
      file is present yet, so all teams start at 1500).

  (2) Dixon-Coles attack/defense + global home advantage + low-score rho, by
      weighted MLE. Target = xG where available (StatsBomb), goals elsewhere
      (Sportradar). Continuous-Poisson density handles non-integer xG; the rho
      low-score correction is evaluated on the realised integer goals.

  (3) Shrinkage toward priors built from the Stage 4 features: each team's
      attack/defense is pulled (ridge) toward an empirical-Bayes for/against
      rate (pseudo-count alpha), so few-match teams collapse toward the average
      team instead of overfitting a fluke result.

Exponential TIME-DECAY weights recent matches more (Dixon & Coles 1997). The
decay rate is a PARAMETER, deliberately NOT hardcoded as a magic constant — it,
the shrink strength, and the EB pseudo-count are tuned by the Stage 7 backtest
against RPS. The placeholder defaults below are starting points only.

No tempo / seconds-between-shots difficulty factor (CLAUDE.md §6/§9).

Input:  data/processed/team_match_features.parquet
Output: data/processed/team_strength.parquet   (attack, defense, home_adv, elo
        per team) + data/processed/strength_params.json (fit + tunable knobs).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.optimize import minimize

from team_aliases import canonical_team

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FEATURES = PROC / "team_match_features.parquet"
OUT = PROC / "team_strength.parquet"
PARAMS_OUT = PROC / "strength_params.json"
FIFA_RANKING = ROOT / "data" / "raw" / "fifa_ranking_2026-06-11.csv"

# --- TUNABLE knobs: placeholder defaults, to be swept in Stage 7 (NOT magic) ---
DECAY_HALFLIFE_DAYS = 540.0    # ~18 months; recency weighting half-life
SHRINK_STRENGTH = 20.0         # ridge pull of attack/defense toward the prior
PRIOR_PSEUDOCOUNT = 5.0        # empirical-Bayes pseudo-matches for the feature prior
ELO_K = 30.0                   # Elo update size
ELO_HOME_ADV = 60.0            # Elo points for a non-neutral home side
FIFA_PRIOR_STRENGTH = 1.0      # how strongly FIFA rank anchors initial Elo (0=off)
DC_FIFA_PRIOR_WEIGHT = 0.85    # FIFA vs feature blend in the DC attack/def prior
DC_PRIOR_GAIN = 0.40           # log-rating units per 1 SD of FIFA strength
ELO_BASE = 1500.0              # Elo scale centre
# --- fixed identifiability constant (a constraint, not a tunable number) ---
GAUGE = 100.0                  # pins sum(attack)=sum(defense)=0


def fifa_ad_prior(teams, gain=DC_PRIOR_GAIN):
    """FIFA-implied attack/defense prior: a stronger nation (higher FIFA points)
    should both score more and concede less, so its standardized FIFA strength
    z maps symmetrically to an attack and a defense prior (gain * z each).
    This anchors the DC ratings across confederations the way the Elo prior does.
    """
    fifa = pd.read_csv(FIFA_RANKING)
    pts = {canonical_team(t): p for t, p in zip(fifa["team"], fifa["points"])}
    vals = np.array([pts.get(t, np.nan) for t in teams], dtype=float)
    have = ~np.isnan(vals)
    mean = vals[have].mean()
    std = vals[have].std()
    z = np.where(have, (vals - mean) / std, 0.0)
    z = np.nan_to_num(z)
    return gain * z, gain * z  # (attack_prior, defense_prior)


def load_fifa_prior(teams, strength=FIFA_PRIOR_STRENGTH, base=ELO_BASE):
    """FIFA-ranking points -> initial Elo, centred on my teams and scaled by
    `strength` (the tunable confederation-anchoring knob; 0 = no prior).

    FIFA points are already on an Elo-like scale, so they seed Elo directly:
    init_i = base + strength * (points_i - mean_points_over_my_teams).
    """
    fifa = pd.read_csv(FIFA_RANKING)
    pts = {canonical_team(t): p for t, p in zip(fifa["team"], fifa["points"])}
    have = [t for t in teams if t in pts]
    centre = float(np.mean([pts[t] for t in have])) if have else base
    init = {}
    for t in teams:
        p = pts.get(t, centre)  # unmatched team -> neutral (no nudge)
        init[t] = base + strength * (p - centre)
    return init, len(have)


def reconstruct_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Two team-rows per match -> one match-row (home/away)."""
    h = df[df.home_away == "home"]
    a = df[df.home_away == "away"]
    m = h.merge(a, on="match_id", suffixes=("_h", "_a"))
    out = pd.DataFrame({
        "date": m["date_h"],
        "home_team": m["team_h"],
        "away_team": m["team_a"],
        "home_goals": m["goals_for_h"].astype(float),
        "away_goals": m["goals_for_a"].astype(float),
        "home_xg": m["xg_for_h"],
        "away_xg": m["xg_for_a"],
        "neutral": m["neutral_h"].astype(bool),
    }).sort_values("date").reset_index(drop=True)
    out["has_xg"] = out["home_xg"].notna() & out["away_xg"].notna()
    # modelling target: xG when present, else goals
    out["home_target"] = np.where(out["has_xg"], out["home_xg"], out["home_goals"])
    out["away_target"] = np.where(out["has_xg"], out["away_xg"], out["away_goals"])
    return out


def compute_elo(matches, teams, k=ELO_K, hfa=ELO_HOME_ADV, fifa_prior=None):
    """Chronological international Elo across all competitions."""
    rating = {t: (fifa_prior.get(t, 1500.0) if fifa_prior else 1500.0) for t in teams}
    for r in matches.itertuples(index=False):
        rh, ra = rating[r.home_team], rating[r.away_team]
        home_bonus = 0.0 if r.neutral else hfa
        exp_h = 1.0 / (1.0 + 10 ** ((ra - rh - home_bonus) / 400.0))
        if r.home_goals > r.away_goals:
            res_h = 1.0
        elif r.home_goals < r.away_goals:
            res_h = 0.0
        else:
            res_h = 0.5
        gd = abs(r.home_goals - r.away_goals)
        g = 1.0 if gd <= 1 else (1.5 if gd == 2 else (11 + gd) / 8.0)  # margin mult
        delta = k * g * (res_h - exp_h)
        rating[r.home_team] = rh + delta
        rating[r.away_team] = ra - delta
    return rating


def build_priors(df, teams, alpha=PRIOR_PSEUDOCOUNT):
    """Empirical-Bayes attack/defense priors from Stage 4 for/against rates."""
    tgt_for = df["xg_for"].fillna(df["goals_for"]).astype(float)
    tgt_against = df["xg_against"].fillna(df["goals_against"]).astype(float)
    overall = float(pd.concat([tgt_for, tgt_against]).mean())

    g = pd.DataFrame({"team": df["team"], "f": tgt_for, "a": tgt_against})
    agg = g.groupby("team").agg(n=("f", "size"), sf=("f", "sum"), sa=("a", "sum"))
    eb_for = (agg["sf"] + alpha * overall) / (agg["n"] + alpha)
    eb_against = (agg["sa"] + alpha * overall) / (agg["n"] + alpha)
    prior_attack = np.log(eb_for / overall)
    prior_defense = np.log(overall / eb_against)
    prior_attack -= prior_attack.mean()
    prior_defense -= prior_defense.mean()

    idx = {t: i for i, t in enumerate(teams)}
    pa = np.zeros(len(teams)); pd_ = np.zeros(len(teams)); n = np.zeros(len(teams))
    for t in teams:
        pa[idx[t]] = prior_attack.get(t, 0.0)
        pd_[idx[t]] = prior_defense.get(t, 0.0)
        n[idx[t]] = agg["n"].get(t, 0)
    return pa, pd_, n, overall


def fit_dixon_coles(matches, teams, prior_attack, prior_defense, overall,
                    halflife_days=DECAY_HALFLIFE_DAYS,
                    shrink=SHRINK_STRENGTH):
    T = len(teams)
    idx = {t: i for i, t in enumerate(teams)}
    hi = matches["home_team"].map(idx).to_numpy()
    ai = matches["away_team"].map(idx).to_numpy()
    ht = matches["home_target"].to_numpy(float)
    at = matches["away_target"].to_numpy(float)
    hg = matches["home_goals"].to_numpy(float)
    ag = matches["away_goals"].to_numpy(float)
    home_active = (~matches["neutral"].to_numpy(bool)).astype(float)

    decay = np.log(2.0) / halflife_days
    age = (matches["date"].max() - matches["date"]).dt.days.to_numpy(float)
    w = np.exp(-decay * age)

    glh = gammaln(ht + 1.0)
    gla = gammaln(at + 1.0)

    def log_tau(lh, la, rho):
        t = np.ones_like(lh)
        m00 = (hg == 0) & (ag == 0); t[m00] = 1.0 - lh[m00] * la[m00] * rho
        m01 = (hg == 0) & (ag == 1); t[m01] = 1.0 + lh[m01] * rho
        m10 = (hg == 1) & (ag == 0); t[m10] = 1.0 + la[m10] * rho
        m11 = (hg == 1) & (ag == 1); t[m11] = 1.0 - rho
        return np.log(np.clip(t, 1e-10, None))

    def nll(p):
        attack = p[:T]; defense = p[T:2 * T]
        home_adv, rho, intercept = p[2 * T], p[2 * T + 1], p[2 * T + 2]
        lh = np.exp(np.clip(intercept + attack[hi] - defense[ai]
                            + home_adv * home_active, -6, 4))
        la = np.exp(np.clip(intercept + attack[ai] - defense[hi], -6, 4))
        ll = w * (ht * np.log(lh) - lh - glh
                  + at * np.log(la) - la - gla
                  + log_tau(lh, la, rho))
        pen = GAUGE * (attack.sum() ** 2 + defense.sum() ** 2)
        pen += shrink * (np.sum((attack - prior_attack) ** 2)
                         + np.sum((defense - prior_defense) ** 2))
        return -ll.sum() + pen

    x0 = np.concatenate([prior_attack, prior_defense,
                         [0.25, 0.0, np.log(overall)]])
    bounds = ([(-3, 3)] * T + [(-3, 3)] * T
              + [(-1.0, 1.0), (-0.15, 0.15), (-2.0, 1.5)])
    res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 5000, "maxfun": 500000,
                            "ftol": 1e-10, "gtol": 1e-7})

    p = res.x
    attack = p[:T] - p[:T].mean()
    defense = p[T:2 * T] - p[T:2 * T].mean()
    return {
        "attack": attack, "defense": defense,
        "home_adv": float(p[2 * T]), "rho": float(p[2 * T + 1]),
        "intercept": float(p[2 * T + 2]), "converged": bool(res.success),
        "nll": float(res.fun),
    }


def main():
    df = pd.read_parquet(FEATURES)
    matches = reconstruct_matches(df)
    teams = sorted(set(matches.home_team) | set(matches.away_team))
    print(f"[05_strength] {len(matches)} matches, {len(teams)} teams "
          f"({int(matches.has_xg.sum())} with xG, {int((~matches.has_xg).sum())} goals-only)")

    fifa_init, n_matched = load_fifa_prior(teams)
    print(f"[05_strength] FIFA prior: {n_matched}/{len(teams)} teams anchored "
          f"(strength={FIFA_PRIOR_STRENGTH})")
    elo = compute_elo(matches, teams, fifa_prior=fifa_init)

    # DC attack/defense prior = blend of EB feature prior and FIFA-implied prior,
    # so few-match / confederation-silo teams are anchored to FIFA strength.
    eb_pa, eb_pd, n, overall = build_priors(df, teams)
    fa, fd = fifa_ad_prior(teams)
    w = DC_FIFA_PRIOR_WEIGHT
    pa = (1 - w) * eb_pa + w * fa
    pdf = (1 - w) * eb_pd + w * fd
    pa -= pa.mean(); pdf -= pdf.mean()
    print(f"[05_strength] DC prior: FIFA weight={w}, shrink={SHRINK_STRENGTH}")
    fit = fit_dixon_coles(matches, teams, pa, pdf, overall, shrink=SHRINK_STRENGTH)
    print(f"[05_strength] DC fit converged={fit['converged']}  "
          f"home_adv={fit['home_adv']:.3f}  rho={fit['rho']:.3f}  "
          f"intercept={fit['intercept']:.3f}")

    out = pd.DataFrame({
        "team": teams,
        "n_matches": n.astype(int),
        "elo": [elo[t] for t in teams],
        "attack": fit["attack"],
        "defense": fit["defense"],
        "home_adv": fit["home_adv"],           # global venue term (per CLAUDE.md §6)
        "prior_attack": pa,
        "prior_defense": pdf,
    })
    out["overall_dc"] = out["attack"] + out["defense"]   # both higher = better
    out = out.sort_values("elo", ascending=False).reset_index(drop=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)

    params = {
        "tunable_for_stage7": {
            "decay_halflife_days": DECAY_HALFLIFE_DAYS,
            "shrink_strength": SHRINK_STRENGTH,
            "prior_pseudocount": PRIOR_PSEUDOCOUNT,
            "elo_k": ELO_K, "elo_home_adv": ELO_HOME_ADV,
            "fifa_prior_strength": FIFA_PRIOR_STRENGTH,
            "dc_fifa_prior_weight": DC_FIFA_PRIOR_WEIGHT,
            "dc_prior_gain": DC_PRIOR_GAIN,
        },
        "fifa_prior_source": FIFA_RANKING.name,
        "fitted": {"home_adv": fit["home_adv"], "rho": fit["rho"],
                   "intercept": fit["intercept"], "overall_rate": overall,
                   "converged": fit["converged"]},
        "note": "decay/shrink/pseudocount are placeholders to be swept in Stage 7.",
    }
    PARAMS_OUT.write_text(json.dumps(params, indent=2))
    print(f"[05_strength] wrote {len(out)} teams -> {OUT}")
    print(f"[05_strength] params -> {PARAMS_OUT}")

    show = out.head(20)[["team", "n_matches", "elo", "attack", "defense",
                         "home_adv", "overall_dc"]].copy()
    show.index = np.arange(1, len(show) + 1)
    print("\n=== Top 20 teams by Elo (cross-competition scale) ===")
    print(show.round({"elo": 0, "attack": 3, "defense": 3, "home_adv": 3,
                      "overall_dc": 3}).to_string())


if __name__ == "__main__":
    main()
