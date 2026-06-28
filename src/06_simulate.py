"""
Stage 06 — Simulation  [StatsBomb + Sportradar ratings]

Two modes (CLAUDE.md §6):

  SINGLE MATCH -> CLOSED FORM. lambda_home/away come from the Dixon-Coles
  ratings blended with a goals-ratio expectation (the tunable xG/goals blend,
  CLAUDE.md §8). The scoreline distribution is the outer product of the two
  marginal goal PMFs WITH the DC low-score correction — exact and instant, no
  Monte Carlo. Overdispersion (MATCH_CHAOS) is applied closed-form via a
  Negative-Binomial marginal (chaos=0 => exact Poisson), so it still moves the
  W/D/L and can be tuned on single-match RPS in Stage 7.

  TOURNAMENT -> MONTE CARLO (~20k) over groups + knockouts, RNG seeded and the
  seed logged. Lower-rated teams get extra goal variance so upsets occur.

Tunable knobs (NOT hardcoded magic — swept in Stage 7 against RPS):
  - BLEND_W    : weight on the xG/DC model vs the goals-ratio model.
  - MATCH_CHAOS: marginal overdispersion / upset variance.

lambda_home = blend * lambda_dc + (1-blend) * lambda_goalsratio
  lambda_dc        = exp(intercept + atk_h - def_a + home_adv * home_active)
  lambda_goalsratio= mu * (gf_rate_h) * (ga_rate_a) * home_mult

xG-aware blend default: when `blend` is not given, it is auto-selected per match
(see effective_blend) — PURE Dixon-Coles (blend=1.0) when BOTH sides carry
coordinate xG (StatsBomb finals teams), else the blended BLEND_W for the
qualifier / no-xG path. This is the one robust finding from the Stage-7 finals
backtest: the goals-ratio blend consistently HURTS once xG is present, but still
helps where there is no xG to lean on. An explicit blend= argument overrides it.

Input:  data/processed/team_strength.parquet, team_match_features.parquet,
        strength_params.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson, nbinom

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
STRENGTH = PROC / "team_strength.parquet"
FEATURES = PROC / "team_match_features.parquet"
PARAMS = PROC / "strength_params.json"

# --- TUNABLE (placeholder defaults; swept in Stage 7) ---
BLEND_W = 0.7          # xG/DC model weight; (1-BLEND_W) on goals-ratio model
MATCH_CHAOS = 0.0      # marginal overdispersion (0 = exact DC-Poisson)
GOALS_RATE_PSEUDO = 10.0   # EB shrink of goals-ratio rates toward league average
GOALS_RATE_CAP = 2.0       # hard cap so silo thrashings can't dominate
# --- structural ---
MAX_GOALS = 12         # scoreline grid truncation
UPSET_VAR = 0.6        # tournament: extra dispersion per 400 Elo of deficit
DEFAULT_SEED = 20260611


# ----------------------------- model context --------------------------------
def load_context():
    s = pd.read_parquet(STRENGTH).set_index("team")
    params = json.loads(PARAMS.read_text())["fitted"]
    f = pd.read_parquet(FEATURES)
    mu = float(f["goals_for"].mean())
    # Empirical-Bayes shrink each team's goals-for/against rate toward the league
    # average by match count, so few-match silo thrashings (e.g. Norway's 4.6/game
    # vs minnows) don't inflate the goals-ratio term. Pseudo-count is tunable.
    n = f.groupby("team").size()
    sgf = f.groupby("team")["goals_for"].sum()
    sga = f.groupby("team")["goals_against"].sum()
    b = GOALS_RATE_PSEUDO
    gf_rate = (((sgf + b * mu) / (n + b)) / mu).clip(0.3, GOALS_RATE_CAP)
    ga_rate = (((sga + b * mu) / (n + b)) / mu).clip(0.3, GOALS_RATE_CAP)
    ctx = {
        "atk": s["attack"].to_dict(),
        "def": s["defense"].to_dict(),
        "elo": s["elo"].to_dict(),
        "home_adv": float(params["home_adv"]),
        "rho": float(params["rho"]),
        "intercept": float(params["intercept"]),
        "mu": mu,
        "gf_rate": gf_rate.to_dict(),
        "ga_rate": ga_rate.to_dict(),
    }
    # which teams carry coordinate xG (appeared in a StatsBomb finals match) —
    # drives the xG-aware pure-DC blend default.
    xg_teams = set(f.loc[f["xg_for"].notna(), "team"])
    ctx["has_xg"] = {t: (t in xg_teams) for t in s.index}
    return ctx


def effective_blend(ctx, home, away, blend):
    """Resolve the xG/goals blend for one match.

    Explicit blend wins. Otherwise auto-select: PURE Dixon-Coles (1.0) when BOTH
    sides carry coordinate xG (StatsBomb finals teams) — the Stage-7 finals
    backtest showed the goals-ratio blend consistently hurts once xG is present —
    else the blended BLEND_W for the qualifier / no-xG path, where the goals-ratio
    term adds signal because the DC ratings there are goals-fit.
    """
    if blend is not None:
        return blend
    hx = ctx.get("has_xg")
    if hx and hx.get(home, False) and hx.get(away, False):
        return 1.0
    return BLEND_W


def lambdas(ctx, home, away, neutral=True, blend=None):
    """Blended expected goals for both sides (xG-aware blend default)."""
    blend = effective_blend(ctx, home, away, blend)
    ha = 0.0 if neutral else ctx["home_adv"]
    dc_h = np.exp(ctx["intercept"] + ctx["atk"][home] - ctx["def"][away] + ha)
    dc_a = np.exp(ctx["intercept"] + ctx["atk"][away] - ctx["def"][home])
    home_mult = np.exp(0.0 if neutral else ctx["home_adv"])
    gr_h = ctx["mu"] * ctx["gf_rate"][home] * ctx["ga_rate"][away] * home_mult
    gr_a = ctx["mu"] * ctx["gf_rate"][away] * ctx["ga_rate"][home]
    lh = blend * dc_h + (1 - blend) * gr_h
    la = blend * dc_a + (1 - blend) * gr_a
    return float(lh), float(la)


def marginal_pmf(lam, chaos, n=MAX_GOALS):
    """Goal-count PMF over 0..n: Poisson if chaos==0, else Negative-Binomial
    with var = lam + chaos*lam^2 (overdispersion)."""
    k = np.arange(n + 1)
    if chaos <= 0:
        p = poisson.pmf(k, lam)
    else:
        r = 1.0 / chaos                      # size; var = lam + lam^2/r
        prob = r / (r + lam)
        p = nbinom.pmf(k, r, prob)
    p[-1] += max(0.0, 1.0 - p.sum())          # fold the truncated tail into n
    return p


def score_grid(ctx, lh, la, chaos=MATCH_CHAOS):
    """Outer-product scoreline grid with the Dixon-Coles low-score correction."""
    ph = marginal_pmf(lh, chaos)
    pa = marginal_pmf(la, chaos)
    grid = np.outer(ph, pa)
    rho = ctx["rho"]
    grid[0, 0] *= 1.0 - lh * la * rho
    grid[0, 1] *= 1.0 + lh * rho
    grid[1, 0] *= 1.0 + la * rho
    grid[1, 1] *= 1.0 - rho
    grid = np.clip(grid, 0.0, None)
    grid /= grid.sum()
    return grid


def summarize(grid):
    n = grid.shape[0] - 1
    p_home = np.tril(grid, -1).sum()    # home goals > away goals
    p_draw = np.trace(grid)
    p_away = np.triu(grid, 1).sum()
    i, j = np.unravel_index(np.argmax(grid), grid.shape)
    idx = np.arange(n + 1)
    xg_home = float((grid.sum(axis=1) * idx).sum())
    xg_away = float((grid.sum(axis=0) * idx).sum())
    return {
        "p_home": float(p_home), "p_draw": float(p_draw), "p_away": float(p_away),
        "most_likely": (int(i), int(j)), "ml_prob": float(grid[i, j]),
        "xg_home": xg_home, "xg_away": xg_away,
    }


def predict_match(ctx, home, away, neutral=True, blend=None, chaos=MATCH_CHAOS):
    eff = effective_blend(ctx, home, away, blend)
    lh, la = lambdas(ctx, home, away, neutral, eff)
    grid = score_grid(ctx, lh, la, chaos)
    out = summarize(grid)
    out.update({"home": home, "away": away, "neutral": neutral,
                "lambda_home": lh, "lambda_away": la, "blend": eff, "grid": grid})
    return out


def print_prediction(r, top=7):
    print(f"\n=== {r['home']} vs {r['away']}  "
          f"({'neutral' if r['neutral'] else r['home']+' at home'}) ===")
    print(f"  expected goals : {r['home']} {r['lambda_home']:.2f}  -  "
          f"{r['lambda_away']:.2f} {r['away']}")
    print(f"  W / D / L      : {r['p_home']*100:5.1f}%  {r['p_draw']*100:5.1f}%  "
          f"{r['p_away']*100:5.1f}%   ({r['home']} / draw / {r['away']})")
    ml = r["most_likely"]
    print(f"  most likely    : {r['home']} {ml[0]}-{ml[1]} {r['away']}  "
          f"({r['ml_prob']*100:.1f}%)")
    print(f"\n  scoreline grid (rows={r['home']} goals, cols={r['away']} goals, %):")
    g = r["grid"]
    header = "        " + "".join(f"{j:>6}" for j in range(top))
    print(header)
    for i in range(top):
        row = "".join(f"{g[i, j]*100:6.2f}" for j in range(top))
        print(f"   {i:>3} |{row}")


# ----------------------------- tournament MC --------------------------------
def _sample_goals(rng, lam, chaos):
    if chaos <= 0:
        return rng.poisson(lam)
    r = 1.0 / chaos
    prob = r / (r + lam)
    return rng.negative_binomial(r, prob)


def simulate_match_mc(ctx, rng, home, away, neutral=True, knockout=False,
                      blend=None, chaos=MATCH_CHAOS):
    lh, la = lambdas(ctx, home, away, neutral, blend)
    # weaker side gets extra variance -> more upsets
    eh, ea = ctx["elo"][home], ctx["elo"][away]
    ch_h = chaos * (1 + UPSET_VAR * max(0.0, (ea - eh) / 400.0))
    ch_a = chaos * (1 + UPSET_VAR * max(0.0, (eh - ea) / 400.0))
    gh = _sample_goals(rng, lh, ch_h)
    ga = _sample_goals(rng, la, ch_a)
    if gh > ga:
        return home, gh, ga
    if ga > gh:
        return away, gh, ga
    if knockout:  # resolve draw by Elo-weighted coin (ET/penalties proxy)
        p_home = 1.0 / (1.0 + 10 ** ((ea - eh) / 400.0))
        return (home if rng.random() < p_home else away), gh, ga
    return None, gh, ga  # group-stage draw


def simulate_group(ctx, rng, teams):
    pts = {t: 0 for t in teams}
    gd = {t: 0 for t in teams}
    for i in range(len(teams)):
        for j in range(i + 1, len(teams)):
            w, gh, ga = simulate_match_mc(ctx, rng, teams[i], teams[j], neutral=True)
            gd[teams[i]] += gh - ga
            gd[teams[j]] += ga - gh
            if w is None:
                pts[teams[i]] += 1; pts[teams[j]] += 1
            else:
                pts[w] += 3
    rank = sorted(teams, key=lambda t: (pts[t], gd[t], rng.random()), reverse=True)
    return rank  # standings order


def simulate_tournament(ctx, groups, n_sims=20000, seed=DEFAULT_SEED):
    """Groups (top 2 advance) -> single-elim knockout. Returns advancement /
    title probabilities. RNG seeded; seed is returned for logging."""
    rng = np.random.default_rng(seed)
    teams = [t for g in groups for t in g]
    champ = {t: 0 for t in teams}
    finalist = {t: 0 for t in teams}
    for _ in range(n_sims):
        qualifiers = []
        for g in groups:
            standings = simulate_group(ctx, rng, g)
            qualifiers.append(standings[:2])  # winner, runner-up
        # seed knockout: A1 vs B2, B1 vs A2, ... (cross pairing)
        bracket = []
        for a in range(0, len(qualifiers), 2):
            if a + 1 < len(qualifiers):
                bracket += [qualifiers[a][0], qualifiers[a + 1][1],
                            qualifiers[a + 1][0], qualifiers[a][1]]
            else:
                bracket += qualifiers[a]
        round_teams = bracket
        final_pair = None
        while len(round_teams) > 1:
            nxt = []
            for a in range(0, len(round_teams), 2):
                w, _, _ = simulate_match_mc(ctx, rng, round_teams[a],
                                            round_teams[a + 1], neutral=True,
                                            knockout=True)
                nxt.append(w)
            if len(round_teams) == 2:
                final_pair = round_teams
            round_teams = nxt
        if final_pair:
            for t in final_pair:
                finalist[t] += 1
        champ[round_teams[0]] += 1
    res = pd.DataFrame({
        "team": teams,
        "p_title": [champ[t] / n_sims for t in teams],
        "p_final": [finalist[t] / n_sims for t in teams],
    }).sort_values("p_title", ascending=False).reset_index(drop=True)
    return res, seed


def main():
    ctx = load_context()
    print(f"[06_simulate] loaded {len(ctx['atk'])} teams | "
          f"BLEND_W={BLEND_W} MATCH_CHAOS={MATCH_CHAOS} "
          f"(home_adv={ctx['home_adv']:.3f}, rho={ctx['rho']:.3f})")

    # --- single-match closed form: France vs Brazil (neutral WC venue) ---
    r = predict_match(ctx, "France", "Brazil", neutral=True)
    print_prediction(r)
    print(f"  blend used     : {r['blend']:.2f}  "
          f"({'pure DC — both sides have xG' if r['blend'] == 1.0 else 'blended (no xG)'})")
    print(f"\n  grid sums to {r['grid'].sum():.6f} (sanity: ~1.0)")

    # --- tournament MC engine: compact illustrative demo (NOT the official draw) ---
    groups = [  # illustrative pots (one strong seed each), not the official draw
        ["France", "Brazil", "Croatia", "South Korea"],
        ["Spain", "Germany", "Uruguay", "Senegal"],
        ["Argentina", "Netherlands", "Morocco", "Australia"],
        ["England", "Portugal", "Japan", "Norway"],
    ]
    res, seed = simulate_tournament(ctx, groups, n_sims=20000, seed=DEFAULT_SEED)
    print(f"\n=== Tournament MC demo (16 teams, 20k sims, seed={seed}) ===")
    print("  NOTE: illustrative groups, not the official 2026 draw.")
    print(res.head(10).assign(
        p_title=lambda d: (d.p_title * 100).round(1),
        p_final=lambda d: (d.p_final * 100).round(1)).to_string(index=False))

    # cross-seed stability check
    res2, _ = simulate_tournament(ctx, groups, n_sims=20000, seed=DEFAULT_SEED + 1)
    merged = res.merge(res2, on="team", suffixes=("", "_2"))
    max_drift = (merged.p_title - merged.p_title_2).abs().max()
    print(f"  cross-seed max |delta p_title| = {max_drift*100:.2f}%  (stable if small)")


if __name__ == "__main__":
    main()
