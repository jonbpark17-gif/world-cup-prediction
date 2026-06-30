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

import sys
import json
import argparse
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
ET_FRACTION = 30.0 / 90.0   # extra time is 30 min -> scale the 90-min lambda down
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


def dc_joint_grid(ctx, lh, la, chaos_home=MATCH_CHAOS, chaos_away=None, n=MAX_GOALS):
    """Joint scoreline grid (rows = home goals, cols = away goals) with the
    Dixon-Coles low-score correction. Marginals may carry SEPARATE overdispersion
    per side (chaos_home/away) — the per-match Monte Carlo uses this for the
    lower-rated-team upset variance; the closed form passes one symmetric chaos.
    Both the closed form and the MC sample/integrate THIS grid, so they agree."""
    if chaos_away is None:
        chaos_away = chaos_home
    ph = marginal_pmf(lh, chaos_home, n)
    pa = marginal_pmf(la, chaos_away, n)
    grid = np.outer(ph, pa)
    rho = ctx["rho"]
    grid[0, 0] *= 1.0 - lh * la * rho
    grid[0, 1] *= 1.0 + lh * rho
    grid[1, 0] *= 1.0 + la * rho
    grid[1, 1] *= 1.0 - rho
    grid = np.clip(grid, 0.0, None)
    grid /= grid.sum()
    return grid


def score_grid(ctx, lh, la, chaos=MATCH_CHAOS):
    """Closed-form scoreline grid (symmetric chaos)."""
    return dc_joint_grid(ctx, lh, la, chaos, chaos)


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


# ----------------------------- per-match Monte Carlo ------------------------
def simulate_match_single(ctx, home, away, neutral=True, knockout=False,
                          blend=None, chaos=MATCH_CHAOS, n_sims=20000,
                          seed=DEFAULT_SEED):
    """Per-fixture Monte Carlo, ALONGSIDE the closed form (does not replace it).

    Draws N correlated scorelines from the DC-corrected joint goal distribution
    (the lower-rated side gets extra dispersion via UPSET_VAR). Because it samples
    the SAME grid the closed form integrates, the 90-minute W/D/L converges to
    predict_match within sampling noise.

    For KNOCKOUTS, every level-after-90 sim is resolved so each sim yields a
    qualifier: extra time with scaled-down lambda (ET_FRACTION), then — if still
    level — a coin-weighted penalty shootout (Elo win probability). RNG seeded;
    the seed is returned/logged (CLAUDE.md §4)."""
    rng = np.random.default_rng(seed)
    blend = effective_blend(ctx, home, away, blend)
    lh, la = lambdas(ctx, home, away, neutral, blend)

    # lower-rated side gets extra goal variance (only bites when chaos>0)
    eh, ea = ctx["elo"][home], ctx["elo"][away]
    ch_h = chaos * (1.0 + UPSET_VAR * max(0.0, (ea - eh) / 400.0))
    ch_a = chaos * (1.0 + UPSET_VAR * max(0.0, (eh - ea) / 400.0))

    grid = dc_joint_grid(ctx, lh, la, ch_h, ch_a)
    ncols = grid.shape[1]
    samp = rng.choice(grid.size, size=n_sims, p=grid.ravel())
    gh = samp // ncols
    ga = samp % ncols

    home90, away90, draw90 = gh > ga, ga > gh, gh == ga
    vals, counts = np.unique(samp, return_counts=True)
    top = vals[counts.argmax()]
    out = {
        "p_home_90": float(home90.mean()), "p_draw_90": float(draw90.mean()),
        "p_away_90": float(away90.mean()),
        "xg_home": float(gh.mean()), "xg_away": float(ga.mean()),
        "most_likely": (int(top // ncols), int(top % ncols)),
        "ml_prob": float(counts.max() / n_sims),
        "lambda_home": lh, "lambda_away": la, "blend": blend,
        "ch_home": ch_h, "ch_away": ch_a,
        "n_sims": n_sims, "seed": seed, "knockout": knockout,
    }

    if knockout:
        qual_home = home90.copy()                 # True where home already through
        dr = np.where(draw90)[0]
        # extra time: scaled-down lambda, independent Poisson over the 30 min
        eg_h = rng.poisson(lh * ET_FRACTION, dr.size)
        eg_a = rng.poisson(la * ET_FRACTION, dr.size)
        qual_home[dr[eg_h > eg_a]] = True
        qual_home[dr[eg_a > eg_h]] = False
        # still level after ET -> coin-weighted penalty shootout (Elo)
        lvl = dr[eg_h == eg_a]
        p_pens = 1.0 / (1.0 + 10 ** ((ea - eh) / 400.0))
        qual_home[lvl] = rng.random(lvl.size) < p_pens
        out["q_home"] = float(qual_home.mean())
        out["q_away"] = float(1.0 - qual_home.mean())
        out["resolved"] = {
            "in_90": float((home90 | away90).mean()),
            "in_et": float((dr.size - lvl.size) / n_sims),
            "on_pens": float(lvl.size / n_sims),
        }
    return out


def compare_single(ctx, home, away, neutral=True, knockout=False,
                   n_sims=20000, seed=DEFAULT_SEED):
    """Closed form vs per-match MC side by side, with a convergence check."""
    cf = predict_match(ctx, home, away, neutral=neutral)
    mc = simulate_match_single(ctx, home, away, neutral=neutral, knockout=knockout,
                               n_sims=n_sims, seed=seed)
    venue = "neutral" if neutral else f"{home} at home"
    tag = ", knockout" if knockout else ""
    print(f"\n=== {home} vs {away}  ({venue}{tag}) ===")
    print(f"  blend = {cf['blend']:.2f} "
          f"({'pure DC — both have xG' if cf['blend'] == 1.0 else 'blended'})   "
          f"lambda: {home} {cf['lambda_home']:.2f}  {away} {cf['lambda_away']:.2f}")
    print(f"  Monte Carlo: N={n_sims} sims, seed={seed}\n")

    print(f"  {'metric':<24}{'closed-form':>13}{'MC':>13}{'diff':>10}")
    pct = [(f"P({home} win) 90'", cf['p_home'], mc['p_home_90']),
           ("P(draw) 90'",        cf['p_draw'], mc['p_draw_90']),
           (f"P({away} win) 90'", cf['p_away'], mc['p_away_90'])]
    for name, a, b in pct:
        print(f"  {name:<24}{a*100:>12.1f}%{b*100:>12.1f}%{(b-a)*100:>+9.2f}pp")
    for name, a, b in [(f"xG {home}", cf['xg_home'], mc['xg_home']),
                       (f"xG {away}", cf['xg_away'], mc['xg_away'])]:
        print(f"  {name:<24}{a:>13.3f}{b:>13.3f}{b-a:>+10.3f}")
    cf_ml = f"{cf['most_likely'][0]}-{cf['most_likely'][1]}"
    mc_ml = f"{mc['most_likely'][0]}-{mc['most_likely'][1]}"
    print(f"  {'most-likely score':<24}{cf_ml:>13}{mc_ml:>13}")

    # convergence check on the 90-minute W/D/L
    maxd = max(abs(cf['p_home'] - mc['p_home_90']),
               abs(cf['p_draw'] - mc['p_draw_90']),
               abs(cf['p_away'] - mc['p_away_90'])) * 100
    se = max(np.sqrt(p * (1 - p) / n_sims)
             for p in (cf['p_home'], cf['p_draw'], cf['p_away'])) * 100
    print(f"\n  CONVERGENCE: max |W/D/L diff| = {maxd:.2f}pp "
          f"(~1 SE = {se:.2f}pp at N={n_sims}; bug-flag threshold = 1.0pp)")
    if maxd > 1.0:
        print("  !! FLAG: MC diverges from closed form by >1pp — investigate as a "
              "possible bug, NOT a real difference.")
    else:
        print("  OK: MC matches closed form within sampling noise (<=1pp).")

    if knockout:
        r = mc["resolved"]
        eh, ea = ctx['elo'][home], ctx['elo'][away]
        p_adv = 1.0 / (1.0 + 10 ** ((ea - eh) / 400.0))
        cf_qh = cf['p_home'] + cf['p_draw'] * p_adv
        print(f"\n  KNOCKOUT (every sim yields a qualifier):")
        print(f"    decided in 90'  : {r['in_90']*100:5.1f}%")
        print(f"    decided in ET   : {r['in_et']*100:5.1f}%")
        print(f"    decided on pens : {r['on_pens']*100:5.1f}%")
        print(f"    EVENTUAL QUALIFIER : {home} {mc['q_home']*100:.1f}%   "
              f"{away} {mc['q_away']*100:.1f}%")
        print(f"    (closed-form 1-coin proxy: {home} {cf_qh*100:.1f}%   "
              f"{away} {(1-cf_qh)*100:.1f}%)")
    return cf, mc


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
    ap = argparse.ArgumentParser(description="Stage 06 simulation")
    ap.add_argument("--compare", nargs=2, metavar=("HOME", "AWAY"),
                    help="closed-form vs per-match Monte Carlo for one fixture")
    ap.add_argument("--knockout", action="store_true",
                    help="resolve a level-after-90 result via ET + penalty shootout")
    ap.add_argument("--home-advantage", action="store_true",
                    help="give HOME the venue term (default: neutral)")
    ap.add_argument("--sims", type=int, default=20000, help="MC sims (default 20000)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--no-log", action="store_true",
                    help="do NOT append to the Excel log (default: every --compare auto-logs)")
    ap.add_argument("--log-mode", choices=["closed-form", "mc"], default="closed-form",
                    help="which mode's numbers to log (default closed-form)")
    ap.add_argument("--stage", default="", help="competition/round label for the log")
    args = ap.parse_args()

    ctx = load_context()
    if args.compare:
        home, away = args.compare
        compare_single(ctx, home, away, neutral=not args.home_advantage,
                       knockout=args.knockout, n_sims=args.sims, seed=args.seed)
        if not args.no_log:   # every fixture prediction auto-logs (lazy import)
            import importlib.util as _il
            _spec = _il.spec_from_file_location(
                "log_prediction", Path(__file__).resolve().parent / "log_prediction.py")
            _logp = _il.module_from_spec(_spec); _spec.loader.exec_module(_logp)
            status, v = _logp.predict_and_log(
                home, away, stage=args.stage, neutral=not args.home_advantage,
                knockout=args.knockout, mode=args.log_mode, n_sims=args.sims,
                seed=args.seed, s6=sys.modules[__name__], ctx=ctx)
            verb = "auto-logged" if status == "logged" else "duplicate (already logged)"
            print(f"\n  [log] {verb} -> {_logp.LOG_PATH}")
        return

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
