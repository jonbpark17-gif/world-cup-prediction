# CLAUDE.md — World Cup Score Prediction Model

This file is the persistent context for this project. Read it at the start of every session. If a decision here conflicts with something in a single task prompt, follow the task prompt but flag the conflict.

---

## 1. Goal

Predict match scorelines (and tournament outcomes) for international football, ultimately the 2026 World Cup. Output for any fixture: win/draw/loss probabilities, most likely scoreline, and each side's expected goals. Quality is judged by **backtested forecast accuracy**, not by how sophisticated the pipeline looks.

## 2. Core principle

**Every magic number must be earned by backtesting, not assumed.** The blend weight between xG and actual goals, any chaos/variance term, shrinkage strength, home advantage — all are tuned against held-out matches scored with Ranked Probability Score (RPS). If a constant can't be justified by improving out-of-sample RPS, it doesn't go in.

## 3. Pipeline architecture

Independent stages. Each reads a cached input and writes a cached output (parquet). Never re-run an expensive upstream stage to debug a downstream one. Commit to git after each stage works.

```
world-cup-model/
  CLAUDE.md
  .env                 # credentials/keys — gitignored, NEVER committed
  data/raw/            # untouched downloads
  data/processed/      # parquet output of each stage
  src/
    01_ingest.py       # download + parse raw events -> data/raw
    02_clean.py        # normalise schema/coords -> processed/events.parquet
    03_xg_model.py      # fit/apply xG -> processed/shots_xg.parquet
    04_features.py      # per-team rolling features (tempo, etc.)
    05_strength.py      # attack/defense ratings (Dixon-Coles + Elo)
    06_simulate.py      # match + tournament simulation
    07_evaluate.py      # backtest harness (RPS) — BUILD THIS EARLY
  tests/
```

Stage 07 is not last in importance — build a thin version of it as soon as stage 06 produces any prediction, because it's how every other constant gets tuned.

## 4. Hard conventions

- **Caching:** every stage writes parquet to `data/processed/`. Downstream stages read parquet, never re-derive.
- **Coordinates:** pick ONE canonical pitch (recommend StatsBomb's 120×80) and convert all providers into it in stage 02. Document the transform. Never let two stages assume different coordinate systems.
- **Credentials:** any API key lives in `.env`, loaded via `python-dotenv`. `.env` is gitignored. Never paste a key into code or chat.
- **Reproducibility:** seed all RNG. Log the seed used for any simulation run.
- **Git:** commit after each working stage. Small, named commits.

## 5. Data sources (in priority order)

1. **StatsBomb open data** (GitHub, free, coordinate-level, includes internationals, no account). This is the primary source for event-level data and will be used for the later xG model.
2. **Sportradar trial data** for match-level stats (shots, goals, fouls, cards). This is the current supplement for match-level coverage, but it does not include shot coordinates, so it will not be used to train or apply the xG model.
3. **FBref via `soccerdata` / `worldfootballR`** for match-level stats to supplement coverage if needed.
4. **Paid (Sportradar / Wyscout / Statsbomb full):** only if coverage gaps justify the cost. Requires a human to register, pay, accept terms, and provide an API key — Claude Code cannot do these steps. Code against them only once a key exists in `.env`.

The project will use a two-source split at the start: Sportradar for match-level data and StatsBomb open data for event-level coordinates and xG later. Keep those sources separate in the pipeline and do not assume shot coordinates exist in the Sportradar feed.

Confirm which competitions are actually obtainable before finalising the schema. Don't design around data you haven't secured.

## 6. Modelling decisions (the important ones)

These override the original informal plan where they differ. Reasons are given so they aren't "corrected" back later.

- **Cross-competition strength → Elo, not tempo.** Time between shots is NOT competition difficulty; fast end-to-end games usually signal weak defending (i.e. weaker competition), so a tempo-based difficulty factor can invert the truth. Instead, maintain an international Elo rating updated on all matches across all competitions. Shared opponents/friendlies link the competitions onto one scale. FIFA rank may be used as a *prior* only.

- **Attack/defense ratings → Dixon-Coles by maximum likelihood, not hand-weighted buckets.** Estimate each team's attack and defense parameters directly from goals (or xG) with a home-advantage term. This yields the λ values the Poisson needs, for free, and beats arbitrary metric weighting. The original "attack column vs defense column" metrics are kept as *features that shrink estimates toward priors* — essential because international teams play few matches — not as the final score.

- **Draw inflation → Dixon-Coles low-score correction (rho/tau).** Independent Poissons under-predict 0-0 and 1-1. Use the DC correlation term. A properly fit model may need far less manual "chaos" than MATCH_CHAOS=0.05.

- **Home advantage is mandatory.** One of the largest, most reliable effects in football. 2026 is hosted by USA/Canada/Mexico — most games neutral, three hosts not. Include a venue term from the start.

- **Single match → closed form. Tournament → Monte Carlo.** For one fixture, the scoreline distribution is the outer product of two Poisson PMFs — exact and instant, no 20k sims needed. Reserve Monte Carlo for group tables and knockout brackets where paths must be simulated.

## 7. xG model rules (stage 03)

- Needs a **labelled training set** of historical shots with goal/no-goal outcomes to fit logistic coefficients. You cannot derive coefficients from coordinates alone.
- Baseline features: distance, angle, y-coordinate. High-value additions if available: **body part** (head/foot), **shot type**, **open play vs set piece**.
- **Penalties are handled separately** with a fixed value (~0.76 xG). Never run them through the distance/angle math — geometry mis-values them badly.
- Validate the xG model on its own (log-loss / calibration curve) before trusting it downstream.

## 8. Blending actual goals into xG

Sound in spirit — xG misses finishing skill and luck. But the weight (the plan's "25%") is **found by backtest search**, not assumed. There is a real optimum; once stage 07 exists, sweep it. **Resolved by the Stage 7 finals backtest (see §10):** when coordinate xG is present, the goals-ratio blend *hurts* — use pure Dixon-Coles (blend=1.0); keep the blend only on the no-xG (qualifier) path. This is now the Stage 6 default (`effective_blend`).

## 9. Anti-patterns (do NOT do these)

- Don't use tempo / seconds-between-shots as a competition-difficulty signal (see §6).
- Don't hardcode 25%, 0.05, or any weight without a backtest justifying it.
- Don't run 20,000 sims for a single match.
- Don't push penalties through the geometric xG model.
- Don't recompute xG or re-scrape inside a downstream stage.
- Don't commit `.env` or any key.
- Don't assume paid-source access that hasn't been secured.

## 10. Validation verdict (honest, recorded — do not overstate)

Measured by out-of-sample RPS vs a naive FIFA-rank logit baseline (`src/07_evaluate.py`). State these plainly; do not "correct" them back to the optimistic single-split figure.

- **Qualifiers (no xG): the model only TIES the FIFA baseline.** Walk-forward / rolling-origin RPS ≈ +0.1% (match-weighted), i.e. no skill. The earlier single-split +2.4% was **test-set-optimistic** — its tuner picked constants on the same block it scored. This test never exercises the xG model (Sportradar has no coordinates).
- **Finals (xG actually used): a small POSITIVE lean, but NOT statistically significant.** Held-out tournament rolling-origin (4 folds, 250 matches; only 2 folds — 147 matches — are genuinely xG-informative, i.e. ≥60% of test teams have prior finals xG). Pure-DC vs baseline: **+2.4%** (all 250) / **+1.7%** (147 informative). Paired bootstrap 95% CI **straddles zero** both ways; P(model better) = 0.85 (all) / 0.70 (informative). So: *probably at least as good as FIFA rank on finals, possibly modestly better — not proven.* Per-fold is inconsistent (the highest-overlap fold, WC2022, the model loses; the biggest "win", AFCON2023, is prior-dominated so not actually xG-driven).
- **One finding survives and is actioned:** on finals, **pure DC (blend=1.0) beats the blended config** (blend=0.7 ties/loses) — now the Stage 6 default when xG is present (§8, `effective_blend`).
- **Goals-ratio cap — TESTED AND REJECTED.** An empirical-Bayes cap on the goals-ratio term (to stop prolific teams like Norway inflating λ against minnows) was added as a tunable and selected by the walk-forward: **no cap value improves out-of-sample RPS** (flat ~0.1609 at the deployed blend=0.7 point, i.e. −6.6% vs baseline; tighter caps slightly *worse*). It only moves Norway cosmetically (λ-vs-minnow 4.6→3.3 at cap 1.5) at the cost of accuracy, and the current `GOALS_RATE_CAP=2.0` isn't even binding (Norway's shrunk rate is 1.96). This confirms the goals-ratio term adds **no out-of-sample value** (the tuner zeroes it via blend=1.0) — don't re-add a cap as a fix. Production left unchanged.
- **The one real lever for improvement: more finals coverage** (more tournaments, less confederation-clustering), judged by *this same* backtest (`python src/07_evaluate.py --finals`). Re-tuning the existing knobs — including this goals-ratio term — is exhausted; new predictive signal is what's needed. Reports: `data/processed/stage7_walkforward.json`, `stage7_finals.json`.

## 11. Open to-do (each must be EARNED via the walk-forward, per §2)

- **Confidence calibration / probability sharpening — TESTED, NOT ADOPTED (production unchanged, temp=1.0).** Motivation (observation only, NOT the acceptance test): on the live WC2026 knockout log the model named winners well (32-game bracket: 25/32 correct 90′ calls, 26/32 qualifiers) but lost to the FIFA-rank baseline on RPS (−7.0%). The pattern was **under-confidence on lopsided favourites** — the model hedged probability into the draw on France/England/USA/Spain-type mismatches, so it was "right pick, wrong confidence" (a calibration miss, not a pick-quality miss). NOTE the direction: `MATCH_CHAOS` *widens* the goal PMF → *more* draws → *less* confident, so raising it is the WRONG lever; the candidate was a **sharpening** transform — a temperature `<1` on the W/D/L vector, `p_i^(1/T)/Σ`. Implemented as the tunable `PHASE_A["temp"]` in `src/07_evaluate.py` (`sharpen()` in `evaluate()`), selected by the walk-forward inner-holdout exactly like blend/chaos.
  - **Result (the acceptance test, §2):** the inner-holdouts consistently *selected* temp≈0.55–0.85, but it does **NOT clear the walk-forward on the headline match-weighted OOS RPS**: 0.150740 → 0.150682 (+0.038%, noise; still +0.1% vs baseline), and it makes the **largest, most reliable fold (n=201) WORSE** (0.1686→0.1704). The fold-mean nudge (0.1537→0.1510) comes entirely from the two smallest folds (n=16, n=52), which match-weighting correctly discounts. **So per §2 it is tested-and-rejected for production, like the goals-ratio cap** — the tunable stays in code at identity (temp=1.0).
  - **BUT unlike the goals-ratio cap it is NOT dead:** on every favourite-heavy test it helps — a blind temp=0.7 improves the **finals backtest** +2.6% (0.2016→0.1963) and, illustratively, would flip the **live 32-game bracket** from −7.0% to +6.2% vs baseline. That tournament flip is the *symptom*, NOT evidence — tuning to it is exactly what this rule forbids. The honest read: sharpening helps favourite-heavy finals-type data but not the qualifier-heavy walk-forward that gates production. **Revisit when finals coverage grows (§10's one real lever)** — more finals folds may let the walk-forward itself endorse it. The knockout log (`data/exports/prediction_log.xlsx`) is a *symptom tracker*, never the tuner's objective. Reports: `stage7_walkforward.json` (now includes per-fold `wdl_temp`).
