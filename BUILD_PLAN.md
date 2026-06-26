# BUILD_PLAN.md — Staged spec for Claude Code

Work one stage at a time. Point Claude Code at a single stage with its input/output contract. Don't start a stage until the previous one's acceptance criteria pass. Stages marked **[runs on StatsBomb now]** need no paid data or accounts. The current plan uses a two-source split: StatsBomb open data for event-level data and xG, and Sportradar trial data for match-level stats where coordinates are unavailable.

---

## Stage 0 — Scaffold  **[do first]**
**Goal:** repo skeleton + environment.
**Tasks:** create the directory tree from CLAUDE.md §3; `requirements.txt` (pandas, numpy, scipy, statsmodels, pyarrow, python-dotenv, matplotlib, soccerdata, requests); `.gitignore` (include `.env`, `data/raw/`, `data/processed/`); init git; stub each `src/0X_*.py` with a `main()` and a docstring describing its I/O contract.
**Done when:** `pip install -r requirements.txt` succeeds and every stub runs without error.

## Stage 1 — Ingest  **[runs on StatsBomb now]**
**Goal:** pull raw event data from StatsBomb and match-level stats from Sportradar.
**Input:** StatsBomb open-data repo (clone or fetch JSON from GitHub) and the Sportradar trial feed.
**Output:** raw JSON cached under `data/raw/statsbomb/` and `data/raw/sportradar/`.
**Tasks:** identify available international competitions/seasons; download competitions, matches, then events for international fixtures; cache locally so it never re-downloads. In parallel, ingest the Sportradar trial match-level stats and store them in a separate raw cache. Build the ingestion layer so a second provider can be slotted in later behind the same interface.
**Done when:** raw StatsBomb events and Sportradar match-level files are on disk and a re-run does no network calls.

## Stage 2 — Clean & normalise  **[runs on StatsBomb now]**
**Goal:** one tidy events table on a canonical pitch plus one tidy match-level stats table.
**Input:** `data/raw/`.
**Output:** `data/processed/events.parquet` and `data/processed/match_stats.parquet`.
**Tasks:** flatten nested JSON; keep needed columns for StatsBomb events (match, team, player, minute, event type, x, y, end_x, end_y, body part, play pattern, outcome); drop the rest; standardise coordinates to the canonical 120×80 pitch; attach a `competition` and `match_date` field to every row. For Sportradar, normalise the match-level stats into a separate table with match, competition, date, goals, shots, fouls, cards, and other available fields.
**Done when:** schema is documented, coordinate ranges are sane, no nulls in key fields, and the same code path would accept a second provider.

## Stage 3 — xG model  **[runs on StatsBomb now]**
**Goal:** an xG value on every StatsBomb shot.
**Input:** shots from `events.parquet` (StatsBomb only).
**Output:** `data/processed/shots_xg.parquet`.
**Tasks:** build labelled shot set (features + goal/no-goal) from StatsBomb events; compute distance, angle, y; add body part / shot type / set-piece flags where present; fit logistic regression; **handle penalties separately at a fixed ~0.76**; output calibration curve and log-loss. Do not try to derive xG from Sportradar because it lacks shot coordinates.
**Done when:** model is calibrated (predicted vs actual goal rate tracks the diagonal), penalties are excluded from the geometric fit, and every shot has an xG.

## Stage 4 — Team features  **[runs on StatsBomb now]**
**Goal:** per-team, per-match rolling features from both sources.
**Input:** `events.parquet` + `shots_xg.parquet` + `match_stats.parquet`.
**Output:** `data/processed/team_match_features.parquet`.
**Tasks:** aggregate to team-match level — StatsBomb-derived xG for/against, shots, shots on target, big chances, 1st/2nd half shots, plus Sportradar match-level stats such as goals for/against, fouls, cards, and other available counting metrics. Use rolling windows, not whole-history averages, so form is captured. Keep the two data sources aligned by match and competition.
**Done when:** one row per team per match with the features above, no leakage from future matches.

## Stage 5 — Strength ratings
**Goal:** attack/defense ratings comparable across competitions.
**Input:** team-match data + match results.
**Output:** `data/processed/team_strength.parquet` (attack, defense, home-adv, plus Elo).
**Tasks:** maintain international **Elo** across all matches (cross-competition scale); fit **Dixon-Coles** (attack, defense, home advantage, low-score rho) by MLE on xG; **shrink** team estimates toward priors built from Stage 4 features + FIFA rank (few-match teams need this). No tempo-based difficulty factor.
**Done when:** ratings are produced for every team, hosts carry a home term, and shrinkage visibly stabilises low-match teams.

## Stage 6 — Simulation
**Goal:** match and tournament predictions.
**Input:** `team_strength.parquet`.
**Output:** per-fixture probabilities + scoreline grid; tournament outcome distribution.
**Tasks:** for a single match compute λ_home, λ_away from the ratings (+ home term + xG/goals blend), then the **closed-form** outer-product Poisson grid (with DC correction) → win/draw/loss, most likely scoreline, expected goals. For the tournament, **Monte Carlo** (~20k) over groups + knockouts, with higher variance for lower-rated teams to allow upsets.
**Done when:** a single fixture returns probabilities + scoreline grid instantly, and a full-tournament run produces stable win probabilities across seeds.

## Stage 7 — Evaluation / backtest  **[build a thin version after Stage 6 first runs]**
**Goal:** measure and tune.
**Input:** historical matches held out from fitting.
**Output:** RPS scores + a tuning report.
**Tasks:** time-based train/test split (never predict the past with future data); score predictions with **Ranked Probability Score**; sweep the tunable constants — xG/goals blend weight, chaos/variance, shrinkage strength, home advantage — selecting by out-of-sample RPS; compare against a naive baseline (e.g. FIFA-rank or bookmaker-implied) to prove the model adds value.
**Done when:** every magic number in the model traces to an RPS improvement, and the model beats the naive baseline out of sample.

---

### Suggested order to actually work in
0 → 1 → 2 → 3 → 4 → 6 (rough) → 7 (thin) → 5 (proper) → 6 (proper) → 7 (full sweep).
Get an end-to-end prediction working early on StatsBomb data, even crude, then improve each stage against the backtest.
