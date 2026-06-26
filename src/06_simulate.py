"""
Stage 06 — Simulation

Match and tournament predictions.

Modelling decisions (CLAUDE.md §6):
  - SINGLE MATCH -> closed form. Compute lambda_home, lambda_away from ratings
    (+ home term + backtested xG/goals blend), then the outer-product Poisson
    grid WITH the Dixon-Coles low-score correction. Exact and instant — do NOT
    run 20k sims for one fixture.
  - TOURNAMENT -> Monte Carlo (~20k) over groups + knockouts. Seed all RNG and
    log the seed (CLAUDE.md §4).

Input:
  - data/processed/team_strength.parquet

Output:
  - per-fixture win/draw/loss probabilities + scoreline grid + expected goals
  - tournament outcome distribution (advancement / win probabilities)

Done when: a single fixture returns probabilities + scoreline grid instantly,
and a full-tournament run gives stable win probabilities across seeds.
"""


def main():
    print("[06_simulate] stub — see docstring for the I/O contract.")
    print("  TODO: closed-form Poisson+DC grid for one match")
    print("  TODO: seeded Monte Carlo for the tournament")


if __name__ == "__main__":
    main()
