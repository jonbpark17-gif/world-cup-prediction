"""
Stage 05 — Strength ratings

Attack/defense ratings comparable ACROSS competitions.

Modelling decisions (CLAUDE.md §6):
  - Cross-competition scale -> international ELO updated on all matches.
    NO tempo-based difficulty factor (it can invert the truth).
  - Attack/defense/home-adv/low-score rho -> DIXON-COLES by MLE on xG (or goals).
  - SHRINK team estimates toward priors built from stage-04 features + FIFA rank
    (FIFA rank is a prior only). International teams play few matches — shrinkage
    is essential to stabilise low-match teams.

Input:
  - data/processed/team_match_features.parquet  + match results

Output:
  - data/processed/team_strength.parquet
      attack, defense, home_adv, low-score rho, Elo per team

Done when: ratings exist for every team, hosts carry a home term, shrinkage
visibly stabilises low-match teams.
"""


def main():
    print("[05_strength] stub — see docstring for the I/O contract.")
    print("  TODO: international Elo + Dixon-Coles MLE + shrinkage to priors")


if __name__ == "__main__":
    main()
