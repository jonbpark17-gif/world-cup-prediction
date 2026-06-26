"""
Stage 03 — xG model  [runs on StatsBomb now]

Put an xG value on every StatsBomb shot. StatsBomb only — Sportradar lacks
shot coordinates, so it cannot be scored here.

Modelling rules (CLAUDE.md §7):
  - Needs a LABELLED training set: historical shots with goal/no-goal outcomes.
  - Baseline features: distance, angle, y-coordinate.
  - High-value additions: body part (head/foot), shot type, open-play vs set piece.
  - PENALTIES handled separately at a fixed ~0.76 xG — never through the
    distance/angle geometry.
  - Validate on its own (log-loss / calibration curve) before trusting downstream.

Input:
  - shots subset of data/processed/events.parquet (StatsBomb only)

Output:
  - data/processed/shots_xg.parquet   every shot with an xg column

Done when: model is calibrated (predicted vs actual goal rate tracks the
diagonal), penalties excluded from the geometric fit, every shot has an xG.
"""


def main():
    print("[03_xg_model] stub — see docstring for the I/O contract.")
    print("  TODO: build labelled shot set, fit logistic xG, fixed penalty value")
    print("  TODO: emit calibration curve + log-loss")


if __name__ == "__main__":
    main()
