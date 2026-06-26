"""
Stage 07 — Evaluation / backtest  [build a THIN version right after stage 06 runs]

This is how every magic number gets earned (CLAUDE.md §2). Not last in
importance — build it early.

Tasks:
  - TIME-BASED train/test split (never predict the past with future data).
  - Score predictions with Ranked Probability Score (RPS).
  - Sweep tunable constants by OUT-OF-SAMPLE RPS:
      xG/goals blend weight, chaos/variance, shrinkage strength, home advantage.
  - Compare against a naive baseline (FIFA-rank or bookmaker-implied) to prove
    the model adds value.

Input:
  - historical matches held out from fitting + model predictions (stage 06)

Output:
  - RPS scores + a tuning report (best constants, baseline comparison)

Done when: every magic number traces to an RPS improvement, and the model beats
the naive baseline out of sample.
"""


def main():
    print("[07_evaluate] stub — see docstring for the I/O contract.")
    print("  TODO: time-split, RPS scorer, constant sweep, baseline comparison")


if __name__ == "__main__":
    main()
