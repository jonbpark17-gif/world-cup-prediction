"""
src/log_prediction.py — append each fixture prediction to an Excel tracking log.

Each prediction appends one row to data/exports/prediction_log.xlsx (created on
first use, appended thereafter). Re-running a fixture already logged is a no-op
(dedup on date + the unordered team pair).

Columns, in four groups:
  inputs        : date, team1, team2, competition_stage, neutral, knockout
  model         : P(team1)/P(draw)/P(team2), confidence (favourite's win
                  probability — how sure the model is), xG each side,
                  most-likely score, top3_scores (the three most probable exact
                  scorelines with their probabilities), model_pick (1/X/2),
                  advancement % each side (knockout), predicted_qualifier
  fill-in later : actual_score, actual_result (1/X/2), actual_qualifier
  auto-accuracy : result_correct, rps, qualifier_correct  -> Excel FORMULAS that
                  stay blank until you type the actuals, then compute themselves.

The `rps` formula is the same Ranked Probability Score the backtest uses
(0.5 * sum of the two cumulative (pred-actual)^2 terms over ordered W/D/L), so a
per-match value here is directly comparable to the Stage-7 RPS figures.

Usage:
  python src/log_prediction.py --teams Brazil Japan --stage "WC2026 R32" \
      --knockout --mode mc
  python src/log_prediction.py --show          # print the sheet structure
Also wired into Stage 6:  python src/06_simulate.py --compare A B --knockout --log
"""

import sys
import argparse
import importlib.util
from datetime import date as _date
from pathlib import Path

import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
LOG_PATH = ROOT / "data" / "exports" / "prediction_log.xlsx"
SHEET = "predictions"

COLUMNS = [
    # inputs
    "date", "team1", "team2", "competition_stage",
    # model
    "p_team1_win", "p_draw", "p_team2_win", "confidence",
    "xg_team1", "xg_team2",
    "most_likely_score", "top3_scores", "model_pick",
    "adv_team1_pct", "adv_team2_pct", "predicted_qualifier",
    # fill in later
    "actual_score", "actual_result", "actual_qualifier",
    # auto (formulas)
    "result_correct", "rps", "qualifier_correct",
]
COL = {name: get_column_letter(i + 1) for i, name in enumerate(COLUMNS)}
IDX = {name: i + 1 for i, name in enumerate(COLUMNS)}
FORMULA_COLS = ["result_correct", "rps", "qualifier_correct"]
PCT_COLS = ["p_team1_win", "p_draw", "p_team2_win", "confidence",
            "adv_team1_pct", "adv_team2_pct"]
XG_COLS = ["xg_team1", "xg_team2"]
TEXT_COLS = ["actual_score", "actual_result", "actual_qualifier"]
HEADER_FILL = "2D8659"   # pitch green


def _formulas(r):
    """Excel formulas for row r — blank until the actuals are filled in."""
    res = f'{COL["actual_result"]}{r}'
    pick = f'{COL["model_pick"]}{r}'
    p1 = f'{COL["p_team1_win"]}{r}'
    px = f'{COL["p_draw"]}{r}'
    aq = f'{COL["actual_qualifier"]}{r}'
    pq = f'{COL["predicted_qualifier"]}{r}'
    return {
        # (a) did the model's most-likely result match the actual result?
        "result_correct": f'=IF({res}="","",IF({pick}={res},1,0))',
        # (b) RPS over ordered W/D/L — identical to the backtest's rps_wdl;
        #     blank until actual_result is filled, then computes.
        "rps": (f'=IF({res}="","",0.5*(({p1}-IF({res}="1",1,0))^2'
                f'+(({p1}+{px})-IF({res}="2",0,1))^2))'),
        # knockout only (predicted_qualifier present): did it actually advance?
        "qualifier_correct": f'=IF(OR({pq}="",{aq}=""),"",IF({pq}={aq},1,0))',
    }


def _new_workbook():
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = SHEET
    ws.append(COLUMNS)
    for c in range(1, len(COLUMNS) + 1):
        cell = ws.cell(row=1, column=c)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=HEADER_FILL)
        cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.column_dimensions[get_column_letter(c)].width = max(11, len(COLUMNS[c - 1]) + 2)
    ws.freeze_panes = "A2"
    return wb


def _exists(ws, d, t1, t2):
    """True if (date, unordered team pair) already logged."""
    for row in ws.iter_rows(min_row=2, max_col=3, values_only=True):
        if row[0] == d and {row[1], row[2]} == {t1, t2}:
            return True
    return False


def append_row(values, path=LOG_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        wb = openpyxl.load_workbook(path)
        ws = wb[SHEET] if SHEET in wb.sheetnames else wb.active
    else:
        wb = _new_workbook()
        ws = wb[SHEET]

    if _exists(ws, values["date"], values["team1"], values["team2"]):
        return "duplicate"

    r = ws.max_row + 1
    for name in COLUMNS:
        if name in FORMULA_COLS:
            continue
        ws.cell(row=r, column=IDX[name], value=values.get(name))
    for name, formula in _formulas(r).items():
        ws.cell(row=r, column=IDX[name], value=formula)

    for name in PCT_COLS:
        ws.cell(row=r, column=IDX[name]).number_format = "0.0%"
    for name in XG_COLS:
        ws.cell(row=r, column=IDX[name]).number_format = "0.00"
    ws.cell(row=r, column=IDX["rps"]).number_format = "0.0000"
    for name in TEXT_COLS:          # keep 1/X/2 as text so formulas compare cleanly
        ws.cell(row=r, column=IDX[name]).number_format = "@"

    wb.save(path)
    return "logged"


def top3_scores(grid, n=3):
    """The n most probable exact scorelines from a closed-form joint grid
    (rows = team1 goals, cols = team2 goals), formatted "1-1 (13%), 1-0 (11%)".
    Uses the exact grid, not MC counts, so it's noise-free."""
    flat = grid.ravel()
    ncols = grid.shape[1]
    order = flat.argsort()[::-1][:n]
    parts = []
    for k in order:
        i, j = int(k // ncols), int(k % ncols)
        parts.append(f"{i}-{j} ({flat[k] * 100:.0f}%)")
    return ", ".join(parts)


# ----------------------------- prediction + logging -------------------------
def _load_s6():
    spec = importlib.util.spec_from_file_location("s6", SRC / "06_simulate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def predict_and_log(home, away, stage="", neutral=True, knockout=False,
                    mode="closed-form", n_sims=20000, seed=None, when=None,
                    path=LOG_PATH, s6=None, ctx=None):
    """Run the Stage-6 prediction for one fixture and append it to the log."""
    s6 = s6 or _load_s6()
    ctx = ctx if ctx is not None else s6.load_context()
    seed = s6.DEFAULT_SEED if seed is None else seed

    cf = s6.predict_match(ctx, home, away, neutral=neutral)
    blend = cf["blend"]
    adv1 = adv2 = None

    if mode.lower() in ("mc", "monte-carlo", "montecarlo"):
        mc = s6.simulate_match_single(ctx, home, away, neutral=neutral,
                                      knockout=knockout, n_sims=n_sims, seed=seed)
        p1, px, p2 = mc["p_home_90"], mc["p_draw_90"], mc["p_away_90"]
        xg1, xg2 = mc["xg_home"], mc["xg_away"]
        ml = mc["most_likely"]
        if knockout:
            adv1, adv2 = mc["q_home"], mc["q_away"]
        mode_label = f"MC-{n_sims // 1000}k"
    else:
        p1, px, p2 = cf["p_home"], cf["p_draw"], cf["p_away"]
        xg1, xg2 = cf["xg_home"], cf["xg_away"]
        ml = cf["most_likely"]
        if knockout:                                   # closed-form: 1-coin Elo proxy
            eh, ea = ctx["elo"][home], ctx["elo"][away]
            p_adv = 1.0 / (1.0 + 10 ** ((ea - eh) / 400.0))
            adv1 = cf["p_home"] + cf["p_draw"] * p_adv
            adv2 = 1.0 - adv1
        mode_label = "closed-form"

    pick = "1" if (p1 >= px and p1 >= p2) else ("X" if px >= p2 else "2")
    pred_q = (home if adv1 >= adv2 else away) if (knockout and adv1 is not None) else None
    # top-3 exact scorelines from the closed-form grid (exact, no MC noise);
    # confidence = the favourite's win probability (how sure the model is).
    top3 = top3_scores(cf["grid"])
    confidence = max(p1, p2)

    values = {
        "date": when or _date.today().isoformat(),
        "team1": home, "team2": away, "competition_stage": stage,
        "p_team1_win": round(p1, 4), "p_draw": round(px, 4), "p_team2_win": round(p2, 4),
        "confidence": round(confidence, 4),
        "xg_team1": round(xg1, 2), "xg_team2": round(xg2, 2),
        "most_likely_score": f"{ml[0]}-{ml[1]}", "top3_scores": top3, "model_pick": pick,
        "adv_team1_pct": round(adv1, 4) if adv1 is not None else None,
        "adv_team2_pct": round(adv2, 4) if adv2 is not None else None,
        "predicted_qualifier": pred_q,
        "actual_score": None, "actual_result": None, "actual_qualifier": None,
    }
    status = append_row(values, path=path)
    return status, values


# ----------------------------- inspection -----------------------------------
def show_log(path=LOG_PATH):
    path = Path(path)
    if not path.exists():
        print(f"[log] no log yet at {path}")
        return
    wb = openpyxl.load_workbook(path)
    ws = wb[SHEET]
    print(f"\nprediction_log.xlsx  ->  sheet '{SHEET}'  ({ws.max_row - 1} rows logged)\n")
    groups = [("INPUTS", COLUMNS[0:4]), ("MODEL OUTPUT", COLUMNS[4:16]),
              ("FILL IN LATER", COLUMNS[16:19]), ("AUTO (formulas)", COLUMNS[19:22])]
    for title, names in groups:
        print(f"  {title}:")
        for n in names:
            print(f"    {COL[n]:>2}  {n}")
    print("\n  auto-accuracy formula templates (row r):")
    for k, v in _formulas("r").items():
        print(f"    {k:<18} {v}")
    if ws.max_row >= 2:
        print("\n  logged rows (key fields):")
        for r in range(2, ws.max_row + 1):
            g = lambda n: ws.cell(row=r, column=IDX[n]).value
            adv = ""
            if g("predicted_qualifier"):
                adv = (f"  adv {g('adv_team1_pct'):.0%}/{g('adv_team2_pct'):.0%}"
                       f" -> {g('predicted_qualifier')}")
            print(f"    {g('date')}  {g('team1')} vs {g('team2')}  [{g('competition_stage')}]"
                  f"  {g('p_team1_win'):.0%}/{g('p_draw'):.0%}/{g('p_team2_win'):.0%}"
                  f"  ml {g('most_likely_score')}  pick {g('model_pick')}{adv}")


def main():
    ap = argparse.ArgumentParser(description="Append a fixture prediction to the Excel log.")
    ap.add_argument("--teams", nargs=2, metavar=("TEAM1", "TEAM2"))
    ap.add_argument("--stage", default="", help="competition / round label")
    ap.add_argument("--home-advantage", action="store_true",
                    help="give TEAM1 the venue term (default: neutral)")
    ap.add_argument("--knockout", action="store_true")
    ap.add_argument("--mode", choices=["closed-form", "mc"], default="closed-form")
    ap.add_argument("--sims", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--date", default=None, help="ISO date (default: today)")
    ap.add_argument("--path", default=str(LOG_PATH))
    ap.add_argument("--show", action="store_true", help="print the sheet structure and exit")
    args = ap.parse_args()

    if args.show:
        show_log(Path(args.path))
        return
    if not args.teams:
        ap.error("--teams TEAM1 TEAM2 is required (or use --show)")

    status, v = predict_and_log(
        args.teams[0], args.teams[1], stage=args.stage,
        neutral=not args.home_advantage, knockout=args.knockout, mode=args.mode,
        n_sims=args.sims, seed=args.seed, when=args.date, path=Path(args.path))
    if status == "duplicate":
        print(f"[log] duplicate — {v['date']} {v['team1']} vs {v['team2']} already "
              f"logged; not appended.")
    else:
        print(f"[log] logged {v['date']} {v['team1']} vs {v['team2']}  "
              f"P={v['p_team1_win']:.1%}/{v['p_draw']:.1%}/{v['p_team2_win']:.1%}")
    print(f"  -> {args.path}")


if __name__ == "__main__":
    main()
