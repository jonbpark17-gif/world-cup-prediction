"""
Visualise what the Stage 3 xG model learned.

Loads the logistic xG pipeline from 03_xg_model.py (same features, same open-play
shots — the module fits in-memory, so we reproduce that exact fit) and writes two
PNGs to data/exports/:

  (1) xg_heatmap.png  — predicted xG across the full 120x80 pitch. For every grid
      cell we compute distance + angle to the x=120 goal (the model's geometry),
      hold the categoricals at a canonical OPEN-PLAY shot (right foot, open play,
      regular play — NOT penalties), and colour by predicted xG. Pitch lines drawn
      on top. A correct model shows a hot zone in front of goal fading with both
      distance and angle; we assert that and flag loudly if it doesn't.

  (2) xg_single_shot.png — one (x, y) shot plotted as a dot, its xG in the title.

Usage:
    python src/visualize_xg.py                 # heatmap + default single shot
    python src/visualize_xg.py --x 102 --y 30  # single shot at a chosen spot
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless — write PNGs, never open a window
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Arc

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
EXPORTS = ROOT / "data" / "exports"
HEATMAP_PNG = EXPORTS / "xg_heatmap.png"
SINGLE_PNG = EXPORTS / "xg_single_shot.png"

PITCH_X, PITCH_Y = 120.0, 80.0

# canonical open-play shot for the heatmap (isolates the geometry the model learnt)
CANON = {"body_part": "Right Foot", "shot_type": "Open Play",
         "play_pattern": "Regular Play"}


def load_xg_module():
    spec = importlib.util.spec_from_file_location("xg", SRC / "03_xg_model.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fit_model(xg):
    """Reproduce the exact final fit from 03_xg_model.main(): open-play shots,
    penalties excluded, geometric + categorical features, logistic pipeline."""
    ev = pd.read_parquet(xg.EVENTS)
    shots = ev[ev["type"] == "Shot"].copy()
    play = shots[~shots["is_penalty"]].copy()
    play = xg.geometric_features(play)
    X = play[xg.NUMERIC + xg.CATEGORICAL]
    y = play["is_goal"].astype(int).to_numpy()
    pipe = xg.build_pipeline().fit(X, y)
    print(f"[viz] fitted xG on {len(play)} open-play shots "
          f"({int(y.sum())} goals, base rate {y.mean():.3f})")
    return pipe


def predict_xg(xg, pipe, x, y, **cat):
    """xG for one or many (x, y) points at a fixed categorical context."""
    df = pd.DataFrame({"x": np.atleast_1d(x).astype(float),
                       "y": np.atleast_1d(y).astype(float)})
    df = xg.geometric_features(df)
    for k, v in {**CANON, **cat}.items():
        df[k] = v
    return pipe.predict_proba(df[xg.NUMERIC + xg.CATEGORICAL])[:, 1]


# ---------------------------------------------------------------------------
# pitch drawing (StatsBomb 120x80)
# ---------------------------------------------------------------------------
def draw_pitch(ax, line="black", lw=1.4):
    ax.add_patch(Rectangle((0, 0), PITCH_X, PITCH_Y, fill=False, ec=line, lw=lw))
    ax.plot([60, 60], [0, 80], color=line, lw=lw)                  # halfway line
    ax.add_patch(Circle((60, 40), 10, fill=False, ec=line, lw=lw))  # centre circle
    ax.plot(60, 40, marker="o", color=line, ms=3)
    for end in ("right", "left"):
        s = 1 if end == "right" else -1
        gx = PITCH_X if end == "right" else 0.0
        # 18-yard box (18 long, y 18..62)
        bx = gx - s * 18
        ax.add_patch(Rectangle((min(gx, bx), 18), 18, 44, fill=False, ec=line, lw=lw))
        # 6-yard box (6 long, y 30..50)
        sx = gx - s * 6
        ax.add_patch(Rectangle((min(gx, sx), 30), 6, 20, fill=False, ec=line, lw=lw))
        # penalty spot (12 from goal line) + arc
        spot_x = gx - s * 12
        ax.plot(spot_x, 40, marker="o", color=line, ms=3)
        t1, t2 = (308, 52) if end == "right" else (128, 232)
        ax.add_patch(Arc((spot_x, 40), 20, 20, angle=0, theta1=t1, theta2=t2,
                         ec=line, lw=lw))
        # goal (y 36..44) drawn just outside the goal line
        ax.add_patch(Rectangle((gx - s * (-2) if False else min(gx, gx - s * 2), 36),
                               2, 8, fill=False, ec=line, lw=lw))
    ax.set_xlim(-3, PITCH_X + 3)
    ax.set_ylim(-3, PITCH_Y + 3)
    ax.set_aspect("equal")
    ax.axis("off")


# ---------------------------------------------------------------------------
# (1) heatmap
# ---------------------------------------------------------------------------
def make_heatmap(xg, pipe, nx=240, ny=160):
    xs = np.linspace(0, PITCH_X, nx)
    ys = np.linspace(0, PITCH_Y, ny)
    gx, gy = np.meshgrid(xs, ys)
    z = predict_xg(xg, pipe, gx.ravel(), gy.ravel()).reshape(gy.shape)

    fig, ax = plt.subplots(figsize=(11, 7.6))
    mesh = ax.pcolormesh(gx, gy, z, cmap="magma", shading="auto",
                         vmin=0.0, vmax=float(z.max()))
    draw_pitch(ax, line="white", lw=1.6)
    cbar = fig.colorbar(mesh, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("predicted xG (open-play shot)")
    ax.set_title(f"Stage 3 xG model — open-play xG surface (attacking the right goal)\n"
                 f"max cell xG = {z.max():.3f} at "
                 f"(x={gx.ravel()[z.argmax()]:.0f}, y={gy.ravel()[z.argmax()]:.0f})")
    fig.tight_layout()
    EXPORTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(HEATMAP_PNG, dpi=130)
    plt.close(fig)

    flags = sanity_check(xg, pipe, z, gx, gy)
    print(f"[viz] heatmap -> {HEATMAP_PNG}")
    return flags


def sanity_check(xg, pipe, z, gx, gy):
    """A correct geometric xG model: peaks near the goal mouth, fades with
    distance (straight on) and with angle (sideways). Flag any violation."""
    flags = []
    # peak should be near the x=120 goal, central
    px, py = gx.ravel()[z.argmax()], gy.ravel()[z.argmax()]
    if px < 108 or not (30 <= py <= 50):
        flags.append(f"PEAK off goal: max xG at (x={px:.0f}, y={py:.0f}), "
                     f"expected near x=120,y~40")
    # distance fade straight on (y=40): 6yd > 12yd(pen spot) > 30yd > 50yd
    d = predict_xg(xg, pipe, [114, 108, 90, 70], [40, 40, 40, 40])
    if not (d[0] > d[1] > d[2] > d[3]):
        flags.append(f"DISTANCE not monotonic straight-on: "
                     f"6yd={d[0]:.3f} 12yd={d[1]:.3f} 30yd={d[2]:.3f} 50yd={d[3]:.3f}")
    # angle fade at fixed distance from goal line (x=110): central > wide
    a = predict_xg(xg, pipe, [110, 110, 110], [40, 24, 8])
    if not (a[0] > a[1] > a[2]):
        flags.append(f"ANGLE not monotonic: central={a[0]:.3f} "
                     f"half={a[1]:.3f} wide={a[2]:.3f}")
    if flags:
        print("\n  !! MODEL SANITY FLAGS !!")
        for f in flags:
            print("   -", f)
    else:
        print("  sanity: PASS — peaks at goal, fades with distance and angle")
        print(f"    straight-on (y=40): 6yd={d[0]:.3f} > spot={d[1]:.3f} "
              f"> 30yd={d[2]:.3f} > 50yd={d[3]:.3f}")
        print(f"    angle (x=110): central={a[0]:.3f} > half={a[1]:.3f} "
              f"> wide={a[2]:.3f}")
    return flags


# ---------------------------------------------------------------------------
# (2) single shot
# ---------------------------------------------------------------------------
def make_single(xg, pipe, x, y, **cat):
    val = float(predict_xg(xg, pipe, x, y, **cat)[0])
    ctx = {**CANON, **cat}
    fig, ax = plt.subplots(figsize=(11, 7.6))
    draw_pitch(ax, line="black", lw=1.4)
    ax.scatter([x], [y], s=260, c=[val], cmap="magma", vmin=0, vmax=0.5,
               edgecolors="black", linewidths=1.5, zorder=5)
    ax.annotate(f"xG = {val:.3f}", (x, y), textcoords="offset points",
                xytext=(10, 10), fontsize=12, fontweight="bold")
    ax.set_title(f"Single shot xG = {val:.3f}   at (x={x:.0f}, y={y:.0f})   "
                 f"[{ctx['body_part']}, {ctx['shot_type']}]")
    fig.tight_layout()
    EXPORTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(SINGLE_PNG, dpi=130)
    plt.close(fig)
    print(f"[viz] single shot ({x:.0f},{y:.0f}) xG={val:.3f} -> {SINGLE_PNG}")
    return val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=float, default=108.0, help="single-shot x (0-120)")
    ap.add_argument("--y", type=float, default=40.0, help="single-shot y (0-80)")
    args = ap.parse_args()

    xg = load_xg_module()
    pipe = fit_model(xg)
    flags = make_heatmap(xg, pipe)
    make_single(xg, pipe, args.x, args.y)
    if flags:
        print("\n[viz] DONE with WARNINGS — see model sanity flags above.")
    else:
        print("\n[viz] DONE — heatmap looks geometrically sane.")


if __name__ == "__main__":
    main()
