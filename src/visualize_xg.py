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
import matplotlib.cm as cm
from matplotlib.colors import Normalize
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


def load_play(xg):
    """Open-play shots (penalties excluded) with geometric features attached."""
    ev = pd.read_parquet(xg.EVENTS)
    shots = ev[ev["type"] == "Shot"].copy()
    play = shots[~shots["is_penalty"]].copy()
    return xg.geometric_features(play)


def fit_model(xg, play):
    """Reproduce the exact final fit from 03_xg_model.main(): open-play shots,
    penalties excluded, geometric + categorical features, logistic pipeline."""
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
def pitch_lines(ax, line="black", lw=1.4, z=2):
    """Draw StatsBomb 120x80 markings only (no limits/axis changes)."""
    ax.add_patch(Rectangle((0, 0), PITCH_X, PITCH_Y, fill=False, ec=line, lw=lw, zorder=z))
    ax.plot([60, 60], [0, 80], color=line, lw=lw, zorder=z)          # halfway line
    ax.add_patch(Circle((60, 40), 10, fill=False, ec=line, lw=lw, zorder=z))
    ax.plot(60, 40, marker="o", color=line, ms=3, zorder=z)
    for end in ("right", "left"):
        s = 1 if end == "right" else -1
        gx = PITCH_X if end == "right" else 0.0
        bx = gx - s * 18                                             # 18-yard box
        ax.add_patch(Rectangle((min(gx, bx), 18), 18, 44, fill=False, ec=line, lw=lw, zorder=z))
        sx = gx - s * 6                                              # 6-yard box
        ax.add_patch(Rectangle((min(gx, sx), 30), 6, 20, fill=False, ec=line, lw=lw, zorder=z))
        spot_x = gx - s * 12                                         # penalty spot + arc
        ax.plot(spot_x, 40, marker="o", color=line, ms=3, zorder=z)
        t1, t2 = (308, 52) if end == "right" else (128, 232)
        ax.add_patch(Arc((spot_x, 40), 20, 20, angle=0, theta1=t1, theta2=t2,
                         ec=line, lw=lw, zorder=z))
        # goal: net box BEHIND the goal line (y 36..44) + thick posts on the line
        depth = 2.6
        back = gx + s * depth
        ax.add_patch(Rectangle((min(gx, back), 36), depth, 8, fill=True,
                               facecolor="white", alpha=0.16, ec=line,
                               lw=lw + 0.6, zorder=z))
        for yy in (38, 40, 42):                                      # net horizontals
            ax.plot([gx, back], [yy, yy], color=line, lw=0.5, alpha=0.55, zorder=z)
        for xx in np.linspace(min(gx, back), max(gx, back), 4)[1:-1]:  # net verticals
            ax.plot([xx, xx], [36, 44], color=line, lw=0.5, alpha=0.55, zorder=z)
        ax.plot([gx, gx], [36, 44], color=line, lw=lw + 1.4, zorder=z)  # posts on line
    ax.set_aspect("equal")


def draw_pitch(ax, line="black", lw=1.4):
    pitch_lines(ax, line=line, lw=lw)
    ax.set_xlim(-3, PITCH_X + 3)
    ax.set_ylim(-3, PITCH_Y + 3)
    ax.axis("off")


# ---------------------------------------------------------------------------
# (1) heatmap
# ---------------------------------------------------------------------------
CONTOUR_LEVELS = [0.05, 0.10, 0.20, 0.40]
GREEN_DARK = "#2d8659"     # mowed-stripe greens (broadcast look)
GREEN_LIGHT = "#34965f"
ZOOM_X0 = 60.0             # crop to the attacking half so the hot zone fills the frame


def _mowed_stripes(ax, stripe_w=7.5, x_min=-5.0, x_max=PITCH_X + 6.0):
    # Explicit base rectangle (NOT set_facecolor): axis("off") hides the axes
    # background patch, so a facecolor would leave the figure white showing through.
    # Extends a little past both goal lines so the behind-goal margin stays grass.
    ax.add_patch(Rectangle((x_min, 0), x_max - x_min, PITCH_Y, facecolor=GREEN_DARK,
                           edgecolor="none", zorder=0))
    start = np.floor(x_min / stripe_w) * stripe_w          # keep stripes aligned to x=0
    for x0 in np.arange(start, x_max, stripe_w):
        if int(round(x0 / stripe_w)) % 2 == 0:
            ax.add_patch(Rectangle((x0, 0), stripe_w, PITCH_Y, facecolor=GREEN_LIGHT,
                                   edgecolor="none", zorder=0.1))


def make_heatmap(xg, pipe, nx=320, ny=220, vmax=0.40, levels=CONTOUR_LEVELS):
    xs = np.linspace(0, PITCH_X, nx)
    ys = np.linspace(0, PITCH_Y, ny)
    gx, gy = np.meshgrid(xs, ys)
    z = predict_xg(xg, pipe, gx.ravel(), gy.ravel()).reshape(gy.shape)

    fig, ax = plt.subplots(figsize=(9.5, 8), layout="constrained")
    fig.set_facecolor(GREEN_DARK)   # surround (incl. colourbar backing) matches the pitch

    # 1) green broadcast pitch
    _mowed_stripes(ax)

    # 2) xG surface as a translucent RGBA overlay; near-zero is fully transparent
    #    so the grass shows through empty areas (no black blob).
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = plt.get_cmap("inferno")
    rgba = cmap(norm(z))
    ramp = 0.05                                  # xG over which alpha fades in
    rgba[..., 3] = np.clip(z / ramp, 0.0, 1.0) * 0.78
    ax.imshow(rgba, extent=[0, PITCH_X, 0, PITCH_Y], origin="lower",
              interpolation="bilinear", zorder=1, aspect="auto")

    # 3) contours with clean labelled boxes
    cs = ax.contour(gx, gy, z, levels=levels, colors="white", linewidths=1.1,
                    alpha=0.9, zorder=3)
    texts = ax.clabel(cs, fmt="%.2f", fontsize=9, inline=True)
    for t in texts:
        t.set_color("#111111")
        t.set_fontweight("bold")
        t.set_bbox(dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.78))

    # 4) crisp white pitch lines on top
    pitch_lines(ax, line="white", lw=2.0, z=4)

    # 5) crop to the attacking half, extended PAST the goal line so the goalmouth
    #    bloom sits fully inside the frame (with margin), kill spines/ticks
    ax.set_xlim(ZOOM_X0, 124.5)
    ax.set_ylim(-1.5, PITCH_Y + 1.5)
    ax.axis("off")

    # colourbar (constrained layout reserves its space automatically)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02, extend="max")
    cbar.set_label("xG  (per-location probability)", fontsize=11, color="white")
    cbar.ax.tick_params(colors="white")
    cbar.outline.set_visible(False)

    # titles (light text on the green surround)
    fig.suptitle("Expected Goals (xG) — Shooting Surface", fontsize=22,
                 fontweight="bold", color="white")
    ax.set_title("Open-play shot · per-location xG", fontsize=13, color="#dceee3",
                 pad=8)

    EXPORTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(HEATMAP_PNG, dpi=220, facecolor=GREEN_DARK)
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
# reference-spot comparison vs StatsBomb's own xG
# ---------------------------------------------------------------------------
# (x, y) on the 120x80 pitch, attacking x=120.
REF_SPOTS = [
    ("penalty spot (12yd central)", 108.0, 40.0),
    ("top of box (18yd central)", 102.0, 40.0),
    ("penalty-area corner (18yd box corner)", 102.0, 18.0),
]


def reference_spots(xg, pipe, play, radius=4.0):
    """Print my model's xG at three reference spots and compare to StatsBomb's.

    Two comparisons per spot:
      - point estimate: my canonical open-play xG exactly at (x, y).
      - neighbourhood:  over the REAL open-play shots within `radius`, the mean
        of (my model on their actual features) vs the mean of statsbomb_xg.
        This is the apples-to-apples falloff check — same shots, two models.
    """
    print(f"\n=== Reference-spot xG: my model vs StatsBomb (neighbourhood r={radius:g}) ===")
    print(f"  {'spot':<40}{'mine@pt':>8}{'mine~':>8}{'SB~':>8}{'mine/SB':>9}{'n':>6}")
    feats = xg.NUMERIC + xg.CATEGORICAL
    rows = []
    for name, x, y in REF_SPOTS:
        pt = float(predict_xg(xg, pipe, x, y)[0])
        d = np.sqrt((play["x"] - x) ** 2 + (play["y"] - y) ** 2)
        near = play[d <= radius]
        if len(near):
            mine = float(pipe.predict_proba(near[feats])[:, 1].mean())
            sb = float(near["statsbomb_xg"].mean())
            ratio = mine / sb if sb > 0 else np.nan
        else:
            mine = sb = ratio = np.nan
        rows.append((name, x, y, pt, mine, sb, ratio, len(near)))
        print(f"  {name:<40}{pt:>8.3f}{mine:>8.3f}{sb:>8.3f}{ratio:>9.2f}{len(near):>6d}")

    # falloff comparison: ratio of (spot xG) to (penalty-spot xG), mine vs SB.
    valid = [r for r in rows if r[7] > 0 and not np.isnan(r[5])]
    if len(valid) >= 2 and not np.isnan(valid[0][4]):
        base_mine, base_sb = valid[0][4], valid[0][5]
        print(f"\n  Distance falloff (relative to penalty spot = 1.00):")
        print(f"  {'spot':<40}{'mine':>8}{'SB':>8}")
        for name, x, y, pt, mine, sb, ratio, n in valid:
            print(f"  {name:<40}{mine/base_mine:>8.2f}{sb/base_sb:>8.2f}")
        # flag if my model falls off materially faster than StatsBomb's
        flags = []
        for name, x, y, pt, mine, sb, ratio, n in valid[1:]:
            rm, rs = mine / base_mine, sb / base_sb
            if rm < 0.7 * rs:
                flags.append(f"{name}: mine retains {rm:.2f} vs SB {rs:.2f} "
                             f"-> my distance falloff is steeper here")
        if flags:
            print("\n  !! DISTANCE-COEFFICIENT FLAG !!")
            for f in flags:
                print("   -", f)
            print("   The geometric distance term may be over-weighted; "
                  "consider down-weighting it or adding a distance^2 / log term.")
        else:
            print("\n  falloff vs StatsBomb: comparable (no over-weighting flag)")
    return rows


# ---------------------------------------------------------------------------
# (2) single shot
# ---------------------------------------------------------------------------
def make_single(xg, pipe, x, y, **cat):
    val = float(predict_xg(xg, pipe, x, y, **cat)[0])
    ctx = {**CANON, **cat}
    fig, ax = plt.subplots(figsize=(9.5, 8), layout="constrained")
    fig.set_facecolor(GREEN_DARK)   # same broadcast surround as the heatmap

    _mowed_stripes(ax)
    pitch_lines(ax, line="white", lw=2.0, z=4)

    # shot marker coloured by xG on the same inferno scale
    norm = Normalize(vmin=0.0, vmax=0.5)
    cmap = plt.get_cmap("inferno")
    ax.scatter([x], [y], s=460, c=[val], cmap=cmap, norm=norm,
               edgecolors="white", linewidths=2.0, zorder=6)
    ax.annotate(f"xG = {val:.3f}", (x, y), textcoords="offset points",
                xytext=(12, 12), fontsize=13, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.3", fc=GREEN_DARK, ec="white",
                          alpha=0.85), zorder=7)
    ax.set_xlim(-5, PITCH_X + 6)
    ax.set_ylim(-3, PITCH_Y + 3)
    ax.axis("off")

    fig.suptitle("Single-Shot xG", fontsize=22, fontweight="bold", color="white")
    ax.set_title(f"{ctx['body_part']} · {ctx['shot_type']} · at (x={x:.0f}, y={y:.0f})",
                 fontsize=13, color="#dceee3", pad=8)

    EXPORTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(SINGLE_PNG, dpi=220, facecolor=GREEN_DARK)
    plt.close(fig)
    print(f"[viz] single shot ({x:.0f},{y:.0f}) xG={val:.3f} -> {SINGLE_PNG}")
    return val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=float, default=108.0, help="single-shot x (0-120)")
    ap.add_argument("--y", type=float, default=40.0, help="single-shot y (0-80)")
    args = ap.parse_args()

    xg = load_xg_module()
    play = load_play(xg)
    pipe = fit_model(xg, play)
    flags = make_heatmap(xg, pipe)
    reference_spots(xg, pipe, play)
    make_single(xg, pipe, args.x, args.y)
    if flags:
        print("\n[viz] DONE with WARNINGS — see model sanity flags above.")
    else:
        print("\n[viz] DONE — heatmap looks geometrically sane.")


if __name__ == "__main__":
    main()
