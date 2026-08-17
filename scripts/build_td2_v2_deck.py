# SPDX-License-Identifier: Apache-2.0
"""Build HTML deck: OOTB vs SFT Phase 1 (Stage 1) vs SFT Phase 2 (Stage 2) on TD2 val set.

Run from alpamayo-coc-autolabeler project root (standard python with matplotlib + numpy):
    python scripts/build_td2_v2_deck.py
"""
from __future__ import annotations
import base64, glob, html as html_mod, json, os, re, sys
from collections import defaultdict
from statistics import mean, median

import numpy as np


def img_tag(path: str, style: str = "") -> str:
    """Return an <img> tag with the image embedded as a base64 data URI."""
    if not os.path.exists(path):
        return ""
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg",
            "png": "image/png"}.get(ext, "image/png")
    data = base64.b64encode(open(path, "rb").read()).decode()
    style_attr = f" style='{style}'" if style else ""
    return f"<img src='data:{mime};base64,{data}'{style_attr}>"


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── paths ──────────────────────────────────────────────────────────────────────
OOTB_JSONL    = "data/td2_eval_ootb/results.jsonl"
STAGE1_DIR    = "data/td2_sft_v2_stage1_eval"
STAGE2_DIR    = "data/td2_sft_v2_stage2_eval"
OOTB_WP_DIR   = "data/td2_ootb_waypoints"
LOG_STAGE1    = "data/td2_sft_stage1_v2.log"
LOG_STAGE2    = "data/td2_sft_stage2_v2.log"
VAL_JSON      = "data/td2_sft/val_examples.json"
RUNS_ROOT     = "data/tartandrive"
OUT_DIR       = "docs/td2_sft_v2_deck"
ASSETS        = os.path.join(OUT_DIR, "assets")
VIDEOS        = os.path.join(OUT_DIR, "videos")

TERRAIN_ORDER = ["meadows", "turnpike_flat", "turnpike_warehouse",
                 "sam_loop", "gupta", "turnpike", "figure_8"]

# trajectory colors
COL_GT   = "#7be0a0"
COL_OOTB = "#5fd0c4"
COL_P1   = "#ffb454"
COL_P2   = "#ff6b6b"


# ── helpers ────────────────────────────────────────────────────────────────────
def terrain(clip_id: str) -> str:
    n = clip_id.lower()
    for k, v in [
        ("slag_heap",          "slag_heap"),
        ("meadows",            "meadows"),
        ("down_meadows",       "meadows"),
        ("figure_8",           "figure_8"),
        ("sam_loop",           "sam_loop"),
        ("turnpike_flat",      "turnpike_flat"),
        ("turnpike_warehouse", "turnpike_warehouse"),
        ("turnpike_misc",      "turnpike"),
        ("turnpike_afternoon", "turnpike"),
        ("turnpike",           "turnpike"),
        ("gupta",              "gupta"),
        ("warehouse",          "gupta"),
    ]:
        if k in n:
            return v
    return "other"


def load_ootb_index(path: str) -> dict[tuple, dict]:
    """Load OOTB results.jsonl → {(clip_id, t0_us): record}. No waypoints."""
    idx = {}
    if not os.path.exists(path):
        return idx
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            idx[(r["clip_id"], int(r["t0_us"]))] = r
    return idx


def load_ootb_wp_dir(d: str) -> dict[tuple, dict]:
    """Load per-keyframe OOTB waypoint JSONs → {(clip_id, t0_us): record}.

    Each JSON has clip_id, t0_us, minADE_m, FDE_m, waypoints, gt_waypoints.
    """
    idx = {}
    if not d or not os.path.exists(d):
        return idx
    for f in glob.glob(os.path.join(d, "*.json")):
        r = json.load(open(f))
        idx[(r["clip_id"], int(r["t0_us"]))] = r
    return idx


def load_sft_dir(d: str) -> dict[tuple, dict]:
    """Load per-keyframe JSON files from a Stage 1/2 eval dir."""
    idx = {}
    if not d or not os.path.exists(d):
        return idx
    for f in glob.glob(os.path.join(d, "*.json")):
        if "_aggregate" in f:
            continue
        r = json.load(open(f))
        idx[(r["clip_id"], int(r["t0_us"]))] = r
    return idx


def parse_loss_log(path: str) -> tuple[list[int], list[float]]:
    steps, losses = [], []
    if not os.path.exists(path):
        return steps, losses
    text = open(path).read()
    for m in re.finditer(r"\{'loss':\s*([\d.eE+\-]+)[^}]*'epoch':\s*([\d.]+)\}", text):
        try:
            v = float(m.group(1))
            if v < 1e9:  # exclude catastrophic spikes from average display
                losses.append(v)
        except ValueError:
            pass
    steps = [(i + 1) * 5 for i in range(len(losses))]
    return steps, losses


def gt_xy_from_loader(clip_id: str, t0_us: int) -> np.ndarray | None:
    """Load ground-truth future trajectory (64×2 ego frame) from td2_loader."""
    try:
        from td2_loader import load_td2_for_alpamayo
        data = load_td2_for_alpamayo(clip_id, t0_us, RUNS_ROOT)
        return data["ego_future_xyz"][0, 0, :, :2].numpy()  # (64, 2)
    except Exception:
        return None


# ── plot generators ────────────────────────────────────────────────────────────
def make_loss_plot(steps1, losses1, steps2, losses2, path: str) -> None:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 3.2), facecolor="#16233a")
    ax.set_facecolor("#16233a")
    s1_max = 0
    if steps1 and losses1:
        ax.plot(steps1, losses1, color=COL_P1, lw=1.8, label="Stage 1 (4000 steps, VLM)")
        s1_max = max(steps1)
    if steps2 and losses2:
        xs2 = [s + s1_max for s in steps2]
        ax.plot(xs2, losses2, color=COL_P2, lw=1.8, label="Stage 2 (755 steps, Action Expert)")
    if steps1 and steps2:
        ax.axvline(s1_max, color=COL_OOTB, lw=1, ls="--", alpha=0.6, label="Stage 1 → Stage 2")
    ax.set_xlabel("global step", color="#9fb2cc", fontsize=9)
    ax.set_ylabel("training loss", color="#9fb2cc", fontsize=9)
    ax.tick_params(colors="#9fb2cc", labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#2a3a55")
    ax.set_title("SFT Training Loss — Exp 2 (TD2, fixed loader + action norm)",
                 color="#e8eef7", fontsize=11)
    ax.legend(fontsize=9, labelcolor="#e8eef7", facecolor="#0e1726", edgecolor="#2a3a55")
    fig.tight_layout(pad=0.8)
    fig.savefig(path, dpi=130, facecolor="#16233a")
    plt.close(fig)


def make_traj_plot(
    clip_id: str,
    t0_us: int,
    gt_wp: list | np.ndarray | None,
    ootb_wp: list | np.ndarray | None,
    s1_wp: list | np.ndarray | None,
    s2_wp: list | np.ndarray | None,
    path: str,
) -> None:
    """Plot 4 trajectories: GT, OOTB, Phase 1, Phase 2.

    Coordinate convention matches Alpamayo ego frame:
      X = forward (plotted on vertical axis)
      Y = left    (plotted on horizontal axis, inverted so left is left)
    """
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    # Fall back to td2_loader for GT if not provided
    if gt_wp is None:
        gt_wp = gt_xy_from_loader(clip_id, t0_us)

    fig, ax = plt.subplots(figsize=(3.2, 3.4), facecolor="#16233a")
    ax.set_facecolor("#16233a")

    for wp, color, label, lw, zorder in [
        (gt_wp,   COL_GT,   "GT",      2.2, 10),
        (ootb_wp, COL_OOTB, "OOTB",    1.5, 8),
        (s1_wp,   COL_P1,   "Phase 1", 1.5, 7),
        (s2_wp,   COL_P2,   "Phase 2", 1.5, 6),
    ]:
        if wp is not None:
            a = np.array(wp)
            # a[:, 0] = forward (X), a[:, 1] = left (Y)
            ax.plot(a[:, 1], a[:, 0], "-", lw=lw, color=color,
                    label=label, alpha=0.9, zorder=zorder)

    # vehicle at origin
    ax.scatter([0], [0], c="white", marker="^", s=28, zorder=15)

    ax.invert_xaxis()          # Y-left axis: positive left on the left
    ax.set_aspect("equal", "datalim")
    ax.tick_params(labelsize=5, colors="#9fb2cc")
    for sp in ax.spines.values():
        sp.set_color("#2a3a55")

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, fontsize=6, labelcolor="#e8eef7",
                  facecolor="#0e1726", edgecolor="#2a3a55", loc="best")

    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=110, facecolor="#16233a")
    plt.close(fig)


def make_img_plot(clip_id: str, t0_us: int, path: str) -> bool:
    """Save the actual front-camera image at t0 for this keyframe."""
    try:
        from td2_loader import load_td2_for_alpamayo
        data = load_td2_for_alpamayo(clip_id, t0_us, RUNS_ROOT)
        frame = data["image_frames"][0, -1]  # last frame = t0; shape (3, H, W)
        img = frame.permute(1, 2, 0).numpy()
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4, 2.3), facecolor="#0e1726")
        ax.imshow(img)
        ax.axis("off")
        fig.tight_layout(pad=0)
        fig.savefig(path, dpi=90, facecolor="#0e1726", bbox_inches="tight")
        plt.close(fig)
        return True
    except Exception:
        return False


# ── CSS ────────────────────────────────────────────────────────────────────────
CSS = """
*, *::before, *::after { box-sizing: border-box; }
body {
  background: #0e1726; color: #e8eef7;
  font: 14px/1.6 -apple-system, Segoe UI, Roboto, Arial, sans-serif;
  margin: 0; padding: 0 0 80px;
}
header { padding: 32px 52px 20px; border-bottom: 1px solid #2a3a55; }
h1 { font-size: 26px; margin: 0 0 6px; }
h2 { font-size: 20px; color: #5fd0c4; margin: 30px 0 8px; }
h3 { font-size: 15px; color: #9fb2cc; margin: 16px 0 4px; }
.wrap { padding: 0 52px; }
.muted { color: #9fb2cc; font-size: 12px; }
.toc { margin: 12px 0 18px; line-height: 2; }
.toc a { color: #5fd0c4; margin-right: 14px; font-size: 13px; text-decoration: none; }
.toc a:hover { text-decoration: underline; }
.kpi-row { display: flex; gap: 12px; flex-wrap: wrap; margin: 10px 0 18px; }
.kpi { background: #16233a; border: 1px solid #2a3a55; border-radius: 10px;
       padding: 10px 16px; text-align: center; min-width: 110px; }
.kpi .v { font-size: 21px; font-weight: 700; color: #ffb454; }
.kpi .l { font-size: 11px; color: #9fb2cc; margin-top: 2px; }
.kpi.good .v { color: #7be0a0; }
.kpi.better .v { color: #5fd0c4; }
.analysis {
  background: #16233a; border-left: 3px solid #5fd0c4; border-radius: 6px;
  padding: 10px 16px; margin: 8px 0 14px; font-size: 13px; line-height: 1.55;
}

/* ── card grid ── */
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
  gap: 16px;
  margin: 12px 0 24px;
}

/* ── card ── */
.card {
  display: flex;
  flex-direction: column;
  gap: 0;
  background: #16233a;
  border: 1px solid #2a3a55;
  border-radius: 8px;
  overflow: hidden;
}

.card video {
  width: 100%;
  height: 160px;
  object-fit: cover;
  border-radius: 8px 8px 0 0;
  display: block;
}

.card .fallback-img {
  width: 100%;
  height: 160px;
  object-fit: cover;
  border-radius: 8px 8px 0 0;
  display: block;
  background: #111;
}

.card-mid {
  display: flex;
  gap: 0;
  flex: 1;
}

.card-traj {
  width: 220px;
  flex-shrink: 0;
  border-radius: 0 0 0 8px;
  overflow: hidden;
  background: #16233a;
}

.card-traj img {
  width: 220px;
  height: 100%;
  object-fit: contain;
  display: block;
}

.card-metrics {
  flex: 1;
  padding: 8px 10px;
  background: #16233a;
  border-radius: 0 0 8px 0;
  border-left: 1px solid #2a3a55;
  display: flex;
  flex-direction: column;
  justify-content: flex-start;
  min-height: 130px;
}

.card-footer {
  padding: 6px 10px;
  font-size: 11px;
  color: #9fb2cc;
  border-top: 1px solid #2a3a55;
  display: flex;
  align-items: center;
  gap: 6px;
  overflow: hidden;
  white-space: nowrap;
}

.card-footer b { color: #e8eef7; }
.terrain-badge {
  flex-shrink: 0;
  font-size: 10px;
  background: #1d2c47;
  color: #5fd0c4;
  border-radius: 4px;
  padding: 1px 6px;
}

/* ── metrics table (inside card) ── */
table.metrics { border-collapse: collapse; width: 100%; font-size: 12px; }
table.metrics th {
  background: #1d2c47; color: #9fb2cc; padding: 4px 7px; text-align: right;
  border-bottom: 1px solid #2a3a55;
}
table.metrics th:first-child { text-align: left; }
table.metrics td { padding: 4px 7px; border-bottom: 1px solid #1a2740; text-align: right; }
table.metrics td:first-child { text-align: left; }
table.metrics tr:hover td { background: #1d2c47; }

/* ── summary tables ── */
table.summary { border-collapse: collapse; width: 100%; font-size: 13px; margin: 8px 0 16px; }
table.summary th {
  background: #1d2c47; color: #9fb2cc; padding: 7px 12px; text-align: right;
  border-bottom: 2px solid #2a3a55;
}
table.summary th:first-child { text-align: left; }
table.summary td { padding: 7px 12px; border-bottom: 1px solid #1a2740; text-align: right; }
table.summary td:first-child { text-align: left; color: #5fd0c4; }
table.summary tr:hover td { background: #1d2c47; }

/* ── ADE color classes ── */
.good  { color: #7be0a0; }
.warn  { color: #ffb454; }
.bad   { color: #ff6b6b; }

/* ── model color classes ── */
.c-ootb { color: #5fd0c4; }
.c-s1   { color: #ffb454; }
.c-s2   { color: #ff6b6b; }

section { border-top: 1px solid #1d2c47; padding-top: 6px; margin-top: 18px; }
.loss-wrap { margin: 12px 0 20px; }
.loss-wrap img { border-radius: 8px; max-width: 860px; width: 100%; }

/* ── tabs ── */
.tab-bar {
  display: flex; gap: 0; margin: 12px 0 0;
  border-bottom: 2px solid #2a3a55;
}
.tab-btn {
  padding: 7px 18px; font-size: 13px; font-weight: 600; cursor: pointer;
  background: none; border: none; border-bottom: 3px solid transparent;
  color: #9fb2cc; margin-bottom: -2px; transition: color .15s, border-color .15s;
}
.tab-btn:hover { color: #e8eef7; }
.tab-btn.active { color: #5fd0c4; border-bottom-color: #5fd0c4; }
.tab-btn.bad-tab.active { color: #ff6b6b; border-bottom-color: #ff6b6b; }
.tab-panel { display: none; }
.tab-panel.active { display: block; }

/* ── legend row ── */
.legend-row {
  display: flex;
  gap: 16px;
  align-items: center;
  margin: 6px 0 14px;
  font-size: 12px;
  flex-wrap: wrap;
}
.legend-row .swatch {
  display: inline-block;
  width: 14px;
  height: 14px;
  border-radius: 3px;
  margin-right: 5px;
  vertical-align: middle;
  flex-shrink: 0;
}
.legend-item {
  display: flex;
  align-items: center;
  color: #e8eef7;
}
"""


def fmt(v, prec=3):
    return "—" if v is None else f"{v:.{prec}f} m"


def color_ade(v):
    if v is None:
        return ""
    if v < 1.5:
        return " class='good'"
    if v < 3.0:
        return " class='warn'"
    return " class='bad'"


LEGEND_HTML = (
    "<div class='legend-row'>"
    f"<div class='legend-item'><span class='swatch' style='background:{COL_GT}'></span>GT</div>"
    f"<div class='legend-item'><span class='swatch' style='background:{COL_OOTB}'></span>OOTB</div>"
    f"<div class='legend-item'><span class='swatch' style='background:{COL_P1}'></span>Phase 1</div>"
    f"<div class='legend-item'><span class='swatch' style='background:{COL_P2}'></span>Phase 2</div>"
    "</div>"
)


def main():
    os.makedirs(ASSETS, exist_ok=True)
    os.makedirs(VIDEOS, exist_ok=True)

    segs = json.load(open(VAL_JSON))
    print(f"Val segments: {len(segs)}")

    # ── load results ──────────────────────────────────────────────────────────
    ootb_wp = load_ootb_wp_dir(OOTB_WP_DIR)   # has waypoints + gt_waypoints
    ootb    = load_ootb_index(OOTB_JSONL)      # fallback for metrics if wp dir missing
    s1      = load_sft_dir(STAGE1_DIR)
    s2      = load_sft_dir(STAGE2_DIR)

    print(f"OOTB WP results: {len(ootb_wp)} (per-sample JSONs with waypoints)")
    print(f"OOTB JSONL:      {len(ootb)} total (metrics fallback)")
    print(f"Stage 1 results: {len(s1)}")
    print(f"Stage 2 results: {len(s2)}")

    if not s1:
        print("  Stage 1 eval not yet complete — building without Stage 1 trajectories")

    # prefer ootb_wp for metrics; fall back to ootb jsonl
    def get_ootb(key):
        return ootb_wp.get(key) or ootb.get(key)

    # ── parse loss logs ───────────────────────────────────────────────────────
    steps1, losses1 = parse_loss_log(LOG_STAGE1)
    steps2, losses2 = parse_loss_log(LOG_STAGE2)
    loss_png = os.path.join(ASSETS, "loss_curve.png")
    make_loss_plot(steps1, losses1, steps2, losses2, loss_png)
    print(f"Loss plot: {loss_png}")

    # ── build per-segment records ─────────────────────────────────────────────
    records = []
    for seg in segs:
        clip, t0 = seg["clip_id"], int(seg["t0_us"])
        key = (clip, t0)
        r_ootb = get_ootb(key)
        records.append({
            "clip":    clip,
            "t0":      t0,
            "terrain": terrain(clip),
            "ootb":    r_ootb,
            "s1":      s1.get(key),
            "s2":      s2.get(key),
        })

    # ── generate trajectory + image plots (skip if cached) ───────────────────
    print(f"\nGenerating trajectory plots (skip if cached)...")
    regen = 0
    for i, row in enumerate(records):
        clip, t0 = row["clip"], row["t0"]
        tag = f"{clip}_{t0}"

        # camera image at t0
        img_path = os.path.join(ASSETS, f"{tag}_img.jpg")
        if not os.path.exists(img_path):
            make_img_plot(clip, t0, img_path)

        # trajectory comparison — regenerate only when missing
        traj_path = os.path.join(ASSETS, f"{tag}_traj.png")
        if not os.path.exists(traj_path):
            regen += 1
            r_ootb = row["ootb"]
            gt_wp  = r_ootb.get("gt_waypoints") if r_ootb else None
            ow     = r_ootb.get("waypoints")    if r_ootb else None
            s1w    = row["s1"].get("waypoints") if row["s1"] else None
            s2w    = row["s2"].get("waypoints") if row["s2"] else None
            try:
                make_traj_plot(clip, t0, gt_wp, ow, s1w, s2w, traj_path)
            except Exception as e:
                print(f"  traj plot error {clip}@{t0}: {e}")

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(records)} clips processed ({regen} new plots)")

    print(f"Plots done ({regen} regenerated, {len(records)-regen} cached).")

    # ── aggregate metrics ─────────────────────────────────────────────────────
    def agg(key, rows):
        vals = [r[key]["minADE_m"] for r in rows if r.get(key)]
        fdes = [r[key]["FDE_m"]    for r in rows if r.get(key)]
        if not vals:
            return None, None, None, 0
        return mean(vals), median(vals), mean(fdes), len(vals)

    by_terrain = defaultdict(list)
    for row in records:
        by_terrain[row["terrain"]].append(row)

    terrains_present = [t for t in TERRAIN_ORDER if by_terrain.get(t)]

    # ── HTML BUILD ────────────────────────────────────────────────────────────
    H = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<title>Alpamayo 1.5 TartanDrive Evaluation</title>",
        f"<style>{CSS}</style></head><body>",
    ]

    # ── header ────────────────────────────────────────────────────────────────
    H.append("<header>")
    H.append("<h1>Alpamayo 1.5 TartanDrive Evaluation</h1>")
    n_s1 = len(s1); n_s2 = len(s2)
    status_s1 = f"{n_s1}/{len(segs)} segments" if n_s1 else "running"
    H.append(
        "<div class='muted'>"
        "Train: 42 clips · 1,801 keyframes (4s stride) &nbsp;|&nbsp; "
        "Val: 12 clips · 499 keyframes (10s stride)"
        "&nbsp;&nbsp;"
        "<a href='https://share.google/PcHxFQJMbHnYynLyV' target='_blank' "
        "style='color:#5fd0c4;font-size:12px;border:1px solid #5fd0c4;"
        "border-radius:4px;padding:2px 8px;text-decoration:none;margin-left:6px'>"
        "&#128196; Metric Reference</a>"
        "</div>"
    )

    # global KPIs
    H.append("<div class='kpi-row'>")
    mn_o, _, fde_o, n_o = agg("ootb", records)
    mn_1, _, fde_1, n_1 = agg("s1",   records)
    mn_2, _, fde_2, n_2 = agg("s2",   records)
    for label, mn, fde, n, cls in [
        ("OOTB",    mn_o, fde_o, n_o, ""),
        ("Phase 1", mn_1, fde_1, n_1, ""),
        ("Phase 2", mn_2, fde_2, n_2, "good"),
    ]:
        if mn is not None:
            H.append(
                f"<div class='kpi {cls}'>"
                f"<div class='v'>{mn:.3f} m</div>"
                f"<div class='l'>{label} — mean minADE</div></div>"
            )
            H.append(
                f"<div class='kpi'>"
                f"<div class='v' style='font-size:16px'>{fde:.3f} m</div>"
                f"<div class='l'>{label} — mean FDE</div></div>"
            )
    if mn_o and mn_2:
        pct = (mn_o - mn_2) / mn_o * 100
        H.append(
            f"<div class='kpi better'>"
            f"<div class='v'>−{pct:.0f}%</div>"
            f"<div class='l'>minADE vs OOTB</div></div>"
        )
    H.append("</div>")

    # TOC
    H.append(
        "<div class='toc'>"
        "<a href='#summary'>Summary Table</a> "
        + " ".join(f"<a href='#{t}'>{t} ({len(by_terrain[t])})</a>"
                   for t in terrains_present)
        + " <a href='#loss'>Training Loss</a>"
        + "</div>"
    )
    H.append("</header><div class='wrap'>")

    # ── Summary table ─────────────────────────────────────────────────────────
    H.append("<section id='summary'><h2>Summary — All Terrains</h2>")
    H.append(
        "<table class='summary'><tr><th>Terrain</th><th>N</th>"
        f"<th class='c-ootb'>OOTB minADE</th>"
        f"<th class='c-s1'>Phase 1 minADE</th>"
        f"<th class='c-s2'>Phase 2 minADE</th>"
        f"<th class='c-ootb'>OOTB FDE</th>"
        f"<th class='c-s2'>Phase 2 FDE</th>"
        "</tr>"
    )
    for t in terrains_present + ["TOTAL"]:
        rows_t = records if t == "TOTAL" else by_terrain[t]
        mn_o, md_o, fde_o, n_o = agg("ootb", rows_t)
        mn_1, md_1, fde_1, n_1 = agg("s1",   rows_t)
        mn_2, md_2, fde_2, n_2 = agg("s2",   rows_t)
        n = len(rows_t)
        bold = (" style='font-weight:600;border-top:2px solid #2a3a55'"
                if t == "TOTAL" else "")
        H.append(
            f"<tr{bold}><td>{t}</td><td>{n}</td>"
            f"<td>{fmt(mn_o)}</td>"
            f"<td>{fmt(mn_1) if n_1 else '⏳'}</td>"
            f"<td{color_ade(mn_2)}>{fmt(mn_2)}</td>"
            f"<td>{fmt(fde_o)}</td>"
            f"<td>{fmt(fde_2)}</td>"
            "</tr>"
        )
    H.append("</table></section>")

    # ── Per-terrain sections ───────────────────────────────────────────────────
    def displacement(row) -> float:
        """Total path length of GT future trajectory — proxy for vehicle motion."""
        r = row.get("ootb") or row.get("s2") or row.get("s1")
        if not r:
            return 0.0
        wp = r.get("gt_waypoints") or r.get("waypoints")
        if not wp or len(wp) < 2:
            return 0.0
        pts = np.array(wp)
        return float(np.linalg.norm(pts[-1]))  # displacement at 6.4 s

    TOP_N_BEST  = 5
    TOP_N_WORST = 3
    MIN_DISP    = 3.0   # metres — minimum displacement to be considered "moving"

    def worst_ade(row) -> float:
        """Phase 2 minADE (or best available) — used to rank worst clips."""
        for key in ("s2", "s1", "ootb"):
            r = row.get(key)
            if r:
                return r.get("minADE_m", 0.0)
        return 0.0

    def render_card_grid(rows, H):
        H.append("<div class='grid'>")
        for row in rows:
            clip, t0 = row["clip"], row["t0"]
            tag       = f"{clip}_{t0}"
            img_path  = os.path.join(ASSETS, f"{tag}_img.jpg")
            traj_path = os.path.join(ASSETS, f"{tag}_traj.png")
            overlay_abs = os.path.join(OUT_DIR, "videos_overlay", f"{tag}.mp4")
            vid_abs     = os.path.join(VIDEOS, f"{tag}.mp4")
            overlay_rel = f"videos_overlay/{tag}.mp4"
            vid_rel     = f"videos/{tag}.mp4"

            H.append("<div class='card'>")

            # video
            if os.path.exists(overlay_abs):
                H.append(f"<video src='{overlay_rel}' autoplay muted loop playsinline preload='metadata'></video>")
            elif os.path.exists(vid_abs):
                H.append(f"<video src='{vid_rel}' autoplay muted loop playsinline preload='metadata'></video>")
            else:
                fb = img_tag(img_path, "")
                H.append(fb.replace("<img ", "<img class='fallback-img' ") if fb
                         else "<div style='height:160px;background:#111'></div>")

            # mid row
            H.append("<div class='card-mid'>")
            H.append("<div class='card-traj'>")
            traj_html = img_tag(traj_path, "width:220px;display:block")
            H.append(traj_html if traj_html else "<div style='width:220px;height:130px;background:#111'></div>")
            H.append("</div>")

            H.append("<div class='card-metrics'>")
            H.append("<table class='metrics'><tr><th>Model</th><th>minADE</th><th>FDE</th></tr>")
            for label, key, color in [("OOTB","ootb",COL_OOTB),("P1","s1",COL_P1),("P2","s2",COL_P2)]:
                r = row.get(key)
                if r:
                    ade = r["minADE_m"]; fde_v = r["FDE_m"]
                    H.append(f"<tr><td style='color:{color}'>{label}</td>"
                             f"<td{color_ade(ade)}>{ade:.2f} m</td><td>{fde_v:.2f} m</td></tr>")
                else:
                    H.append(f"<tr><td style='color:{color}'>{label}</td><td>—</td><td>—</td></tr>")
            H.append("</table></div></div>")  # .card-metrics .card-mid

            clip_short = clip[:42] + ("…" if len(clip) > 42 else "")
            H.append(f"<div class='card-footer'><b>{html_mod.escape(clip_short)}</b>"
                     f" @ {t0/1e6:.1f}s"
                     f"<span class='terrain-badge'>{html_mod.escape(row['terrain'])}</span></div>")
            H.append("</div>")  # .card
        H.append("</div>")  # .grid

    for t in terrains_present:
        all_rows = by_terrain[t]
        total_t  = len(all_rows)

        # moving = displacement at 6.4s > MIN_DISP
        moving = [r for r in all_rows if displacement(r) >= MIN_DISP]

        # best: highest displacement (most movement), top 5
        best = sorted(moving, key=displacement, reverse=True)[:TOP_N_BEST]
        best = sorted(best, key=lambda r: r["t0"])

        # worst: highest minADE, moving only, top 3
        worst = sorted(moving, key=worst_ade, reverse=True)[:TOP_N_WORST]
        worst = sorted(worst, key=lambda r: r["t0"])

        label_h2 = t.replace("_", " ").title()
        H.append(f"<section id='{t}'><h2>{label_h2}</h2>")

        # terrain aggregate table (over all moving clips)
        H.append("<table class='summary'><tr><th>Model</th><th>N</th>"
                 "<th>mean minADE</th><th>median minADE</th><th>mean FDE</th></tr>")
        for label, key, color in [("OOTB","ootb",COL_OOTB),("Phase 1","s1",COL_P1),("Phase 2","s2",COL_P2)]:
            mn, md, fde, n = agg(key, all_rows)
            H.append(f"<tr><td style='color:{color}'>{label}</td><td>{n}</td>"
                     f"<td>{fmt(mn)}</td><td>{fmt(md)}</td><td>{fmt(fde)}</td></tr>")
        H.append("</table>")

        H.append(LEGEND_HTML)

        # tab bar
        tab_id_best  = f"tab-best-{t}"
        tab_id_worst = f"tab-worst-{t}"
        H.append(
            f"<div class='tab-bar'>"
            f"<button class='tab-btn active' onclick=\"switchTab(this,'{tab_id_best}')\">Best {len(best)}</button>"
            f"<button class='tab-btn bad-tab' onclick=\"switchTab(this,'{tab_id_worst}')\">Worst {len(worst)}</button>"
            f"</div>"
        )

        # best panel
        H.append(f"<div class='tab-panel active' id='{tab_id_best}'>")
        render_card_grid(best, H)
        H.append("</div>")

        # worst panel
        H.append(f"<div class='tab-panel' id='{tab_id_worst}'>")
        render_card_grid(worst, H)
        H.append("</div>")

        H.append("</section>")

    # ── Loss curves (at end) ──────────────────────────────────────────────────
    H.append("<section id='loss'><h2>SFT Training Loss</h2>")
    H.append(f"<div class='loss-wrap'>{img_tag(loss_png)}</div>")
    H.append("</section>")

    H.append("""<script>
function switchTab(btn, panelId) {
  const section = btn.closest('section');
  section.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  section.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  section.querySelector('#' + panelId).classList.add('active');
}
</script>""")
    H.append("</div></body></html>")

    out_path = os.path.join(OUT_DIR, "index.html")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write("\n".join(H))
    print(f"\nDeck written → {out_path}")

    # console summary
    print("\n=== Global ===")
    for label, key in [("OOTB", "ootb"), ("Phase 1", "s1"), ("Phase 2", "s2")]:
        mn, md, fde_v, n = agg(key, records)
        if mn:
            print(f"  {label:<12} n={n}  minADE={mn:.3f}  median={md:.3f}  FDE={fde_v:.3f}")
        else:
            print(f"  {label:<12} (no results)")
    print("\n=== By terrain ===")
    for t in terrains_present:
        rows_t = by_terrain[t]
        mn2, _, fde2, n2 = agg("s2",   rows_t)
        mno, _, fdeo, no = agg("ootb", rows_t)
        if mn2 and mno:
            pct = (mno - mn2) / mno * 100
            print(f"  {t:<22} n={n2}  OOTB={mno:.3f}  Phase2={mn2:.3f}  ({pct:+.0f}%)")


if __name__ == "__main__":
    main()
