# SPDX-License-Identifier: Apache-2.0
"""Build HTML deck comparing OOTB vs SFT Phase 1 vs SFT Phase 1 v2 on TartanDrive val set.

Includes SFT training loss curves, per-clip 3-way trajectory plots, and aggregate metrics.
Run from the alpamayo-coc-autolabeler project root with standard venv (matplotlib, numpy).

    python scripts/build_sft_deck.py
"""
from __future__ import annotations
import glob, html, json, os, re, subprocess, sys
from collections import defaultdict
from statistics import mean, median

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── directories ────────────────────────────────────────────────────────────────
OOTB_DIR      = "data/offroad_alpamayo_full"
SFT1_DIR      = "data/offroad_sft_phase1"
SFT1V2_DIR    = "data/offroad_sft_phase1_v2"
LOG_PHASE1    = "data/sft_stage1_offroad.log"
LOG_PHASE1_V2 = "data/sft_stage1_offroad_v2.log"
VAL_JSON      = "data/offroad_sft/val_examples.json"
EGO_ZIP       = "data/offroad/labels/egomotion/egomotion.chunk_0000.zip"
VIDEO_DIR     = "data/offroad_videos/camera"
OUT_DIR       = "docs/deck_sft"
ASSETS        = os.path.join(OUT_DIR, "assets")
VIDEO_ASSETS  = os.path.join(ASSETS, "videos")

# seconds before/after t0 for trimmed clip
VIDEO_PRE_S  = 3.0   # show 3s of history before t0
VIDEO_POST_S = 6.5   # show the full 6.4s prediction horizon + margin

MODELS = [
    ("OOTB", OOTB_DIR, "#5fd0c4"),
    ("SFT Phase1", SFT1_DIR, "#ffb454"),
    ("SFT Phase1 v2", SFT1V2_DIR, "#ff6b6b"),
]

# ── helpers ────────────────────────────────────────────────────────────────────
def dom_cat(clip: str) -> str:
    c = re.sub(r"_\d{3}$", "", clip)
    c = re.sub(r"_?\d{4}-\d{2}-\d{2}(-\d{2}-\d{2}-\d{2})?", "", c).strip("_")
    for key, name in [("slag_heap", "slag_heap"), ("meadows", "meadows"),
                      ("figure_8", "figure_8"), ("turnpike", "turnpike"),
                      ("rough_rider", "turnpike"), ("gupta", "gupta_warehouse"),
                      ("warehouse", "gupta_warehouse")]:
        if c.startswith(key):
            return name
    return "other"


def load_result(out_dir: str, clip: str, t0: int) -> dict | None:
    p = os.path.join(out_dir, f"{clip}_{t0}.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def parse_loss_log(path: str) -> tuple[list[int], list[float]]:
    """Extract (step, loss) pairs from HF Trainer stdout."""
    steps, losses = [], []
    pat = re.compile(r"'loss':\s*([\d.]+).*?'epoch':\s*([\d.]+)", re.S)
    step_pat = re.compile(r"(\d+)/\d+\s*\[")
    if not os.path.exists(path):
        return [], []
    text = open(path).read()
    # Try JSON-style log lines first
    for m in re.finditer(r"\{'loss':\s*([\d.]+)[^}]*'epoch':\s*([\d.]+)\}", text):
        loss_val = float(m.group(1))
        losses.append(loss_val)
    # Infer step numbers (logged every 5 steps for 350 steps)
    for i, loss in enumerate(losses):
        steps.append((i + 1) * 5)
    return steps, losses


def trim_video(clip: str, t0_us: int, out_path: str) -> bool:
    """Trim the front-camera MP4 to a window around t0 using ffmpeg stream-copy.
    Returns True if the output file was created (or already existed)."""
    if os.path.exists(out_path):
        return True
    src = os.path.join(VIDEO_DIR, f"{clip}.camera_front_wide_120fov.mp4")
    if not os.path.exists(src):
        return False
    start_s = max(0.0, t0_us / 1e6 - VIDEO_PRE_S)
    duration_s = VIDEO_PRE_S + VIDEO_POST_S
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{start_s:.3f}", "-i", src,
             "-t", f"{duration_s:.3f}", "-c", "copy", "-an", out_path],
            check=True, capture_output=True,
        )
        return True
    except Exception as e:
        print(f"  video trim failed for {clip}@{t0_us}: {e}")
        return False


def gt_xy_from_ego(clip: str, t0: int, n: int = 64, dt: float = 0.1) -> np.ndarray | None:
    try:
        from tartandrive_to_alpamayo import _load_egomotion, _interp_pose
        ts, xyz, quat = _load_egomotion(EGO_ZIP, clip)
        fut = t0 + (np.arange(1, n + 1) * dt * 1e6)
        fxyz, _ = _interp_pose(ts, xyz, quat, fut)
        t0xyz, t0rot = _interp_pose(ts, xyz, quat, np.array([float(t0)]))
        return t0rot[0].inv().apply(fxyz - t0xyz[0])[:, :2]
    except Exception:
        return None


def make_loss_plot(steps: list[int], losses: list[float], label: str, color: str,
                   path: str, offset_step: int = 0, ylim: tuple = (2.0, 4.0)) -> None:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    if not steps:
        return
    xs = [s + offset_step for s in steps]
    fig, ax = plt.subplots(figsize=(6, 2.8), facecolor="#16233a")
    ax.set_facecolor("#16233a")
    ax.plot(xs, losses, color=color, lw=1.8, label=label)
    ax.set_xlabel("global step", color="#9fb2cc", fontsize=9)
    ax.set_ylabel("loss", color="#9fb2cc", fontsize=9)
    ax.tick_params(colors="#9fb2cc", labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#2a3a55")
    ax.set_ylim(*ylim)
    ax.set_title(label, color="#e8eef7", fontsize=11)
    ax.legend(fontsize=8, labelcolor="#e8eef7", facecolor="#0e1726", edgecolor="#2a3a55")
    fig.tight_layout(pad=0.6)
    fig.savefig(path, dpi=110, facecolor="#16233a")
    plt.close(fig)


def make_combined_loss_plot(steps1, losses1, steps2, losses2, path: str) -> None:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.2), facecolor="#16233a")
    ax.set_facecolor("#16233a")
    if steps1:
        ax.plot(steps1, losses1, color="#ffb454", lw=1.8, label="Phase 1 (ckpt-350)")
    if steps2:
        xs2 = [s + max(steps1, default=0) for s in steps2]
        ax.plot(xs2, losses2, color="#ff6b6b", lw=1.8, label="Phase 1 v2 (ckpt-700)")
    if steps1 and steps2:
        ax.axvline(max(steps1), color="#5fd0c4", lw=1, ls="--", alpha=0.6, label="resume point")
    ax.set_xlabel("global step", color="#9fb2cc", fontsize=9)
    ax.set_ylabel("training loss", color="#9fb2cc", fontsize=9)
    ax.tick_params(colors="#9fb2cc", labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#2a3a55")
    ax.set_title("SFT Training Loss", color="#e8eef7", fontsize=12)
    ax.legend(fontsize=9, labelcolor="#e8eef7", facecolor="#0e1726", edgecolor="#2a3a55")
    fig.tight_layout(pad=0.8)
    fig.savefig(path, dpi=120, facecolor="#16233a")
    plt.close(fig)


def make_traj_plot(clip: str, t0: int, model_preds: list[tuple[str, np.ndarray, str]],
                   path: str) -> None:
    """Overlay GT + multiple model predictions on one plot."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.0, 3.2), facecolor="#16233a")
    ax.set_facecolor("#16233a")
    gt = gt_xy_from_ego(clip, t0)
    if gt is not None:
        ax.plot(gt[:, 1], gt[:, 0], "g-", lw=2.0, label="GT", zorder=10)
    for label, wp, color in model_preds:
        if wp is not None and len(wp):
            wp = np.array(wp)
            ax.plot(wp[:, 1], wp[:, 0], "-", lw=1.3, color=color, label=label, alpha=0.85)
    ax.scatter([0], [0], c="white", marker="^", s=24, zorder=15)
    ax.invert_xaxis()
    ax.set_aspect("equal", "datalim")
    ax.tick_params(labelsize=5, colors="#9fb2cc")
    for sp in ax.spines.values():
        sp.set_color("#2a3a55")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, fontsize=6, labelcolor="#e8eef7", facecolor="#0e1726",
                  edgecolor="#2a3a55", loc="best")
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=100, facecolor="#16233a")
    plt.close(fig)


# ── CSS ────────────────────────────────────────────────────────────────────────
CSS = """
body{background:#0e1726;color:#e8eef7;font:15px/1.55 -apple-system,Segoe UI,Roboto,Arial,sans-serif;margin:0;padding:0 0 80px}
header{padding:34px 56px;border-bottom:1px solid #2a3a55}
h1{font-size:30px;margin:0 0 6px}h2{font-size:24px;color:#5fd0c4;margin:34px 0 6px}
h3{font-size:18px;color:#9fb2cc;margin:20px 0 4px}
.wrap{padding:0 56px}.muted{color:#9fb2cc;font-size:13px}
a{color:#5fd0c4}
.toc{margin:14px 0 20px}.toc a{margin-right:16px;font-size:14px}
.kpi{display:flex;gap:14px;flex-wrap:wrap;margin:10px 0 6px}
.kpi .c{background:#16233a;border:1px solid #2a3a55;border-radius:10px;padding:8px 14px;text-align:center}
.kpi .v{font-size:22px;font-weight:700;color:#ffb454}.kpi .l{font-size:12px;color:#9fb2cc}
.analysis{background:#16233a;border-left:3px solid #5fd0c4;border-radius:8px;padding:12px 16px;margin:10px 0 16px;font-size:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:16px}
.card{background:#16233a;border:1px solid #2a3a55;border-radius:10px;padding:12px}
.card img{width:100%;border-radius:6px;background:#111}
.badge{display:inline-block;font-size:11px;background:#1d2c47;border:1px solid #2a3a55;border-radius:6px;padding:1px 7px;margin:2px 0}
.m{font-size:12px;color:#cfe;margin:2px 0}
.lbl{font-size:12px;color:#9fb2cc;margin-top:3px}.lbl b{color:#e8eef7}
.bad{color:#ff6b6b}.good{color:#7be0a0}.warn{color:#ffb454}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}
th{background:#1d2c47;color:#9fb2cc;padding:6px 10px;text-align:right;border-bottom:1px solid #2a3a55}
th:first-child{text-align:left}
td{padding:5px 10px;border-bottom:1px solid #1a2740;text-align:right;color:#e8eef7}
td:first-child{text-align:left;color:#5fd0c4}
tr:hover td{background:#1d2c47}
.model-ootb{color:#5fd0c4}.model-sft1{color:#ffb454}.model-sft1v2{color:#ff6b6b}
section{border-top:1px solid #1d2c47;padding-top:8px;margin-top:20px}
.loss-wrap{display:flex;gap:20px;flex-wrap:wrap;margin:10px 0 20px}
.loss-wrap img{border-radius:8px;max-width:100%}
"""


def main():
    os.makedirs(ASSETS, exist_ok=True)
    os.makedirs(VIDEO_ASSETS, exist_ok=True)

    # ── load val segment list ──────────────────────────────────────────────────
    segs = json.load(open(VAL_JSON))

    # ── parse loss logs ────────────────────────────────────────────────────────
    steps1, losses1 = parse_loss_log(LOG_PHASE1)
    steps2, losses2 = parse_loss_log(LOG_PHASE1_V2)

    # ── generate loss curve plots ──────────────────────────────────────────────
    loss_combined_png = os.path.join(ASSETS, "loss_combined.png")
    make_combined_loss_plot(steps1, losses1, steps2, losses2, loss_combined_png)
    print(f"Loss plot: {loss_combined_png}")

    # ── load all per-clip results ──────────────────────────────────────────────
    records = []
    for seg in segs:
        clip, t0 = seg["clip_id"], int(seg["t0_us"])
        row = {"clip": clip, "t0": t0, "cat": dom_cat(clip)}
        for label, d, _color in MODELS:
            r = load_result(d, clip, t0)
            row[label] = r
        records.append(row)

    # ── trim per-segment videos ───────────────────────────────────────────────
    print("Trimming videos...")
    for row in records:
        clip, t0 = row["clip"], row["t0"]
        vid_out = os.path.join(VIDEO_ASSETS, f"{clip}_{t0}.mp4")
        row["video"] = trim_video(clip, t0, vid_out)
    n_vids = sum(1 for r in records if r["video"])
    print(f"Videos ready: {n_vids}/{len(records)}")

    # ── generate 3-way trajectory plots ──────────────────────────────────────
    for row in records:
        clip, t0 = row["clip"], row["t0"]
        preds = []
        for label, _, color in MODELS:
            r = row[label]
            wp = np.array(r["waypoints"]) if r else None
            preds.append((label, wp, color))
        png = os.path.join(ASSETS, f"{clip}_{t0}_compare.png")
        try:
            make_traj_plot(clip, t0, preds, png)
        except Exception as e:
            print(f"  plot error {clip}@{t0}: {e}")
    print(f"Generated {len(records)} trajectory comparison plots")

    # ── compute aggregate metrics ──────────────────────────────────────────────
    def agg(label, rows):
        vals = [r[label]["minADE_m"] for r in rows if r.get(label)]
        fdes = [r[label]["FDE_m"] for r in rows if r.get(label)]
        return (mean(vals) if vals else None, median(vals) if vals else None,
                mean(fdes) if fdes else None, len(vals))

    # group by category
    by_cat = defaultdict(list)
    for row in records:
        by_cat[row["cat"]].append(row)

    # ── HTML BUILD ─────────────────────────────────────────────────────────────
    H = [f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
         f"<title>SFT Comparison — TartanDrive Val</title>"
         f"<style>{CSS}</style></head><body>"]

    # ── header ────────────────────────────────────────────────────────────────
    n_covered = sum(1 for r in records if any(r.get(lbl) for lbl, _, _ in MODELS))
    H.append("<header>")
    H.append("<h1>Alpamayo 1.5 SFT — TartanDrive Validation Comparison</h1>")
    H.append(f"<div class='muted'>{len(records)} val segments · 3 models: "
             "<span class='model-ootb'>OOTB</span> · "
             "<span class='model-sft1'>SFT Phase 1 (ckpt-350)</span> · "
             "<span class='model-sft1v2'>SFT Phase 1 v2 (ckpt-700)</span>"
             " · GT (green) in ego frame @ t0</div>")

    # global KPIs
    for label, _, _ in MODELS:
        mn, md, fde_m, n = agg(label, records)
        if mn is not None:
            H.append(f"<div class='kpi'>"
                     f"<div class='c'><div class='v' style='font-size:15px'>{label}</div><div class='l'>model</div></div>"
                     f"<div class='c'><div class='v'>{mn:.3f} m</div><div class='l'>mean minADE</div></div>"
                     f"<div class='c'><div class='v'>{md:.3f} m</div><div class='l'>median minADE</div></div>"
                     f"<div class='c'><div class='v'>{fde_m:.3f} m</div><div class='l'>mean FDE</div></div>"
                     f"<div class='c'><div class='v'>{n}</div><div class='l'>clips evaluated</div></div>"
                     f"</div>")

    # TOC
    cats = sorted(by_cat.keys())
    H.append("<div class='toc'>"
             "<a href='#loss'>Loss Curves</a> "
             "<a href='#global'>Global Metrics</a> "
             + " ".join(f"<a href='#{c}'>{c} ({len(by_cat[c])})</a>" for c in cats)
             + "</div>")
    H.append("</header><div class='wrap'>")

    # ── SFT Loss curves ────────────────────────────────────────────────────────
    H.append("<section id='loss'><h2>SFT Training Loss</h2>")
    H.append(f"<div class='loss-wrap'><img src='assets/loss_combined.png' style='max-width:700px'></div>")

    # Loss curve summary
    if losses1:
        H.append("<div class='analysis'>")
        H.append(f"<b>Phase 1</b> (350 steps, 5 epochs): "
                 f"loss {losses1[0]:.3f} → {losses1[-1]:.3f} "
                 f"(Δ = {losses1[0]-losses1[-1]:.3f}). ")
        if losses2:
            H.append(f"<b>Phase 1 v2</b> (resumed from ckpt-350, another 350 steps): "
                     f"loss {losses2[0]:.3f} → {losses2[-1]:.3f} "
                     f"(Δ = {losses2[0]-losses2[-1]:.3f}). "
                     f"Phase 1 v2 shows lower training loss but <b>higher minADE</b> on the val set "
                     f"— signs of overfitting on the slag_heap-heavy training distribution.")
        H.append("</div>")
    H.append("</section>")

    # ── Global metrics table ───────────────────────────────────────────────────
    H.append("<section id='global'><h2>Global Metrics — All 25 Val Segments</h2>")
    H.append("<table><tr><th>Model</th><th>Clips</th><th>Mean minADE</th>"
             "<th>Median minADE</th><th>Mean FDE</th></tr>")
    for label, _, _ in MODELS:
        mn, md, fde_m, n = agg(label, records)
        if mn is not None:
            H.append(f"<tr><td>{label}</td><td>{n}</td>"
                     f"<td>{mn:.3f} m</td><td>{md:.3f} m</td><td>{fde_m:.3f} m</td></tr>")
        else:
            H.append(f"<tr><td>{label}</td><td>0</td><td>—</td><td>—</td><td>—</td></tr>")
    H.append("</table>")
    H.append("</section>")

    # ── Per-category sections ──────────────────────────────────────────────────
    for cat in cats:
        rows = by_cat[cat]
        anchor = re.sub(r"\W", "_", cat)
        H.append(f"<section id='{anchor}'><h2>{cat} — {len(rows)} clips</h2>")

        # Per-cat metrics table
        H.append("<table><tr><th>Model</th><th>Clips</th><th>Mean minADE</th>"
                 "<th>Median minADE</th><th>Mean FDE</th></tr>")
        for label, _, _ in MODELS:
            mn, md, fde_m, n = agg(label, rows)
            H.append(f"<tr><td>{label}</td><td>{n}</td>"
                     f"<td>{'—' if mn is None else f'{mn:.3f} m'}</td>"
                     f"<td>{'—' if md is None else f'{md:.3f} m'}</td>"
                     f"<td>{'—' if fde_m is None else f'{fde_m:.3f} m'}</td></tr>")
        H.append("</table>")

        # Per-clip cards
        H.append("<div class='grid'>")
        for row in sorted(rows, key=lambda r: r["t0"]):
            clip, t0 = row["clip"], row["t0"]
            png = os.path.join(ASSETS, f"{clip}_{t0}_compare.png")
            rel_png = os.path.relpath(png, OUT_DIR)
            vid_path = os.path.join(VIDEO_ASSETS, f"{clip}_{t0}.mp4")
            rel_vid = os.path.relpath(vid_path, OUT_DIR)
            H.append("<div class='card'>")
            if row.get("video") and os.path.exists(vid_path):
                H.append(f"<video src='{rel_vid}' controls muted loop playsinline preload='none' "
                         f"style='width:100%;border-radius:6px;background:#000;margin-bottom:6px'></video>")
            if os.path.exists(png):
                H.append(f"<img src='{rel_png}' alt='trajectory'/>")
            H.append(f"<div class='lbl'><b>{html.escape(clip[:36])}</b> @ {t0/1e6:.1f}s</div>")
            # metrics row per model
            H.append("<table style='margin:4px 0'>")
            H.append("<tr><th>Model</th><th>minADE</th><th>FDE</th></tr>")
            for label, _, color in MODELS:
                r = row.get(label)
                if r:
                    ade = r["minADE_m"]
                    fde = r["FDE_m"]
                    cls = "good" if ade < 1.5 else ("warn" if ade < 3.0 else "bad")
                    H.append(f"<tr><td style='color:{color}'>{label}</td>"
                             f"<td class='{cls}'>{ade:.3f} m</td>"
                             f"<td>{fde:.3f} m</td></tr>")
                else:
                    H.append(f"<tr><td style='color:{color}'>{label}</td>"
                             f"<td>—</td><td>—</td></tr>")
            H.append("</table>")
            H.append("</div>")
        H.append("</div></section>")

    H.append("</div></body></html>")

    out_path = os.path.join(OUT_DIR, "index.html")
    open(out_path, "w").write("\n".join(H))
    print(f"\nDeck written: {out_path}")

    # Print aggregate summary to console
    print("\n=== Global Metrics ===")
    for label, _, _ in MODELS:
        mn, md, fde_m, n = agg(label, records)
        if mn is not None:
            print(f"  {label:<20s}  n={n}  mean_minADE={mn:.3f}  median={md:.3f}  mean_FDE={fde_m:.3f}")
        else:
            print(f"  {label:<20s}  (no results)")

    print("\n=== By Category ===")
    for cat in cats:
        print(f"  {cat}")
        for label, _, _ in MODELS:
            mn, md, fde_m, n = agg(label, by_cat[cat])
            if mn is not None:
                print(f"    {label:<20s}  n={n}  mean_minADE={mn:.3f}  median={md:.3f}")


if __name__ == "__main__":
    main()
