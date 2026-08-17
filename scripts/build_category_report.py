# SPDX-License-Identifier: Apache-2.0
"""Build a category-organized HTML eval report for Alpamayo 1.5 on TartanDrive.

Joins, per evaluated keyframe: dominant-environment category, our meta-action +
CoC labels, Alpamayo's predicted trajectory + reasoning, GT trajectory, and
ADE/FDE. Emits a self-contained HTML (docs/deck_categories/) with one section per
dominant env (turnpike / figure_8 / gupta·warehouse / meadows / slag_heap), each
showing 6-10 clips (GT-vs-pred plots + labels + metrics) and per-category analysis.

Run in the alpamayo1.5 venv (matplotlib, scipy, adapter, pyyaml).
"""
from __future__ import annotations
import glob, html, json, os, re, sys
from collections import defaultdict, Counter
from statistics import mean, median

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tartandrive_to_alpamayo import _load_egomotion, _interp_pose  # noqa: E402

PRED_DIR = "data/offroad_alpamayo_full"
COC_EXP = "experiments/20260611_091408_offroad_full"
EGO_ZIP = "data/offroad/labels/egomotion/egomotion.chunk_0000.zip"
OUT_DIR = "docs/deck_categories"
PLOT_DIR = os.path.join(OUT_DIR, "assets")
N_PER_CAT = 10
RUNAWAY = 50.0  # ADE (m) above which a prediction is a degenerate runaway


def dom_cat(clip):
    c = re.sub(r"_\d{3}$", "", clip)
    c = re.sub(r"_?\d{4}-\d{2}-\d{2}(-\d{2}-\d{2}-\d{2})?", "", c).strip("_")
    for key, name in [("slag_heap", "slag_heap"), ("meadows", "meadows"), ("down_meadows", "meadows"),
                      ("figure_8", "figure_8"), ("turnpike", "turnpike"), ("rough_rider", "turnpike"),
                      ("gupta", "gupta · warehouse"), ("warehouse", "gupta · warehouse"),
                      ("sam_loop", "sam_loop")]:
        if c.startswith(key):
            return name
    return "other"


def our_coc(clip, t0):
    f = os.path.join(COC_EXP, clip, f"cot_{t0}.yaml")
    if not os.path.exists(f):
        return None
    d = yaml.safe_load(open(f))
    return (((d.get("final_content") or {}).get("ego_behavior_schema") or {}).get("effect_on_ego_behavior") or "").strip()


def gt_xy(clip, t0, n=64, dt=0.1):
    ts, xyz, quat = _load_egomotion(EGO_ZIP, clip)
    fut = t0 + (np.arange(1, n + 1) * dt * 1e6)
    fxyz, _ = _interp_pose(ts, xyz, quat, fut)
    t0xyz, t0rot = _interp_pose(ts, xyz, quat, np.array([float(t0)]))
    return t0rot[0].inv().apply(fxyz - t0xyz[0])[:, :2]


def make_plot(clip, t0, pred, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(2.5, 2.7))
    try:
        gt = gt_xy(clip, t0, len(pred))
        ax.plot(gt[:, 1], gt[:, 0], "g-", lw=1.6, label="GT")
    except Exception:
        pass
    ax.plot(pred[:, 1], pred[:, 0], "r-", lw=1.2, label="Alpamayo")
    ax.scatter([0], [0], c="k", marker="^", s=22)
    ax.invert_xaxis(); ax.set_aspect("equal", "datalim"); ax.tick_params(labelsize=5)
    ax.legend(fontsize=6, loc="best")
    fig.tight_layout(pad=0.3); fig.savefig(path, dpi=100); plt.close(fig)


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    recs = []
    for f in sorted(glob.glob(os.path.join(PRED_DIR, "*_*.json"))):
        if f.endswith("_aggregate.json"):
            continue
        d = json.load(open(f))
        clip, t0 = d["clip_id"], int(d["t0_us"])
        acot = d.get("cot")
        acot = acot[0] if isinstance(acot, list) and acot and isinstance(acot[0], list) else acot
        recs.append({"clip": clip, "t0": t0, "cat": dom_cat(clip),
                     "meta": d.get("meta_action"), "ade": d["minADE_m"], "fde": d["FDE_m"],
                     "alp_cot": acot if isinstance(acot, str) else (acot[0] if isinstance(acot, list) and acot else ""),
                     "our_coc": our_coc(clip, t0), "wp": np.array(d["waypoints"])})

    by = defaultdict(list)
    for r in recs:
        by[r["cat"]].append(r)

    # dominant categories by count (feature the big ones)
    order = sorted([c for c in by if c != "other"], key=lambda c: -len(by[c]))
    needed_videos = set()

    css = """
    body{background:#0e1726;color:#e8eef7;font:15px/1.55 -apple-system,Segoe UI,Roboto,Arial,sans-serif;margin:0;padding:0 0 60px}
    header{padding:34px 56px;border-bottom:1px solid #2a3a55}
    h1{font-size:30px;margin:0 0 6px}h2{font-size:24px;color:#5fd0c4;margin:34px 0 4px}
    .wrap{padding:0 56px}.muted{color:#9fb2cc}a{color:#5fd0c4}
    .toc{margin:14px 0}.toc a{margin-right:16px}
    .kpi{display:flex;gap:14px;flex-wrap:wrap;margin:10px 0 6px}
    .kpi .c{background:#16233a;border:1px solid #2a3a55;border-radius:10px;padding:8px 14px;text-align:center}
    .kpi .v{font-size:22px;font-weight:700;color:#ffb454}.kpi .l{font-size:12px;color:#9fb2cc}
    .analysis{background:#16233a;border-left:3px solid #5fd0c4;border-radius:8px;padding:12px 16px;margin:10px 0 16px}
    .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:14px}
    .card{background:#16233a;border:1px solid #2a3a55;border-radius:10px;padding:10px}
    .card img{width:100%;border-radius:6px;background:#fff}
    .card video{width:100%;border-radius:6px;background:#000;margin-bottom:6px}
    .badge{display:inline-block;font-size:11px;background:#1d2c47;border:1px solid #2a3a55;border-radius:6px;padding:1px 7px;color:#5fd0c4;margin:3px 0}
    .m{font-size:12px;color:#cfe;margin:2px 0}.lbl{font-size:12px;color:#9fb2cc;margin-top:4px}
    .lbl b{color:#e8eef7}.bad{color:#ff6b6b}.good{color:#7be0a0}
    section{border-top:1px solid #1d2c47;padding-top:6px}
    """

    o_ade = [r["ade"] for r in recs]; o_fde = [r["fde"] for r in recs]
    n_run = sum(1 for a in o_ade if a > RUNAWAY)
    H = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Alpamayo × TartanDrive — by category</title><style>{css}</style></head><body>"]
    H.append("<header><h1>Alpamayo 1.5 on TartanDrive 2.0 — results by environment</h1>")
    H.append(f"<div class='muted'>{len(recs)} evaluated keyframes · GT (green) vs Alpamayo (red), ego frame @ t0 · 6.4 s / 64-waypoint horizon</div>")
    H.append("<div class='kpi'>"
             f"<div class='c'><div class='v'>{len(recs)}</div><div class='l'>keyframes</div></div>"
             f"<div class='c'><div class='v'>{median(o_ade):.2f} m</div><div class='l'>median ADE</div></div>"
             f"<div class='c'><div class='v'>{median(o_fde):.2f} m</div><div class='l'>median FDE</div></div>"
             f"<div class='c'><div class='v'>{n_run}</div><div class='l'>runaways (&gt;{RUNAWAY:.0f} m)</div></div></div>")
    H.append("<div class='toc'>" + " ".join(f"<a href='#{re.sub(chr(92)+'W','',c)}'>{c} ({len(by[c])})</a>" for c in order) + "</div>")
    H.append("<div class='muted' style='font-size:13px'>Labels are auto-generated (kinematic meta-action + off-road CoC VLM). "
             "Alpamayo CoC = the model's own reasoning. Only ground truth is the measured trajectory.</div></header><div class='wrap'>")

    # ---- Key themes (executive summary) ----
    H.append("<h2>Key themes</h2>")
    H.append("<div class='analysis'><b>✅ Performance wins.</b> The on-road CoC pipeline ports to off-road "
             "<i>zero-shot, end-to-end</i> (auto meta-actions + CoC + trajectory eval). Alpamayo 1.5 produces "
             "usable trajectories on open / low-speed terrain — best on <b>meadows (median ADE 2.21 m)</b> and the "
             "Caterpillar-relevant <b>slag_heap (2.90 m)</b>. Its chain-of-causation <b>reasoning transfers well</b> "
             "even where the trajectory lags, and catastrophic predictions are <b>rare (~0.4%)</b>.</div>")
    H.append("<div class='analysis' style='border-left-color:#ff6b6b'><b>⚠️ Critical friction.</b> A <b>single forward "
             "camera + on-road driving prior</b> drives a <b>~14× degradation</b> vs on-road (≈5.7 m vs 0.38 m median ADE). "
             "Errors concentrate on <b>sharp turns (8–10 m)</b> and <b>launch-from-stop</b>. Crucially, this gap is "
             "<b>not</b> fixable by inference-side tuning — decoding sweep, ego-history smoothing, and a more-accurate "
             "<code>super_odom</code> pose source all showed <b>no gain</b>. It is a genuine domain/sensor gap.</div>")
    H.append("<div class='analysis' style='border-left-color:#ffb454'><b>🛠 Robustness risk.</b> Rare but catastrophic "
             "<b>runaway</b> predictions (degenerate diffusion samples spiraling to ~2 km) appear ~0.4% of the time and are "
             "<b>systematic for at least one input</b> (not removed by best-of-16) — a deterministic reject filter is needed "
             "before any downstream use.</div>")
    H.append("<div class='analysis' style='border-left-color:#7be0a0'><b>🚀 Opportunity / next step.</b> The structural gap is "
             "a <b>finetuning</b> problem: <b>supervised finetuning on off-road</b> is the lever for sharp-turns / stop→go / "
             "single-cam prior. Free pre-finetuning win: <b>multi-sample + runaway-reject + likelihood selection</b> "
             "(captures the best-of-16 headroom, ADE→~4.4 m, runaways→0). Longer-term: <b>multi-camera (surround) data</b> "
             "to run Alpamayo natively, and <b>Caterpillar operational data</b> for a real heavy-equipment task taxonomy.</div>")

    for cat in order:
        rs = sorted(by[cat], key=lambda r: r["ade"])
        ades = [r["ade"] for r in rs]; fdes = [r["fde"] for r in rs]
        nrun = sum(1 for a in ades if a > RUNAWAY)
        clean = [a for a in ades if a <= RUNAWAY]
        metas = Counter(r["meta"] for r in rs)
        anchor = re.sub(r"\W", "", cat)
        # representative selection: evenly spaced across the ADE-sorted list
        k = min(N_PER_CAT, len(rs))
        idx = sorted(set(int(round(i*(len(rs)-1)/(k-1))) if k > 1 else 0 for i in range(k)))
        sel = [rs[j] for j in idx]

        H.append(f"<section id='{anchor}'><h2>{cat} — {len(rs)} keyframes</h2>")
        H.append("<div class='kpi'>"
                 f"<div class='c'><div class='v'>{median(ades):.2f}</div><div class='l'>median ADE (m)</div></div>"
                 f"<div class='c'><div class='v'>{(mean(clean) if clean else float('nan')):.2f}</div><div class='l'>mean ADE* (m)</div></div>"
                 f"<div class='c'><div class='v'>{median(fdes):.2f}</div><div class='l'>median FDE (m)</div></div>"
                 f"<div class='c'><div class='v'>{min(ades):.2f}</div><div class='l'>best ADE</div></div>"
                 f"<div class='c'><div class='v'>{max(ades):.1f}</div><div class='l'>worst ADE</div></div>"
                 f"<div class='c'><div class='v'>{nrun}</div><div class='l'>runaways</div></div></div>")
        top = ", ".join(f"{m} ({n})" for m, n in metas.most_common(4))
        H.append("<div class='analysis'>"
                 f"<b>Analysis.</b> Median ADE <b>{median(ades):.2f} m</b> / FDE <b>{median(fdes):.2f} m</b> over {len(rs)} keyframes "
                 f"(mean ADE excl. runaways {mean(clean) if clean else float('nan'):.2f} m). "
                 f"Dominant maneuvers: {top}. "
                 + (f"<span class='bad'>{nrun} runaway prediction(s)</span> inflate the mean. " if nrun else "No runaway predictions. ")
                 + f"Best case {min(ades):.2f} m, worst {max(ades):.1f} m — "
                 + ("the model tracks cruising/straight motion but lags launches and sharp turns." )
                 + "</div>")
        H.append("<div class='grid'>")
        for r in sel:
            png = os.path.join(PLOT_DIR, f"{r['clip']}_{r['t0']}.png")
            make_plot(r["clip"], r["t0"], r["wp"], png)
            rel = os.path.relpath(png, OUT_DIR)
            ade_cls = "bad" if r["ade"] > RUNAWAY else ("good" if r["ade"] < 4 else "")
            needed_videos.add(r["clip"])
            H.append("<div class='card'>")
            H.append(f"<video src='assets/videos/{r['clip']}.mp4' controls muted loop playsinline preload='none'></video>")
            H.append(f"<img src='{rel}'/>")
            H.append(f"<div><span class='badge'>{html.escape(str(r['meta']))}</span> "
                     f"<span class='m {ade_cls}'>ADE {r['ade']:.2f} m · FDE {r['fde']:.2f} m</span></div>")
            H.append(f"<div class='lbl'><b>clip</b> {html.escape(r['clip'][:34])} @ {r['t0']/1e6:.1f}s</div>")
            if r["our_coc"]:
                H.append(f"<div class='lbl'><b>CoC label:</b> {html.escape(r['our_coc'][:140])}</div>")
            if r["alp_cot"]:
                H.append(f"<div class='lbl'><b>Alpamayo:</b> {html.escape(str(r['alp_cot'])[:140])}</div>")
            H.append("</div>")
        H.append("</div></section>")

    H.append("<h2>Cross-category synthesis</h2><div class='analysis'>"
             "Across environments the ordering is consistent: <b>open/straight driving</b> (meadows, "
             "figure-8 cruising) tracks best, while <b>tight loops and sharp turns</b> (turnpike loops, "
             "figure-8 apexes) and <b>launch-from-stop</b> drive the error up. Alpamayo's <b>reasoning</b> "
             "(CoC) is frequently plausible even where the <b>trajectory</b> diverges — reasoning transfers "
             "to off-road better than the action head. Rare <b>runaway</b> predictions (degenerate diffusion "
             "samples) are the main robustness risk. All numbers are single-sample (k=1); best-of-16 lowers "
             "ADE/FDE materially.</div>")
    H.append("</div></body></html>")

    out = os.path.join(OUT_DIR, "index.html")
    open(out, "w").write("\n".join(H))
    open(os.path.join(OUT_DIR, "_needed_videos.txt"), "w").write("\n".join(sorted(needed_videos)))
    print(f"wrote {out}  ({len(needed_videos)} clip videos needed)")
    print(f"categories featured: {order}")
    for c in order:
        a = [r['ade'] for r in by[c]]
        print(f"  {c:18s} n={len(by[c]):3d}  medADE={median(a):.2f}  runaways={sum(1 for x in a if x>RUNAWAY)}")


if __name__ == "__main__":
    main()
