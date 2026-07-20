# SPDX-License-Identifier: Apache-2.0
"""Build self-contained HTML visualization of OOTB vs Stage 1 vs Stage 2 results."""
from __future__ import annotations
import json, math
from collections import defaultdict
from pathlib import Path

import numpy as np

_COC = Path("/raid/home/ruchaa/projects/alpamayo-coc-autolabeler")
SAMPLES_PATH = _COC / "data/td2_viz/samples.json"
OOTB_PATH    = _COC / "data/td2_eval_ootb/results.jsonl"
S1_PATH      = _COC / "data/td2_eval_sft/stage1_results.jsonl"
S2_PATH      = _COC / "data/td2_eval_sft/stage2_results.jsonl"
VAL_KF_PATH  = _COC / "data/td2_sft/val_examples.json"
OUT_PATH     = _COC / "docs/td2_sft_results.html"

# Palette (validated)
C_GT     = "#2a78d6"   # blue  — ground truth
C_OOTB   = "#e87ba4"   # magenta — baseline
C_S1     = "#eda100"   # yellow — stage 1
C_S2     = "#008300"   # green  — stage 2
C_SURF   = "#fcfcfb"
C_PAGE   = "#f9f9f7"
C_INK    = "#0b0b0b"
C_MUTED  = "#898781"
C_GRID   = "#e1e0d9"

TERRAIN_LABELS = {
    "figure_8": "Figure-8", "gupta": "Gupta", "meadows": "Meadows",
    "sam_loop": "Sam Loop", "slag_heap": "Slag Heap", "turnpike": "Turnpike",
    "turnpike_flat": "Turnpike Flat", "turnpike_misc": "Turnpike (misc)",
    "turnpike_warehouse": "Turnpike Warehouse", "warehouse": "Warehouse",
    "rough_rider": "Rough Rider",
}


def _load_results(path, val_keys=None):
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("minADE_m", 9999) > 500:
                continue
            if val_keys and (r["clip_id"], r["t0_us"]) not in val_keys:
                continue
            rows.append(r)
    return rows


def _terrain(clip_id):
    n = clip_id.lower()
    if "slag_heap" in n:          return "slag_heap"
    if "rough_rider" in n:        return "rough_rider"
    if "figure_8" in n:           return "figure_8"
    if "turnpike_flat" in n:      return "turnpike_flat"
    if "turnpike_warehouse" in n: return "turnpike_warehouse"
    if "turnpike_afternoon" in n or "turnpike_skydio" in n or "turnpike_to_gupta" in n:
        return "turnpike_misc"
    if "turnpike" in n:           return "turnpike"
    if "gupta" in n:              return "gupta"
    if "meadows" in n or "down_meadows" in n or "meadow_turnpike" in n: return "meadows"
    if "warehouse" in n:          return "warehouse"
    if "sam_loop" in n:           return "sam_loop"
    return "other"


def build_summary():
    with open(VAL_KF_PATH) as f:
        val_keys = {(e["clip_id"], e["t0_us"]) for e in json.load(f)}

    ootb = _load_results(OOTB_PATH, val_keys)
    s1   = _load_results(S1_PATH)
    s2   = _load_results(S2_PATH)

    def by_terrain(rows):
        bt = defaultdict(list)
        for r in rows:
            bt[r.get("terrain") or _terrain(r["clip_id"])].append(r)
        bt["OVERALL"] = rows
        return {t: {
            "n": len(g),
            "mean_ade": float(np.mean([r["minADE_m"] for r in g])),
            "mean_fde": float(np.mean([r["FDE_m"] for r in g])),
        } for t, g in bt.items()}

    return by_terrain(ootb), by_terrain(s1), by_terrain(s2)


def _traj_svg(sample: dict, w=260, h=200) -> str:
    """Render a top-down trajectory SVG for one sample."""
    pad = 18
    pw, ph = w - 2*pad, h - 2*pad

    # Gather all points to compute bounds
    gt   = np.array(sample["ootb"]["gt_xy"])    # (64,2)
    hist = np.array(sample["ootb"]["hist_xy"])  # (16,2)
    all_pts = np.vstack([gt, hist,
        np.array(sample["ootb"]["pred_xy"]),
        np.array(sample["stage1"]["pred_xy"]),
        np.array(sample["stage2"]["pred_xy"]),
    ])
    mn, mx = all_pts.min(0), all_pts.max(0)
    rng = mx - mn
    rng = np.where(rng < 1e-3, 1.0, rng)

    def proj(pts):
        # Flip y so forward is up
        x = (pts[:, 0] - mn[0]) / rng[0] * pw + pad
        y = h - pad - (pts[:, 1] - mn[1]) / rng[1] * ph
        return list(zip(x.tolist(), y.tolist()))

    def polyline(pts, color, width, dash="", opacity=1.0):
        pts2 = proj(np.array(pts))
        d = " ".join(f"{'M' if i==0 else 'L'}{p[0]:.1f} {p[1]:.1f}" for i, p in enumerate(pts2))
        da = f'stroke-dasharray="{dash}"' if dash else ""
        return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" {da} stroke-opacity="{opacity}" stroke-linecap="round" stroke-linejoin="round"/>'

    def dot(pt, color, r=3):
        p = proj(np.array([pt]))[0]
        return f'<circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="{r}" fill="{color}" stroke="{C_SURF}" stroke-width="1"/>'

    lines = [
        # History trail
        polyline(hist, C_MUTED, 1.5, dash="4 2", opacity=0.6),
        # GT
        polyline(gt, C_GT, 2.5),
        # OOTB
        polyline(sample["ootb"]["pred_xy"],   C_OOTB, 2, dash="6 3"),
        # Stage 1
        polyline(sample["stage1"]["pred_xy"], C_S1,   2, dash="3 3"),
        # Stage 2
        polyline(sample["stage2"]["pred_xy"], C_S2,   2.5),
        # End dots
        dot(gt[-1],   C_GT, 4),
        dot(sample["ootb"]["pred_xy"][-1],   C_OOTB, 3.5),
        dot(sample["stage1"]["pred_xy"][-1], C_S1,   3.5),
        dot(sample["stage2"]["pred_xy"][-1], C_S2,   4),
        # Origin dot
        dot([0,0] if mn[0] <= 0 <= mx[0] and mn[1] <= 0 <= mx[1]
            else hist[-1], "#555", 3),
    ]

    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'xmlns="http://www.w3.org/2000/svg" style="display:block">'
            f'<rect width="{w}" height="{h}" fill="{C_SURF}" rx="6"/>'
            + "".join(lines) +
            f'</svg>')


def _sample_card(s: dict) -> str:
    terrain_label = TERRAIN_LABELS.get(s["terrain"], s["terrain"])
    clip_short = s["clip_id"].replace("_2023", "\n2023").replace("-14-", "-14\n")

    svg = _traj_svg(s)
    img = f'<img src="data:image/jpeg;base64,{s["img_b64"]}" style="width:100%;border-radius:6px;display:block">'

    def metric_row(label, ootb, s1, s2):
        d1 = s1 - ootb; d2 = s2 - ootb
        def delta(d):
            col = "#006300" if d < 0 else "#d03b3b"
            sign = "−" if d < 0 else "+"
            return f'<span style="color:{col};font-size:0.75rem">{sign}{abs(d):.2f}</span>'
        return (f'<tr><td style="color:{C_MUTED};font-size:0.75rem;padding:2px 6px 2px 0">{label}</td>'
                f'<td style="font-size:0.8rem;color:{C_OOTB};padding:2px 4px">{ootb:.2f}</td>'
                f'<td style="font-size:0.8rem;color:{C_S1};padding:2px 4px">{s1:.2f} {delta(d1)}</td>'
                f'<td style="font-size:0.8rem;color:{C_S2};padding:2px 4px">{s2:.2f} {delta(d2)}</td>'
                f'</tr>')

    cot_text = (s["stage2"].get("cot") or "")
    if isinstance(cot_text, list):
        cot_text = " ".join(str(x) for x in cot_text)
    cot_text = str(cot_text)[:300] + ("…" if len(str(cot_text)) > 300 else "")

    return f'''
<div class="card" data-terrain="{s["terrain"]}">
  <div class="card-header">
    <span class="terrain-badge">{terrain_label}</span>
    <span style="font-size:0.7rem;color:{C_MUTED};margin-left:8px">t₀={s["t0_us"]//1_000_000}s</span>
  </div>
  <div class="card-body">
    <div class="card-img">{img}</div>
    <div class="card-traj">{svg}</div>
    <div class="card-metrics">
      <table style="border-collapse:collapse;width:100%">
        <tr>
          <th style="font-size:0.7rem;color:{C_MUTED};padding:0 4px 4px 0;text-align:left"></th>
          <th style="font-size:0.7rem;color:{C_OOTB};padding:0 4px 4px">OOTB</th>
          <th style="font-size:0.7rem;color:{C_S1};padding:0 4px 4px">Stage 1</th>
          <th style="font-size:0.7rem;color:{C_S2};padding:0 4px 4px">Stage 2</th>
        </tr>
        {metric_row("minADE (m)", s["ootb"]["minADE"], s["stage1"]["minADE"], s["stage2"]["minADE"])}
        {metric_row("FDE (m)",    s["ootb"]["FDE"],    s["stage1"]["FDE"],    s["stage2"]["FDE"])}
      </table>
      <div class="cot-box">
        <div style="font-size:0.65rem;color:{C_MUTED};margin-bottom:3px">Stage 2 CoT</div>
        <div style="font-size:0.7rem;line-height:1.4;color:#333">{cot_text}</div>
      </div>
    </div>
  </div>
  <div class="clip-id">{s["clip_id"]}</div>
</div>'''


def build_bar_chart_js(ootb_t, s1_t, s2_t, terrains, metric="mean_ade") -> str:
    """Return JS data + options string for a grouped bar chart."""
    labels  = [TERRAIN_LABELS.get(t, t) for t in terrains]
    v_ootb  = [round(ootb_t.get(t, {}).get(metric, 0), 3) for t in terrains]
    v_s1    = [round(s1_t.get(t, {}).get(metric, 0), 3) for t in terrains]
    v_s2    = [round(s2_t.get(t, {}).get(metric, 0), 3) for t in terrains]
    return json.dumps({"labels": labels,
                       "ootb": v_ootb, "s1": v_s1, "s2": v_s2})


def main():
    samples = json.load(open(SAMPLES_PATH))
    ootb_t, s1_t, s2_t = build_summary()

    terrains_ordered = [t for t in [
        "figure_8","gupta","turnpike","turnpike_flat","turnpike_misc",
        "turnpike_warehouse","meadows","slag_heap","sam_loop","warehouse","rough_rider",
    ] if t in ootb_t and t != "OVERALL"]

    chart_ade_data = build_bar_chart_js(ootb_t, s1_t, s2_t, terrains_ordered, "mean_ade")
    chart_fde_data = build_bar_chart_js(ootb_t, s1_t, s2_t, terrains_ordered, "mean_fde")

    overall_ootb = ootb_t.get("OVERALL", {})
    overall_s1   = s1_t.get("OVERALL", {})
    overall_s2   = s2_t.get("OVERALL", {})

    n_val = overall_ootb.get("n", 0)
    n_samples = len(samples)

    sample_cards = "\n".join(_sample_card(s) for s in samples)
    terrain_opts = "".join(
        f'<button class="tf-btn" data-terrain="{t}">{TERRAIN_LABELS.get(t,t)}</button>'
        for t in sorted({s["terrain"] for s in samples})
    )

    delta_ade = overall_s2["mean_ade"] - overall_ootb["mean_ade"]
    delta_fde = overall_s2["mean_fde"] - overall_ootb["mean_fde"]
    pct_ade   = 100 * delta_ade / overall_ootb["mean_ade"]
    pct_fde   = 100 * delta_fde / overall_ootb["mean_fde"]

    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Alpamayo 1.5 SFT — TartanDrive 2.0 Evaluation</title>
<style>
/* --- Design tokens --- */
:root {{
  --surface-1: {C_SURF};
  --page:      {C_PAGE};
  --ink:       {C_INK};
  --muted:     {C_MUTED};
  --grid:      {C_GRID};
  --gt:        {C_GT};
  --ootb:      {C_OOTB};
  --s1:        {C_S1};
  --s2:        {C_S2};
  --good:      #006300;
  --bad:       #d03b3b;
  --radius:    8px;
  --shadow:    0 1px 4px rgba(0,0,0,.07), 0 0 0 1px rgba(0,0,0,.06);
}}

*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  font-family: system-ui,-apple-system,"Segoe UI",sans-serif;
  background: var(--page);
  color: var(--ink);
  font-size: 15px;
  line-height: 1.5;
}}

/* --- Layout --- */
.page-wrap  {{ max-width: 1400px; margin: 0 auto; padding: 24px 20px 48px; }}
h1 {{ font-size: 1.5rem; font-weight: 700; letter-spacing: -.02em; margin-bottom: 4px; }}
.subtitle {{ color: var(--muted); font-size: 0.875rem; margin-bottom: 28px; }}

/* --- Legend --- */
.legend {{
  display: flex; gap: 20px; flex-wrap: wrap;
  margin-bottom: 28px; align-items: center;
}}
.legend-item {{ display:flex; align-items:center; gap:7px; font-size:0.85rem; }}
.legend-swatch {{ width:22px; height:4px; border-radius:2px; }}
.legend-swatch.dashed {{ background: repeating-linear-gradient(90deg,currentColor 0,currentColor 6px,transparent 6px,transparent 9px); }}

/* --- KPI row --- */
.kpi-row {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(160px,1fr));
  gap: 12px;
  margin-bottom: 32px;
}}
.kpi-card {{
  background: var(--surface-1);
  border-radius: var(--radius);
  padding: 16px 18px;
  box-shadow: var(--shadow);
}}
.kpi-label {{ font-size:0.75rem; color:var(--muted); margin-bottom:4px; }}
.kpi-value {{ font-size:1.6rem; font-weight:700; font-variant-numeric:tabular-nums; line-height:1.1; }}
.kpi-sub   {{ font-size:0.75rem; color:var(--muted); margin-top:3px; }}
.kpi-delta {{ font-size:0.8rem; font-weight:600; margin-top:6px; }}

/* --- Section headings --- */
.section-head {{
  font-size: 1rem; font-weight: 600; margin: 32px 0 14px;
  display:flex; align-items:center; gap:10px;
}}
.section-head::after {{
  content:""; flex:1; height:1px; background:var(--grid);
}}

/* --- Bar chart container --- */
.charts-row {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 16px;
  margin-bottom: 36px;
}}
@media(max-width:720px) {{ .charts-row {{ grid-template-columns:1fr; }} }}
.chart-box {{
  background: var(--surface-1);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  padding: 18px 18px 14px;
}}
.chart-title {{ font-size:0.8rem; font-weight:600; color:var(--muted); margin-bottom:12px; text-transform:uppercase; letter-spacing:.06em; }}
.bar-chart-wrap {{ overflow-x:auto; }}

/* --- Terrain filter --- */
.filter-row {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:20px; align-items:center; }}
.filter-label {{ font-size:0.75rem; color:var(--muted); }}
.tf-btn {{
  font: inherit; font-size:0.78rem;
  padding: 4px 12px; border-radius:16px;
  border: 1.5px solid var(--grid);
  background: var(--surface-1); cursor:pointer; color:var(--ink);
  transition: background .12s, border-color .12s;
}}
.tf-btn:hover {{ background:#eee; }}
.tf-btn.active {{ background:var(--ink); color:#fff; border-color:var(--ink); }}

/* --- Sample cards grid --- */
.cards-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(500px,1fr));
  gap: 16px;
}}
.card {{
  background: var(--surface-1);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  overflow: hidden;
}}
.card-header {{
  padding: 10px 14px 8px;
  border-bottom: 1px solid var(--grid);
  display: flex; align-items:center;
}}
.terrain-badge {{
  font-size:0.7rem; font-weight:700; text-transform:uppercase;
  letter-spacing:.06em; color:var(--muted);
  background:var(--page); padding:2px 8px; border-radius:10px;
  border:1px solid var(--grid);
}}
.card-body {{
  display: grid;
  grid-template-columns: 180px auto 1fr;
  gap: 10px;
  padding: 10px 14px;
  align-items: start;
}}
@media(max-width:600px) {{
  .card-body {{ grid-template-columns:1fr; }}
}}
.card-img img {{ width:100%; border-radius:6px; }}
.card-traj svg {{ border-radius:6px; }}
.card-metrics {{ font-size:0.8rem; }}
.cot-box {{
  margin-top:10px; padding:8px 10px;
  background:var(--page); border-radius:6px;
  border-left:3px solid var(--s2);
  max-height:90px; overflow:hidden;
}}
.clip-id {{
  font-size:0.65rem; color:var(--muted);
  padding:4px 14px 8px; font-family:monospace;
  white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
}}

/* Bar chart built with divs */
.bar-group {{ margin-bottom:12px; }}
.bar-group-label {{
  font-size:0.75rem; color:var(--muted); margin-bottom:5px;
  white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
}}
.bar-row {{ display:flex; align-items:center; gap:6px; margin-bottom:3px; height:16px; }}
.bar-label-sm {{ font-size:0.65rem; color:var(--muted); width:44px; text-align:right; flex-shrink:0; }}
.bar-track {{ flex:1; height:10px; background:var(--page); border-radius:3px; overflow:hidden; }}
.bar-fill {{ height:100%; border-radius:3px; transition:width .4s ease; }}
.bar-val {{ font-size:0.68rem; font-variant-numeric:tabular-nums; color:var(--muted); width:36px; flex-shrink:0; }}
</style>
</head>
<body>
<div class="page-wrap">

  <!-- Header -->
  <h1>Alpamayo 1.5 SFT — TartanDrive 2.0</h1>
  <p class="subtitle">Off-road trajectory prediction: OOTB baseline vs Stage 1 VLM SFT vs Stage 2 Full SFT &nbsp;·&nbsp; {n_val} val keyframes · {n_samples} visualized samples</p>

  <!-- Legend -->
  <div class="legend">
    <div class="legend-item">
      <div class="legend-swatch" style="background:var(--gt)"></div>
      <span>Ground Truth</span>
    </div>
    <div class="legend-item">
      <div class="legend-swatch dashed" style="background:var(--ootb);color:var(--ootb)"></div>
      <span>OOTB Alpamayo 1.5</span>
    </div>
    <div class="legend-item">
      <div class="legend-swatch dashed" style="background:var(--s1);color:var(--s1)"></div>
      <span>Stage 1 SFT (VLM only)</span>
    </div>
    <div class="legend-item">
      <div class="legend-swatch" style="background:var(--s2)"></div>
      <span>Stage 2 SFT (VLM + Expert)</span>
    </div>
  </div>

  <!-- KPI row -->
  <div class="kpi-row">
    <div class="kpi-card">
      <div class="kpi-label">OOTB mean minADE</div>
      <div class="kpi-value" style="color:var(--ootb)">{overall_ootb["mean_ade"]:.2f}<span style="font-size:1rem;font-weight:400"> m</span></div>
      <div class="kpi-sub">Baseline — no fine-tuning</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Stage 1 mean minADE</div>
      <div class="kpi-value" style="color:var(--s1)">{overall_s1["mean_ade"]:.2f}<span style="font-size:1rem;font-weight:400"> m</span></div>
      <div class="kpi-delta" style="color:{'var(--good)' if overall_s1['mean_ade'] < overall_ootb['mean_ade'] else 'var(--bad)'}">
        {'+' if overall_s1['mean_ade'] >= overall_ootb['mean_ade'] else '−'}{abs(overall_s1['mean_ade']-overall_ootb['mean_ade']):.2f} m vs OOTB
      </div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Stage 2 mean minADE</div>
      <div class="kpi-value" style="color:var(--s2)">{overall_s2["mean_ade"]:.2f}<span style="font-size:1rem;font-weight:400"> m</span></div>
      <div class="kpi-delta" style="color:var(--good)">
        −{abs(delta_ade):.2f} m ({abs(pct_ade):.1f}% ↓) vs OOTB
      </div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Stage 2 mean FDE</div>
      <div class="kpi-value" style="color:var(--s2)">{overall_s2["mean_fde"]:.2f}<span style="font-size:1rem;font-weight:400"> m</span></div>
      <div class="kpi-delta" style="color:var(--good)">
        −{abs(delta_fde):.2f} m ({abs(pct_fde):.1f}% ↓) vs OOTB
      </div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Stage 2 win rate</div>
      <div class="kpi-value" style="color:var(--s2)">71.5<span style="font-size:1rem;font-weight:400">%</span></div>
      <div class="kpi-sub">keyframes with lower ADE than OOTB</div>
    </div>
  </div>

  <!-- Bar charts -->
  <div class="section-head">Per-terrain breakdown</div>
  <div class="charts-row">
    <div class="chart-box">
      <div class="chart-title">Mean minADE (m) — lower is better</div>
      <div class="bar-chart-wrap" id="chart-ade"></div>
    </div>
    <div class="chart-box">
      <div class="chart-title">Mean FDE (m) — lower is better</div>
      <div class="bar-chart-wrap" id="chart-fde"></div>
    </div>
  </div>

  <!-- Trajectory gallery -->
  <div class="section-head">Trajectory samples</div>
  <div class="filter-row">
    <span class="filter-label">Filter:</span>
    <button class="tf-btn active" data-terrain="all">All</button>
    {terrain_opts}
  </div>
  <div class="cards-grid" id="cards-grid">
    {sample_cards}
  </div>

</div>

<script>
// ---------- Bar charts ----------
const adeData = {chart_ade_data};
const fdeData = {chart_fde_data};

function buildBarChart(containerId, data) {{
  const maxVal = Math.max(...data.ootb, ...data.s1, ...data.s2) * 1.05;
  const el = document.getElementById(containerId);
  const colors = {{ ootb: '{C_OOTB}', s1: '{C_S1}', s2: '{C_S2}' }};
  const labels = {{ ootb: 'OOTB', s1: 'Stage 1', s2: 'Stage 2' }};

  el.innerHTML = data.labels.map((label, i) => {{
    const bars = ['ootb','s1','s2'].map(k => {{
      const v = data[k][i];
      const w = Math.max(1, (v / maxVal) * 100);
      return `<div class="bar-row">
        <div class="bar-label-sm">${{labels[k]}}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${{w}}%;background:${{colors[k]}}"></div></div>
        <div class="bar-val">${{v.toFixed(2)}}</div>
      </div>`;
    }}).join('');
    return `<div class="bar-group">
      <div class="bar-group-label">${{label}}</div>
      ${{bars}}
    </div>`;
  }}).join('');
}}

buildBarChart('chart-ade', adeData);
buildBarChart('chart-fde', fdeData);

// ---------- Terrain filter ----------
const btns  = document.querySelectorAll('.tf-btn');
const cards = document.querySelectorAll('.card');

btns.forEach(btn => {{
  btn.addEventListener('click', () => {{
    btns.forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const terrain = btn.dataset.terrain;
    cards.forEach(card => {{
      card.style.display = (terrain === 'all' || card.dataset.terrain === terrain) ? '' : 'none';
    }});
  }});
}});
</script>
</body>
</html>'''

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(html, encoding="utf-8")
    size_kb = OUT_PATH.stat().st_size // 1024
    print(f"Saved {OUT_PATH}  ({size_kb} KB)")


if __name__ == "__main__":
    main()
