#!/usr/bin/env python3
"""Generate clean, publication-grade SVG charts for Chronos-3 in docs/assets/."""
from pathlib import Path
import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parents[1] / "docs/assets"
OUT.mkdir(parents=True, exist_ok=True)

FONT = "'DejaVu Sans', 'Liberation Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'DejaVu Sans Mono', 'Liberation Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

HEADER_STYLE = f"""
  <style>
    .title {{ font: 700 16.5px {FONT}; fill: #0f172a; }}
    .sub {{ font: 400 10.6px {FONT}; fill: #475569; }}
    .section {{ font: 700 12px {FONT}; fill: #1e293b; }}
    .label {{ font: 600 10.5px {FONT}; fill: #1e293b; }}
    .label-muted {{ font: 400 9.5px {FONT}; fill: #64748b; }}
    .val {{ font: 700 10.5px {MONO}; fill: #0f172a; }}
    .val-white {{ font: 700 10px {MONO}; fill: #ffffff; }}
    .val-green {{ font: 700 10px {MONO}; fill: #047857; }}
    .val-red {{ font: 700 10px {MONO}; fill: #b91c1c; }}
    .val-blue {{ font: 700 10px {MONO}; fill: #1d4ed8; }}
    .axis {{ font: 500 9.5px {MONO}; fill: #64748b; }}
    .badge {{ font: 700 9.5px {FONT}; fill: #065f46; }}
    .badge-blue {{ font: 700 9.5px {FONT}; fill: #1e40af; }}
    .badge-warn {{ font: 700 9.8px {FONT}; fill: #b91c1c; }}
    .note {{ font: 400 9.8px {FONT}; fill: #64748b; }}
    .box-title {{ font: 700 11.5px {FONT}; fill: #0f172a; }}
    .box-sub {{ font: 500 9.6px {MONO}; fill: #475569; }}
  </style>
"""


def write_svg(name: str, body: str, width: int, height: int):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">\n'
        f"{HEADER_STYLE}\n"
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" fill="#ffffff" stroke="#e2e8f0"/>\n'
        f"{body}\n"
        f"</svg>\n"
    )
    ET.fromstring(svg)
    (OUT / name).write_text(svg, encoding="utf-8")
    print(f"Wrote {OUT / name} ({len(svg)} B)")


def chart_architectures():
    w, h = 980, 456
    L = []
    L.append('  <defs>')
    L.append('    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">')
    L.append('      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>')
    L.append('    </marker>')
    L.append('    <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">')
    L.append('      <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>')
    L.append('    </marker>')
    L.append('  </defs>')
    L.append('  <text x="28" y="34" class="title">Two Chronos-3 Edge Architectures Inside Cloudflare Workers (128 MiB / Isolate)</text>')
    L.append('  <text x="28" y="54" class="sub">Unified Rust/WASM engine (+relaxed-simd AVX-VNNI/FMA3) · Zero 4-bit weights · Multivariate, aggregation &amp; Workers AI steering.</text>')

    # Architecture 1 Panel
    L.append('  <rect x="28" y="74" width="924" height="164" rx="10" fill="#f8fafc" stroke="#cbd5e1"/>')
    L.append('  <rect x="42" y="84" width="186" height="22" rx="11" fill="#dbeafe"/>')
    L.append('  <text x="135" y="99" text-anchor="middle" class="badge-blue">ARCH 1 · SINGLE WORKER</text>')
    L.append('  <text x="242" y="99" class="box-title">chronos-3-mini (46M) — 50.2 MB .bin · 86.9 MB Peak · 4.7× Faster Than Chronos-2</text>')

    L.append('  <rect x="42" y="122" width="122" height="78" rx="8" fill="#ffffff" stroke="#94a3b8"/>')
    L.append('  <text x="103" y="145" text-anchor="middle" class="label">POST /forecast</text>')
    L.append('  <text x="103" y="163" text-anchor="middle" class="box-sub">univariate / mv</text>')
    L.append('  <text x="103" y="179" text-anchor="middle" class="box-sub">+ agg + text</text>')
    L.append('  <line x1="164" y1="161" x2="196" y2="161" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>')

    L.append('  <rect x="200" y="116" width="466" height="108" rx="9" fill="#eff6ff" stroke="#2563eb" stroke-width="2"/>')
    L.append('  <text x="214" y="137" class="label" style="fill:#1d4ed8">Worker: chronos-3-mini (255 KiB WASM, +relaxed-simd)</text>')
    L.append('  <text x="214" y="156" class="box-sub">50.2 MB .bin -> 86.9 MB RAM (Q8_BLK4 + Q12_BLK4 + FP32 IO)</text>')
    L.append('  <text x="214" y="174" class="box-sub">9.1 MB below 96 MB cap · 960 vpdpbusd + 1,571 FMA3 · gsp=0</text>')
    L.append('  <text x="214" y="196" class="val-green">workerd: 19.7 ms (512/64) · 349 ms (8k/1k) · 5.89 s / 43t</text>')

    L.append('  <line x1="666" y1="142" x2="704" y2="142" stroke="#475569" stroke-width="1.6" stroke-dasharray="4,3" marker-end="url(#arr)"/>')
    L.append('  <rect x="708" y="118" width="228" height="44" rx="7" fill="#ffffff" stroke="#cbd5e1"/>')
    L.append('  <text x="720" y="136" class="label">R2 Bucket (cold load only)</text>')
    L.append('  <text x="720" y="152" class="box-sub">1 BYOB stream · 0 warm reads</text>')

    L.append('  <line x1="666" y1="192" x2="704" y2="192" stroke="#2563eb" stroke-width="1.6" marker-end="url(#arr-blue)"/>')
    L.append('  <rect x="708" y="170" width="228" height="46" rx="7" fill="#f0fdf4" stroke="#10b981"/>')
    L.append('  <text x="720" y="188" class="label" style="fill:#065f46">Workers AI (optional)</text>')
    L.append('  <text x="720" y="205" class="box-sub">qwen3-embedding-0.6b × 95.0</text>')

    # Architecture 2 Panel
    L.append('  <rect x="28" y="254" width="924" height="176" rx="10" fill="#f8fafc" stroke="#cbd5e1"/>')
    L.append('  <rect x="42" y="264" width="226" height="22" rx="11" fill="#d1fae5"/>')
    L.append('  <text x="155" y="279" text-anchor="middle" class="badge">ARCH 2 · TWO-WORKER SHARDED</text>')
    L.append('  <text x="282" y="279" class="box-title">chronos-3-small (156M) — Pure Q8_G64 Split Across Service Binding</text>')

    L.append('  <rect x="42" y="308" width="94" height="68" rx="8" fill="#ffffff" stroke="#94a3b8"/>')
    L.append('  <text x="89" y="332" text-anchor="middle" class="label">Client</text>')
    L.append('  <text x="89" y="348" text-anchor="middle" class="box-sub">POST</text>')
    L.append('  <text x="89" y="363" text-anchor="middle" class="box-sub">/forecast</text>')
    L.append('  <line x1="136" y1="342" x2="168" y2="342" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>')

    L.append('  <rect x="172" y="296" width="308" height="118" rx="9" fill="#ecfdf5" stroke="#059669" stroke-width="2"/>')
    L.append('  <text x="184" y="316" class="label" style="fill:#047857">Worker A: c3-small-front (101 KiB)</text>')
    L.append('  <text x="184" y="335" class="box-sub">84.9 MB: Input + Text + Layers 0..6</text>')
    L.append('  <text x="184" y="352" class="box-sub">FP16 I/O + Q8_G64 (zero 4-bit)</text>')
    L.append('  <text x="184" y="369" class="box-sub">Peak RAM: 94.6 MB (39.6 MB free)</text>')
    L.append('  <text x="184" y="392" class="val-blue">+ Optional Workers AI steering</text>')

    L.append('  <line x1="480" y1="348" x2="608" y2="348" stroke="#2563eb" stroke-width="2.4" marker-end="url(#arr-blue)"/>')
    L.append('  <rect x="488" y="304" width="114" height="38" rx="5" fill="#ffffff" stroke="#93c5fd"/>')
    L.append('  <text x="545" y="319" text-anchor="middle" class="label" style="fill:#1d4ed8">Service Binding</text>')
    L.append('  <text x="545" y="334" text-anchor="middle" class="box-sub">C3SHARD1 FP16</text>')
    L.append('  <text x="545" y="367" text-anchor="middle" class="box-sub">29–875 KB</text>')
    L.append('  <text x="545" y="382" text-anchor="middle" class="box-sub">private RPC</text>')

    L.append('  <rect x="612" y="296" width="324" height="118" rx="9" fill="#ecfdf5" stroke="#059669" stroke-width="2"/>')
    L.append('  <text x="624" y="316" class="label" style="fill:#047857">Worker B: c3-small-back (130 KiB)</text>')
    L.append('  <text x="624" y="335" class="box-sub">84.4 MB: Layers 7..11 + 103Q + AggHead</text>')
    L.append('  <text x="624" y="352" class="box-sub">Pure Q8_G64 encoder + Q6_G64 AggHead</text>')
    L.append('  <text x="624" y="369" class="box-sub">Peak RAM: 94.2 MB (40.0 MB free)</text>')
    L.append('  <text x="624" y="392" class="val-green">Live (Dec 5): 329 ms · -83.2% MAE</text>')

    write_svg("c3-architectures.svg", "\n".join(L), w, h)


def chart_memory_latency():
    w, h = 980, 586
    L = []
    L.append('  <text x="28" y="34" class="title">Memory Budget &amp; Speed: Chronos-3 vs. Chronos-2 in Local workerd</text>')
    L.append('  <text x="28" y="54" class="sub">All targets stay below the 96 MB safe cap (128 MiB ceiling) while cutting warm latency up to 4.7× vs. Chronos-2.</text>')

    # --- Top Panel: Memory ---
    L.append('  <text x="28" y="84" class="section">1. Peak WASM Linear Memory (8,192 / 1,024 + AggHead &amp; MAX_ROW_TOKENS=768) vs. 96 MB Safe Cap &amp; 128 MiB Wall</text>')
    x0, pw = 248, 682
    max_mb = 170.0
    sx = lambda mb: x0 + (min(mb, max_mb) / max_mb) * pw
    x_cap = sx(96.0)
    x_wall = sx(134.2)
    y_top, p_h = 114, 178

    L.append(f'  <rect x="{x0}" y="{y_top}" width="{x_cap - x0:.1f}" height="{p_h}" fill="#f8fafc"/>')
    L.append(f'  <rect x="{x_cap:.1f}" y="{y_top}" width="{x_wall - x_cap:.1f}" height="{p_h}" fill="#fffbeb"/>')
    L.append(f'  <rect x="{x_wall:.1f}" y="{y_top}" width="{x0 + pw - x_wall:.1f}" height="{p_h}" fill="#fef2f2"/>')
    for mb in (0, 32, 64, 96, 128, 160):
        gx = sx(mb)
        L.append(f'  <line x1="{gx:.1f}" y1="{y_top}" x2="{gx:.1f}" y2="{y_top + p_h}" stroke="#e2e8f0"/>')
        L.append(f'  <text x="{gx:.1f}" y="{y_top + p_h + 15}" text-anchor="middle" class="axis">{mb} MB</text>')
    L.append(f'  <line x1="{x_cap:.1f}" y1="{y_top - 4}" x2="{x_cap:.1f}" y2="{y_top + p_h}" stroke="#d97706" stroke-width="1.6" stroke-dasharray="4,3"/>')
    L.append(f'  <text x="{x_cap - 5:.1f}" y="{y_top - 8}" text-anchor="end" class="badge" style="fill:#b45309">Safe Cap (96 MB)</text>')
    L.append(f'  <line x1="{x_wall:.1f}" y1="{y_top - 4}" x2="{x_wall:.1f}" y2="{y_top + p_h}" stroke="#dc2626" stroke-width="2" stroke-dasharray="5,4"/>')
    L.append(f'  <text x="{x_wall + 6:.1f}" y="{y_top - 8}" text-anchor="start" class="badge-warn">128 MiB Wall (134.2 MB)</text>')

    mem_rows = [
        ("Chronos-3 Mini (1-Worker)", "50.2 MB .bin + precomp", 50.24, 86.90, "#2563eb", "#60a5fa", "86.9 MB (9.1 MB &lt; cap)"),
        ("Chronos-3 Small · Front", "156M shard A · 84.9 MB", 84.94, 94.63, "#059669", "#34d399", "94.6 MB (1.4 MB &lt; cap)"),
        ("Chronos-3 Small · Back", "156M shard B · 84.4 MB", 84.39, 94.18, "#0d9488", "#2dd4bf", "94.2 MB (1.8 MB &lt; cap)"),
        ("Chronos-2 Edge (1-Worker)", "120M · 88.7 MB weights", 88.73, 95.88, "#64748b", "#94a3b8", "95.9 MB (0.1 MB &lt; cap)"),
    ]
    for i, (lbl, sub, wt, tot, c1, c2, note) in enumerate(mem_rows):
        ry = y_top + 10 + i * 42
        L.append(f'  <text x="236" y="{ry + 13}" text-anchor="end" class="label">{lbl}</text>')
        L.append(f'  <text x="236" y="{ry + 26}" text-anchor="end" class="label-muted">{sub}</text>')
        w1 = sx(wt) - x0
        w2 = sx(tot) - sx(wt)
        L.append(f'  <rect x="{x0}" y="{ry}" width="{w1:.1f}" height="28" rx="4" fill="{c1}"/>')
        L.append(f'  <rect x="{sx(wt):.1f}" y="{ry}" width="{w2:.1f}" height="28" rx="2" fill="{c2}"/>')
        L.append(f'  <text x="{x0 + 8}" y="{ry + 18}" class="val-white">{wt:.1f} MB</text>')
        L.append(f'  <rect x="{sx(tot) + 6:.1f}" y="{ry + 4}" width="166" height="20" rx="3" fill="#ffffff" opacity="0.92"/>')
        L.append(f'  <text x="{sx(tot) + 10:.1f}" y="{ry + 18}" class="val-green">{note}</text>')

    # --- Bottom Panel: Warm Latency ---
    L.append('  <text x="28" y="342" class="section">2. Local workerd Warm Median Latency: Chronos-2 vs. Chronos-3 Mini Baseline (9407a96) vs. Optimized (3c091b2)</text>')

    def draw_group_panel(px, py, pw_, ph_, title, groups, max_ms, ticks):
        L.append(f'  <rect x="{px}" y="{py}" width="{pw_}" height="{ph_}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
        L.append(f'  <text x="{px + 14}" y="{py + 22}" class="label">{title}</text>')
        bx0 = px + 50
        by0 = py + 40
        bw = pw_ - 66
        bh = ph_ - 78
        sy = lambda ms: by0 + bh - (min(ms, max_ms) / max_ms) * bh
        for tv in ticks:
            gy = sy(tv)
            L.append(f'  <line x1="{bx0}" y1="{gy:.1f}" x2="{bx0 + bw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
            L.append(f'  <text x="{bx0 - 6}" y="{gy + 3.5:.1f}" text-anchor="end" class="axis">{tv}</text>')
        gw = bw / len(groups)
        bar_colors = ["#64748b", "#93c5fd", "#2563eb"]
        for gi, (glabel, vals) in enumerate(groups):
            gx_center = bx0 + (gi + 0.5) * gw
            bar_w = min(30, (gw - 24) / len(vals))
            start_x = gx_center - (len(vals) * (bar_w + 5) - 5) / 2
            for vi, (v, col) in enumerate(zip(vals, bar_colors)):
                bx = start_x + vi * (bar_w + 5)
                top = sy(v)
                bh_v = by0 + bh - top
                L.append(f'  <rect x="{bx:.1f}" y="{top:.1f}" width="{bar_w:.1f}" height="{bh_v:.1f}" rx="3" fill="{col}"/>')
                lbl_v = f"{v:.0f}" if v >= 100 else f"{v:.1f}"
                L.append(f'  <text x="{bx + bar_w / 2:.1f}" y="{top - 4:.1f}" text-anchor="middle" class="axis" style="fill:#0f172a;font-weight:700">{lbl_v}</text>')
            L.append(f'  <text x="{gx_center:.1f}" y="{by0 + bh + 16}" text-anchor="middle" class="label" style="font-size:10px">{glabel}</text>')

    draw_group_panel(
        28, 356, 454, 182,
        "Short &amp; Medium Workloads (ms, lower is faster)",
        [
            ("168/64", [39.6, 18.4, 11.0]),
            ("512/64", [93.2, 31.9, 19.7]),
            ("512/1024", [247.8, 110.6, 61.4]),
        ],
        280, [0, 70, 140, 210, 280],
    )
    draw_group_panel(
        498, 356, 454, 182,
        "Max Context (8,192/1,024 ms) &amp; 43-Task Suite (×100 ms)",
        [
            ("8,192/1,024 (ms)", [1597, 686, 349]),
            ("43 Tasks (×0.1s)", [218, 93.6, 58.9]),
        ],
        1800, [0, 450, 900, 1350, 1800],
    )

    leg = [
        (28, 562, "#64748b", "Chronos-2 Edge (120M, 1-Worker)"),
        (334, 562, "#93c5fd", "Chronos-3 Mini Initial (9407a96)"),
        (640, 562, "#2563eb", "Chronos-3 Mini Optimized (3c091b2)"),
    ]
    for lx, ly, col, txt in leg:
        L.append(f'  <rect x="{lx}" y="{ly - 9}" width="12" height="12" rx="3" fill="{col}"/>')
        L.append(f'  <text x="{lx + 18}" y="{ly + 1}" class="label" style="font-size:10px">{txt}</text>')

    write_svg("c3-memory-latency.svg", "\n".join(L), w, h)


def chart_profiling_gains():
    w, h = 980, 438
    L = []
    L.append('  <text x="28" y="34" class="title">Profiler-Driven Optimization Trajectory (9407a96 → PR #1 → PR #2)</text>')
    L.append('  <text x="28" y="54" class="sub">Two autonomous Teamwork rounds using workerd perf + V8 jitdump profiling cut c3-mini latency 40%–50% with zero quality loss.</text>')

    # Left Panel: 3-stage trajectory across key metrics (% of 9407a96)
    L.append('  <rect x="28" y="72" width="486" height="338" rx="9" fill="#f8fafc" stroke="#e2e8f0"/>')
    L.append('  <text x="44" y="96" class="section">A. Cumulative Latency Reduction vs. 9407a96 Baseline</text>')
    L.append('  <text x="44" y="112" class="note" style="font-size:9.3px">PR #1: SIMD + Q8/Q6 IO  |  PR #2: +relaxed-simd VNNI/FMA3 + Q8_BLK4</text>')

    x0 = 216
    pw = 258  # 100% = 258px
    sx = lambda frac: x0 + frac * pw
    for pct in (0, 25, 50, 75, 100):
        gx = sx(pct / 100.0)
        L.append(f'  <line x1="{gx:.1f}" y1="126" x2="{gx:.1f}" y2="356" stroke="#e2e8f0"/>')
        L.append(f'  <text x="{gx:.1f}" y="372" text-anchor="middle" class="axis">{pct}%</text>')

    stages = [
        ("Composite (7 shapes)", "104.9 → 66.3 → 59.2 ms", 104.87, 66.31, 59.22, "-43.5%"),
        ("8,192/1,024 + AggHead", "704.0 → 409.9 → 353.0 ms", 703.96, 409.86, 353.00, "-49.9%"),
        ("512 / 1,024", "110.6 → 67.6 → 61.4 ms", 110.55, 67.58, 61.39, "-44.5%"),
        ("43-Task fast (268 req)", "9.36 → 6.81 → 5.89 s", 9.36, 6.81, 5.89, "-37.1%"),
        ("43-Task accurate (TTA)", "47.28 → 30.82 → 28.82 s", 47.28, 30.82, 28.82, "-39.0%"),
    ]
    for i, (lbl, sub, v0, v1, v2, delta) in enumerate(stages):
        ry = 134 + i * 44
        L.append(f'  <text x="206" y="{ry + 12}" text-anchor="end" class="label">{lbl}</text>')
        L.append(f'  <text x="206" y="{ry + 25}" text-anchor="end" class="label-muted">{sub}</text>')
        L.append(f'  <rect x="{x0}" y="{ry}" width="{pw:.1f}" height="8" rx="2" fill="#cbd5e1"/>')
        L.append(f'  <rect x="{x0}" y="{ry + 10}" width="{(v1 / v0) * pw:.1f}" height="8" rx="2" fill="#60a5fa"/>')
        w2 = (v2 / v0) * pw
        L.append(f'  <rect x="{x0}" y="{ry + 20}" width="{w2:.1f}" height="9" rx="2" fill="#2563eb"/>')
        L.append(f'  <text x="{x0 + w2 + 6:.1f}" y="{ry + 28}" class="val-green">{delta}</text>')

    L.append('  <rect x="44" y="388" width="12" height="8" rx="2" fill="#cbd5e1"/>')
    L.append('  <text x="60" y="396" class="note">9407a96 Initial</text>')
    L.append('  <rect x="174" y="388" width="12" height="8" rx="2" fill="#60a5fa"/>')
    L.append('  <text x="190" y="396" class="note">PR #1 (d880875)</text>')
    L.append('  <rect x="314" y="388" width="12" height="8" rx="2" fill="#2563eb"/>')
    L.append('  <text x="330" y="396" class="note">PR #2 (3c091b2)</text>')

    # Right Panel: What workerd perf + jitdump Caught & Fixed
    L.append('  <rect x="528" y="72" width="424" height="338" rx="9" fill="#f8fafc" stroke="#e2e8f0"/>')
    L.append('  <text x="544" y="96" class="section">B. V8/TurboFan Bottlenecks Eliminated (d880875 → PR #2)</text>')
    L.append('  <text x="544" y="112" class="note" style="font-size:9.3px">Measured via workerd perf record, perf inject -j &amp; wasm-dis</text>')

    cards = [
        ("Standalone q8_tile_tail CPU (168/64)", "15.04% -> 0.00%", "Eliminated via contiguous Q8_BLK4 + SIMD tail", "#ecfdf5", "#059669"),
        ("Cold finish_weights() (Node 24)", "59.6 -> 31.9 ms (-46.5%)", "SIMD f16->f32 transpose + Q8_BLK4 repack", "#eff6ff", "#2563eb"),
        ("workerd Liftoff JIT share (168/64)", "12.40% -> 3.88%", "Hot Q8/SDPA loops stay zero-spill TurboFan", "#eff6ff", "#2563eb"),
        ("SDPA Softmax + V (8192/1024+agg)", "16.13% -> 11.40%", "Paired 2-query compacted V + f32x4.pmax", "#ecfdf5", "#059669"),
        ("TurboFan AVX-VNNI &amp; FMA3", "0 XMM spills (gsp=0)", "960 {vex} vpdpbusd + 1,571 vfmadd231ps", "#ecfdf5", "#047857"),
    ]
    for i, (head, stat, desc, bg, col) in enumerate(cards):
        cy = 128 + i * 54
        L.append(f'  <rect x="544" y="{cy}" width="392" height="46" rx="7" fill="{bg}" stroke="#cbd5e1"/>')
        L.append(f'  <text x="556" y="{cy + 16}" class="label">{head}</text>')
        L.append(f'  <text x="924" y="{cy + 16}" text-anchor="end" class="val" style="fill:{col};font-size:10px">{stat}</text>')
        L.append(f'  <text x="556" y="{cy + 34}" class="note">{desc}</text>')

    write_svg("c3-profiling-gains.svg", "\n".join(L), w, h)


def chart_accuracy():
    w, h = 980, 446
    L = []
    L.append('  <text x="28" y="34" class="title">43-Task Accuracy: Chronos-3 Beats Chronos-2 With Zero FP32 Quantization Drift</text>')
    L.append('  <text x="28" y="54" class="sub">Geometric-mean error deltas across 43 windows (chronos-benchmark-ii, fev-bench, gift-eval) served via workerd HTTP (3c091b2).</text>')

    # Left panel: vs Chronos-2 WASM
    L.append('  <rect x="28" y="72" width="456" height="346" rx="9" fill="#f8fafc" stroke="#e2e8f0"/>')
    L.append('  <text x="44" y="96" class="section">A. Error Reduction vs. Chronos-2 WASM</text>')
    L.append('  <text x="44" y="112" class="note">Negative % = lower error than Chronos-2 (120M)</text>')

    zero_x = 454
    bar_span = 188
    sx = lambda pct: zero_x + (pct / 20.0) * bar_span
    for pct in (-20, -15, -10, -5, 0):
        gx = sx(pct)
        L.append(f'  <line x1="{gx:.1f}" y1="126" x2="{gx:.1f}" y2="352" stroke="{"#475569" if pct==0 else "#e2e8f0"}" stroke-width="{"1.5" if pct==0 else "1"}"/>')
        L.append(f'  <text x="{gx:.1f}" y="368" text-anchor="middle" class="axis">{pct:+d}%</text>')

    rows_a = [
        ("c3-mini · fast", "1-Worker · 4.7× faster", -4.89, -10.67, "#2563eb", "#60a5fa"),
        ("c3-mini · accurate", "1-Worker · TTA", -6.31, -9.24, "#1d4ed8", "#3b82f6"),
        ("c3-small · fast", "2-Worker · sharded", -6.93, -16.71, "#059669", "#34d399"),
        ("c3-small · accurate", "2-Worker · TTA", -9.23, -11.64, "#047857", "#10b981"),
    ]
    for i, (lbl, sub, sql, mase, c_sql, c_mase) in enumerate(rows_a):
        ry = 136 + i * 54
        L.append(f'  <text x="196" y="{ry + 14}" text-anchor="end" class="label">{lbl}</text>')
        L.append(f'  <text x="196" y="{ry + 28}" text-anchor="end" class="label-muted">{sub}</text>')
        x_s = sx(sql)
        L.append(f'  <rect x="{x_s:.1f}" y="{ry}" width="{zero_x - x_s:.1f}" height="15" rx="3" fill="{c_sql}"/>')
        L.append(f'  <text x="{x_s - 5:.1f}" y="{ry + 11.5}" text-anchor="end" class="axis" style="fill:#0f172a;font-weight:700">{sql:+.2f}%</text>')
        x_m = sx(mase)
        L.append(f'  <rect x="{x_m:.1f}" y="{ry + 18}" width="{zero_x - x_m:.1f}" height="15" rx="3" fill="{c_mase}"/>')
        L.append(f'  <text x="{x_m - 5:.1f}" y="{ry + 29.5}" text-anchor="end" class="axis" style="fill:#047857;font-weight:700">{mase:+.2f}%</text>')

    L.append('  <rect x="44" y="384" width="12" height="10" rx="2" fill="#1d4ed8"/>')
    L.append('  <text x="62" y="393" class="note">SQL (quantile loss)</text>')
    L.append('  <rect x="244" y="384" width="12" height="10" rx="2" fill="#34d399"/>')
    L.append('  <text x="262" y="393" class="note">MASE (median error)</text>')

    # Right panel: Drift vs Upstream PyTorch FP32
    L.append('  <rect x="500" y="72" width="452" height="346" rx="9" fill="#f8fafc" stroke="#e2e8f0"/>')
    L.append('  <text x="516" y="96" class="section">B. Quantization &amp; Kernel Drift vs. FP32</text>')
    L.append('  <text x="516" y="112" class="note" style="font-size:9.3px">Geomean SQL drift &amp; worst task (43-task + promo24)</text>')

    zx2 = 702
    sc2 = 34.0
    sx2 = lambda pct: zx2 + pct * sc2
    L.append(f'  <rect x="{sx2(-0.5):.1f}" y="126" width="{sx2(0.5) - sx2(-0.5):.1f}" height="226" fill="#ecfdf5"/>')
    for pct in (-1, 0, 1, 2):
        gx = sx2(pct)
        L.append(f'  <line x1="{gx:.1f}" y1="126" x2="{gx:.1f}" y2="352" stroke="{"#475569" if pct==0 else "#e2e8f0"}" stroke-width="{"1.5" if pct==0 else "1"}"/>')
        L.append(f'  <text x="{gx:.1f}" y="368" text-anchor="middle" class="axis">{pct:+d}%</text>')
    L.append(f'  <text x="{zx2}" y="138" text-anchor="middle" class="badge" style="font-size:9px">±0.5% band</text>')

    rows_b = [
        ("c3-mini · fast", -0.073, +1.52, "#2563eb"),
        ("c3-mini · accurate", +0.043, +1.15, "#1d4ed8"),
        ("c3-mini · promo24", -0.028, +1.55, "#0284c7"),
        ("c3-small · fast", -0.050, +0.75, "#059669"),
        ("c3-small · accurate", -0.020, +0.40, "#047857"),
    ]
    for i, (lbl, gm, worst, col) in enumerate(rows_b):
        ry = 160 + i * 40
        L.append(f'  <text x="652" y="{ry + 4}" text-anchor="end" class="label">{lbl}</text>')
        gx_gm = sx2(gm)
        gx_w = sx2(worst)
        L.append(f'  <line x1="{gx_gm:.1f}" y1="{ry}" x2="{gx_w:.1f}" y2="{ry}" stroke="{col}" stroke-width="2.5" opacity="0.55"/>')
        L.append(f'  <circle cx="{gx_gm:.1f}" cy="{ry}" r="6" fill="{col}"/>')
        L.append(f'  <rect x="{gx_w - 3:.1f}" y="{ry - 5}" width="6" height="10" rx="1.5" fill="{col}" opacity="0.8"/>')
        L.append(f'  <text x="{gx_w + 8:.1f}" y="{ry + 3.5}" class="axis" style="fill:#0f172a;font-weight:700">{gm:+.3f}% (max {worst:+.2f}%)</text>')

    L.append('  <circle cx="522" cy="389" r="4.5" fill="#059669"/>')
    L.append('  <text x="534" y="393" class="note">Geomean SQL drift</text>')
    L.append('  <rect x="708" y="384" width="6" height="10" rx="1.5" fill="#059669" opacity="0.8"/>')
    L.append('  <text x="722" y="393" class="note">Worst single task</text>')

    write_svg("c3-accuracy-vs-c2.svg", "\n".join(L), w, h)


def chart_workers_ai_steering():
    data = {"ctx": [90.7, 79.1, 62.6, 65.1, 61.2, 72.5, 63.3, 66.1, 99.6, 95.3, 105.7, 96.4, 108.5, 91.6, 81.2, 84.3, 84.9, 85.4, 60.4, 65.3, 61.3, 64.6, 71.1, 58.6, 62.5, 67.1, 95.3, 89.2, 100.3, 92.8, 103.5, 86.2, 71.1, 78.7, 76.2, 78.4, 56.5, 61.3, 51.4, 51.0, 52.8, 52.4, 55.3, 59.3, 57.9, 58.5, 62.5, 67.8, 61.3, 70.5, 72.5, 62.3, 3.0, 1.5, 1.5, 1.4, 1.2, 1.5, 1.4, 1.3, 1.4, 1.4, 1.3, 1.2, 1.2, 1.2, 1.3, 1.2, 1.3, 1.4, 1.5, 1.5, 1.3, 1.4, 1.4, 1.5, 1.7, 2.1, 1.8, 1.7, 1.5, 1.3, 1.3, 1.3, 1.4, 1.3, 1.3, 1.3, 1.3, 1.5, 1.7, 2.0, 1.8, 2.0, 1.7, 1.5, 1.4, 1.3, 1.4, 1.4, 1.4, 1.3, 1.5, 1.3, 1.2, 1.2, 1.2, 1.4, 1.6, 1.7, 1.9, 1.9, 2.0, 2.0, 1.9, 1.8, 1.9, 2.0, 2.1, 2.2, 2.2, 2.1, 1.9, 1.8, 1.5, 1.4, 1.3, 1.3], "truth": [1.5, 1.4, 1.5, 1.5, 1.6, 1.8, 1.9, 1.8, 1.9, 2.0, 2.1, 2.0, 1.8, 1.9, 1.8, 1.8, 1.8, 2.0, 2.0, 2.1, 2.1, 2.3, 2.4, 2.3, 2.8, 12.6, 30.8, 46.9, 63.1, 88.2, 96.4, 95.3, 102.0, 95.9, 91.5, 86.2, 85.8, 86.0, 82.8, 84.3, 86.4, 79.3, 80.5, 82.7, 81.8, 86.2, 74.1, 70.1, 71.9, 66.2, 65.5, 65.5, 65.2, 61.1, 61.7, 63.3, 66.8, 72.8, 69.2, 65.2, 64.9, 65.0, 62.6, 61.9, 63.5, 62.5, 62.6, 68.4, 75.5, 86.1, 93.4, 96.6, 95.2, 91.2, 98.4, 93.6, 97.9, 94.8, 99.1, 95.8, 91.4, 92.8, 87.9, 89.2, 83.2, 83.8, 79.8, 79.4, 76.2, 71.1, 71.4, 71.7, 74.6, 69.7, 66.8, 62.7], "unsteered": [1.5, 1.5, 1.5, 1.5, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6, 1.7, 1.7, 1.7, 1.7, 1.7, 1.7, 1.8, 1.8, 1.9, 2.0, 2.0, 2.1, 2.1, 2.2, 2.2, 2.3, 2.4, 2.5, 2.6, 2.6, 2.6, 2.7, 2.7, 2.6, 2.5, 2.5, 2.4, 2.3, 2.2, 2.1, 2.1, 2.0, 1.9, 1.9, 1.8, 1.8, 1.7, 1.6, 1.6, 1.6, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.6, 1.6, 1.6, 1.6, 1.7, 1.7, 1.8, 1.8, 1.9, 2.0, 2.1, 2.1, 2.2, 2.3, 2.4, 2.4, 2.4, 2.5, 2.6, 2.6, 2.6, 2.6, 2.6, 2.6, 2.6, 2.5, 2.4, 2.4, 2.3, 2.3, 2.2, 2.1, 2.1, 2.1, 2.0, 2.0, 2.0, 2.0, 1.9], "small_p50": [1.4, 1.4, 1.4, 1.4, 1.4, 1.5, 1.4, 1.4, 1.5, 1.4, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.6, 1.6, 1.7, 1.8, 1.8, 1.9, 2.1, 2.1, 2.1, 2.2, 2.4, 2.6, 2.9, 3.8, 22.9, 69.2, 79.1, 84.3, 81.2, 76.7, 73.1, 71.1, 70.6, 70.6, 71.3, 72.1, 72.3, 70.9, 68.1, 65.5, 63.0, 61.1, 59.7, 59.1, 59.2, 60.0, 61.0, 61.2, 60.2, 58.6, 57.5, 59.8, 63.5, 67.3, 68.0, 65.3, 62.6, 61.1, 59.6, 58.6, 59.7, 63.4, 67.5, 72.2, 76.2, 78.9, 77.7, 77.0, 77.3, 79.2, 81.1, 81.4, 80.7, 81.1, 84.8, 87.3, 84.6, 80.5, 77.4, 75.7, 74.9, 74.4, 73.7, 72.3, 70.8, 70.0, 71.6, 74.1, 71.5, 64.9], "small_p10": [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.9, 0.9, 1.0, 1.0, 1.0, 1.0, 1.1, 1.1, 1.0, 1.1, 1.2, 1.3, 1.4, 1.7, 4.9, 53.7, 61.9, 67.2, 64.4, 60.5, 57.4, 55.9, 55.6, 55.8, 56.6, 57.6, 58.0, 56.6, 54.0, 51.6, 49.4, 47.9, 46.7, 46.2, 46.4, 47.2, 48.2, 48.3, 47.5, 46.0, 44.9, 47.0, 50.2, 53.6, 54.0, 51.4, 49.0, 47.7, 46.4, 45.6, 46.5, 49.9, 53.5, 57.8, 61.4, 63.8, 62.6, 61.9, 62.0, 63.5, 65.2, 65.4, 64.6, 65.1, 68.5, 70.6, 68.0, 64.1, 61.1, 59.5, 58.8, 58.3, 57.7, 56.3, 54.9, 54.0, 55.4, 57.5, 54.8, 48.6], "small_p90": [1.8, 1.8, 1.8, 1.9, 1.9, 2.0, 2.0, 2.0, 2.1, 2.1, 2.1, 2.2, 2.2, 2.2, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 3.0, 3.2, 3.3, 3.4, 3.6, 3.9, 4.3, 4.8, 7.1, 46.5, 86.1, 97.9, 102.7, 99.1, 93.8, 89.7, 87.3, 86.5, 86.3, 86.8, 87.4, 87.5, 85.9, 83.0, 80.1, 77.3, 75.2, 73.5, 72.8, 72.8, 73.6, 74.6, 74.8, 73.7, 72.0, 70.9, 73.5, 77.6, 81.7, 82.8, 80.1, 77.0, 75.3, 73.6, 72.4, 73.7, 77.8, 82.4, 87.5, 92.0, 95.0, 93.8, 93.1, 93.6, 95.9, 98.1, 98.5, 98.0, 98.4, 102.4, 105.4, 102.5, 98.1, 94.9, 93.0, 92.2, 91.6, 90.8, 89.3, 87.9, 87.2, 89.0, 92.0, 89.5, 82.4], "mini_p50": [1.3, 1.3, 1.3, 1.3, 1.3, 1.4, 1.4, 1.4, 1.4, 1.4, 1.5, 1.5, 1.6, 1.6, 1.6, 1.6, 1.6, 1.7, 1.7, 1.8, 1.8, 1.9, 1.9, 2.0, 2.1, 2.2, 2.3, 2.5, 2.7, 3.4, 21.1, 59.1, 62.6, 64.4, 63.5, 62.8, 63.3, 63.1, 61.8, 61.1, 61.5, 61.9, 62.1, 61.5, 59.9, 57.5, 55.6, 54.0, 52.8, 52.1, 51.5, 51.0, 50.6, 50.6, 51.0, 51.4, 51.7, 52.6, 52.7, 52.2, 52.2, 52.3, 52.0, 51.4, 50.9, 51.5, 52.5, 54.5, 56.9, 59.3, 61.5, 62.9, 63.2, 63.1, 63.0, 63.4, 63.7, 63.6, 63.4, 63.6, 64.3, 64.6, 64.3, 63.9, 63.8, 63.7, 63.5, 63.4, 63.5, 63.4, 63.2, 63.2, 63.6, 63.8, 62.6, 58.6]}
    ctx = data["ctx"]
    truth = data["truth"]
    unst = data["unsteered"]
    sp50 = data["small_p50"]
    sp10 = data["small_p10"]
    sp90 = data["small_p90"]
    mp50 = data["mini_p50"]

    w, h = 980, 456
    L = []
    L.append('  <text x="28" y="34" class="title">Live Cloudflare Edge Text Steering via Workers AI (@cf/qwen/qwen3-embedding-0.6b)</text>')
    L.append('  <text x="28" y="54" class="sub">Live Edge failover benchmark (2026-12-05 receipt; preserved on 3c091b2): prompt cuts MAE 83.2% (small) / 70.0% (mini).</text>')

    px, py, pw, ph = 64, 78, 884, 272
    x_min, x_max = -2048.0, 576.0
    y_min, y_max = 0.0, 115.0
    sx = lambda step: px + ((step - x_min) / (x_max - x_min)) * pw
    sy = lambda val: py + ph - ((max(y_min, min(y_max, val)) - y_min) / (y_max - y_min)) * ph

    x_cut = sx(0.0)
    x_rec = sx(144.0)
    L.append(f'  <rect x="{px}" y="{py}" width="{x_cut - px:.1f}" height="{ph}" fill="#f8fafc"/>')
    L.append(f'  <rect x="{x_cut:.1f}" y="{py}" width="{px + pw - x_cut:.1f}" height="{ph}" fill="#f0fdf4" opacity="0.55"/>')

    for yv in (0, 25, 50, 75, 100):
        gy = sy(yv)
        L.append(f'  <line x1="{px}" y1="{gy:.1f}" x2="{px + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
        L.append(f'  <text x="{px - 8}" y="{gy + 3.5:.1f}" text-anchor="end" class="axis">{yv}</text>')
    L.append(f'  <text x="18" y="{py + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 18 {py + ph/2:.1f})" class="label-muted">CPU Demand</text>')

    for d in (-7, -6, -5, -4, -3, -2, -1, 0, 1, 2):
        step = d * 288
        if step < x_min or step > x_max:
            continue
        gx = sx(step)
        L.append(f'  <line x1="{gx:.1f}" y1="{py}" x2="{gx:.1f}" y2="{py + ph}" stroke="{"#475569" if d==0 else "#e2e8f0"}" stroke-width="{"1.5" if d==0 else "1"}" stroke-dasharray="{"4,3" if d==0 else ""}"/>')
        lbl = "Cutoff (t=0)" if d == 0 else f"{d:+d}d"
        L.append(f'  <text x="{gx:.1f}" y="{py + ph + 16}" text-anchor="middle" class="axis">{lbl}</text>')

    L.append(f'  <line x1="{x_rec:.1f}" y1="{py}" x2="{x_rec:.1f}" y2="{py + ph}" stroke="#059669" stroke-width="1.3" stroke-dasharray="3,3"/>')
    L.append(f'  <text x="{x_rec + 5:.1f}" y="{py + 15}" class="badge" style="font-size:9.2px">Recovery (+12h)</text>')
    L.append(f'  <text x="{sx(-580):.1f}" y="{sy(14):.1f}" text-anchor="middle" class="label-muted">4-day failover outage (~2 CPU)</text>')
    L.append(f'  <text x="{sx(-1600):.1f}" y="{py + 15}" text-anchor="middle" class="label-muted">Pre-outage baseline (~79 CPU)</text>')

    def poly_pts(xs, ys):
        return " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))

    ctx_xs = [-2048 + i * 16 for i in range(len(ctx))]
    fut_xs = [i * 6 for i in range(len(truth))]

    band_pts = poly_pts(fut_xs, sp90) + " " + poly_pts(list(reversed(fut_xs)), list(reversed(sp10)))
    L.append(f'  <polygon points="{band_pts}" fill="#10b981" opacity="0.22"/>')
    L.append(f'  <polyline points="{poly_pts(ctx_xs, ctx)}" fill="none" stroke="#334155" stroke-width="1.8"/>')
    L.append(f'  <polyline points="{poly_pts(fut_xs, truth)}" fill="none" stroke="#0f172a" stroke-width="2.0" stroke-dasharray="2,2"/>')
    L.append(f'  <polyline points="{poly_pts(fut_xs, unst)}" fill="none" stroke="#dc2626" stroke-width="2.0" stroke-dasharray="6,4"/>')
    L.append(f'  <polyline points="{poly_pts(fut_xs, mp50)}" fill="none" stroke="#2563eb" stroke-width="2.0"/>')
    L.append(f'  <polyline points="{poly_pts(fut_xs, sp50)}" fill="none" stroke="#059669" stroke-width="2.6"/>')

    L.append('  <rect x="366" y="106" width="376" height="78" rx="8" fill="#ffffff" stroke="#cbd5e1" opacity="0.96"/>')
    L.append('  <text x="380" y="124" class="label">Workers AI Steering (@cf/qwen/qwen3-embedding-0.6b)</text>')
    L.append('  <text x="380" y="142" class="val-red">Unsteered baseline:   MAE = 56.14 (flat)</text>')
    L.append('  <text x="380" y="158" class="val-blue">c3-mini (1-Worker):   MAE = 16.84 (-70.0%)</text>')
    L.append('  <text x="380" y="174" class="val-green">c3-small (2-Worker):  MAE =  9.44 (-83.2%)</text>')

    L.append('  <line x1="64" y1="398" x2="88" y2="398" stroke="#334155" stroke-width="2"/>')
    L.append('  <text x="96" y="402" class="note">Observed history</text>')
    L.append('  <line x1="264" y1="398" x2="288" y2="398" stroke="#0f172a" stroke-width="2" stroke-dasharray="2,2"/>')
    L.append('  <text x="296" y="402" class="note">Ground truth (post-recovery 79.1)</text>')
    L.append('  <line x1="574" y1="398" x2="598" y2="398" stroke="#dc2626" stroke-width="2" stroke-dasharray="6,4"/>')
    L.append('  <text x="606" y="402" class="note">Unsteered baseline (MAE 56.14)</text>')

    L.append('  <rect x="64" y="418" width="24" height="12" fill="#10b981" opacity="0.24"/>')
    L.append('  <line x1="64" y1="424" x2="88" y2="424" stroke="#059669" stroke-width="2.6"/>')
    L.append('  <text x="96" y="428" class="note">c3-small (2-Worker) + Workers AI p50 &amp; p10–p90 (MAE 9.44)</text>')
    L.append('  <line x1="574" y1="424" x2="598" y2="424" stroke="#2563eb" stroke-width="2.2"/>')
    L.append('  <text x="606" y="428" class="note">c3-mini (1-Worker) + Workers AI p50 (MAE 16.84)</text>')

    write_svg("c3-workers-ai-steering.svg", "\n".join(L), w, h)


if __name__ == "__main__":
    chart_architectures()
    chart_memory_latency()
    chart_profiling_gains()
    chart_accuracy()
    chart_workers_ai_steering()
