#!/usr/bin/env python3
"""Generate clean, publication-grade SVG charts for docs/assets/."""
from pathlib import Path
import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parents[1] / "docs/assets"
OUT.mkdir(parents=True, exist_ok=True)

FONT = "'DejaVu Sans', 'Liberation Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'DejaVu Sans Mono', 'Liberation Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

HEADER_STYLE = f"""
  <style>
    .title {{ font: 700 17px {FONT}; fill: #0f172a; }}
    .sub {{ font: 400 11.5px {FONT}; fill: #475569; }}
    .section {{ font: 700 12.5px {FONT}; fill: #1e293b; }}
    .label {{ font: 600 11px {FONT}; fill: #1e293b; }}
    .label-muted {{ font: 400 9.8px {FONT}; fill: #64748b; }}
    .val {{ font: 700 11px {MONO}; fill: #0f172a; }}
    .val-white {{ font: 700 10.2px {MONO}; fill: #ffffff; }}
    .val-green {{ font: 700 10.8px {MONO}; fill: #047857; }}
    .val-red {{ font: 700 10.8px {MONO}; fill: #b91c1c; }}
    .val-blue {{ font: 700 10.5px {MONO}; fill: #1d4ed8; }}
    .axis {{ font: 500 9.8px {MONO}; fill: #64748b; }}
    .badge {{ font: 600 10.2px {FONT}; fill: #065f46; }}
    .badge-warn {{ font: 600 10.2px {FONT}; fill: #b91c1c; }}
    .note {{ font: 400 10px {FONT}; fill: #64748b; }}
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


def chart_memory_envelope():
    w, h = 920, 424
    x0, plot_w = 232, 540
    max_mb = 165.0
    sx = lambda mb: x0 + (min(mb, max_mb) / max_mb) * plot_w

    lines = []
    lines.append('  <text x="28" y="34" class="title">10× Less Memory: Full 120M Chronos-2 Inside Cloudflare Workers (128 MiB)</text>')
    lines.append('  <text x="28" y="54" class="sub">Peak memory at max context (8,192 / 1,024) vs Cloudflare Workers\' 128 MiB isolate ceiling.</text>')

    x_wall = sx(134.2)
    lines.append(f'  <rect x="{x0}" y="82" width="{x_wall - x0:.1f}" height="248" fill="#f8fafc"/>')
    lines.append(f'  <rect x="{x_wall:.1f}" y="82" width="{x0 + plot_w - x_wall:.1f}" height="248" fill="#fef2f2" opacity="0.9"/>')

    for mb in (0, 32, 64, 96, 128, 160):
        gx = sx(mb)
        lines.append(f'  <line x1="{gx:.1f}" y1="82" x2="{gx:.1f}" y2="330" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'  <text x="{gx:.1f}" y="348" text-anchor="middle" class="axis">{mb} MB</text>')

    lines.append(f'  <line x1="{x_wall:.1f}" y1="74" x2="{x_wall:.1f}" y2="330" stroke="#dc2626" stroke-width="2" stroke-dasharray="5,4"/>')
    lines.append(f'  <text x="{x_wall - 6:.1f}" y="73" text-anchor="end" class="badge-warn">Cloudflare Workers Limit: 128 MiB (134.2 MB)</text>')

    def draw_break(bx, by, bh):
        lines.append(f'  <polygon points="{bx},{by-2} {bx+8},{by-2} {bx},{by+bh+2} {bx-8},{by+bh+2}" fill="#ffffff"/>')
        lines.append(f'  <polygon points="{bx+13},{by-2} {bx+21},{by-2} {bx+13},{by+bh+2} {bx+5},{by+bh+2}" fill="#ffffff"/>')

    # Row 1: PyTorch FP32 (CPU)
    y1 = 96
    lines.append(f'  <text x="218" y="{y1 + 14}" text-anchor="end" class="label">PyTorch FP32 (CPU)</text>')
    lines.append(f'  <text x="218" y="{y1 + 28}" text-anchor="end" class="label-muted">478 MB weights + runtime RSS</text>')
    lines.append(f'  <rect x="{x0}" y="{y1}" width="{plot_w}" height="34" rx="5" fill="#fca5a5"/>')
    draw_break(x0 + plot_w - 46, y1, 34)
    lines.append(f'  <text x="{x0 + 12}" y="{y1 + 21}" class="val-red">959.8 MB peak RSS — 7.2× over Workers limit</text>')

    # Row 2: Standard FP16 weights alone
    y2 = 152
    lines.append(f'  <text x="218" y="{y2 + 14}" text-anchor="end" class="label">Standard FP16 Model</text>')
    lines.append(f'  <text x="218" y="{y2 + 28}" text-anchor="end" class="label-muted">Weights alone (excl. runtime)</text>')
    lines.append(f'  <rect x="{x0}" y="{y2}" width="{plot_w}" height="34" rx="5" fill="#fdba74"/>')
    draw_break(x0 + plot_w - 46, y2, 34)
    lines.append(f'  <text x="{x0 + 12}" y="{y2 + 21}" class="val" style="fill:#9a3412">239.0 MB weights — 1.8× over Workers limit</text>')

    # Row 3: Naive INT8 + untiled scratch
    y3 = 208
    lines.append(f'  <text x="218" y="{y3 + 14}" text-anchor="end" class="label">Naive INT8 + Untiled</text>')
    lines.append(f'  <text x="218" y="{y3 + 28}" text-anchor="end" class="label-muted">Standard buffers @ 8,192 ctx</text>')
    w_i8 = sx(121.7) - x0
    w_sc = sx(150.5) - sx(121.7)
    lines.append(f'  <rect x="{x0}" y="{y3}" width="{w_i8:.1f}" height="34" rx="5" fill="#94a3b8"/>')
    lines.append(f'  <rect x="{sx(121.7):.1f}" y="{y3}" width="{w_sc:.1f}" height="34" rx="4" fill="#f59e0b"/>')
    lines.append(f'  <text x="{x0 + 12}" y="{y3 + 21}" class="val-white">121.7 MB weights</text>')
    lines.append(f'  <text x="{sx(121.7) + 6:.1f}" y="{y3 + 21}" class="val-white">+28.8 MB</text>')
    lines.append(f'  <text x="{sx(150.5) + 10:.1f}" y="{y3 + 21}" class="val-red">150.5 MB OOM</text>')

    # Row 4: This Engine (WASM SIMD)
    y4 = 270
    lines.append(f'  <text x="218" y="{y4 + 14}" text-anchor="end" class="label" style="fill:#1d4ed8">This Engine (WASM)</text>')
    lines.append(f'  <text x="218" y="{y4 + 29}" text-anchor="end" class="label-muted">Full 120M · 0 OOMs on edge</text>')
    w_wt = sx(88.73) - x0
    w_ar = sx(95.23) - sx(88.73)
    w_ov = sx(95.88) - sx(95.23)
    lines.append(f'  <rect x="{x0}" y="{y4}" width="{w_wt:.1f}" height="40" rx="5" fill="#2563eb"/>')
    lines.append(f'  <rect x="{sx(88.73):.1f}" y="{y4}" width="{w_ar:.1f}" height="40" fill="#0ea5e9"/>')
    lines.append(f'  <rect x="{sx(95.23):.1f}" y="{y4}" width="{w_ov:.1f}" height="40" rx="2" fill="#0f172a"/>')
    lines.append(f'  <text x="{x0 + 12}" y="{y4 + 24}" class="val-white">88.7 MB weights (Q6/Q8 + FP16/32)</text>')
    lines.append(f'  <rect x="{sx(95.88) + 8:.1f}" y="{y4 + 3}" width="218" height="34" rx="4" fill="#ffffff" opacity="0.92"/>')
    lines.append(f'  <text x="{sx(95.88) + 12:.1f}" y="{y4 + 16}" class="val-green">95.9 MB constant</text>')
    lines.append(f'  <text x="{sx(95.88) + 12:.1f}" y="{y4 + 32}" class="note">6.5 MB arena · 38.3 MB headroom</text>')

    # Clean spacious 2-row legend
    legend = [
        (28, 380, "#2563eb", "Packed 120M weights (88.7 MB)"),
        (318, 380, "#0ea5e9", "Tiled scratch arena (6.5 MB)"),
        (600, 380, "#0f172a", "WASM code + stack (0.65 MB)"),
        (28, 402, "#94a3b8", "Naive INT8 weights (121.7 MB)"),
        (318, 402, "#f59e0b", "Untiled attention/FFN scratch (28.8 MB)"),
    ]
    for lx, ly, col, txt in legend:
        lines.append(f'  <rect x="{lx}" y="{ly - 9}" width="11" height="11" rx="2.5" fill="{col}"/>')
        lines.append(f'  <text x="{lx + 17}" y="{ly}" class="note">{txt}</text>')

    write_svg("memory-envelope.svg", "\n".join(lines), w, h)


def chart_speed_and_edge():
    w, h = 920, 412
    lines = []
    lines.append('  <text x="28" y="34" class="title">Faster Than Single-Core PyTorch CPU — Verified on Live Cloudflare Edge</text>')
    lines.append('  <text x="28" y="54" class="sub">Left: WASM SIMD speedup vs PyTorch OpenBLAS FP32 (3,800 forecasts). Right: live Workers HTTPS latency.</text>')

    # Left panel: Speedup vs PyTorch FP32 (higher = faster)
    lx, ly, lw, lh = 28, 76, 434, 280
    lines.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    lines.append(f'  <text x="{lx + 16}" y="{ly + 24}" class="section">Single-Core Speedup vs PyTorch FP32</text>')
    lines.append(f'  <text x="{lx + 16}" y="{ly + 40}" class="note">PyTorch time / WASM time (higher = faster)</text>')

    bx0 = lx + 136
    bw = 248
    max_s = 1.95
    ss = lambda r: bx0 + (r / max_s) * bw

    for tick in (0.0, 0.5, 1.0, 1.5):
        gx = ss(tick)
        is_one = tick == 1.0
        lines.append(
            f'  <line x1="{gx:.1f}" y1="{ly + 54}" x2="{gx:.1f}" y2="{ly + 240}" '
            f'stroke="{"#334155" if is_one else "#e2e8f0"}" stroke-width="{"1.5" if is_one else "1"}" '
            f'{"stroke-dasharray=\"4,3\"" if is_one else ""}/>'
        )
        lines.append(f'  <text x="{gx:.1f}" y="{ly + 256}" text-anchor="middle" class="axis">{tick:.1f}×</text>')
    lines.append(f'  <text x="{ss(1.0) + 5:.1f}" y="{ly + 64}" text-anchor="start" class="note" style="font-size:9.2px">PyTorch = 1.0×</text>')

    cpu_rows = [
        ("Chronos-II (401)", 1.423, "19.6 vs 27.9s", True),
        ("fev-bench (1,981)", 1.185, "162 vs 192s", True),
        ("Paired 512 / 64", 1.159, "97 vs 112 ms", True),
        ("All 3,800 (512)", 1.113, "363 vs 404s", True),
        ("GIFT-Eval (1,418)", 1.014, "181 vs 184s", True),
        ("Long 8,192 / 1,024", 0.826, "1.67 vs 1.38s", False),
    ]
    for idx, (label, speedup, detail, faster) in enumerate(cpu_rows):
        gy = ly + 70 + idx * 28
        col = "#059669" if faster else "#3b82f6"
        lines.append(f'  <text x="{bx0 - 10}" y="{gy + 14}" text-anchor="end" class="label" style="font-size:10.5px">{label}</text>')
        bar_w = (speedup / max_s) * bw
        lines.append(f'  <rect x="{bx0}" y="{gy + 1}" width="{bar_w:.1f}" height="18" rx="4" fill="{col}"/>')
        lines.append(f'  <text x="{bx0 + 7}" y="{gy + 14}" class="val-white" style="font-size:9.8px">{speedup:.2f}×</text>')
        if not faster:
            lines.append(f'  <rect x="{bx0 + bar_w + 4:.1f}" y="{gy + 3}" width="84" height="14" rx="3" fill="#f8fafc" opacity="0.95"/>')
        lines.append(f'  <text x="{bx0 + bar_w + 6:.1f}" y="{gy + 14}" class="note" style="font-size:9.2px">{detail}</text>')

    # Right panel: Live Cloudflare Workers Edge Latency
    rx, ry, rw, rh = 476, 76, 416, 280
    lines.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    lines.append(f'  <text x="{rx + 16}" y="{ry + 24}" class="section">Live Cloudflare Workers Edge Latency</text>')
    lines.append(f'  <text x="{rx + 16}" y="{ry + 40}" class="note">End-to-end HTTPS p50 / p95 (0 errors)</text>')

    ex0 = rx + 144
    ew = 250
    max_ms = 5600.0
    se = lambda ms: ex0 + (ms / max_ms) * ew

    for ms in (0, 1000, 2500, 5000):
        gx = se(ms)
        lines.append(f'  <line x1="{gx:.1f}" y1="{ry + 54}" x2="{gx:.1f}" y2="{ry + 240}" stroke="#e2e8f0" stroke-width="1"/>')
        lbl = "0" if ms == 0 else f"{ms/1000:.1f}s"
        lines.append(f'  <text x="{gx:.1f}" y="{ry + 256}" text-anchor="middle" class="axis">{lbl}</text>')

    edge_rows = [
        ("512 / 64", 261, 330, "Warm · typical"),
        ("512 / 1,024", 617, 674, "Warm · long horizon"),
        ("R2 cold load", 1029, None, "88.7 MB · 1×/isolate"),
        ("8,192 / 1,024", 4813, 5218, "Warm · max context"),
    ]
    for idx, (label, p50, p95, sub) in enumerate(edge_rows):
        gy = ry + 70 + idx * 41
        lines.append(f'  <text x="{ex0 - 10}" y="{gy + 12}" text-anchor="end" class="label" style="font-size:10.5px">{label}</text>')
        lines.append(f'  <text x="{ex0 - 10}" y="{gy + 25}" text-anchor="end" class="note" style="font-size:9.2px">{sub}</text>')
        if p95 is not None:
            w95 = (p95 / max_ms) * ew
            w50 = (p50 / max_ms) * ew
            lines.append(f'  <rect x="{ex0}" y="{gy + 2}" width="{w95:.1f}" height="21" rx="4" fill="#bfdbfe"/>')
            lines.append(f'  <rect x="{ex0}" y="{gy + 2}" width="{w50:.1f}" height="21" rx="4" fill="#2563eb"/>')
            if p50 >= 2000:
                lines.append(f'  <text x="{ex0 + 8}" y="{gy + 16}" class="val-white" style="font-size:9.8px">p50 {p50:,} ms · p95 {p95:,} ms</text>')
            else:
                lines.append(f'  <text x="{ex0 + w95 + 6:.1f}" y="{gy + 16}" class="val-blue" style="font-size:10px">{p50} / {p95} ms</text>')
        else:
            wc = (p50 / max_ms) * ew
            lines.append(f'  <rect x="{ex0}" y="{gy + 2}" width="{wc:.1f}" height="21" rx="4" fill="#0f766e"/>')
            lines.append(f'  <text x="{ex0 + wc + 6:.1f}" y="{gy + 16}" class="val-green" style="font-size:10px">{p50:,} ms cold</text>')

    lines.append('  <rect x="28" y="370" width="864" height="26" rx="6" fill="#ecfdf5" stroke="#a7f3d0"/>')
    lines.append('  <text x="460" y="387" text-anchor="middle" class="badge">Live Edge: 1 ms startup · 1.03 s R2 cold load · 0 warm R2 reads · 0.0 bit-exact diff vs local · 0 OOMs</text>')

    write_svg("speed-and-edge-latency.svg", "\n".join(lines), w, h)


def chart_accuracy_224_tasks():
    w, h = 920, 424
    lines = []
    lines.append('  <text x="28" y="34" class="title">Full 120M Accuracy (±0.12% of PyTorch FP32) Across 224 Public Benchmarks</text>')
    lines.append('  <text x="28" y="54" class="sub">Equal-task-weighted error delta vs 120M PyTorch FP32 (lower is better). Raw 9-decile outputs; zero calibration.</text>')

    # Left Panel: Why compress 120M instead of using 28M chronos-2-small?
    lx, ly, lw, lh = 28, 76, 404, 296
    lines.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    lines.append(f'  <text x="{lx + 16}" y="{ly + 24}" class="section">Why Compress 120M vs Using 28M Small?</text>')
    lines.append(f'  <text x="{lx + 16}" y="{ly + 40}" class="note">Error increase vs 120M FP32 (lower is better)</text>')

    bx0 = lx + 120
    bw_max = 224
    max_pct = 16.0
    sb = lambda pct: max(3.0, (abs(pct) / max_pct) * bw_max)

    for p in (0, 5, 10, 15):
        gx = bx0 + (p / max_pct) * bw_max
        lines.append(f'  <line x1="{gx:.1f}" y1="{ly + 54}" x2="{gx:.1f}" y2="{ly + 240}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'  <text x="{gx:.1f}" y="{ly + 256}" text-anchor="middle" class="axis">+{p}%</text>')

    groups = [
        ("Chronos-II SQL", 8.90, 0.055),
        ("Chronos-II MASE", 8.80, 0.099),
        ("fev-bench SQL", 4.16, 0.005),
        ("fev-bench MASE", 13.98, -0.046),
    ]
    for idx, (gname, v_small, v_c2) in enumerate(groups):
        gy = ly + 66 + idx * 43
        lines.append(f'  <text x="{bx0 - 10}" y="{gy + 17}" text-anchor="end" class="label">{gname}</text>')
        ws = sb(v_small)
        lines.append(f'  <rect x="{bx0}" y="{gy}" width="{ws:.1f}" height="13" rx="3" fill="#f97316"/>')
        lines.append(f'  <text x="{bx0 + ws + 6:.1f}" y="{gy + 11}" class="axis" style="fill:#c2410c">+{v_small:.2f}%</text>')
        wc = max(3.5, sb(v_c2))
        c_col = "#059669" if v_c2 <= 0 else "#2563eb"
        lines.append(f'  <rect x="{bx0}" y="{gy + 16}" width="{wc:.1f}" height="13" rx="3" fill="{c_col}"/>')
        sign = "+" if v_c2 >= 0 else "−"
        lines.append(f'  <text x="{bx0 + wc + 6:.1f}" y="{gy + 27}" class="val-blue" style="font-size:10px">{sign}{abs(v_c2):.2f}%</text>')

    lines.append(f'  <rect x="{lx + 16}" y="{ly + 272}" width="10" height="10" rx="2" fill="#f97316"/>')
    lines.append(f'  <text x="{lx + 30}" y="{ly + 281}" class="note">28M small (FP32)</text>')
    lines.append(f'  <rect x="{lx + 196}" y="{ly + 272}" width="10" height="10" rx="2" fill="#2563eb"/>')
    lines.append(f'  <text x="{lx + 210}" y="{ly + 281}" class="note">120M WASM (this engine)</text>')

    # Right Panel: Zoomed ±0.4% across all 224 tasks at 512 and 8,192 ctx
    rx, ry, rw, rh = 448, 76, 444, 296
    lines.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    lines.append(f'  <text x="{rx + 16}" y="{ry + 24}" class="section">Zoomed: All 224 Tasks (±0.4% Scale)</text>')
    lines.append(f'  <text x="{rx + 16}" y="{ry + 40}" class="note">3,800 forecasts @ 512 ctx · 1,532 @ 8,192 ctx</text>')

    z_left = rx + 124
    z_right = rx + 302
    z_w = z_right - z_left
    z_min, z_max = -0.45, 0.45
    sz = lambda val: z_left + ((val - z_min) / (z_max - z_min)) * z_w

    for p in (-0.4, -0.2, 0.0, 0.2, 0.4):
        gx = sz(p)
        stroke = "#64748b" if p == 0.0 else "#e2e8f0"
        sw = "1.5" if p == 0.0 else "1"
        lines.append(f'  <line x1="{gx:.1f}" y1="{ry + 54}" x2="{gx:.1f}" y2="{ry + 240}" stroke="{stroke}" stroke-width="{sw}"/>')
        lbl = "0%" if p == 0.0 else (f"+{p:.1f}%" if p > 0 else f"{p:.1f}%")
        lines.append(f'  <text x="{gx:.1f}" y="{ry + 256}" text-anchor="middle" class="axis">{lbl}</text>')

    z_rows = [
        ("Chronos-II (27)", 0.055, 0.089, 0.099, "512 ctx"),
        ("fev-bench (100)", 0.005, -0.081, -0.046, "512 ctx"),
        ("GIFT-Eval (97)", -0.070, -0.102, -0.118, "512 ctx"),
        ("Chronos-II (27)", 0.262, 0.299, 0.194, "8,192 ctx"),
        ("fev-bench (99)", 0.208, 0.160, -0.163, "8,192 ctx"),
        ("GIFT-Eval (97)", -0.002, 0.008, -0.098, "8,192 ctx"),
    ]
    colors = ("#2563eb", "#0891b2", "#059669")
    z0 = sz(0.0)
    for idx, (sname, sql, wql, mase, ctx_lbl) in enumerate(z_rows):
        gy = ry + 62 + idx * 29 + (8 if idx >= 3 else 0)
        if idx == 3:
            lines.append(f'  <line x1="{rx + 12}" y1="{gy - 5}" x2="{rx + rw - 12}" y2="{gy - 5}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'  <text x="{z_left - 8}" y="{gy + 11}" text-anchor="end" class="label" style="font-size:10.5px">{sname}</text>')
        lines.append(f'  <text x="{z_left - 8}" y="{gy + 22}" text-anchor="end" class="note" style="font-size:9.2px">{ctx_lbl}</text>')
        for m_i, val in enumerate((sql, wql, mase)):
            by = gy + m_i * 7
            x_val = sz(val)
            bx = min(z0, x_val)
            bw = max(2.0, abs(x_val - z0))
            lines.append(f'  <rect x="{bx:.1f}" y="{by}" width="{bw:.1f}" height="5.5" rx="2" fill="{colors[m_i]}"/>')
        lines.append(f'  <text x="{z_right + 10:.1f}" y="{gy + 14}" class="axis" style="font-size:9.2px">{sql:+.2f} / {wql:+.2f} / {mase:+.2f}%</text>')

    rx_l = rx + 16
    for col, nm in zip(colors, ("SQL", "WQL", "MASE")):
        lines.append(f'  <rect x="{rx_l}" y="{ry + 272}" width="10" height="10" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{rx_l + 14}" y="{ry + 281}" class="note">{nm}</text>')
        rx_l += 58
    lines.append(f'  <text x="{rx + rw - 14}" y="{ry + 281}" text-anchor="end" class="badge" style="font-size:9.8px">0 / 224 tasks &gt; +5% (512 ctx)</text>')

    lines.append('  <text x="28" y="402" class="note">Every 512-ctx suite sits within ±0.12% of FP32 (±0.30% at 8,192 ctx) — vs +4% to +14% loss from downsizing to 28M.</text>')
    write_svg("accuracy-224-tasks.svg", "\n".join(lines), w, h)


def chart_architecture():
    w, h = 920, 380
    lines = []
    lines.append('  <text x="28" y="34" class="title">How a 120M Transformer Runs Resident in 95.9 MB of WASM SIMD</text>')
    lines.append('  <text x="28" y="54" class="sub">Specialized at compile time to amazon/chronos-2 (12L · D=768 · FF=3072 · patch=16 · 9 deciles) — zero calibration.</text>')

    boxes = [
        (28, 76, 178, 66, "#f8fafc", "#cbd5e1", "Cloudflare R2", "1 object · 88.7 MB", "1 read cold · 0 warm"),
        (238, 76, 196, 66, "#eff6ff", "#93c5fd", "128 KiB BYOB Stream", "Incremental SHA-256", "0 full-model JS copies"),
        (466, 76, 224, 66, "#ecfdf5", "#6ee7b7", "WebAssembly.Memory", "95.9 MB constant", "Static compile-time offsets"),
        (722, 76, 170, 66, "#f8fafc", "#cbd5e1", "POST /forecast", "1–8,192 ctx · 1–1,024 h", "9 native deciles"),
    ]
    for x, y, bw, bh, bg, st, t1, t2, t3 in boxes:
        lines.append(f'  <rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="8" fill="{bg}" stroke="{st}" stroke-width="1.5"/>')
        lines.append(f'  <text x="{x + bw/2:.1f}" y="{y + 22}" text-anchor="middle" class="label">{t1}</text>')
        lines.append(f'  <text x="{x + bw/2:.1f}" y="{y + 39}" text-anchor="middle" class="val" style="font-size:10.3px">{t2}</text>')
        lines.append(f'  <text x="{x + bw/2:.1f}" y="{y + 55}" text-anchor="middle" class="note" style="font-size:9.3px">{t3}</text>')

    for ax1, ax2 in ((206, 236), (434, 464), (690, 720)):
        ay = 109
        lines.append(f'  <line x1="{ax1}" y1="{ay}" x2="{ax2 - 4}" y2="{ay}" stroke="#475569" stroke-width="1.8"/>')
        lines.append(f'  <polygon points="{ax2},{ay} {ax2 - 7},{ay - 4} {ax2 - 7},{ay + 4}" fill="#475569"/>')

    lines.append('  <text x="28" y="172" class="section">Proportional 95.9 MB Resident Memory Map</text>')
    bar_x, bar_y, bar_w, bar_h = 28, 182, 864, 34
    segs = [
        ("FP32", 3.14, "#0f172a"),
        ("FP16 I/O", 9.44, "#0284c7"),
        ("Q8 (15.3 MB)", 15.33, "#2563eb"),
        ("Split-Plane 6-Bit Encoder (60.8 MB)", 60.82, "#4f46e5"),
        ("Arena", 7.15, "#10b981"),
    ]
    total = sum(s[1] for s in segs)
    cx = bar_x
    for idx, (lbl, mb, col) in enumerate(segs):
        sw = (mb / total) * bar_w
        rx = 5 if idx in (0, len(segs) - 1) else 0
        lines.append(f'  <rect x="{cx:.1f}" y="{bar_y}" width="{sw:.1f}" height="{bar_h}" rx="{rx}" fill="{col}"/>')
        if sw >= 62:
            lines.append(f'  <text x="{cx + sw/2:.1f}" y="{bar_y + 21}" text-anchor="middle" class="val-white" style="font-size:10px">{lbl}</text>')
        cx += sw

    lines.append('  <text x="28" y="232" class="note">FP32 heads/norms 3.1 MB · FP16 I/O MLPs 9.4 MB · Q8 sensitive 15.3 MB · Q6 encoder 60.8 MB · Tiled arena + WASM 7.15 MB</text>')

    pillars = [
        ("Exact O @ V Diag Split", "Group softmax = 1.0 → fuse O·V", "Keep 36 KB diagonal in FP32", "(~25% of energy, −12 matmuls)"),
        ("Free FFN Neuron Sort", "ReLU FFN is perm-invariant", "Sort by max(|Wo[:,j]|) in blocks", "(−19% error · 0 B · 0 cycles)"),
        ("Zero 4-Bit · Zero Calib", "Split-plane 6-bit (low4+high2)", "Q8 on 17 sensitive projections", "FP32 heads + on-the-fly FP16"),
        ("119 KiB WASM SIMD", "Compile-time static byte offsets", "32-tok tiled scratch (6.5 MB)", "16-tok i32x4 dot + 4-q attn"),
    ]
    pw = 207
    gap = 12
    for i, (pt, p1, p2, p3) in enumerate(pillars):
        px = 28 + i * (pw + gap)
        py = 252
        lines.append(f'  <rect x="{px}" y="{py}" width="{pw}" height="96" rx="7" fill="#f8fafc" stroke="#e2e8f0"/>')
        lines.append(f'  <text x="{px + 10}" y="{py + 21}" class="label" style="font-size:10.8px">{pt}</text>')
        lines.append(f'  <text x="{px + 10}" y="{py + 41}" class="val-blue" style="font-size:9.5px">{p1}</text>')
        lines.append(f'  <text x="{px + 10}" y="{py + 60}" class="note" style="font-size:9.5px">{p2}</text>')
        lines.append(f'  <text x="{px + 10}" y="{py + 77}" class="note" style="font-size:9.5px">{p3}</text>')

    write_svg("architecture-c2edge30.svg", "\n".join(lines), w, h)


if __name__ == "__main__":
    chart_memory_envelope()
    chart_speed_and_edge()
    chart_accuracy_224_tasks()
    chart_architecture()
