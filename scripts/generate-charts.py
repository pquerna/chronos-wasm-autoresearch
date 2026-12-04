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
    .title {{ font: 700 17.5px {FONT}; fill: #0f172a; }}
    .sub {{ font: 400 12px {FONT}; fill: #475569; }}
    .section {{ font: 700 13px {FONT}; fill: #1e293b; }}
    .label {{ font: 600 11.5px {FONT}; fill: #1e293b; }}
    .label-muted {{ font: 400 10.5px {FONT}; fill: #64748b; }}
    .val {{ font: 700 11.5px {MONO}; fill: #0f172a; }}
    .val-white {{ font: 700 10.5px {MONO}; fill: #ffffff; }}
    .val-green {{ font: 700 11px {MONO}; fill: #047857; }}
    .val-red {{ font: 700 11px {MONO}; fill: #b91c1c; }}
    .val-blue {{ font: 700 11px {MONO}; fill: #1d4ed8; }}
    .axis {{ font: 500 10px {MONO}; fill: #64748b; }}
    .badge {{ font: 600 10.5px {FONT}; fill: #065f46; }}
    .badge-warn {{ font: 600 10.5px {FONT}; fill: #991b1b; }}
    .note {{ font: 400 10.5px {FONT}; fill: #64748b; }}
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
    w, h = 920, 400
    x0, plot_w = 244, 540
    max_mb = 160.0
    sx = lambda mb: x0 + (min(mb, max_mb) / max_mb) * plot_w

    lines = []
    lines.append('  <text x="28" y="34" class="title">Cloudflare Workers 128 MiB Memory Envelope (8,192 Context / 1,024 Horizon)</text>')
    lines.append('  <text x="28" y="54" class="sub">Measured on live Workers Paid isolates: 128 MiB (134.2 MB) hard wall · 96.0 MB soaked zero-OOM cap.</text>')

    lines.append(f'  <rect x="{x0}" y="86" width="{sx(96) - x0:.1f}" height="214" fill="#ecfdf5" opacity="0.6"/>')
    lines.append(f'  <rect x="{sx(134.2):.1f}" y="86" width="{sx(160) - sx(134.2):.1f}" height="214" fill="#fef2f2" opacity="0.85"/>')

    for mb in (0, 32, 64, 96, 128, 160):
        gx = sx(mb)
        lines.append(f'  <line x1="{gx:.1f}" y1="86" x2="{gx:.1f}" y2="300" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'  <text x="{gx:.1f}" y="318" text-anchor="middle" class="axis">{mb} MB</text>')

    x_safe = sx(96.0)
    x_wall = sx(134.2)
    lines.append(f'  <line x1="{x_safe:.1f}" y1="78" x2="{x_safe:.1f}" y2="300" stroke="#059669" stroke-width="2" stroke-dasharray="5,4"/>')
    lines.append(f'  <text x="{x_safe - 6:.1f}" y="76" text-anchor="end" class="badge">Soaked Cap: 96.0 MB</text>')

    lines.append(f'  <line x1="{x_wall:.1f}" y1="78" x2="{x_wall:.1f}" y2="300" stroke="#dc2626" stroke-width="2" stroke-dasharray="5,4"/>')
    lines.append(f'  <text x="{x_wall + 6:.1f}" y="76" text-anchor="start" class="badge-warn">128 MiB Wall (134.2 MB)</text>')

    # Row 1: RFC 0002 A38
    y1 = 104
    lines.append(f'  <text x="230" y="{y1 + 14}" text-anchor="end" class="label">RFC 0002 A38 (Huffman FP32)</text>')
    lines.append(f'  <text x="230" y="{y1 + 29}" text-anchor="end" class="label-muted">FP32 sideplane fallback</text>')
    lines.append(f'  <rect x="{x0}" y="{y1}" width="{plot_w}" height="34" rx="5" fill="#fca5a5"/>')
    bx = x0 + plot_w - 64
    lines.append(f'  <polygon points="{bx},{y1-2} {bx+9},{y1-2} {bx+1},{y1+36} {bx-8},{y1+36}" fill="#ffffff"/>')
    lines.append(f'  <polygon points="{bx+14},{y1-2} {bx+23},{y1-2} {bx+15},{y1+36} {bx+6},{y1+36}" fill="#ffffff"/>')
    lines.append(f'  <text x="{x0 + 12}" y="{y1 + 21}" class="val-red">459 MB weights (~550+ MB RSS) — OOM (3.4× over wall)</text>')

    # Row 2: RFC 0002 A34
    y2 = 166
    lines.append(f'  <text x="230" y="{y2 + 14}" text-anchor="end" class="label">RFC 0002 A34 (INT8 + FP32 I/O)</text>')
    lines.append(f'  <text x="230" y="{y2 + 29}" text-anchor="end" class="label-muted">Unfused V/O + untiled scratch</text>')
    w_a34_wt = sx(121.7) - x0
    w_a34_sc = sx(150.5) - sx(121.7)
    lines.append(f'  <rect x="{x0}" y="{y2}" width="{w_a34_wt:.1f}" height="34" rx="5" fill="#94a3b8"/>')
    lines.append(f'  <rect x="{sx(121.7):.1f}" y="{y2}" width="{w_a34_sc:.1f}" height="34" rx="4" fill="#f59e0b"/>')
    lines.append(f'  <text x="{x0 + 12}" y="{y2 + 21}" class="val-white">121.7 MB weights</text>')
    lines.append(f'  <text x="{sx(121.7) + 8:.1f}" y="{y2 + 21}" class="val-white">+28.8 MB</text>')
    lines.append(f'  <text x="{sx(150.5) + 10:.1f}" y="{y2 + 21}" class="val-red">150.5 MB OOM</text>')

    # Row 3: C2EDGE30
    y3 = 232
    lines.append(f'  <text x="230" y="{y3 + 14}" text-anchor="end" class="label" style="fill:#1d4ed8">C2EDGE30 (This Release)</text>')
    lines.append(f'  <text x="230" y="{y3 + 29}" text-anchor="end" class="label-muted">120M resident · 120/120 live OK</text>')
    w_wt = sx(88.73) - x0
    w_ar = sx(95.23) - sx(88.73)
    w_ov = sx(95.88) - sx(95.23)
    lines.append(f'  <rect x="{x0}" y="{y3}" width="{w_wt:.1f}" height="38" rx="5" fill="#2563eb"/>')
    lines.append(f'  <rect x="{sx(88.73):.1f}" y="{y3}" width="{w_ar:.1f}" height="38" fill="#0ea5e9"/>')
    lines.append(f'  <rect x="{sx(95.23):.1f}" y="{y3}" width="{w_ov:.1f}" height="38" rx="2" fill="#0f172a"/>')
    lines.append(f'  <text x="{x0 + 12}" y="{y3 + 23}" class="val-white">88.73 MB weights (Q6/Q8 + FP16 + FP32)</text>')
    lines.append(f'  <text x="{sx(95.88) + 12:.1f}" y="{y3 + 15}" class="val-green">95.88 MB constant</text>')
    lines.append(f'  <text x="{sx(95.88) + 12:.1f}" y="{y3 + 31}" class="note">6.5 MB arena + 0.65 MB WASM · 38.3 MB under wall</text>')

    # Clean 2-column x 2-row legend at bottom (zero crowding)
    legend = [
        (28, 352, "#2563eb", "C2EDGE30 weights (88.73 MB)"),
        (270, 352, "#0ea5e9", "Tiled 8,192-ctx scratch arena (6.50 MB)"),
        (540, 352, "#0f172a", "WASM + stack (0.65 MB)"),
        (28, 376, "#f59e0b", "Legacy RFC 0002 untiled scratch (28.8 MB)"),
        (340, 376, "#94a3b8", "Legacy RFC 0002 INT8 weights (121.7 MB)"),
    ]
    for lx, ly, col, txt in legend:
        lines.append(f'  <rect x="{lx}" y="{ly - 9}" width="11" height="11" rx="2.5" fill="{col}"/>')
        lines.append(f'  <text x="{lx + 17}" y="{ly}" class="note">{txt}</text>')

    write_svg("memory-envelope.svg", "\n".join(lines), w, h)


def chart_accuracy_224_tasks():
    w, h = 920, 424
    lines = []
    lines.append('  <text x="28" y="34" class="title">Forecast Accuracy Across All 224 Public Tasks vs 120M PyTorch FP32</text>')
    lines.append('  <text x="28" y="54" class="sub">Equal-task-weighted geometric mean delta (lower / negative is better). Raw native 9-decile outputs; zero post-processing.</text>')

    # Left Panel: 120M C2EDGE30 vs 28M chronos-2-small
    lx, ly, lw, lh = 28, 76, 406, 296
    lines.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    lines.append(f'  <text x="{lx + 16}" y="{ly + 24}" class="section">120M C2EDGE30 vs 28M chronos-2-small</text>')
    lines.append(f'  <text x="{lx + 16}" y="{ly + 40}" class="note">Degradation vs 120M FP32 (lower is better)</text>')

    bx0 = lx + 122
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
        lines.append(f'  <text x="{bx0 + wc + 6:.1f}" y="{gy + 27}" class="val-blue" style="font-size:10px">{sign}{abs(v_c2):.3f}%</text>')

    lines.append(f'  <rect x="{lx + 16}" y="{ly + 272}" width="10" height="10" rx="2" fill="#f97316"/>')
    lines.append(f'  <text x="{lx + 30}" y="{ly + 281}" class="note">28M chronos-2-small (FP32)</text>')
    lines.append(f'  <rect x="{lx + 218}" y="{ly + 272}" width="10" height="10" rx="2" fill="#2563eb"/>')
    lines.append(f'  <text x="{lx + 232}" y="{ly + 281}" class="note">120M C2EDGE30 (WASM)</text>')

    # Right Panel: Zoomed C2EDGE30 across all 3 suites
    rx, ry, rw, rh = 450, 76, 442, 296
    lines.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    lines.append(f'  <text x="{rx + 16}" y="{ry + 24}" class="section">C2EDGE30 Zoomed: All 224 Tasks (±1.5% Bar)</text>')
    lines.append(f'  <text x="{rx + 16}" y="{ry + 40}" class="note">3,800 forecasts @ 512 ctx · 1,532 forecasts @ 8,192 ctx</text>')

    z_left = rx + 126
    z_right = rx + 420
    z_w = z_right - z_left
    z_min, z_max = -0.5, 1.65
    sz = lambda val: z_left + ((val - z_min) / (z_max - z_min)) * z_w

    for p in (-0.5, 0.0, 0.5, 1.0, 1.5):
        gx = sz(p)
        stroke = "#94a3b8" if p == 0.0 else ("#dc2626" if p == 1.5 else "#e2e8f0")
        dash = ' stroke-dasharray="4,3"' if p == 1.5 else ""
        sw = "1.5" if p in (0.0, 1.5) else "1"
        lines.append(f'  <line x1="{gx:.1f}" y1="{ry + 54}" x2="{gx:.1f}" y2="{ry + 240}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        lbl = "0%" if p == 0.0 else (f"+{p:.1f}%" if p > 0 else f"{p:.1f}%")
        lines.append(f'  <text x="{gx:.1f}" y="{ry + 256}" text-anchor="middle" class="axis">{lbl}</text>')
    lines.append(f'  <text x="{sz(1.5) - 5:.1f}" y="{ry + 66}" text-anchor="end" class="badge-warn" style="font-size:9.5px">RFC 0005 Gate (+1.5%)</text>')

    z_rows = [
        ("Chronos-II (27)", 0.055, 0.089, 0.099, "512 ctx"),
        ("fev-bench (100)", 0.005, -0.081, -0.046, "512 ctx"),
        ("GIFT-Eval (97)", -0.070, -0.102, -0.118, "512 ctx"),
        ("Chronos-II (27)", 0.262, 0.299, 0.194, "8192 ctx"),
        ("fev-bench (99)", 0.208, 0.160, -0.163, "8192 ctx"),
        ("GIFT-Eval (97)", -0.002, 0.008, -0.098, "8192 ctx"),
    ]
    colors = ("#2563eb", "#0891b2", "#059669")
    z0 = sz(0.0)
    for idx, (sname, sql, wql, mase, ctx_lbl) in enumerate(z_rows):
        gy = ry + 64 + idx * 29 + (8 if idx >= 3 else 0)
        if idx == 3:
            lines.append(f'  <line x1="{rx + 12}" y1="{gy - 6}" x2="{rx + rw - 12}" y2="{gy - 6}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'  <text x="{z_left - 8}" y="{gy + 11}" text-anchor="end" class="label" style="font-size:11px">{sname}</text>')
        lines.append(f'  <text x="{z_left - 8}" y="{gy + 22}" text-anchor="end" class="note" style="font-size:9.5px">{ctx_lbl}</text>')
        for m_i, val in enumerate((sql, wql, mase)):
            by = gy + m_i * 7
            x_val = sz(val)
            bx = min(z0, x_val)
            bw = max(2.5, abs(x_val - z0))
            lines.append(f'  <rect x="{bx:.1f}" y="{by}" width="{bw:.1f}" height="5.5" rx="2" fill="{colors[m_i]}"/>')
        max_x = max(sz(sql), sz(wql), sz(mase), z0)
        lines.append(f'  <text x="{max_x + 7:.1f}" y="{gy + 14}" class="axis" style="font-size:9.5px">{sql:+.2f} / {wql:+.2f} / {mase:+.2f}%</text>')

    rx_l = rx + 16
    for col, nm in zip(colors, ("SQL", "WQL", "MASE")):
        lines.append(f'  <rect x="{rx_l}" y="{ry + 272}" width="10" height="10" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{rx_l + 14}" y="{ry + 281}" class="note">{nm}</text>')
        rx_l += 58
    lines.append(f'  <text x="{rx + rw - 14}" y="{ry + 281}" text-anchor="end" class="badge" style="font-size:10px">0 / 224 tasks &gt; +5% (512 ctx)</text>')

    lines.append('  <text x="28" y="402" class="note">Every C2EDGE30 suite sits within ±0.30% of PyTorch FP32 (5× tighter than the +1.5% gate), with fewer quantile crossings than FP32.</text>')
    write_svg("accuracy-224-tasks.svg", "\n".join(lines), w, h)


def chart_speed_and_edge():
    w, h = 920, 396
    lines = []
    lines.append('  <text x="28" y="34" class="title">Inference Performance: Single-Core CPU &amp; Live Cloudflare Edge</text>')
    lines.append('  <text x="28" y="54" class="sub">Left: workerd WASM SIMD vs PyTorch OpenBLAS FP32 (3,800 forecasts). Right: live Workers edge (120/120 HTTP 200).</text>')

    # Left panel
    lx, ly, lw, lh = 28, 76, 424, 264
    lines.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    lines.append(f'  <text x="{lx + 16}" y="{ly + 24}" class="section">Single-Core CPU Time vs PyTorch FP32</text>')
    lines.append(f'  <text x="{lx + 16}" y="{ly + 40}" class="note">WASM / PyTorch ratio (&lt; 1.00× = WASM faster)</text>')

    bx0 = lx + 136
    bw = 266
    max_r = 1.70
    sr = lambda r: bx0 + (r / max_r) * bw

    for tick in (0.0, 0.5, 1.0, 1.5):
        gx = sr(tick)
        is_one = tick == 1.0
        lines.append(f'  <line x1="{gx:.1f}" y1="{ly + 54}" x2="{gx:.1f}" y2="{ly + 226}" stroke="{"#475569" if is_one else "#e2e8f0"}" stroke-width="{"1.5" if is_one else "1"}" {"stroke-dasharray=\"4,3\"" if is_one else ""}/>')
        lines.append(f'  <text x="{gx:.1f}" y="{ly + 243}" text-anchor="middle" class="axis">{tick:.1f}×</text>')
    lines.append(f'  <text x="{sr(1.0) + 5:.1f}" y="{ly + 65}" text-anchor="start" class="note" style="font-size:9.5px">PyTorch = 1.0×</text>')

    cpu_rows = [
        ("Chronos-II (401)", 0.703, "19.6s / 27.9s", True),
        ("fev-bench (1,981)", 0.844, "162s / 192s", True),
        ("GIFT-Eval (1,418)", 0.986, "181s / 184s", True),
        ("All 3,800 (512)", 0.899, "363s / 404s", True),
        ("Paired 8192/1024", 1.211, "1.67s / 1.38s", False),
    ]
    for idx, (label, ratio, detail, faster) in enumerate(cpu_rows):
        gy = ly + 74 + idx * 30
        col = "#059669" if faster else "#3b82f6"
        lines.append(f'  <text x="{bx0 - 10}" y="{gy + 14}" text-anchor="end" class="label" style="font-size:11px">{label}</text>')
        bar_w = (ratio / max_r) * bw
        lines.append(f'  <rect x="{bx0}" y="{gy + 1}" width="{bar_w:.1f}" height="18" rx="4" fill="{col}"/>')
        lines.append(f'  <text x="{bx0 + 7}" y="{gy + 14}" class="val-white" style="font-size:10px">{ratio:.3f}×</text>')
        lines.append(f'  <text x="{bx0 + bar_w + 6:.1f}" y="{gy + 14}" class="note" style="font-size:9.5px">{detail}</text>')

    # Right panel
    rx, ry, rw, rh = 468, 76, 424, 264
    lines.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    lines.append(f'  <text x="{rx + 16}" y="{ry + 24}" class="section">Live Cloudflare Workers Edge Latency</text>')
    lines.append(f'  <text x="{rx + 16}" y="{ry + 40}" class="note">End-to-end HTTPS p50 / p95 over internet (0 errors)</text>')

    ex0 = rx + 142
    ew = 260
    max_ms = 5600.0
    se = lambda ms: ex0 + (ms / max_ms) * ew

    for ms in (0, 1000, 2500, 5000):
        gx = se(ms)
        lines.append(f'  <line x1="{gx:.1f}" y1="{ry + 54}" x2="{gx:.1f}" y2="{ry + 226}" stroke="#e2e8f0" stroke-width="1"/>')
        lbl = "0" if ms == 0 else f"{ms/1000:.1f}s"
        lines.append(f'  <text x="{gx:.1f}" y="{ry + 243}" text-anchor="middle" class="axis">{lbl}</text>')

    edge_rows = [
        ("short (512 / 64)", 261, 330, "50 / 50 OK"),
        ("extended (512 / 1024)", 617, 674, "30 / 30 OK"),
        ("R2 cold load", 1029, None, "88.7 MB · 1 R2 read"),
        ("long (8192 / 1024)", 4813, 5218, "25 / 25 OK"),
    ]
    for idx, (label, p50, p95, sub) in enumerate(edge_rows):
        gy = ry + 66 + idx * 38
        lines.append(f'  <text x="{ex0 - 10}" y="{gy + 12}" text-anchor="end" class="label" style="font-size:11px">{label}</text>')
        lines.append(f'  <text x="{ex0 - 10}" y="{gy + 25}" text-anchor="end" class="note" style="font-size:9.5px">{sub}</text>')
        if p95 is not None:
            w95 = (p95 / max_ms) * ew
            w50 = (p50 / max_ms) * ew
            lines.append(f'  <rect x="{ex0}" y="{gy + 2}" width="{w95:.1f}" height="20" rx="4" fill="#bfdbfe"/>')
            lines.append(f'  <rect x="{ex0}" y="{gy + 2}" width="{w50:.1f}" height="20" rx="4" fill="#2563eb"/>')
            if p50 >= 2000:
                lines.append(f'  <text x="{ex0 + 8}" y="{gy + 16}" class="val-white" style="font-size:10px">p50 {p50:,} ms · p95 {p95:,} ms</text>')
            else:
                lines.append(f'  <text x="{ex0 + w95 + 6:.1f}" y="{gy + 16}" class="val-blue" style="font-size:10.5px">{p50} / {p95} ms</text>')
        else:
            wc = (p50 / max_ms) * ew
            lines.append(f'  <rect x="{ex0}" y="{gy + 2}" width="{wc:.1f}" height="20" rx="4" fill="#0f766e"/>')
            lines.append(f'  <text x="{ex0 + wc + 6:.1f}" y="{gy + 16}" class="val-green" style="font-size:10.5px">{p50:,} ms cold</text>')

    lines.append('  <rect x="28" y="356" width="864" height="24" rx="6" fill="#ecfdf5" stroke="#a7f3d0"/>')
    lines.append('  <text x="460" y="372" text-anchor="middle" class="badge">Live Edge: 1 ms startup · 1.03 s R2 cold load · 0 warm R2 reads · 0.0 bit-exact diff vs local · 120/120 HTTP 200</text>')

    write_svg("speed-and-edge-latency.svg", "\n".join(lines), w, h)


def chart_architecture():
    w, h = 920, 354
    lines = []
    lines.append('  <text x="28" y="34" class="title">C2EDGE30: Zero-Generality Resident Mixed-Precision Architecture</text>')
    lines.append('  <text x="28" y="54" class="sub">Specialized exclusively for amazon/chronos-2 (120M, 12L, D=768, FF=3072, 9 deciles). Zero calibration; zero warm R2 reads.</text>')

    boxes = [
        (28, 76, 178, 66, "#f8fafc", "#cbd5e1", "Cloudflare R2", "1 object · 88.73 MB", "1 read cold · 0 warm"),
        (238, 76, 196, 66, "#eff6ff", "#93c5fd", "128 KiB BYOB Stream", "Incremental SHA-256", "0 full-model JS copies"),
        (466, 76, 224, 66, "#ecfdf5", "#6ee7b7", "WebAssembly.Memory", "95.88 MB constant", "Compile-time static offsets"),
        (722, 76, 170, 66, "#f8fafc", "#cbd5e1", "POST /forecast", "1–8192 ctx · 1–1024 h", "9 native deciles"),
    ]
    for x, y, bw, bh, bg, st, t1, t2, t3 in boxes:
        lines.append(f'  <rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="8" fill="{bg}" stroke="{st}" stroke-width="1.5"/>')
        lines.append(f'  <text x="{x + bw/2:.1f}" y="{y + 22}" text-anchor="middle" class="label">{t1}</text>')
        lines.append(f'  <text x="{x + bw/2:.1f}" y="{y + 39}" text-anchor="middle" class="val" style="font-size:10.5px">{t2}</text>')
        lines.append(f'  <text x="{x + bw/2:.1f}" y="{y + 55}" text-anchor="middle" class="note" style="font-size:9.5px">{t3}</text>')

    for ax1, ax2 in ((206, 236), (434, 464), (690, 720)):
        ay = 109
        lines.append(f'  <line x1="{ax1}" y1="{ay}" x2="{ax2 - 4}" y2="{ay}" stroke="#475569" stroke-width="1.8"/>')
        lines.append(f'  <polygon points="{ax2},{ay} {ax2 - 7},{ay - 4} {ax2 - 7},{ay + 4}" fill="#475569"/>')

    lines.append('  <text x="28" y="172" class="section">Proportional 95.88 MB Resident Memory Map (Static Compile-Time Offsets)</text>')
    bar_x, bar_y, bar_w, bar_h = 28, 182, 864, 34
    segs = [
        ("FP32", 3.14, "#0f172a"),
        ("FP16 I/O", 9.44, "#0284c7"),
        ("Q8_G64 (15.3 MB)", 15.33, "#2563eb"),
        ("Split-Plane Q6_G64 Encoder (60.8 MB)", 60.82, "#4f46e5"),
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

    pillars = [
        ("FP32 + On-the-Fly FP16", "2.95 MB FP32 boundary heads", "9.44 MB FP16 MLPs decoded", "branchlessly in SIMD (0 copy)"),
        ("Q8_G64 + Split-Plane Q6", "Q8 on 12×v, L0/1/11 wi, L11", "67 mats in split-plane low4+high2", "Q6 (3-iter LS, zero 4-bit)"),
        ("Exact Weight Transforms", "Diag-split fused full-rank O@V", "wo-col-max sorted FFN neurons", "(-19% wo error, 0 B, 0 cycles)"),
        ("WASM SIMD Micro-Kernels", "16-token hsum4_i32x4 · TILE=32", "L2-tiled 4-query head-major attn", "zero-spill 2×8 probs@V"),
    ]
    pw = 207
    gap = 12
    for i, (pt, p1, p2, p3) in enumerate(pillars):
        px = 28 + i * (pw + gap)
        py = 232
        lines.append(f'  <rect x="{px}" y="{py}" width="{pw}" height="94" rx="7" fill="#f8fafc" stroke="#e2e8f0"/>')
        lines.append(f'  <text x="{px + 10}" y="{py + 21}" class="label" style="font-size:11px">{pt}</text>')
        lines.append(f'  <text x="{px + 10}" y="{py + 40}" class="val-blue" style="font-size:9.8px">{p1}</text>')
        lines.append(f'  <text x="{px + 10}" y="{py + 59}" class="note" style="font-size:9.8px">{p2}</text>')
        lines.append(f'  <text x="{px + 10}" y="{py + 75}" class="note" style="font-size:9.8px">{p3}</text>')

    write_svg("architecture-c2edge30.svg", "\n".join(lines), w, h)


if __name__ == "__main__":
    chart_memory_envelope()
    chart_accuracy_224_tasks()
    chart_speed_and_edge()
    chart_architecture()
