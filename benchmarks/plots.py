"""Generate self-contained SVG charts directly from archived raw JSON benchmark files."""
import argparse
import html
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
DOCS = ROOT / "docs"

BG = "#0f172a"
PANEL = "#1e293b"
GRID = "#334155"
TEXT = "#e2e8f0"
MUTED = "#94a3b8"
BLUE = "#38bdf8"
GREEN = "#34d399"
AMBER = "#fbbf24"
RED = "#f87171"
PURPLE = "#a78bfa"


def svg_header(width: int, height: int, title: str) -> list[str]:
    safe_title = html.escape(title)
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{safe_title}" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif">',
        f'<title>{safe_title}</title>',
        f'<rect width="{width}" height="{height}" rx="12" fill="{BG}"/>',
        f'<text x="28" y="34" fill="{TEXT}" font-size="16" font-weight="600">{safe_title}</text>',
    ]


def line_path(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(points))


def build_goodput_svg(data: dict) -> str:
    rows = data["saturation"]["per_rate"]
    rates = [r["target_rps"] for r in rows]
    completed = [r["median_completed_rps"] for r in rows]
    goodput = [r["median_goodput_rps"] for r in rows]
    ttft_p95 = [r["median_ttft_p95_ms"] or 0.0 for r in rows]
    tpot_p95 = [r["median_tpot_p95_ms"] or 0.0 for r in rows]
    slo_ttft = data["slo"]["ttft_ms"]

    W, H = 880, 360
    out = svg_header(W, H, "Open-Loop Load Sweep (distilgpt2, M4 MPS, paged KV, 2 trials/rate)")
    out.append(
        f'<text x="28" y="54" fill="{MUTED}" font-size="11.5">'
        f'Source: benchmarks/load-m4-mps.json · SLO: TTFT ≤ {slo_ttft:.0f} ms, TPOT ≤ {data["slo"]["tpot_ms"]:.0f} ms, '
        f'attainment ≥ {data["slo"]["goodput_fraction"]*100:.0f}%, rejection ≤ {data["slo"]["max_rejection_rate"]*100:.0f}%'
        f'</text>'
    )

    # Panel 1: Throughput vs Goodput
    p1x, p1y, pw, ph = 58, 90, 360, 210
    max_rps = max(max(rates), max(completed)) * 1.1
    def sx1(v): return p1x + (v - min(rates)) / (max(rates) - min(rates)) * pw
    def sy1(v): return p1y + ph - (v / max_rps) * ph

    out.append(f'<rect x="{p1x}" y="{p1y}" width="{pw}" height="{ph}" rx="6" fill="{PANEL}"/>')
    out.append(f'<text x="{p1x + pw/2}" y="{p1y - 10}" text-anchor="middle" fill="{TEXT}" font-size="12.5" font-weight="600">Throughput vs SLO Goodput (req/s)</text>')
    for tick in (0, 5, 10, 15, 20, 25):
        if tick > max_rps:
            continue
        yy = sy1(tick)
        out.append(f'<line x1="{p1x}" y1="{yy:.1f}" x2="{p1x+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{p1x-8}" y="{yy+4:.1f}" text-anchor="end" fill="{MUTED}" font-size="10.5">{tick}</text>')
    for r in rates:
        xx = sx1(r)
        out.append(f'<text x="{xx:.1f}" y="{p1y+ph+18}" text-anchor="middle" fill="{MUTED}" font-size="10.5">{r:g}</text>')
    out.append(f'<text x="{p1x+pw/2}" y="{p1y+ph+38}" text-anchor="middle" fill="{MUTED}" font-size="11">Offered arrival rate (req/s)</text>')

    # Highlight max passing rate
    max_pass = data["saturation"].get("max_passing_rps")
    if max_pass is not None:
        kx = sx1(max_pass)
        out.append(f'<line x1="{kx:.1f}" y1="{p1y}" x2="{kx:.1f}" y2="{p1y+ph}" stroke="{AMBER}" stroke-width="1.2" stroke-dasharray="4 4"/>')
        out.append(f'<text x="{kx+4:.1f}" y="{p1y+14}" fill="{AMBER}" font-size="10">SLO max {max_pass:g} rps</text>')

    pts_comp = [(sx1(r), sy1(c)) for r, c in zip(rates, completed)]
    pts_good = [(sx1(r), sy1(g)) for r, g in zip(rates, goodput)]
    out.append(f'<path d="{line_path(pts_comp)}" fill="none" stroke="{BLUE}" stroke-width="2.5"/>')
    out.append(f'<path d="{line_path(pts_good)}" fill="none" stroke="{GREEN}" stroke-width="2.5"/>')
    for x, y in pts_comp:
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{BLUE}"/>')
    for x, y in pts_good:
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{GREEN}"/>')

    # Legend panel 1
    out.append(f'<circle cx="{p1x+14}" cy="{p1y+ph-28}" r="3.5" fill="{BLUE}"/><text x="{p1x+24}" y="{p1y+ph-24}" fill="{TEXT}" font-size="10.5">Completed req/s</text>')
    out.append(f'<circle cx="{p1x+14}" cy="{p1y+ph-12}" r="3.5" fill="{GREEN}"/><text x="{p1x+24}" y="{p1y+ph-8}" fill="{TEXT}" font-size="10.5">SLO goodput req/s</text>')

    # Panel 2: TTFT p95 & TPOT p95
    p2x, p2y = 488, 90
    max_ttft = max(max(ttft_p95), slo_ttft) * 1.15
    def sx2(v): return p2x + (v - min(rates)) / (max(rates) - min(rates)) * pw
    def sy2(v): return p2y + ph - (v / max_ttft) * ph

    out.append(f'<rect x="{p2x}" y="{p2y}" width="{pw}" height="{ph}" rx="6" fill="{PANEL}"/>')
    out.append(f'<text x="{p2x + pw/2}" y="{p2y - 10}" text-anchor="middle" fill="{TEXT}" font-size="12.5" font-weight="600">Median Tail Latency p95 (ms)</text>')
    for tick in (0, 250, 500, 750, 1000, 1250):
        if tick > max_ttft:
            continue
        yy = sy2(tick)
        out.append(f'<line x1="{p2x}" y1="{yy:.1f}" x2="{p2x+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{p2x-8}" y="{yy+4:.1f}" text-anchor="end" fill="{MUTED}" font-size="10.5">{tick}</text>')
    for r in rates:
        xx = sx2(r)
        out.append(f'<text x="{xx:.1f}" y="{p2y+ph+18}" text-anchor="middle" fill="{MUTED}" font-size="10.5">{r:g}</text>')
    out.append(f'<text x="{p2x+pw/2}" y="{p2y+ph+38}" text-anchor="middle" fill="{MUTED}" font-size="11">Offered arrival rate (req/s)</text>')

    slo_y = sy2(slo_ttft)
    out.append(f'<line x1="{p2x}" y1="{slo_y:.1f}" x2="{p2x+pw}" y2="{slo_y:.1f}" stroke="{RED}" stroke-width="1.2" stroke-dasharray="4 4"/>')
    out.append(f'<text x="{p2x+6}" y="{slo_y-5:.1f}" fill="{RED}" font-size="10">TTFT SLO {slo_ttft:.0f} ms</text>')

    pts_ttft = [(sx2(r), sy2(t)) for r, t in zip(rates, ttft_p95)]
    pts_tpot = [(sx2(r), sy2(t)) for r, t in zip(rates, tpot_p95)]
    out.append(f'<path d="{line_path(pts_ttft)}" fill="none" stroke="{RED}" stroke-width="2.5"/>')
    out.append(f'<path d="{line_path(pts_tpot)}" fill="none" stroke="{PURPLE}" stroke-width="2.5"/>')
    for x, y in pts_ttft:
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{RED}"/>')
    for x, y in pts_tpot:
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{PURPLE}"/>')

    out.append(f'<circle cx="{p2x+14}" cy="{p2y+20}" r="3.5" fill="{RED}"/><text x="{p2x+24}" y="{p2y+24}" fill="{TEXT}" font-size="10.5">TTFT p95 (ms)</text>')
    out.append(f'<circle cx="{p2x+14}" cy="{p2y+36}" r="3.5" fill="{PURPLE}"/><text x="{p2x+24}" y="{p2y+40}" fill="{TEXT}" font-size="10.5">TPOT p95 (ms)</text>')

    out.append("</svg>")
    return "\n".join(out) + "\n"


def build_reference_svg(data: dict) -> str:
    rows = data["summary"]["rows"]
    workloads = ["single_16x32", "single_192x32", "mixed_batch4"]
    modes = [("hf_generate", "HF generate()", BLUE), ("engine_dense", "Engine dense", GREEN), ("engine_paged", "Engine paged", AMBER)]
    lookup = {(r["workload"], r["mode"]): r for r in rows}

    W, H = 780, 340
    out = svg_header(W, H, "Hugging Face Reference vs Engine Continuous Batch (M4 MPS, 6 trials/mode)")
    out.append(
        f'<text x="28" y="54" fill="{MUTED}" font-size="11.5">'
        f'Source: benchmarks/reference-m4-mps.json · distilgpt2 float32 · Exact greedy match vs HF single reference'
        f'</text>'
    )
    px, py, pw, ph = 64, 90, 680, 190
    max_val = max(r["throughput_p50_tok_s"] for r in rows) * 1.15
    def sy(v): return py + ph - (v / max_val) * ph

    out.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="6" fill="{PANEL}"/>')
    for tick in range(0, 501, 100):
        if tick > max_val:
            continue
        yy = sy(tick)
        out.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{px-10}" y="{yy+4:.1f}" text-anchor="end" fill="{MUTED}" font-size="10.5">{tick}</text>')
    out.append(f'<text x="22" y="{py+ph/2}" transform="rotate(-90 22 {py+ph/2})" text-anchor="middle" fill="{MUTED}" font-size="11">Median output tok/s</text>')

    group_w = pw / len(workloads)
    bar_w = 46
    gap = 10
    for gi, wl in enumerate(workloads):
        cx = px + gi * group_w + group_w / 2
        start_x = cx - (3 * bar_w + 2 * gap) / 2
        for mi, (mode, _, color) in enumerate(modes):
            val = lookup[(wl, mode)]["throughput_p50_tok_s"]
            bx = start_x + mi * (bar_w + gap)
            by = sy(val)
            bh = py + ph - by
            out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="4" fill="{color}"/>')
            out.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-6:.1f}" text-anchor="middle" fill="{TEXT}" font-size="10">{val:.0f}</text>')
        out.append(f'<text x="{cx:.1f}" y="{py+ph+20}" text-anchor="middle" fill="{TEXT}" font-size="11.5">{wl}</text>')

    lx = px + 180
    for mode, label, color in modes:
        out.append(f'<rect x="{lx}" y="{H-26}" width="12" height="12" rx="3" fill="{color}"/>')
        out.append(f'<text x="{lx+18}" y="{H-16}" fill="{TEXT}" font-size="11">{html.escape(label)}</text>')
        lx += 130
    out.append("</svg>")
    return "\n".join(out) + "\n"


def build_routing_svg(data: dict) -> str:
    summary = data["summary"]
    stages = data["stages"]
    W, H = 780, 320
    out = svg_header(W, H, "2-Replica Routing Under Asymmetric Contention (distilgpt2 CPU subprocesses)")
    out.append(
        f'<text x="28" y="54" fill="{MUTED}" font-size="11.5">'
        f'Source: benchmarks/routing-m4-cpu.json · 3 req/s × 6 s × 2 trials · 3 direct 96:48 background requests on replica-0'
        f'</text>'
    )

    # Panel 1: TTFT p95 median + individual trial dots
    p1x, p1y, pw, ph = 64, 90, 310, 175
    policies = [("round_robin", "round_robin", AMBER), ("least_load", "least_load", GREEN)]
    max_ttft = max(s["summary"]["ttft_ms"]["p95"] for s in stages) * 1.15
    def sy1(v): return p1y + ph - (v / max_ttft) * ph

    out.append(f'<rect x="{p1x}" y="{p1y}" width="{pw}" height="{ph}" rx="6" fill="{PANEL}"/>')
    out.append(f'<text x="{p1x+pw/2}" y="{p1y-10}" text-anchor="middle" fill="{TEXT}" font-size="12" font-weight="600">TTFT p95 (ms): median bar + trials</text>')
    for tick in (0, 100, 200, 300):
        if tick > max_ttft:
            continue
        yy = sy1(tick)
        out.append(f'<line x1="{p1x}" y1="{yy:.1f}" x2="{p1x+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{p1x-8}" y="{yy+4:.1f}" text-anchor="end" fill="{MUTED}" font-size="10">{tick}</text>')

    for idx, (key, label, color) in enumerate(policies):
        cx = p1x + (idx + 0.5) * (pw / 2)
        med = summary[key]["median_ttft_p95_ms"]
        by = sy1(med)
        out.append(f'<rect x="{cx-32:.1f}" y="{by:.1f}" width="64" height="{p1y+ph-by:.1f}" rx="4" fill="{color}" opacity="0.8"/>')
        out.append(f'<text x="{cx:.1f}" y="{by-8:.1f}" text-anchor="middle" fill="{TEXT}" font-size="10.5">{med:.1f} ms</text>')
        trials = [s["summary"]["ttft_ms"]["p95"] for s in stages if s["policy"] == key]
        for ti, val in enumerate(trials):
            dx = -10 if ti == 0 else 10
            out.append(f'<circle cx="{cx+dx:.1f}" cy="{sy1(val):.1f}" r="4" fill="{TEXT}" stroke="{BG}" stroke-width="1"/>')
        out.append(f'<text x="{cx:.1f}" y="{p1y+ph+20}" text-anchor="middle" fill="{TEXT}" font-size="11">{label}</text>')

    # Panel 2: Dispatched requests per replica
    p2x, p2y = 434, 90
    max_req = max(
        v for p in ("round_robin", "least_load") for v in summary[p]["total_dispatched_by_replica"].values()
    ) * 1.25
    def sy2(v): return p2y + ph - (v / max_req) * ph
    out.append(f'<rect x="{p2x}" y="{p2y}" width="{pw}" height="{ph}" rx="6" fill="{PANEL}"/>')
    out.append(f'<text x="{p2x+pw/2}" y="{p2y-10}" text-anchor="middle" fill="{TEXT}" font-size="12" font-weight="600">Total Requests Dispatched (2 trials)</text>')
    for tick in (0, 5, 10, 15, 20, 25):
        if tick > max_req:
            continue
        yy = sy2(tick)
        out.append(f'<line x1="{p2x}" y1="{yy:.1f}" x2="{p2x+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{p2x-8}" y="{yy+4:.1f}" text-anchor="end" fill="{MUTED}" font-size="10">{tick}</text>')
    for idx, (key, label, _) in enumerate(policies):
        cx = p2x + (idx + 0.5) * (pw / 2)
        counts = summary[key]["total_dispatched_by_replica"]
        for ri, (rep, color) in enumerate((("replica-0", RED), ("replica-1", BLUE))):
            val = counts[rep]
            bx = cx - 34 + ri * 36
            by = sy2(val)
            out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="32" height="{p2y+ph-by:.1f}" rx="4" fill="{color}"/>')
            out.append(f'<text x="{bx+16:.1f}" y="{by-6:.1f}" text-anchor="middle" fill="{TEXT}" font-size="10">{val}</text>')
        out.append(f'<text x="{cx:.1f}" y="{p2y+ph+20}" text-anchor="middle" fill="{TEXT}" font-size="11">{label}</text>')

    out.append(f'<rect x="{p2x+65}" y="{H-26}" width="10" height="10" rx="2" fill="{RED}"/><text x="{p2x+80}" y="{H-17}" fill="{TEXT}" font-size="10.5">replica-0 (contended)</text>')
    out.append(f'<rect x="{p2x+205}" y="{H-26}" width="10" height="10" rx="2" fill="{BLUE}"/><text x="{p2x+220}" y="{H-17}" fill="{TEXT}" font-size="10.5">replica-1</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DOCS)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    charts = [
        ("goodput-curve.svg", BENCH / "load-m4-mps.json", build_goodput_svg),
        ("reference-comparison.svg", BENCH / "reference-m4-mps.json", build_reference_svg),
        ("routing-comparison.svg", BENCH / "routing-m4-cpu.json", build_routing_svg),
    ]
    for filename, src, builder in charts:
        data = json.loads(src.read_text())
        dest = args.out_dir / filename
        dest.write_text(builder(data))
        print(f"Wrote {dest} from {src}")


if __name__ == "__main__":
    main()
