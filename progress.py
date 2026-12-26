"""Plot final measurements by model revision, directly from results.tsv."""
from math import floor, log10
import os
from pathlib import Path
import tempfile
from xml.sax.saxutils import escape

from series import ROOT, PRIMARY, METRICS, snapshot

INK, MUTED, GRID, AXIS = "#14283b", "#536679", "#dfe6ec", "#a5b4c0"
GREEN, BLUE, OTHER = "#007960", "#315bbc", "#ae5b12"
PANELS = [
    (PRIMARY, "Validation loss", "bits / byte", "↓"),
    (METRICS[0], "CORE", "centered accuracy", "↑"),
] + [(key, key.removesuffix(" bits per byte"), "bits / byte", "↓") for key in METRICS[1:]]


def scale(values, intervals):
    """Even, readable ticks, including for a single result or a flat series."""
    lo, hi = min(values), max(values)
    mid = (lo + hi) / 2
    span = hi - lo
    target = (span or max(abs(mid) * .08, .02)) / intervals
    unit = 10 ** max(-6, floor(log10(target)))
    digits = max(0, -floor(log10(unit)))
    # Center on a round tick and leave a margin around both extremes.
    center = round(mid / unit) * unit
    minimum = max(target, (max(hi - center, center - lo) + .07 * span) * 2 / intervals)
    step = next(i * unit for i in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15) if i * unit >= minimum)
    ticks = [center + (i - intervals // 2) * step for i in range(intervals + 1)]
    return [round(t, digits) for t in ticks], digits


def experiments(n, limit):
    if n <= limit:
        return range(1, n + 1)
    target = n / (limit - 1)
    unit = 10 ** floor(log10(target))
    step = next(i * unit for i in (2, 3, 4, 5, 8, 10) if i * unit >= target)
    return [1, *range(step, n - step // 2, step), n]


def chart(state):
    ref = state.get("reference")
    rows = [r for r in state["rows"] if r["bench"]]
    n = state["attempts"]
    best = next((r for r in rows if r["run"] == state["champion"]), None)
    baseline = rows[0] if rows else None
    height = 540 if rows else 108
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{height}" viewBox="0 0 1080 {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Chrysalis model history</title>',
        '<desc id="desc">The baseline and each published champion in chronological order. Straight lines connect measured validation losses. Geometry shows layers × width, query heads, active/total routed experts and stored parameters. The five diagnostics have independent scales. A dotted line marks the separate time-matched nanochat reference when available.</desc>',
        f'<rect width="1080" height="{height}" rx="12" fill="white"/>',
        '<g font-family="DejaVu Sans,Arial,sans-serif" style="font-variant-numeric:tabular-nums">',
    ]
    add = svg.append

    def text(x, y, label, size=15, color=MUTED, weight=400, anchor="start"):
        add(f'<text x="{x:g}" y="{y:g}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def dotted(x0, x1, y, metric=""):
        add(f'<line x1="{x0:g}" x2="{x1:g}" y1="{y:.3f}" y2="{y:.3f}" stroke="{OTHER}" '
            f'stroke-width="2.4" stroke-linecap="round" stroke-dasharray="0 6"{metric}/>')

    def stats(row):
        return f'{row["train_s"]:.2f} s · {row["steps"]:,} steps · {row["tokens"]/1e6:.1f}M tokens'

    def line(x1, y1, x2, y2, color=GRID, width=1):
        add(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{color}" stroke-width="{width}"/>')

    if not rows:
        text(540, 63, "No completed experiments yet", 22, MUTED, 400, "middle")
    else:
        line(24, 241, 1056, 241)
        line(24, 385, 1056, 385)
    for index, (key, label, unit, arrow) in enumerate(PANELS):
        primary = key == PRIMARY
        if primary:
            left, top, width, limit = 24, 0, 1032, 11
        elif index <= 2:
            left, top, width, limit = 24 + (index - 1) * 534, 241, 498, 7
        else:
            left, top, width, limit = 24 + (index - 3) * 356, 385, 320, 5
        a, b = (102, 198) if primary else (53, 107)
        comparison = ref["bench"].get(key) if ref else None
        direction = "lower" if arrow == "↓" else "higher"
        add(f'<g id="metric-{index}" transform="translate({left} {top})"><title>{escape(key)} · {direction} is better</title>')
        if not rows:
            add('</g>')
            continue
        pts = [(r, r["bench"][key]) for r in rows if key in r["bench"]]
        if primary:
            text(0, 30, label, 24, INK, 700)
            text(219, 30, f"{arrow}  {unit}", 17)
            if best == rows[-1] and baseline["gpu"]:
                gpu = baseline["gpu"].removeprefix("NVIDIA GeForce ")
                text(523, 29, f'1 × {gpu}   ·   {int(baseline["train_s"])/60:g} min timed', 16, INK, 600, "middle")
            if best != rows[-1]:
                text(663, 30, f'Latest #{rows[-1]["experiment"]} · {pts[-1][1]:.6f}', 17, OTHER, 400, "end")
            if best:
                if best != baseline and best == rows[-1] and baseline.get("geometry"):
                    text(width-144, 30, f'{pts[0][1]:.6f}  →', 21, MUTED, 400, "end")
                else:
                    text(width-143, 30, f'Champion #{best["experiment"]}', 17, GREEN, 400, "end")
                text(width, 31, f'{best["bench"][key]:.6f}', 23, GREEN, 700, "end")
            else:
                text(width, 30, "No champion", 18, MUTED, 400, "end")
            if baseline.get("geometry"):
                text(0, 58, f'Baseline #{baseline["experiment"]}   ·   {baseline["geometry"]}', 15, INK)
            if best and best != baseline and best.get("geometry"):
                text(width, 58, f'Champion #{best["experiment"]}   ·   {best["geometry"]}', 15, GREEN, 600, "end")
            if baseline["train_s"]:
                text(0, 80, stats(baseline), 14)
            if best and best != baseline and best["train_s"]:
                text(width, 80, stats(best), 14, anchor="end")
            if comparison is not None:
                dotted(436, 460, 53)
                text(468, 58, ref["label"], 15, OTHER, 700)
                text(516, 80, f'{stats(ref)} · {comparison:.6f} BPB', 14, OTHER, 400, "middle")
            elif ref:
                text(516, 80, "Reference budget or GPU differs", 14, OTHER, anchor="middle")
            text(0, b+25, "Revision", 15)
        else:
            text(0, 30, label, 18, INK, 700)
            if comparison is not None:
                text(118, 30, f"{arrow} {'BPB' if arrow == '↓' else unit}", 13)
                dotted(width-152, width-134, 25)
                text(width-78, 30, f"{comparison:.4f}", 13, OTHER, 600, "end")
            else:
                text(124, 30, f"{arrow} {unit}", 14)
            if pts:
                last, value = pts[-1]
                text(width, 30, f'{value:.4f}', 17 if comparison is not None else 19, BLUE, 700, 'end')
                if last != rows[-1]:
                    text(width, 47, f'As of #{last["experiment"]}', 13, MUTED, 400, 'end')
        if not pts:
            text(width/2, 92, "No measurement", 15, MUTED, 400, 'middle')
            add("</g>")
            continue

        values = [v for _, v in pts]
        if comparison is not None:
            values.append(comparison)
        ticks, digits = scale(values, 4 if primary else 2)
        labels = [f"{v:.{digits}f}" if v else "0" for v in ticks]
        x0 = max(116 if primary else 55, max(map(len, labels)) * 10 + 10)
        x1 = width - max(13, 5 * len(str(n)) + 4)

        def x(i):
            return x0 + (x1-x0) * ((i-1)/(n-1) if n > 1 else .5)

        def y(v):
            return b - (b-a) * (v-ticks[0]) / (ticks[-1]-ticks[0])

        for v, tick in zip(ticks, labels):
            line(x0, y(v), x1, y(v))
            text(x0-12, y(v)+5, tick, 15 if primary else 14, anchor="end")
        for i in experiments(n, limit):
            line(x(i), a, x(i), b)
            line(x(i), b, x(i), b+4, AXIS)
            text(x(i), b+(25 if primary else 22), i, 15 if primary else 14, anchor="middle")
        line(x0, a, x0, b, AXIS)
        line(x0, b, x1, b, AXIS)

        if comparison is not None:
            dotted(x0, x1, y(comparison), f' data-reference="{escape(ref["label"])}" data-value="{comparison}"')
        if primary:
            record = [f'{x(r["experiment"]):.3f} {y(v):.3f}' for r, v in pts if r["status"] == "keep"]
            if len(record) > 1:
                add(f'<path id="record" d="M{"L".join(record)}" fill="none" stroke="{GREEN}" stroke-width="3" stroke-linejoin="round"/>')
            if len(pts) == n == 1 and best:
                marker = y(pts[0][1])
                add(f'<rect x="{x(1)+12:g}" y="{marker-11:g}" width="89" height="22" fill="white"/>')
                text(x(1)+16, marker+5, "Baseline", 16, GREEN, 700)
        else:
            for (r, v), (s, w) in zip(pts, pts[1:]):
                i, j = r["experiment"], s["experiment"]
                if j == i+1:
                    add(f'<path d="M{x(i):.3f} {y(v):.3f}L{x(j):.3f} {y(w):.3f}" stroke="{BLUE}" stroke-width="2"/>')
        radius = min(7 if primary else 5, max(2.1 if primary else 1, (x1-x0)*.34/n))
        for r, v in pts:
            i = r["experiment"]
            fill = (GREEN if primary else BLUE) if r["status"] == "keep" else OTHER
            title = escape(f'#{i} · {r["run"]} · {key} · {v} · {r["status"]}')
            if r["train_s"]:
                title += " · " + escape(stats(r))
            if primary and r in (baseline, best):
                role = "baseline" if r == baseline else "champion"
                title += " · " + escape(r.get("geometry", ""))
                add(f'<ellipse data-role="{role}" cx="{x(i):.3f}" cy="{y(v):.3f}" rx="{radius+2.4:.2f}" ry="{radius+2.4:.2f}" fill="none" stroke="{INK if r == baseline else GREEN}" stroke-width="1.6"/>')
            add(f'<circle data-experiment="{i}" data-value="{v}" cx="{x(i):.3f}" cy="{y(v):.3f}" r="{radius:.2f}" fill="{fill}" stroke="white" stroke-width="{min(1.6, radius/3):.2f}"><title>{title}</title></circle>')
        add("</g>")
    add("</g></svg>")
    return "\n".join(svg)+"\n"


def render(root=ROOT):
    content = chart(snapshot(root))
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as f:
        f.write(content)
        tmp = Path(f.name)
    tmp.chmod(0o644)
    os.replace(tmp, root/"progress.svg")


if __name__ == "__main__":
    render()
