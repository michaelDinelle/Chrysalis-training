"""Plot final measurements by experiment, directly from results.tsv."""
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
    (METRICS[1], "CORE loss", "nats / token", "↓"),
    (METRICS[2], "MMLU", "bits / byte", "↓"),
    (METRICS[3], "GSM8K", "bits / byte", "↓"),
    (METRICS[4], "MATH", "bits / byte", "↓"),
    (METRICS[5], "HumanEval", "bits / byte", "↓"),
]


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
    rows = [r for r in state["rows"] if r["bench"]]
    n = state["attempts"]
    best = next((r for r in rows if r["run"] == state["champion"]), None)
    height = 540 if rows else 108
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{height}" viewBox="0 0 1080 {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Chrysalis experiment history</title>',
        '<desc id="desc">Final scores by experiment, in chronological order. Green marks accepted runs, amber marks other scores. The green staircase tracks the best accepted validation loss. The six diagnostics have independent scales.</desc>',
        f'<rect width="1080" height="{height}" rx="12" fill="white"/>',
        '<g font-family="DejaVu Sans,Arial,sans-serif" style="font-variant-numeric:tabular-nums">',
    ]
    add = svg.append

    def text(x, y, label, size=15, color=MUTED, weight=400, anchor="start"):
        add(f'<text x="{x:g}" y="{y:g}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def line(x1, y1, x2, y2, color=GRID, width=1):
        add(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{color}" stroke-width="{width}"/>')

    if not rows:
        text(540, 63, "No completed experiments yet", 22, MUTED, 400, "middle")
    else:
        line(24, 241, 1056, 241)
        line(24, 385, 1056, 385)
    for index, (key, label, unit, arrow) in enumerate(PANELS):
        primary = key == PRIMARY
        col, row = (index - 1) % 3, (index - 1) // 3
        left, top = (24, 0) if primary else (24 + col * 356, 241 + row * 144)
        width = 1032 if primary else 320
        a, b = (63, 194) if primary else (53, 107)
        direction = "lower" if arrow == "↓" else "higher"
        add(f'<g id="metric-{index}" transform="translate({left} {top})"><title>{escape(key)} · {direction} is better</title>')
        if not rows:
            add('</g>')
            continue
        pts = [(r, r["bench"][key]) for r in rows if key in r["bench"]]
        if primary:
            text(0, 36, label, 24, INK, 700)
            text(220, 36, f"{arrow}  {unit}", 17)
            if best != rows[-1]:
                text(692, 36, f'Latest #{rows[-1]["experiment"]} · {pts[-1][1]:.6f}', 17, OTHER, 400, "end")
            if best:
                text(width-143, 36, f'Champion #{best["experiment"]}', 17, GREEN, 400, "end")
                text(width, 37, f'{best["bench"][key]:.6f}', 23, GREEN, 700, "end")
            else:
                text(width, 36, "No champion", 18, MUTED, 400, "end")
            text(0, b+25, "Experiment", 15)
        else:
            text(0, 30, label, 18, INK, 700)
            text(67 if index == 1 else 124, 30, f"{arrow} {unit}", 14)
            if pts:
                last, value = pts[-1]
                text(width, 30, f'{value:.4f}', 19, BLUE, 700, 'end')
                if last != rows[-1]:
                    text(width, 47, f'As of #{last["experiment"]}', 13, MUTED, 400, 'end')
        if not pts:
            text(width/2, 92, "No measurement", 15, MUTED, 400, 'middle')
            add("</g>")
            continue

        ticks, digits = scale([v for _, v in pts], 4 if primary else 2)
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
        for i in experiments(n, 11 if primary else 5):
            line(x(i), a, x(i), b)
            line(x(i), b, x(i), b+4, AXIS)
            text(x(i), b+(25 if primary else 22), i, 15 if primary else 14, anchor="middle")
        line(x0, a, x0, b, AXIS)
        line(x0, b, x1, b, AXIS)

        if primary:
            record = []
            for r, v in pts:
                if r["status"] == "keep":
                    xx = x(r["experiment"])
                    record.append(f'H{xx:.3f}V{y(v):.3f}' if record else f'M{xx:.3f} {y(v):.3f}')
            end = pts[-1][0]["experiment"]
            if record and best and (len(record) > 1 or best["experiment"] < end):
                add(f'<path id="record" d="{"".join(record)}H{x(end):.3f}" fill="none" stroke="{GREEN}" stroke-width="3" stroke-linejoin="round"/>')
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
            fill = GREEN if r["status"] == "keep" else OTHER
            title = escape(f'#{i} · {r["run"]} · {key} · {v} · {r["status"]}')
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
