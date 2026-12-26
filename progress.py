"""Static GitHub view of the canonical ledger. No GPU or plotting dependencies."""
from pathlib import Path
from xml.sax.saxutils import escape
import os
import tempfile

from series import ROOT, PRIMARY, METRICS, snapshot

INK, MUTED, LINE = "#142c3c", "#425c70", "#dce5eb"
GREEN, BLUE, OTHER = "#00755e", "#315abb", "#96520a"
PANELS = [
    (PRIMARY, "Validation loss", "bits / byte", "↓"),
    (METRICS[0], "CORE", "centered accuracy", "↑"),
    (METRICS[1], "CORE loss", "nats / token", "↓"),
    (METRICS[2], "MMLU", "bits / byte", "↓"),
    (METRICS[3], "GSM8K", "bits / byte", "↓"),
    (METRICS[4], "MATH", "bits / byte", "↓"),
    (METRICS[5], "HumanEval", "bits / byte", "↓"),
]


def chart(state):
    rows = [r for r in state["rows"] if r["bench"]]
    n = state["attempts"]
    trends = len(rows) > 1
    pitch = 194 if trends else 137
    header = 42 if trends or (rows and not state["champion"]) else 0
    height = 24 + header + 2*pitch if rows else 108
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" viewBox="0 0 960 {height}" role="img" aria-labelledby="title desc">',
           '<title id="title">Chrysalis experiment history</title>',
           '<desc id="desc">Latest available final scores. Arrows indicate the preferred direction. Only validation loss selects the champion. Experiments run left to right on independent scales.</desc>',
           f'<rect width="960" height="{height}" rx="16" fill="#f6f9fb"/>',
           '<g font-family="DejaVu Sans,Arial,sans-serif" style="font-variant-numeric:tabular-nums">']
    add = svg.append

    def text(x, y, label, size=18, color=MUTED, weight=400, anchor="start"):
        add(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(label)}</text>')

    if not rows:
        text(480, 63, "No completed experiments yet", 24, MUTED, 400, "middle")
    if header:
        best = next((r for r in rows if r["run"] == state["champion"]), None)
        text(34, 36, f"Experiments  1–{n}" if trends else "Final scores", 19, INK, 700)
        text(926, 36, f'Champion  #{best["experiment"]}' if best else "No champion", 19, GREEN, 700, "end")

    for index, (key, label, unit, arrow) in enumerate(PANELS):
        slot = index + int(index > 0)
        left = 12 + 234*(slot % 4)
        top = 12 + header + pitch*(slot//4)
        primary = key == PRIMARY
        color = GREEN if primary else BLUE
        pts = [(r, r["bench"][key]) for r in rows if key in r["bench"]]
        direction = "lower" if arrow == "↓" else "higher"
        add(f'<g id="metric-{index}" transform="translate({left} {top})"><title>{escape(key)} · {direction} is better</title>')
        if not rows:
            add("</g>")
            continue
        width = 456 if primary else 234
        if primary:
            add(f'<rect width="{width}" height="{pitch-6}" rx="12" fill="#def2eb"/>')
        text(22, 36, label, 20, GREEN if primary else INK, 700)
        text(width-23, 36, arrow, 21, color, 700, "end")
        if not primary:
            text(22, 117, unit, 18)
        if not pts:
            text(22, 84, "—", 32)
            add("</g>")
            continue

        last, value = pts[-1]
        number = f"{value:.6f}" if primary else f"{value:.4f}"
        spark = len(pts) > 1
        if primary:
            text(22 if spark else 48, 103, number, min(48, 386 // len(number)), GREEN, 700)
            text(433, 103, unit, 19, GREEN, 400, "end")
        else:
            text(22 if spark else 43, 83, number, min(36, 242 // len(number)), BLUE, 700)
        if last != rows[-1]:
            text(22, 136, f'Last measured #{last["experiment"]}', 15)
        vals = [v for _, v in pts]
        low, high = min(vals), max(vals)

        def x(i):
            return 27 + (width-54)*(i-1)/(n-1) if spark else 27

        def y(v):
            if not spark:
                return 87 if primary else 72
            return 162 if high == low else 146 + 32*(high-v)/(high-low)

        if primary and spark:
            path = []
            for r, v in pts:
                if r["status"] == "keep":
                    xx = x(r["experiment"])
                    path.append(f"H{xx:.3f}V{y(v):.3f}" if path else f"M{xx:.3f} {y(v):.3f}")
            if path and any(r["status"] == "keep" for r, _ in pts[:-1]):
                add(f'<path id="record" d="{"".join(path)}H{x(last["experiment"]):.3f}" fill="none" stroke="{GREEN}" stroke-width="2.5"/>')
        elif spark:
            for (a, v), (b, w) in zip(pts, pts[1:]):
                i, j = a["experiment"], b["experiment"]
                if j == i+1:
                    add(f'<path d="M{x(i):.3f} {y(v):.3f}L{x(j):.3f} {y(w):.3f}" stroke="{BLUE}" stroke-width="2"/>')
        for r, v in pts:
            i = r["experiment"]
            fill = GREEN if r["status"] == "keep" else OTHER
            title = escape(f'#{i} · {r["run"]} · {key} · {v} · {r["status"]}')
            radius = 6 if not spark else min(5, max(1, 70/n))
            add(f'<circle data-experiment="{i}" data-value="{v}" cx="{x(i):.3f}" cy="{y(v):.3f}" r="{radius:.2f}" fill="{fill}" stroke="white" stroke-width="{min(1.5, radius/3):.2f}"><title>{title}</title></circle>')
        add("</g>")
    add("</g></svg>")
    return "\n".join(svg)+"\n"


def render(root=ROOT):
    content=chart(snapshot(root))
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as f:
        f.write(content)
        tmp=Path(f.name)
    tmp.chmod(0o644)
    os.replace(tmp,root/"progress.svg")


if __name__=="__main__":
    render()
