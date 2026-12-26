"""Static GitHub view of the canonical ledger. No GPU or plotting dependencies."""
from pathlib import Path
from xml.sax.saxutils import escape
import os
import tempfile

from series import ROOT, PRIMARY, METRICS, snapshot

INK, MUTED, LINE = "#142c3c", "#425c70", "#dce5eb"
GREEN, BLUE, OTHER = "#00755e", "#315abb", "#96520a"
PANELS = [
    (PRIMARY, "Validation loss", "bits / byte", "lower"),
    (METRICS[0], "CORE", "centered accuracy", "higher"),
    (METRICS[1], "CORE answer loss", "nats / token", "lower"),
    (METRICS[2], "MMLU", "accuracy (%)", "higher"),
    (METRICS[3], "MMLU", "bits / byte", "lower"),
    (METRICS[4], "GSM8K", "bits / byte", "lower"),
    (METRICS[5], "MATH", "bits / byte", "lower"),
    (METRICS[6], "HumanEval", "bits / byte", "lower"),
]


def chart(state):
    rows = [r for r in state["rows"] if r["bench"]]
    n = state["attempts"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="1270" viewBox="0 0 1000 1270" role="img" aria-labelledby="title desc">',
           '<title id="title">Chrysalis experiment history</title>',
           '<desc id="desc">Final checkpoint measurements by experiment number. Only lower validation bits per byte selects the champion. Missing values have no points.</desc>',
           '<rect width="1000" height="1270" rx="20" fill="#eff4f7"/>',
           '<g font-family="DejaVu Sans,Arial,sans-serif">']
    add = svg.append

    def text(x, y, label, size=17, color=MUTED, weight=400, anchor="start"):
        add(f'<text x="{x:g}" y="{y:g}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def line(x, y, x2, y2, color=LINE, width=1):
        add(f'<path d="M{x:.3f} {y:.3f}L{x2:.3f} {y2:.3f}" stroke="{color}" stroke-width="{width}"/>')

    text(32, 48, "Experiment history", 32, INK, 700)
    if rows:
        stamp = rows[-1]["run"]
        text(968, 45, f'Last scored run started   {stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}   {stamp[9:11]}:{stamp[11:13]} UTC', 17, MUTED, 400, "end")
    text(32, 82, "Final checkpoints   ·   experiment number →", 19)
    text(968, 82, f'{len(rows)} scored   ·   {sum(r["diag_state"] == "complete" for r in rows)} complete', 18, INK, 700, "end")
    if rows:
        best = next((r for r in rows if r["run"] == state["champion"]), None)
        text(32, 119, f'Champion   #{best["experiment"]}   ·   {best["bench"][PRIMARY]:.6f} BPB' if best else "No champion", 19, GREEN, 700)
        for x, color, label in [(474,GREEN,"Kept"), (578,OTHER,"Discarded"), (732,BLUE,"Diagnostic")]:
            add(f'<rect x="{x}" y="106" width="13" height="13" rx="6" fill="{color}"/>')
            text(x+20,119,label)
        add(f'<path d="M883 108h13v9h13" fill="none" stroke="{GREEN}" stroke-width="3"/>')
        text(917,119,"Best")
    else:
        text(32,119,"No completed experiments yet",20,GREEN,700)

    for index, (key, label, unit, direction) in enumerate(PANELS):
        left, top = 20 + 488*(index % 2), 140 + 280*(index//2)
        primary = key == PRIMARY
        color = GREEN if primary else BLUE
        factor = 100 if key == "MMLU" else 1
        pts = [(r, r["bench"][key]*factor) for r in rows if key in r["bench"]]
        add(f'<g id="metric-{index}" transform="translate({left} {top})"><title>{escape(key)} · {direction} is better</title>')
        add(f'<rect x="2" y="2" width="468" height="260" rx="15" stroke="{GREEN if primary else LINE}" stroke-width="{3 if primary else 1}" fill="white"/>')
        text(20,35,label,22,INK,700)
        text(20,63,unit,17)
        text(451,63,("↓ " if direction=="lower" else "↑ ")+direction+" is better",16,color,700,"end")
        if not pts:
            text(236,160,"Awaiting measurement",18,MUTED,400,"middle")
            add("</g>")
            continue
        last = pts[-1][1]
        number = f"{last:.2f}%" if factor==100 else f"{last:.6f}"
        if pts[-1][0]["experiment"] != rows[-1]["experiment"]:
            number = f'#{pts[-1][0]["experiment"]}  {number}'
        text(451,35,number,19 if "#" in number else 23,color,700,"end")
        vals = [v for _,v in pts]
        low, high = min(vals), max(vals)
        span = max(high-low, .01 if factor==100 else .00001)
        if low==high:
            span = max(.01*abs(low), .5 if factor==100 else .005)
        low -= span*.25
        high += span*.25
        if key!="CORE":
            low = max(0.,low)
        if factor==100:
            high=min(100.,high)
        precision = next((d for d in range(2,7) if len({round(low,d),round((low+high)/2,d),round(high,d)}) == 3),6)
        x = lambda i: 280 if n<=1 else 124 + 310*(i-1)/(n-1)
        y = lambda v: 91 + 109*(high-v)/(high-low)
        for v in [high,(high+low)/2,low]:
            line(115,y(v),444,y(v))
            text(106,y(v)+5,f"{v:.{precision}f}",15,MUTED,400,"end")
        for i in sorted({1+round((n-1)*j/4) for j in range(5)}):
            text(x(i),235,f"#{i}",16,MUTED,400,"middle")
        if primary:
            path = []
            for r,v in pts:
                if r["status"]=="keep":
                    xx = x(r["experiment"])
                    path.append(f"H{xx:.3f}V{y(v):.3f}" if path else f"M{xx:.3f} {y(v):.3f}")
            if path and any(r["status"] == "keep" for r, _ in pts[:-1]):
                add(f'<path id="record" d="{"".join(path)}H{x(pts[-1][0]["experiment"]):.3f}" fill="none" stroke="{GREEN}" stroke-width="3"/>')
        else:
            for (a,v),(b,w) in zip(pts,pts[1:]):
                if b["experiment"] == a["experiment"]+1:
                    line(x(a["experiment"]),y(v),x(b["experiment"]),y(w),"#94ade4",2.5)
        for r,v in pts:
            i=r["experiment"]
            fill=OTHER if primary and r["status"]=="discard" else color
            raw=r["bench"][key]
            title=escape(f'#{i} · {r["run"]} · {key} · {raw} · {r["status"]}')
            radius=6 if n<28 else 3.5 if n<90 else 2
            add(f'<circle data-experiment="{i}" data-value="{raw}" cx="{x(i):.3f}" cy="{y(v):.3f}" r="{radius}" fill="{fill}" stroke="white" stroke-width="{1.5 if n<90 else .4}"><title>{title}</title></circle>')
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
