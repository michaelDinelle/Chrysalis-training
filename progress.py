"""Deterministic README view. The ledger is never populated from this asset."""

from xml.sax.saxutils import escape
from series import ROOT, history


def render(root=ROOT):
    rows = history(root)
    pts = [(i, float(r["val_bpb"]), r) for i, r in enumerate(rows, 1) if r["status"] in ("keep", "discard")]
    green, blue, muted = "#007762", "#4d65b5", "#53657a"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="440" viewBox="0 0 1040 440" role="img" aria-labelledby="title">',
        '<title id="title">Chrysalis final validation bits per byte by experiment, lower is better</title>',
        '<rect x="1" y="1" width="1038" height="438" rx="18" fill="#f9fbfc" stroke="#c9d4dd"/>',
        '<g font-family="DejaVu Sans,Arial,sans-serif">',
    ]

    def text(x, y, s, size=16, color=muted, anchor="start", weight=400):
        svg.append(
            f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    text(36, 45, "Final validation loss", 25, "#142d38", weight=700)
    text(36, 74, "Bits per byte   /   lower is better", 16)
    for x, c, label in ((548, green, "Accepted"), (693, blue, "Other valid")):
        svg.append(f'<rect x="{x}" y="34" width="12" height="12" rx="6" fill="{c}"/>')
        text(x + 20, 46, label)
    svg.append(f'<path d="M849 44h15v-9h17" stroke="{green}" fill="none" stroke-width="3"/>')
    text(890, 46, "Best so far")
    if pts:
        vals = [v for _, v, _ in pts]
        span = max(max(vals) - min(vals), 0.0001 if len(set(vals)) > 1 else 0.02)
        lo = max(0, min(vals) - span * 0.17)
        hi = max(vals) + span * 0.17
        if len(set(vals)) == 1:
            hi += span * 0.33
            lo = max(0, lo - span * 0.33)
        digits = 6 if hi - lo < 0.001 else 4 if hi - lo < 0.1 else 3
        text(1003, 75, f"Best  {min(vals):.{digits}f}", 16, green, "end", 700)
    for k in range(6):
        y = 113 + 46 * k
        svg.append(f'<path d="M111 {y}H1000" stroke="#dce4ea"/>')
        if pts:
            text(98, y + 5, f"{hi - (hi - lo) * k / 5:.{digits}f}", 14, muted, "end")
    if not pts:
        svg.append('<rect x="266" y="178" width="508" height="101" rx="12" fill="#f9fbfc" stroke="#dce4ea"/>')
        text(520, 222, "No completed experiments yet", 22, "#142d38", "middle", 700)
        text(520, 252, "The first valid run will set the baseline.", 16, muted, "middle")
    else:
        n = len(rows)
        x = lambda i: 555 if n == 1 else 128 + 854 * (i - 1) / (n - 1)
        y = lambda v: 113 + 230 * (hi - v) / (hi - lo)
        ticks = sorted({1 + round((n - 1) * j / 8) for j in range(9)})
        for i in ticks:
            text(x(i), 370, i, 14, muted, "middle")
        path = []
        for i, v, r in pts:
            if r["status"] == "keep":
                path.append(f"H{x(i):.3f}V{y(v):.3f}" if path else f"M{x(i):.3f} {y(v):.3f}")
        if len(pts) > 1:
            svg.append(
                f'<path id="record" d="{"".join(path)}H{x(pts[-1][0]):.3f}" fill="none" stroke="{green}" stroke-width="2.6"/>'
            )
        for i, v, r in pts:
            color = green if r["status"] == "keep" else blue
            title = escape(f"{i} · {r['run']} · {v} BPB · {r['status']}")
            svg.append(
                f'<circle cx="{x(i):.3f}" cy="{y(v):.3f}" r="{6 if n < 70 else 3}" fill="{color}" stroke="white" stroke-width="1.5"><title>{title}</title></circle>'
            )
        stamp = pts[-1][2]["run"]
        text(
            1000,
            410,
            f"Latest score   {stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}  {stamp[9:11]}:{stamp[11:13]} UTC",
            13,
            muted,
            "end",
        )
    text(111, 410, "Experiment number   →   chronological order", 15)
    svg.append("</g></svg>")
    tmp = root / "progress.svg.tmp"
    tmp.write_text("\n".join(svg) + "\n")
    tmp.replace(root / "progress.svg")


if __name__ == "__main__":
    render()
