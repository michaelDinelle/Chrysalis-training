// One chart in the MiMo style: title and legend on one line (latest values, or the values under the cursor), a label
// at the end of each line, labelled axes, and optional reference lines such as GPT-2's CORE. With more than three
// lines the legend sits beside the plot. Nothing moves while hovering: uPlot writes the legend values into fixed-width
// slots, and new data every few seconds keeps the cursor and the zoom.
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { short, val } from "./format.ts";

export type Series = {
  label: string; x: number[]; y: (number | null)[]; color: string;
  dash?: number[]; width?: number; faint?: boolean; points?: boolean;
  row?: string; col?: number; // its place in a table legend (see Chart's cols)
};
/** A table legend's column: one per run, shown by the run's color and the line style its series are drawn with. */
export type Col = { label: string; color: string; dash?: number[] };
export type Ref = { label: string; y: number };
/** A run's phase, as a stretch of the x-axis (e.g. its bag phase): `to` is Infinity while it lasts past the data. */
export type Band = { from: number; to: number; label: string; color: string };

const HEIGHT = 190;
export const LANE = 16; // room under the x-axis for the bands, between the ticks and their labels
const cssVar = (v: string) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const lastIdx = (ys: ArrayLike<number | null | undefined>, before = ys.length) => {
  for (let i = before - 1; i >= 0; i--) if (ys[i] != null) return i;
  return -1;
};

/** xName keys the shared cursor and the hover readout; xLabel and yLabel title the axes; hint is the title's tooltip.
 * cols: show the legend as a table, a row per series row (e.g. a data source) and a column per col (e.g. a run);
 * hovering a row highlights its lines and fades the rest.
 * bands: phases, each a labelled bar in its run's color along the x-axis and a dashed line up from where it ends.
 * tail: scale y to the last 90% of the x-range (a loss curve isn't flattened by its first steps). xMax: the axis runs
 * from 0 to at least here (sparse benchmark points still show where training is). zero: y starts at 0. */
export function Chart({ title, sub, hint, series, xName, xLabel, yLabel, xFmt = short, log = false, theme, refs = [],
  delta = false, tail = false, xMax, zero = false, cols, bands = [] }: {
  title: string; sub?: string; hint?: string; series: Series[]; xName: string; xLabel: string; yLabel: string;
  xFmt?: (v: number) => string; log?: boolean; theme: string; refs?: Ref[]; delta?: boolean; tail?: boolean;
  xMax?: number; zero?: boolean; cols?: Col[]; bands?: Band[];
}) {
  const box = useRef<HTMLDivElement>(null);
  const legend = useRef<HTMLDivElement>(null);
  const xread = useRef<HTMLSpanElement>(null);
  const plot = useRef<uPlot | null>(null);
  const zoomed = useRef(false);
  const live = series.filter((s) => s.x.length && s.y.some((v) => v != null));
  const mains = live.map((s, i) => ({ s, i })).filter(({ s }) => !s.faint);
  const side = mains.length > 3, ends = !side;
  const data = useMemo(() => {
    if (!live.length) return null;
    const parts = live.map((s) => [s.x, log ? s.y.map((v) => (v != null && v > 0 ? v : null)) : s.y] as uPlot.AlignedData);
    if (xMax != null) parts.push([[0, xMax], [null, null]]); // a hidden series that stretches the x-axis
    return uPlot.join(parts);
  }, [series, log, xMax]); // eslint-disable-line react-hooks/exhaustive-deps
  const lane = bands.length ? LANE : 0;
  const shape = JSON.stringify([live.map((s) => [s.label, s.color, s.dash, s.faint, s.points, s.width]), log, theme, refs, xName,
    xLabel, yLabel, tail, zero, xMax != null, lane]);
  const sig = live.map((s) => `${s.x.length},${s.x.at(-1)},${s.y.at(-1)}`).join("|") + `|${xMax}|${JSON.stringify(bands)}`;
  const bandsNow = useRef(bands); // read when drawing: a band that moves (a projected end) redraws without a rebuild
  bandsNow.current = bands;

  useEffect(() => { // (re)build when the series set, scale or theme changes; new data alone updates in place below
    const el = box.current;
    if (!el || !data) return;
    const dpr = devicePixelRatio, grid = cssVar("--border"), muted = cssVar("--muted"), faint = cssVar("--faint");
    const font = "10.5px ui-monospace, Menlo, monospace";
    const axis = { stroke: muted, font, grid: { stroke: grid, width: 1 }, ticks: { stroke: grid, width: 1, size: 3 },
      labelFont: "11px -apple-system, BlinkMacSystemFont, sans-serif", labelSize: 14, labelGap: 0 };
    const values = (u: uPlot) => { // legend: values under the cursor, else each line's latest
      const idx = u.cursor.idx;
      legend.current?.querySelectorAll<HTMLElement>("[data-i]").forEach((el) => {
        const ys = u.data[Number(el.dataset.i) + 1]!;
        el.textContent = val(idx == null ? ys[lastIdx(ys)] : ys[idx]);
      });
      if (xread.current) xread.current.textContent = idx == null ? "" : `${xName} ${xFmt(u.data[0][idx]!)}`;
    };
    const decorate = (u: uPlot) => { // reference lines, then a dot and the latest value at the end of each line
      const ctx = u.ctx, { left, top, width, height } = u.bbox;
      ctx.save();
      ctx.font = font.replace("10.5px", `${10.5 * dpr}px`);
      for (const r of refs) {
        const y = u.valToPos(r.y, "y", true);
        if (y < top || y > top + height) continue;
        ctx.strokeStyle = faint;
        ctx.lineWidth = dpr;
        ctx.setLineDash([4 * dpr, 4 * dpr]);
        ctx.beginPath();
        ctx.moveTo(left, y);
        ctx.lineTo(left + width, y);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = muted;
        ctx.textAlign = "left";
        ctx.fillText(`${r.label} ${r.y}`, left + 6 * dpr, y - 5 * dpr);
      }
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      for (const { s, i } of ends ? mains : []) {
        const ys = u.data[i + 1]!, j = lastIdx(ys);
        if (j < 0) continue;
        const x = u.valToPos(u.data[0][j]!, "x", true), y = u.valToPos(ys[j]!, "y", true);
        ctx.fillStyle = s.color;
        ctx.beginPath();
        ctx.arc(x, y, 3 * dpr, 0, 2 * Math.PI);
        ctx.fill();
        ctx.fillText(val(ys[j]), x + 6 * dpr, y);
      }
      ctx.restore();
    };
    const phases = (u: uPlot) => { // under the lines: each band's bar along the x-axis, and a dashed line up from its end
      const ctx = u.ctx, { left, top, width, height } = u.bbox, y = top + height + 4 * dpr, h = (LANE - 4) * dpr;
      ctx.save();
      ctx.font = font.replace("10.5px", `${10.5 * dpr}px`);
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.lineWidth = dpr;
      ctx.strokeStyle = muted;
      for (const b of bandsNow.current) {
        const a = u.valToPos(b.from, "x", true), e = Number.isFinite(b.to) ? u.valToPos(b.to, "x", true) : Infinity;
        const x0 = Math.max(left, a), x1 = Math.min(left + width, e);
        if (!(x1 > x0)) continue;
        ctx.globalAlpha = 0.28;
        ctx.fillStyle = b.color;
        ctx.fillRect(x0, y, x1 - x0, h);
        ctx.globalAlpha = 1;
        if (e <= left + width) {
          ctx.setLineDash([3 * dpr, 3 * dpr]);
          ctx.beginPath();
          ctx.moveTo(x1, y + h);
          ctx.lineTo(x1, top);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        // the label inside the bar, else its first part ("bag phase") from the bar's start, or up to its end near the edge
        const short = b.label.split(" · ")[0]!, pad = 4 * dpr;
        const text = ctx.measureText(b.label).width + 2 * pad <= x1 - x0 ? b.label : short, w = ctx.measureText(text).width;
        const tx = x0 + pad + w <= left + width ? x0 + pad : x1 - pad - w;
        ctx.fillStyle = muted;
        if (tx >= left) ctx.fillText(text, tx, y + h / 2);
      }
      ctx.restore();
    };
    const yRange: uPlot.Range.Function = (u, lo, hi) => {
      if (tail) { // min and max over the last 90% of the x-range
        const xs = u.data[0], x0 = xs[0]!, cut = x0 + 0.1 * (xs[xs.length - 1]! - x0);
        [lo, hi] = [Infinity, -Infinity];
        for (let k = 1; k < u.data.length; k++)
          u.data[k]!.forEach((y, j) => { if (y != null && xs[j]! >= cut) { lo = Math.min(lo, y); hi = Math.max(hi, y); } });
        if (!Number.isFinite(lo)) return uPlot.rangeNum(0, 1, 0.1, true);
      }
      for (const y of [...refs.map((r) => r.y), ...(zero ? [0] : [])]) [lo, hi] = [Math.min(lo, y), Math.max(hi, y)];
      return uPlot.rangeNum(lo, hi, 0.1, true);
    };
    const u = new uPlot({
      width: el.clientWidth, height: HEIGHT + lane, padding: [8, ends ? 50 : 10, 0, 0], legend: { show: false },
      cursor: { drag: { x: true, y: false }, sync: { key: xName }, points: { size: 6 } },
      scales: { x: { time: false }, y: log ? { distr: 3 } : tail || zero || refs.length ? { range: yRange } : {} },
      axes: [{ ...axis, label: xLabel, size: 22 + lane, gap: 5 + lane, space: 64, values: (_u, vs) => vs.map((v) => xFmt(v)) },
        { ...axis, label: yLabel, size: 44, values: (_u, vs) => vs.map((v) => short(v)) }],
      series: [{ label: xName },
        ...live.map((s) => ({ label: s.label, stroke: s.faint ? `${s.color}40` : s.color, width: s.width ?? 1.5, dash: s.dash,
          spanGaps: true, points: s.points ? { show: true, size: 5, fill: s.color, stroke: s.color } : { show: false } })),
        ...(xMax != null ? [{ label: "", show: false }] : [])],
      hooks: { ready: [values], setData: [values], setCursor: [values], drawAxes: [phases], draw: [decorate], setSelect: [() => { zoomed.current = true; }] },
    }, data, el);
    u.over.addEventListener("dblclick", () => { zoomed.current = false; });
    plot.current = u;
    const ro = new ResizeObserver(() => u.setSize({ width: el.clientWidth, height: HEIGHT + lane }));
    ro.observe(el);
    return () => { ro.disconnect(); u.destroy(); plot.current = null; };
  }, [shape]); // eslint-disable-line react-hooks/exhaustive-deps

  // new points: redraw in place before the browser paints, keeping a drag-zoom until it is double-clicked away
  useLayoutEffect(() => { if (plot.current && data) plot.current.setData(data, !zoomed.current); }, [sig]); // eslint-disable-line react-hooks/exhaustive-deps

  const [group, name] = title.includes(" / ") ? title.split(" / ") : ["", title];
  const highlight = (row: string | null) => { // fade every line but the hovered row's
    const u = plot.current;
    if (!u) return;
    live.forEach((s, k) => { u.series[k + 1]!.alpha = row == null || s.row === row ? 1 : 0.15; });
    u.redraw(false, false);
  };
  const rows = [...new Set(mains.map(({ s }) => s.row ?? s.label))];
  const at = new Map(mains.map(({ s, i }) => [`${s.row}|${s.col}`, { s, i }]));
  const table = cols && side && (
    <table className="ltable">
      <thead>
        <tr>
          <th />
          {cols.map((c, j) => (
            <th key={j} title={c.label}>
              <span className="ldot" style={{ background: c.color }} />
              <svg width="16" height="6"><line x1="0" y1="3" x2="16" y2="3" stroke="currentColor" strokeWidth="1.5"
                strokeDasharray={c.dash?.join(" ")} /></svg>
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row} onMouseEnter={() => highlight(row)} onMouseLeave={() => highlight(null)}>
            <td className="lrow" title={row}>
              <span className="ldot" style={{ background: mains.find(({ s }) => s.row === row)?.s.color }} />{row}
            </td>
            {cols.map((_, j) => {
              const c = at.get(`${row}|${j}`);
              return c ? <td key={j} className="lval" data-i={c.i} /> : <td key={j} className="lval">—</td>;
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
  const entries = mains.map(({ s, i }) => {
    const j = lastIdx(s.y), k = lastIdx(s.y, j);
    const d = delta && j >= 0 && k >= 0 ? s.y[j]! - s.y[k]! : null;
    return (
      <span key={s.label} className="lentry" title={s.label}>
        <span className="ldot" style={{ background: s.color }} />
        {(side || mains.length > 1) && <span className="lname">{s.label}</span>}
        <span className="lval" data-i={i} />
        {d != null && <span className="ldelta">{d >= 0 ? "▲" : "▼"}{val(Math.abs(d))}</span>}
      </span>
    );
  });
  return (
    <div className="chart">
      <div className="chead">
        <div className="ctitle" title={hint}>{group && <span className="muted">{group}/</span>}<b>{name}</b></div>
        {sub && <span className="csub" title={sub}>{sub}</span>}
        {!side && <div className="clegend" ref={legend}>{entries}</div>}
      </div>
      {live.length ? (
        <div className={side ? (table ? "cbody side wide" : "cbody side") : "cbody"}>
          <div className="plot"><div ref={box} /><span className="xread" ref={xread} /></div>
          {side && <div className="lside" ref={legend}>{table || entries}</div>}
        </div>
      ) : <div className="empty">no data yet</div>}
    </div>
  );
}
