import { useLayoutEffect, useMemo, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { type Run, short, val } from "./format.ts";

export type Series = {
  label: string; x: number[]; y: (number | null)[]; color: string;
  dash?: number[]; width?: number; faint?: boolean; points?: boolean;
  run?: Run; row?: string;
};
export type Col = Run;
export type Ref = { label: string; y: number };
export type Band = { id: string; short: string; title: string; from: number; to: number; label: string; color: string };

const HEIGHT = 190;
export const LANE = 16;
const cssVar = (v: string) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const lastIdx = (ys: ArrayLike<number | null | undefined>, before = ys.length) => {
  for (let i = before - 1; i >= 0; i--) if (ys[i] != null) return i;
  return -1;
};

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
  const side = !!cols || mains.length > 3, ends = !side;
  const data = useMemo(() => {
    if (!live.length) return null;
    const parts = live.map((s) => [s.x, log ? s.y.map((v) => (v != null && v > 0 ? v : null)) : s.y] as uPlot.AlignedData);
    if (xMax != null) parts.push([[0, xMax], [null, null]]);
    return uPlot.join(parts);
  }, [series, log, xMax]);
  const lane = new Set(bands.map((b) => b.id)).size * LANE;
  const shape = JSON.stringify([cols?.map((r) => r.name), live.map((s) => [s.run?.name, s.label, s.color, s.dash, s.faint, s.points, s.width]), log, theme, refs, xName,
    xLabel, yLabel, tail, zero, xMax != null, lane]);
  const bandsNow = useRef(bands);
  bandsNow.current = bands;

  useLayoutEffect(() => {
    const el = box.current;
    if (!el || !data) return;
    zoomed.current = false;
    if (xread.current) xread.current.textContent = "";
    const dpr = devicePixelRatio, grid = cssVar("--border"), muted = cssVar("--muted"), reference = theme === "dark" ? "#e2ad58" : "#99520c";
    const font = "10.5px ui-monospace, Menlo, monospace";
    const axis = { stroke: muted, font, grid: { stroke: grid, width: 1 }, ticks: { stroke: grid, width: 1, size: 3 },
      labelFont: "11px -apple-system, BlinkMacSystemFont, sans-serif", labelSize: 14, labelGap: 0 };
    const values = (u: uPlot) => {
      const idx = u.cursor.idx;
      legend.current?.querySelectorAll<HTMLElement>("[data-i]").forEach((el) => {
        const ys = u.data[Number(el.dataset.i) + 1]!;
        el.textContent = val(idx == null ? ys[lastIdx(ys)] : ys[idx]);
      });
      if (xread.current) xread.current.textContent = idx == null ? "" : `${xName} ${xFmt(u.data[0][idx]!)}`;
    };
    const decorate = (u: uPlot) => {
      const ctx = u.ctx, { left, top, width, height } = u.bbox;
      ctx.save();
      ctx.font = font.replace("10.5px", `${10.5 * dpr}px`);
      for (const r of refs) {
        const y = u.valToPos(r.y, "y", true);
        if (y < top || y > top + height) continue;
        ctx.save();
        ctx.strokeStyle = reference;
        ctx.lineWidth = 2 * dpr;
        ctx.lineCap = "round";
        ctx.setLineDash([0, 5 * dpr]);
        ctx.beginPath();
        ctx.moveTo(left, y);
        ctx.lineTo(left + width, y);
        ctx.stroke();
        ctx.restore();
        ctx.fillStyle = reference;
        ctx.textAlign = "left";
        ctx.fillText(`${r.label} · ${r.y.toFixed(4)}`, left + 6 * dpr, y - 5 * dpr);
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
        const before = refs.length && x > left + 60 * dpr && x < left + width - 12 * dpr;
        ctx.textAlign = before ? "right" : "left";
        ctx.fillText(val(ys[j]), x + (before ? -6 : 6) * dpr, y);
      }
      ctx.restore();
    };
    const phases = (u: uPlot) => {
      const ctx = u.ctx, { left, top, width, height } = u.bbox, y = top + height + 4 * dpr, h = (LANE - 4) * dpr;
      ctx.save();
      ctx.font = font.replace("10.5px", `${10.5 * dpr}px`);
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.lineWidth = dpr;
      ctx.strokeStyle = muted;
      const ids = Array.from(new Set(bandsNow.current.map(b => b.id)));
      for (const [i,b] of bandsNow.current.entries()) {
        const topY = y + ids.indexOf(b.id)*LANE*dpr;
        const a = u.valToPos(b.from, "x", true), e = Number.isFinite(b.to) ? u.valToPos(b.to, "x", true) : Infinity;
        const x0 = Math.max(left, a), x1 = Math.min(left + width, e);
        if (i === 0 || bandsNow.current[i-1]?.id !== b.id) {
          ctx.textAlign = "right"; ctx.fillStyle = b.color; ctx.globalAlpha = 1;
          ctx.fillText(b.id.slice(-6), left-5*dpr, topY+h/2);
          ctx.textAlign = "left";
        }
        if (!(x1 > x0)) continue;
        ctx.fillStyle = b.color;
        ctx.globalAlpha = b.short.startsWith("Loop") ? 0.38 : i % 2 ? 0.13 : 0.25;
        ctx.fillRect(x0, topY, x1 - x0, h);
        ctx.globalAlpha = 1;
        if (a > left && a <= left + width) {
          ctx.strokeStyle = b.color;
          ctx.globalAlpha = b.short.startsWith("Loop") ? 0.95 : 0.58;
          ctx.setLineDash([3*dpr,3*dpr]);
          ctx.beginPath(); ctx.moveTo(a,topY); ctx.lineTo(a,top); ctx.stroke();
          ctx.setLineDash([]);
          ctx.globalAlpha = 1;
          ctx.fillRect(a,topY,2*dpr,h);
        }
        const pad = 4 * dpr;
        const text = [b.label, b.short, b.short.startsWith("Loop") ? b.short.slice(5) : b.short.slice(0,1)].find(t => ctx.measureText(t).width + 2*pad <= x1-x0);
        ctx.fillStyle = muted;
        if (text) ctx.fillText(text,x0+pad,topY+h/2);
      }
      ctx.restore();
    };
    const yRange: uPlot.Range.Function = (u, lo, hi) => {
      if (tail) {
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
  }, [shape]);

  useLayoutEffect(() => {
    const u = plot.current;
    if (u && data && u.data !== data) u.setData(data, !zoomed.current);
  }, [data]);

  const [group, name] = title.includes(" / ") ? title.split(" / ") : ["", title];
  const highlight = (match?: (s: Series) => boolean) => {
    const u = plot.current;
    if (!u) return;
    live.forEach((s, k) => { u.series[k + 1]!.alpha = !match || match(s) ? 1 : 0.15; });
    u.redraw(false, false);
  };
  const rows = [...new Set(mains.map(({ s }) => s.row ?? s.label))];
  const at = new Map(mains.map(({ s, i }) => [`${s.row}|${s.run?.name}`, { s, i }]));
  const table = cols && (
    <table className="ltable" style={{ minWidth: 120 * cols.length }}>
      <thead>
        <tr>
          <th />
          {cols.map((c) => (
            <th key={c.name} title={c.title} onMouseEnter={() => highlight((s) => s.run === c)} onMouseLeave={() => highlight()}>
              <span className="ldot" style={{ background: c.color }} />{c.label}
              <svg width="16" height="6"><line x1="0" y1="3" x2="16" y2="3" stroke="currentColor" strokeWidth="1.5"
                strokeDasharray={c.dash?.join(" ")} /></svg>
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row} onMouseEnter={() => highlight((s) => s.row === row)} onMouseLeave={() => highlight()}>
            <td className="lrow" title={row}>
              <span className="ldot" style={{ background: mains.find(({ s }) => s.row === row)?.s.color }} />{row}
            </td>
            {cols.map((run) => {
              const c = at.get(`${row}|${run.name}`);
              return c ? <td key={run.name} className="lval" data-i={c.i} /> : <td key={run.name} className="lval">—</td>;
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
      <span key={s.run?.name ?? s.label} className="lentry" title={s.run?.title ?? s.label}
        onMouseEnter={() => highlight((other) => s.run ? other.run === s.run : other === s)} onMouseLeave={() => highlight()}>
        <span className="ldot" style={{ background: s.color }} />
        <span className="lname">{s.label}</span>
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
        <div className={side ? (cols && cols.length > 1 ? "cbody side wide" : "cbody side") : "cbody"}>
          <div className="plot"><div title={bands.map(b => b.title).join("\n")} ref={box} /><span className="xread" ref={xread} /></div>
          {side && <div className="lside" ref={legend}>{table || entries}</div>}
        </div>
      ) : <div className="empty">no data yet</div>}
    </div>
  );
}
