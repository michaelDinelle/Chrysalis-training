// One chart in the MiMo style: title and legend on top (latest values, or the values under the cursor), a label at
// the end of each line, and optional reference lines such as GPT-2's CORE. Charts with the same x-axis share a cursor.
import { useEffect, useMemo, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { short, val } from "./format.ts";

export type Series = {
  label: string; x: number[]; y: (number | null)[]; color: string;
  dash?: number[]; width?: number; faint?: boolean; points?: boolean;
};
export type Ref = { label: string; y: number };

const HEIGHT = 216;
const cssVar = (v: string) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const lastIdx = (ys: ArrayLike<number | null | undefined>, before = ys.length) => {
  for (let i = before - 1; i >= 0; i--) if (ys[i] != null) return i;
  return -1;
};

/** xName keys the shared cursor and the hover readout; xLabel and yLabel title the axes. tail: scale the y-axis to
 * the last 90% of the x-range, so a loss curve isn't flattened by its first few steps. */
export function Chart({ title, sub, series, xName, xLabel, yLabel, xFmt = short, log = false, theme, refs = [], delta = false,
  tail = false }: {
  title: string; sub?: string; series: Series[]; xName: string; xLabel: string; yLabel: string; xFmt?: (v: number) => string;
  log?: boolean; theme: string; refs?: Ref[]; delta?: boolean; tail?: boolean;
}) {
  const box = useRef<HTMLDivElement>(null);
  const legend = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);
  const live = series.filter((s) => s.x.length && s.y.some((v) => v != null));
  const mains = live.map((s, i) => ({ s, i })).filter(({ s }) => !s.faint);
  const data = useMemo(() => (live.length
    ? uPlot.join(live.map((s) => [s.x, log ? s.y.map((v) => (v != null && v > 0 ? v : null)) : s.y] as uPlot.AlignedData))
    : null), [series, log]); // eslint-disable-line react-hooks/exhaustive-deps
  const shape = JSON.stringify([live.map((s) => [s.label, s.color, s.dash, s.faint, s.points, s.width]), log, theme, refs, xName,
    xLabel, yLabel, tail]);

  useEffect(() => { // (re)build when the series set, scale or theme changes; new data alone updates in place below
    const el = box.current;
    if (!el || !data) return;
    const dpr = devicePixelRatio, grid = cssVar("--border"), muted = cssVar("--muted"), faint = cssVar("--faint");
    const font = "10.5px ui-monospace, Menlo, monospace";
    const axis = { stroke: muted, font, grid: { stroke: grid, width: 1 }, ticks: { stroke: grid, width: 1, size: 4 },
      labelFont: "11px -apple-system, BlinkMacSystemFont, sans-serif", labelSize: 16, labelGap: 2 };
    const showValues = (u: uPlot) => { // legend: values under the cursor, else each line's latest
      const idx = u.cursor.idx;
      legend.current?.querySelectorAll<HTMLElement>("[data-i]").forEach((el) => {
        const ys = u.data[Number(el.dataset.i) + 1]!;
        el.textContent = val(idx == null ? ys[lastIdx(ys)] : ys[idx]);
      });
      const xs = legend.current?.querySelector<HTMLElement>("[data-x]");
      if (xs) xs.textContent = idx == null ? "" : `${xName} ${xFmt(u.data[0][idx]!)}`;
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
        ctx.textAlign = "right";
        ctx.fillText(`${r.label} ${r.y}`, left + width - 4 * dpr, y - 4 * dpr);
      }
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      for (const { s, i } of mains.length <= 4 ? mains : []) { // more lines than that: the legend carries the values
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
    const yRange: uPlot.Range.Function = (u, lo, hi) => {
      if (tail) { // min and max over the last 90% of the x-range
        const xs = u.data[0], x0 = xs[0]!, cut = x0 + 0.1 * (xs[xs.length - 1]! - x0);
        [lo, hi] = [Infinity, -Infinity];
        for (let k = 1; k < u.data.length; k++)
          u.data[k]!.forEach((y, j) => { if (y != null && xs[j]! >= cut) { lo = Math.min(lo, y); hi = Math.max(hi, y); } });
        if (!Number.isFinite(lo)) return uPlot.rangeNum(0, 1, 0.1, true);
      }
      for (const r of refs) [lo, hi] = [Math.min(lo, r.y), Math.max(hi, r.y)];
      return uPlot.rangeNum(lo, hi, 0.1, true);
    };
    const u = new uPlot({
      width: el.clientWidth, height: HEIGHT, padding: [10, 56, 0, 0], legend: { show: false },
      cursor: { drag: { x: true, y: false }, sync: { key: xName }, points: { size: 6 } },
      scales: {
        x: { time: false },
        y: log ? { distr: 3 } : tail || refs.length ? { range: yRange } : {},
      },
      axes: [{ ...axis, label: xLabel, size: 26, values: (_u, vs) => vs.map((v) => xFmt(v)) },
        { ...axis, label: yLabel, size: 48, values: (_u, vs) => vs.map((v) => short(v)) }],
      series: [{ label: xName },
        ...live.map((s) => ({ label: s.label, stroke: s.faint ? `${s.color}40` : s.color, width: s.width ?? 1.6, dash: s.dash,
          spanGaps: true, points: s.points ? { show: true, size: 5, fill: s.color, stroke: s.color } : { show: false } }))],
      hooks: { setCursor: [showValues], draw: [decorate] },
    }, data, el);
    plot.current = u;
    const ro = new ResizeObserver(() => u.setSize({ width: el.clientWidth, height: HEIGHT }));
    ro.observe(el);
    return () => { ro.disconnect(); u.destroy(); plot.current = null; };
  }, [shape]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => { if (plot.current && data) plot.current.setData(data); }, [data]);

  const [group, name] = title.includes(" / ") ? title.split(" / ") : ["", title];
  const multi = mains.length > 1;
  return (
    <div className="chart">
      <div className="chead">
        <div className="ctitle">
          {group && <span className="muted">{group}/</span>}<b>{name}</b>{sub && <span className="csub">{sub}</span>}
        </div>
        <div className="clegend" ref={legend}>
          <span className="muted" data-x="" />
          {mains.map(({ s, i }) => {
            const j = lastIdx(s.y), k = lastIdx(s.y, j);
            const d = delta && j >= 0 && k >= 0 ? s.y[j]! - s.y[k]! : null;
            return (
              <span key={s.label} className="lentry">
                <span className="ldot" style={{ background: s.color }} />
                {multi && <span className="lname">{s.label}</span>}
                <span className="num" data-i={i}>{val(s.y[j])}</span>
                {d != null && <span className="ldelta">{d >= 0 ? "▲" : "▼"}{val(Math.abs(d))}</span>}
              </span>
            );
          })}
        </div>
      </div>
      {live.length ? <div ref={box} className="plot" /> : <div className="empty">no data yet</div>}
    </div>
  );
}
