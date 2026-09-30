import { useEffect, useMemo, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import type { State, TrainPoint } from "../types.ts";
import { ema, val } from "./format.ts";

export type View = { x: "step" | "tokens" | "hours"; log: boolean; smooth: number };
type Series = { label: string; x: number[]; y: (number | null)[]; color: string; dash?: number[]; width?: number; faint?: boolean };

const PAL = ["#4f8ff7", "#f0883e", "#3fb950", "#d2a8ff", "#ff7b72", "#79c0ff", "#e3b341", "#56d4bc", "#f778ba", "#a5a5a5"];
const COMPARE = PAL[1]!;

/** One quantity from the training log, optionally with its EMA (the raw values stay underneath, faint). */
function trainSeries(s: State, key: keyof TrainPoint, view: View, color: string, opts: { smooth?: boolean; dash?: number[] } = {}): Series[] {
  const tr = s.train ?? [], t0 = tr[0]?.t ?? 0;
  const xOf = (p: TrainPoint) => (view.x === "tokens" ? p.tokens : view.x === "hours" ? (p.t == null ? null : (p.t - t0) / 3600) : p.step);
  const pts = tr.filter((p) => xOf(p) != null);
  const x = pts.map((p) => xOf(p)!), y = pts.map((p) => p[key] as number | null);
  const label = s.selected ?? "";
  if (!opts.smooth || !view.smooth) return [{ label, x, y, color, dash: opts.dash }];
  return [{ label: `${label} (raw)`, x, y, color, dash: opts.dash, width: 1, faint: true },
    { label, x, y: ema(y, view.smooth), color, dash: opts.dash }];
}

function valSeries(s: State, fields: string[], view: View, colored: boolean, dash?: number[]): Series[] {
  const va = s.val ?? [], t0 = s.train?.[0]?.t ?? va[0]?.t ?? 0;
  const batch = s.runs.find((r) => r.name === s.selected)?.batch ?? 0;
  const xOf = (p: { step: number; t: number | null }) =>
    view.x === "tokens" ? (p.step + 1) * batch : view.x === "hours" ? (p.t == null ? null : (p.t - t0) / 3600) : p.step;
  const pts = va.filter((p) => xOf(p) != null);
  return fields.map((f, i) => ({ label: colored ? f : `${s.selected} · ${f}`, x: pts.map((p) => xOf(p)!),
    y: pts.map((p) => (p[f] as number | null) ?? null), color: colored ? PAL[i % PAL.length]! : COMPARE, dash,
    width: f === "mean" ? 2.2 : 1.2 }));
}

function gpuSeries(s: State, fields: [keyof State["telemetry"][number], string][]): Series[] {
  const tel = s.telemetry, t0 = s.train?.[0]?.t ?? tel[0]?.time ?? 0;
  return fields.map(([f, label], i) => ({ label, x: tel.map((p) => (p.time - t0) / 3600),
    y: tel.map((p) => p[f] as number | null), color: PAL[i]!, dash: i ? [4, 4] : undefined }));
}

function panels(s: State, o: State | null, view: View): [string, Series[], string?][] {
  const cmp = (key: keyof TrainPoint, smooth = false) => (o ? trainSeries(o, key, view, COMPARE, { dash: [6, 4], smooth }).slice(-1) : []);
  const last = s.val?.at(-1);
  const sources = last ? Object.keys(last).filter((k) => !["step", "t", "mean"].includes(k)) : [];
  return [
    ["loss / train", [...trainSeries(s, "loss", view, PAL[0]!, { smooth: true }), ...cmp("loss", true)]],
    ["loss / validation", [...valSeries(s, ["mean", ...sources], view, true), ...(o ? valSeries(o, ["mean"], view, false, [6, 4]) : [])]],
    ["optim / learning rate", [...trainSeries(s, "lr", view, PAL[0]!), ...cmp("lr")]],
    ["optim / grad norm (before clipping at 0.5)", [...trainSeries(s, "gnorm", view, PAL[0]!, { smooth: true }), ...cmp("gnorm", true)]],
    ["perf / tokens per second", [...trainSeries(s, "tokS", view, PAL[0]!), ...cmp("tokS")]],
    ["perf / MFU (bf16 peak)", [...trainSeries(s, "mfu", view, PAL[0]!), ...cmp("mfu")]],
    ["moe / max expert load (max ÷ mean)", trainSeries(s, "moe", view, PAL[0]!, { smooth: true })],
    ["sys / peak GPU memory (GB)", trainSeries(s, "mem", view, PAL[0]!)],
    ["gpu / power (W)", gpuSeries(s, [["power", "power"], ["powerLimit", "limit"]]), "hours"],
    ["gpu / SM clock (MHz)", gpuSeries(s, [["smClock", "clock"], ["smClockMax", "max"]]), "hours"],
    ["gpu / temperature (°C)", gpuSeries(s, [["temp", "temperature"]]), "hours"],
    ["gpu / utilization (%)", gpuSeries(s, [["util", "utilization"]]), "hours"],
  ];
}

export function Metrics({ state, other, view, setView, theme, run, setRun, compare, setCompare }: {
  state: State; other: State | null; view: View; setView: (v: View) => void; theme: string;
  run: string | null; setRun: (r: string) => void; compare: string | null; setCompare: (r: string | null) => void;
}) {
  const names = state.runs.map((r) => r.name);
  return (
    <>
      <div className="controls">
        <label>run <select value={run ?? ""} onChange={(e) => setRun(e.target.value)}>
          {names.map((n) => <option key={n}>{n}</option>)}
        </select></label>
        <label>compare <select value={compare ?? ""} onChange={(e) => setCompare(e.target.value || null)}>
          <option value="">none</option>{names.map((n) => <option key={n}>{n}</option>)}
        </select></label>
        <Segmented options={["step", "tokens", "hours"]} value={view.x} onChange={(x) => setView({ ...view, x: x as View["x"] })} />
        <Segmented options={["linear", "log"]} value={view.log ? "log" : "linear"} onChange={(y) => setView({ ...view, log: y === "log" })} />
        <label>smoothing <select value={view.smooth} onChange={(e) => setView({ ...view, smooth: Number(e.target.value) })}>
          {[0, 0.6, 0.9, 0.97].map((a) => <option key={a} value={a}>{a || "off"}</option>)}
        </select></label>
        <span className="muted hint">drag to zoom · double-click to reset</span>
      </div>
      <div className="grid">
        {panels(state, other, view).map(([title, series, xLabel]) => (
          <Chart key={title} title={title} series={series} xLabel={xLabel ?? view.x} log={view.log} theme={theme} />
        ))}
      </div>
    </>
  );
}

function Segmented({ options, value, onChange }: { options: string[]; value: string; onChange: (v: string) => void }) {
  return (
    <span className="seg">
      {options.map((o) => <button key={o} className={o === value ? "on" : ""} onClick={() => onChange(o)}>{o}</button>)}
    </span>
  );
}

const cssVar = (v: string) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

function Chart({ title, series, xLabel, log, theme }: { title: string; series: Series[]; xLabel: string; log: boolean; theme: string }) {
  const box = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);
  const live = series.filter((s) => s.x.length && s.y.some((v) => v != null));
  const data = useMemo(() => (live.length
    ? uPlot.join(live.map((s) => [s.x, log ? s.y.map((v) => (v != null && v > 0 ? v : null)) : s.y] as uPlot.AlignedData))
    : null), [series, log]);
  const shape = JSON.stringify([live.map((s) => [s.label, s.color, s.dash, s.faint]), log, theme, xLabel]);

  useEffect(() => { // (re)build when the series set, scale or theme changes; data alone updates in place below
    const el = box.current;
    if (!el || !data) return;
    const grid = cssVar("--border"), muted = cssVar("--muted"), font = "10.5px ui-monospace, Menlo, monospace";
    const axis = { stroke: muted, font, grid: { stroke: grid, width: 1 }, ticks: { stroke: grid, width: 1 } };
    const u = new uPlot({
      width: el.clientWidth, height: 210,
      cursor: { drag: { x: true, y: false } },
      scales: { x: { time: false }, y: { distr: log ? 3 : 1 } },
      axes: [{ ...axis, values: (_u, vs) => vs.map((v) => val(v)) }, { ...axis, size: 62, values: (_u, vs) => vs.map((v) => val(v)) }],
      series: [{ label: xLabel, value: (_u, v) => val(v) },
        ...live.map((s) => ({ label: s.label, stroke: s.faint ? `${s.color}40` : s.color, width: s.width ?? 1.6, dash: s.dash,
          points: { show: false }, spanGaps: true, value: (_u: uPlot, v: number | null) => val(v) }))],
    }, data, el);
    plot.current = u;
    const ro = new ResizeObserver(() => u.setSize({ width: el.clientWidth, height: 210 }));
    ro.observe(el);
    return () => { ro.disconnect(); u.destroy(); plot.current = null; };
  }, [shape]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => { if (plot.current && data) plot.current.setData(data); }, [data]);

  const main = live.find((s) => !s.faint) ?? live[0];
  const lastY = main?.y.findLast((v) => v != null) ?? null;
  return (
    <div className="chart">
      <div className="t">{title}<span className="last">{val(lastY)}</span></div>
      {live.length ? <div ref={box} /> : <div className="empty">no data</div>}
    </div>
  );
}
