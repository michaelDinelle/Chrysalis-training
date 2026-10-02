// The training and hardware charts. Every chart overlays the main runs, one colour each, like MiMo's pro and flash.
import { bagLabel, type Pt, type Run, type State, type TrainPoint } from "../types.ts";
import { type Band, Chart, type Col, type Series } from "./Chart.tsx";
import { sourceColors } from "./Composition.tsx";
import { ema, short } from "./format.ts";

export type View = { x: "step" | "tokens" | "time"; log: boolean; smooth: number };
/** A chart's x-axis: the view's for training, the GPU clock for telemetry. */
export type Axis = View["x"] | "clock";
/** y: the axis title with its unit. hint: the longer explanation, shown as the title's tooltip. */
export type Panel = { title: string; sub?: string; hint?: string; x: Axis; y: string; series: Series[]; tail?: boolean;
  cols?: Col[] };

const LOSS = "nats per token";
const HOURS = "hours since start";

/** The GPU clock's zero: the first run's start, or the first telemetry sample. */
const clock0 = (s: State) => Math.min(...s.runs.map((r) => r.started ?? Infinity), s.telemetry[0]?.time ?? Infinity);

/** A point's x: its step, the tokens read before it, or hours since its run started ("time") or since t0 ("clock"). */
const xOf = (axis: Axis, r: Run, t0 = 0) => (p: Pt) => {
  if (axis === "step" || axis === "tokens") return axis === "step" ? p.step : p.tokens;
  const zero = axis === "time" ? r.started : t0;
  return p.t == null || zero == null ? null : (p.t - zero) / 3600;
};
export const xLabel = (axis: Axis) => (axis === "time" || axis === "clock" ? HOURS : axis);
export const xFmt = (axis: Axis) => (axis === "time" || axis === "clock" ? (v: number) => `${short(v)}h` : short);

/** Each run's bag phase on this axis, for every chart: one source (the run's schedule, placed by the server). */
export const bands = (s: State, colors: string[], axis: Axis): Band[] => s.runs.flatMap((r, i) => {
  if (!r.bagPhase) return [];
  const x = xOf(axis, r, clock0(s));
  return [{ from: x(r.bagPhase.from) ?? 0, to: x(r.bagPhase.to) ?? Infinity, label: bagLabel(r.schedule), color: colors[i]! }];
});

function trainSeries(runs: Run[], colors: string[], key: keyof TrainPoint, axis: Axis, smooth = 0): Series[] {
  return runs.flatMap((r, i) => {
    const x = xOf(axis, r), pts = r.train.filter((p) => x(p) != null);
    const xs = pts.map((p) => x(p)!), ys = pts.map((p) => p[key] as number | null), color = colors[i]!;
    if (!smooth) return [{ label: r.title, x: xs, y: ys, color }];
    return [{ label: `${r.title} (raw)`, x: xs, y: ys, color, width: 1, faint: true }, { label: r.title, x: xs, y: ema(ys, smooth), color }];
  });
}

const valSeries = (runs: Run[], colors: string[], axis: Axis): Series[] => runs.map((r, i) => {
  const x = xOf(axis, r), pts = r.val.filter((p) => x(p) != null);
  return { label: r.title, x: pts.map((p) => x(p)!), y: pts.map((p) => p.mean ?? null), color: colors[i]!, points: true };
});

/** Validation loss per data source: color = the source, line style = the run (the first listed, the one training, is solid). */
const RUN_DASH: (number[] | undefined)[] = [undefined, [6, 4], [2, 3], [8, 3, 2, 3]];
const sourceSeries = (runs: Run[], axis: Axis): Series[] => runs.flatMap((r, i) => {
  const x = xOf(axis, r), pts = r.val.filter((p) => x(p) != null), colors = sourceColors(r.sources);
  return r.sources.map((s) => ({ label: runs.length > 1 ? `${r.title} · ${s.name}` : s.name, row: s.name, col: i,
    x: pts.map((p) => x(p)!), y: pts.map((p) => (p[s.key] as number | undefined) ?? null), color: colors[s.key]!,
    dash: RUN_DASH[i % RUN_DASH.length], width: 1.3 }));
});

export const evalSeries = (runs: Run[], colors: string[], key: string, axis: Axis): Series[] => runs.map((r, i) => {
  const x = xOf(axis, r), pts = r.evals.filter((p) => x(p) != null);
  return { label: r.title, x: pts.map((p) => x(p)!), y: pts.map((p) => p.bench[key] ?? null), color: colors[i]!, points: true };
});

const gpuSeries = (s: State, fields: [keyof State["telemetry"][number], string][], scale = 1): Series[] => {
  const t0 = clock0(s);
  return fields.map(([f, label], i) => ({ label, x: s.telemetry.map((p) => (p.time - t0) / 3600),
    y: s.telemetry.map((p) => (p[f] == null ? null : (p[f] as number) * scale)), color: i ? "#8a8a8a" : "#4f8ff7",
    dash: i ? [4, 4] : undefined }));
};

const live = (list: Panel[]) => list.filter((p) => p.series.some((x) => x.y.some((v) => v != null)));

export function training(s: State, colors: string[], view: View): Panel[] {
  const runs = s.runs, clip = runs[0]?.args.clip, x = view.x, sm = view.smooth;
  return live([
    { title: "loss / train", x, y: LOSS, hint: "training loss per logging window (in a bag phase, the loss of predicting the " +
      "next bag's tokens); the faint line is unsmoothed", series: trainSeries(runs, colors, "loss", x, sm), tail: true },
    { title: "loss / validation", x, y: LOSS, hint: "held-out next-token loss, averaged over the data sources",
      series: valSeries(runs, colors, x), tail: true },
    { title: "loss / validation by source", x, y: LOSS, series: sourceSeries(runs, x), tail: true,
      cols: runs.length > 1 ? runs.map((r, i) => ({ label: r.title, color: colors[i]!, dash: RUN_DASH[i % RUN_DASH.length] })) : undefined },
    { title: "optim / learning rate", x, y: "learning rate", series: trainSeries(runs, colors, "lr", x) },
    { title: "optim / grad norm", sub: clip ? `before clipping at ${clip}` : undefined, x, y: "L2 norm",
      series: trainSeries(runs, colors, "gnorm", x, sm), tail: true },
    { title: "moe / max expert load", x, y: "busiest ÷ mean", hint: "tokens routed to the busiest expert ÷ the mean, worst layer",
      series: trainSeries(runs, colors, "moe", x, sm), tail: true },
  ]);
}

export function hardware(s: State, colors: string[], view: View): Panel[] {
  const runs = s.runs, x = view.x;
  return live([
    { title: "perf / tokens per second", x, y: "tokens / s", hint: "tokens read per second (a bag phase reads a bag per position)",
      series: trainSeries(runs, colors, "tokS", x) },
    { title: "perf / MFU", x, y: "fraction of peak", hint: "model FLOPs per second ÷ the GPU's dense bf16 peak",
      series: trainSeries(runs, colors, "mfu", x) },
    { title: "gpu / memory", x: "clock", y: "GiB", hint: "used by every process on the GPU (trainer and benchmark), and the total",
      series: gpuSeries(s, [["memUsed", "used"], ["memTotal", "total"]], 1 / 1024) },
    { title: "gpu / power", x: "clock", y: "watts", series: gpuSeries(s, [["power", "draw"], ["powerLimit", "cap"]]) },
    { title: "gpu / SM clock", x: "clock", y: "MHz", series: gpuSeries(s, [["smClock", "clock"], ["smClockMax", "max"]]) },
    { title: "gpu / temperature", x: "clock", y: "°C", series: gpuSeries(s, [["temp", "temperature"]]) },
    { title: "gpu / utilization", x: "clock", y: "% busy", hint: "share of time a kernel was running (nvidia-smi)",
      series: gpuSeries(s, [["util", "utilization"]]) },
  ]);
}

export function Controls({ view, setView, runs, colors }: { view: View; setView: (v: View) => void; runs: Run[]; colors: string[] }) {
  return (
    <div className="controls">
      <Seg options={["step", "tokens", "time"]} value={view.x} onChange={(x) => setView({ ...view, x: x as View["x"] })} />
      <Seg options={["linear", "log"]} value={view.log ? "log" : "linear"} onChange={(y) => setView({ ...view, log: y === "log" })} />
      <label className="smooth">smoothing
        <input type="range" min={0} max={0.99} step={0.01} value={view.smooth}
          onChange={(e) => setView({ ...view, smooth: Number(e.target.value) })} />
        <span className="num">{view.smooth ? view.smooth.toFixed(2) : "off"}</span>
      </label>
      {runs.length > 1 && runs.map((r, i) => (
        <span key={r.name} className="lentry"><span className="ldot" style={{ background: colors[i] }} />{r.title}</span>
      ))}
      <span className="muted hint">drag to zoom · double-click to reset</span>
    </div>
  );
}

function Seg({ options, value, onChange }: { options: string[]; value: string; onChange: (v: string) => void }) {
  return (
    <span className="seg">
      {options.map((o) => <button key={o} className={o === value ? "on" : ""} onClick={() => onChange(o)}>{o}</button>)}
    </span>
  );
}

export function Grid({ list, state, colors, view, theme }: { list: Panel[]; state: State; colors: string[]; view: View; theme: string }) {
  return (
    <div className="grid">
      {list.map((p) => (
        <Chart key={p.title} title={p.title} sub={p.sub} hint={p.hint} series={p.series} theme={theme} log={view.log} tail={p.tail}
          cols={p.cols} bands={bands(state, colors, p.x)} xName={p.x} xLabel={xLabel(p.x)} xFmt={xFmt(p.x)} yLabel={p.y} />
      ))}
    </div>
  );
}
