import { bagLabel, type Pt, type TrainPoint } from "../types.ts";
import { type Band, Chart, type Col, type Series } from "./Chart.tsx";
import { sourceColors } from "./Composition.tsx";
import { type Run, type State, ema, short } from "./format.ts";

export type View = { x: "step" | "tokens" | "time"; log: boolean; smooth: number };
export type Axis = View["x"] | "clock";
export type Panel = { title: string; sub?: string; hint?: string; x: Axis; y: string; series: Series[]; tail?: boolean;
  cols?: Col[] };

const LOSS = "nats per token";
const HOURS = "hours since start";

const clock0 = (s: State) => Math.min(...s.runs.map((r) => r.started ?? Infinity), s.telemetry[0]?.time ?? Infinity);

const xOf = (axis: Axis, r: Run, t0 = 0) => (p: Pt) => {
  if (axis === "step" || axis === "tokens") return axis === "step" ? p.step : p.tokens;
  const zero = axis === "time" ? r.started : t0;
  return p.t == null || zero == null ? null : (p.t - zero) / 3600;
};
export const xLabel = (axis: Axis) => (axis === "time" || axis === "clock" ? HOURS : axis);
export const xFmt = (axis: Axis) => (axis === "time" || axis === "clock" ? (v: number) => `${short(v)}h` : short);

export const bands = (s: State, axis: Axis): Band[] => s.runs.flatMap((r) => {
  const x = xOf(axis, r, clock0(s));
  const events = r.transitions ?? [];
  if (!events.length) return r.bagPhase ? [{
    from: x(r.bagPhase.from) ?? 0, to: x(r.bagPhase.to) ?? Infinity, label: bagLabel(r.schedule),
    short: "Bags", color: r.color, id: r.name, title: r.label,
  }] : [];
  const end = r.status === "running" ? Infinity : x({ step:r.step, tokens:r.tokens, t:r.last }) ?? Infinity;
  return events.map((e, i) => ({
    from: x(e) ?? 0, to: events[i + 1] ? x(events[i + 1]!) ?? end : end,
    label:e.label, short:e.short, color:r.color, id:r.name,
    title:`${r.label} · step ${e.step.toLocaleString()} · ${e.label}`,
  }));
});

function trainSeries(runs: Run[], key: keyof TrainPoint, axis: Axis, smooth = 0): Series[] {
  return runs.flatMap((r) => {
    const x = xOf(axis, r), pts = r.train.filter((p) => x(p) != null);
    const xs = pts.map((p) => x(p)!), ys = pts.map((p) => p[key] as number | null), color = r.color;
    if (!smooth) return [{ run: r, label: r.label, x: xs, y: ys, color }];
    return [{ run: r, label: `${r.label} (raw)`, x: xs, y: ys, color, width: 1, faint: true }, { run: r, label: r.label, x: xs, y: ema(ys, smooth), color }];
  });
}

const valSeries = (runs: Run[], axis: Axis): Series[] => runs.map((r) => {
  const x = xOf(axis, r), pts = r.val.filter((p) => x(p) != null);
  return { run: r, label: r.label, x: pts.map((p) => x(p)!), y: pts.map((p) => p.mean ?? null), color: r.color, points: true };
});

const sourceSeries = (runs: Run[], axis: Axis): Series[] => runs.flatMap((r) => {
  const x = xOf(axis, r), pts = r.val.filter((p) => x(p) != null), colors = sourceColors(r.sources);
  return r.sources.map((s) => ({ label: s.name, run: r, row: s.name,
    x: pts.map((p) => x(p)!), y: pts.map((p) => (p[s.key] as number | undefined) ?? null), color: colors[s.key]!,
    dash: r.dash, width: 1.3 }));
});

export function evalSeries(runs:Run[],key:string,axis:Axis,ref?:State["reference"]): Series[] {
  const lines:Series[]=runs.map((r) => {
  const x = xOf(axis, r), pts = r.evals.filter((p) => x(p) != null);
  return { run: r, label: r.label, x: pts.map((p) => x(p)!), y: pts.map((p) => p.bench[key] ?? null), color: r.color, points: true };
  });
  if(ref?.curve?.length)lines.push({label:ref.label,color:"#858e9c",dash:[2,5],points:true,
    x:ref.curve.map(p=>axis==="step"?p.step:axis==="tokens"?p.tokens:p.seconds/3600),
    y:ref.curve.map(p=>p.bench[key]??null)});
  return lines;
}

const gpuSeries = (s: State, fields: [keyof State["telemetry"][number], string][], scale = 1): Series[] => {
  const t0 = clock0(s);
  return fields.map(([f, label], i) => ({ label, x: s.telemetry.map((p) => (p.time - t0) / 3600),
    y: s.telemetry.map((p) => (p[f] == null ? null : (p[f] as number) * scale)), color: i ? "#8a8a8a" : "#4f8ff7",
    dash: i ? [4, 4] : undefined }));
};

const live = (list: Panel[]) => list.filter((p) => p.series.some((x) => x.y.some((v) => v != null)));

export function training(s: State, view: View): Panel[] {
  const runs = s.runs, x = view.x, sm = view.smooth;
  const clip = runs.every((r) => r.args.clip === runs[0]?.args.clip) ? runs[0]?.args.clip : null;
  return live([
    { title: "loss / train", x, y: LOSS, hint: "training loss per logging window (in a bag phase, the loss of predicting the " +
      "next bag's tokens); the faint line is unsmoothed", series: trainSeries(runs, "loss", x, sm), tail: true },
    { title: "loss / validation", x, y: LOSS, hint: "held-out next-token loss, averaged over the data sources",
      series: valSeries(runs, x), tail: true },
    { title: "loss / validation by source", x, y: LOSS, series: sourceSeries(runs, x), tail: true,
      cols: runs },
    { title: "optim / learning rate", x, y: "learning rate", series: trainSeries(runs, "lr", x) },
    { title: "optim / grad norm", sub: clip ? `before clipping at ${clip}` : undefined, x, y: "L2 norm",
      series: trainSeries(runs, "gnorm", x, sm), tail: true },
    { title: "moe / max expert load", x, y: "busiest ÷ mean", hint: "tokens routed to the busiest expert ÷ the mean, worst layer",
      series: trainSeries(runs, "moe", x, sm), tail: true },
  ]);
}

export function hardware(s: State, view: View): Panel[] {
  const runs = s.runs, x = view.x;
  return live([
    { title: "perf / tokens per second", x, y: "tokens / s", hint: "tokens read per second (a bag phase reads a bag per position)",
      series: trainSeries(runs, "tokS", x) },
    { title: "perf / MFU", x, y: "fraction of peak", hint: "model FLOPs per second ÷ the GPU's dense bf16 peak",
      series: trainSeries(runs, "mfu", x) },
    { title: "rental GPU / memory", x: "clock", y: "GiB", hint: "used by every process on the GPU (trainer and benchmark), and the total",
      series: gpuSeries(s, [["memUsed", "used"], ["memTotal", "total"]], 1 / 1024) },
    { title: "rental GPU / power", x: "clock", y: "watts", series: gpuSeries(s, [["power", "draw"], ["powerLimit", "cap"]]) },
    { title: "rental GPU / SM clock", x: "clock", y: "MHz", series: gpuSeries(s, [["smClock", "clock"], ["smClockMax", "max"]]) },
    { title: "rental GPU / temperature", x: "clock", y: "°C", series: gpuSeries(s, [["temp", "temperature"]]) },
    { title: "rental GPU / utilization", x: "clock", y: "% busy", hint: "share of time a kernel was running (nvidia-smi)",
      series: gpuSeries(s, [["util", "utilization"]]) },
  ]);
}

export function Controls({ view, setView, runs }: { view: View; setView: (v: View) => void; runs: Run[] }) {
  return (
    <div className="controls">
      <Seg options={["step", "tokens", "time"]} value={view.x} onChange={(x) => setView({ ...view, x: x as View["x"] })} />
      <Seg options={["linear", "log"]} value={view.log ? "log" : "linear"} onChange={(y) => setView({ ...view, log: y === "log" })} />
      <label className="smooth">smoothing
        <input type="range" min={0} max={0.99} step={0.01} value={view.smooth}
          onChange={(e) => setView({ ...view, smooth: Number(e.target.value) })} />
        <span className="num">{view.smooth ? view.smooth.toFixed(2) : "off"}</span>
      </label>
      {runs.map((r) => (
        <span key={r.name} className="lentry" title={r.title}><span className="ldot" style={{ background: r.color }} />{r.label}</span>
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

export function Grid({ list, state, view, theme }: { list: Panel[]; state: State; view: View; theme: string }) {
  return (
    <div className="grid">
      {list.map((p) => (
        <Chart key={p.title} title={p.title} sub={p.sub} hint={p.hint} series={p.series} theme={theme} log={view.log} tail={p.tail}
          cols={p.cols} bands={p.x === "clock" ? [] : bands(state, p.x)} xName={p.x} xLabel={xLabel(p.x)} xFmt={xFmt(p.x)} yLabel={p.y} />
      ))}
    </div>
  );
}
