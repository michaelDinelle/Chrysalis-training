// The training and hardware charts. Every chart overlays the main runs, one colour each, like MiMo's pro and flash.
import type { Run, State, TrainPoint } from "../types.ts";
import { Chart, type Series } from "./Chart.tsx";
import { sourceColors } from "./Composition.tsx";
import { ema, short } from "./format.ts";

export type View = { x: "step" | "tokens" | "time"; log: boolean; smooth: number };
/** y: the axis title with its unit. hint: the longer explanation, shown as the title's tooltip. */
export type Panel = { title: string; sub?: string; hint?: string; y: string; series: Series[]; clock?: boolean; tail?: boolean };

const LOSS = "nats per token";
const CLOCK = "hours since start"; // GPU telemetry always runs on wall-clock time

type Pt = { step: number; tokens: number | null; t: number | null };
const xOf = (r: Run, view: View) => (p: Pt) =>
  view.x === "tokens" ? p.tokens : view.x === "time" ? (p.t == null || r.started == null ? null : (p.t - r.started) / 3600) : p.step;
export const xLabel = (view: View) => (view.x === "time" ? CLOCK : view.x);
export const xFmt = (view: View) => (view.x === "time" ? (v: number) => `${short(v)}h` : short);

function trainSeries(runs: Run[], colors: string[], key: keyof TrainPoint, view: View, smooth = false): Series[] {
  return runs.flatMap((r, i) => {
    const x = xOf(r, view), pts = r.train.filter((p) => x(p) != null);
    const xs = pts.map((p) => x(p)!), ys = pts.map((p) => p[key] as number | null), color = colors[i]!;
    if (!smooth || !view.smooth) return [{ label: r.title, x: xs, y: ys, color }];
    return [{ label: `${r.title} (raw)`, x: xs, y: ys, color, width: 1, faint: true }, { label: r.title, x: xs, y: ema(ys, view.smooth), color }];
  });
}

const valSeries = (runs: Run[], colors: string[], view: View): Series[] => runs.map((r, i) => {
  const x = xOf(r, view), pts = r.val.filter((p) => x(p) != null);
  return { label: r.title, x: pts.map((p) => x(p)!), y: pts.map((p) => p.mean ?? null), color: colors[i]!, points: true };
});

/** Validation loss per data source; with several runs, each run gets its own dash pattern. */
const sourceSeries = (runs: Run[], view: View): Series[] => runs.flatMap((r, i) => {
  const x = xOf(r, view), pts = r.val.filter((p) => x(p) != null), sources = r.mix?.sources ?? [];
  const colors = sourceColors(sources);
  return sources.map((s) => ({ label: runs.length > 1 ? `${r.title} · ${s.name}` : s.name, x: pts.map((p) => x(p)!),
    y: pts.map((p) => (p[s.key] as number | undefined) ?? null), color: colors[s.key]!, dash: i ? [6, 4] : undefined, width: 1.3 }));
});

export const evalSeries = (runs: Run[], colors: string[], key: string, view: View): Series[] => runs.map((r, i) => {
  const x = xOf(r, view), pts = r.evals.filter((p) => x(p) != null);
  return { label: r.title, x: pts.map((p) => x(p)!), y: pts.map((p) => p.bench[key] ?? null), color: colors[i]!, points: true };
});

// CORE's 22 tasks in the Mosaic Eval Gauntlet's categories (llm-foundry scripts/eval/yamls/eval_gauntlet_v0.1.yaml),
// the suite DCLM drew CORE from: world knowledge, commonsense reasoning, language understanding, symbolic problem
// solving, reading comprehension (short names here, full ones in the chart's tooltip).
const CATEGORIES: [string, string, string[]][] = [
  ["knowledge", "#4f8ff7", ["jeopardy", "bigbench_qa_wikidata", "arc_easy", "arc_challenge"]],
  ["commonsense", "#3fb950", ["copa", "commonsense_qa", "piqa", "openbook_qa"]],
  ["language", "#d2a8ff", ["lambada_openai", "hellaswag_zeroshot", "hellaswag", "winograd", "winogrande",
    "bigbench_language_identification"]],
  ["symbolic", "#e3b341", ["bigbench_dyck_languages", "agi_eval_lsat_ar", "bigbench_cs_algorithms",
    "bigbench_operators", "bigbench_repeat_copy_logic"]],
  ["reading", "#56d4bc", ["squad", "coqa", "boolq"]],
];

/** CORE per category: the mean centered accuracy of its tasks at each evaluation; each run gets its own dash. */
export const categorySeries = (runs: Run[], view: View): Series[] => runs.flatMap((r, i) => {
  const x = xOf(r, view), pts = r.evals.filter((p) => x(p) != null);
  return CATEGORIES.map(([name, color, tasks]) => ({
    label: runs.length > 1 ? `${r.title} · ${name}` : name, x: pts.map((p) => x(p)!), color, points: true,
    dash: i ? [6, 4] : undefined,
    y: pts.map((p) => (tasks.every((t) => p.tasks[t] != null) ? tasks.reduce((s, t) => s + p.tasks[t]!, 0) / tasks.length : null)),
  }));
});

const gpuSeries = (s: State, fields: [keyof State["telemetry"][number], string][], scale = 1): Series[] => {
  const t0 = Math.min(...s.runs.map((r) => r.started ?? Infinity), s.telemetry[0]?.time ?? Infinity);
  return fields.map(([f, label], i) => ({ label, x: s.telemetry.map((p) => (p.time - t0) / 3600),
    y: s.telemetry.map((p) => (p[f] == null ? null : (p[f] as number) * scale)), color: i ? "#8a8a8a" : "#4f8ff7",
    dash: i ? [4, 4] : undefined }));
};

const live = (list: Panel[]) => list.filter((p) => p.series.some((x) => x.y.some((v) => v != null)));

export function training(s: State, colors: string[], view: View): Panel[] {
  const runs = s.runs, clip = runs[0]?.args.clip;
  return live([
    { title: "loss / train", y: LOSS, hint: "training loss per logging window; the faint line is unsmoothed",
      series: trainSeries(runs, colors, "loss", view, true), tail: true },
    { title: "loss / validation", y: LOSS, hint: "held-out loss, averaged over the data sources",
      series: valSeries(runs, colors, view), tail: true },
    { title: "loss / validation by source", y: LOSS, series: sourceSeries(runs, view), tail: true },
    { title: "optim / learning rate", y: "learning rate", series: trainSeries(runs, colors, "lr", view) },
    { title: "optim / grad norm", sub: clip ? `before clipping at ${clip}` : undefined, y: "L2 norm",
      series: trainSeries(runs, colors, "gnorm", view, true), tail: true },
    { title: "moe / max expert load", y: "busiest ÷ mean", hint: "tokens routed to the busiest expert ÷ the mean, worst layer",
      series: trainSeries(runs, colors, "moe", view, true), tail: true },
  ]);
}

export function hardware(s: State, colors: string[], view: View): Panel[] {
  const runs = s.runs;
  return live([
    { title: "perf / tokens per second", y: "tokens / s", series: trainSeries(runs, colors, "tokS", view) },
    { title: "perf / MFU", y: "fraction of peak", hint: "model FLOPs per second ÷ the GPU's dense bf16 peak",
      series: trainSeries(runs, colors, "mfu", view) },
    { title: "gpu / memory", y: "GiB", hint: "used by every process on the GPU (trainer and benchmark), and the total",
      series: gpuSeries(s, [["memUsed", "used"], ["memTotal", "total"]], 1 / 1024), clock: true },
    { title: "gpu / power", y: "watts", series: gpuSeries(s, [["power", "draw"], ["powerLimit", "cap"]]), clock: true },
    { title: "gpu / SM clock", y: "MHz", series: gpuSeries(s, [["smClock", "clock"], ["smClockMax", "max"]]), clock: true },
    { title: "gpu / temperature", y: "°C", series: gpuSeries(s, [["temp", "temperature"]]), clock: true },
    { title: "gpu / utilization", y: "% busy", hint: "share of time a kernel was running (nvidia-smi)",
      series: gpuSeries(s, [["util", "utilization"]]), clock: true },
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

export function Grid({ list, view, theme }: { list: Panel[]; view: View; theme: string }) {
  return (
    <div className="grid">
      {list.map((p) => (
        <Chart key={p.title} title={p.title} sub={p.sub} hint={p.hint} series={p.series} theme={theme} log={view.log} tail={p.tail}
          xName={p.clock ? "clock" : view.x} xLabel={p.clock ? CLOCK : xLabel(view)} yLabel={p.y}
          xFmt={p.clock ? (v) => `${short(v)}h` : xFmt(view)} />
      ))}
    </div>
  );
}
