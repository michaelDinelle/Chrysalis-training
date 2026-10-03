// The whole dashboard on one page, in the order of Xiaomi's public MiMo-V2.6 RL dashboard: notices, run cards,
// benchmarks, training and hardware charts, the batch composition, then each run's setup.
import { useState } from "react";
import type { Run, State } from "../types.ts";
import { Chart, type Ref } from "./Chart.tsx";
import { bands, Controls, evalSeries, Grid, hardware, training, type View, xFmt, xLabel } from "./Charts.tsx";
import { Composition } from "./Composition.tsx";
import { ago, dur, fmt, int, local } from "./format.ts";
import { Setup } from "./Setup.tsx";

// CORE of the GPT-2 models (measured) and the GPT-3 models (estimated from the six tasks the GPT-3 paper shares with
// CORE), from nanochat's miniseries v1: https://github.com/karpathy/nanochat/discussions/420
const CORE_REFS: [string, number][] = [
  ["GPT-2 Small", 0.114], ["GPT-3 Small (est.)", 0.148], ["GPT-2 Medium", 0.185], ["GPT-2 Large", 0.215],
  ["GPT-3 Medium (est.)", 0.216], ["GPT-2 XL", 0.257], ["GPT-3 Large (est.)", 0.266], ["GPT-3 XL (est.)", 0.291],
  ["GPT-3 2.7B (est.)", 0.329], ["GPT-3 6.7B (est.)", 0.361], ["GPT-3 13B (est.)", 0.385], ["GPT-3 175B (est.)", 0.427],
];

/** The nearest reference model at or below the best score so far, and the next one above it. */
const refsFor = (best: number | null): Ref[] => {
  const below = CORE_REFS.filter(([, y]) => best != null && y <= best).at(-1);
  const above = CORE_REFS.find(([, y]) => best == null || y > best);
  return [below, above].filter((r) => r != null).map(([label, y]) => ({ label, y }));
};

const BENCH: Record<string, { sub: (examples: number) => string; hint: string; y: string; core?: boolean }> = {
  CORE: { sub: (n) => `22 tasks${n > 0 ? ` × ${n}` : ", fixed few-shot examples"}`, y: "centered accuracy", core: true,
    hint: "DCLM's 22-task suite, each task's few-shot examples fixed and computed once (the standard draws them per question and reads lower); 0 = chance, 1 = perfect; higher is better" },
  "CORE answer loss": { sub: () => "lower is better", y: "nats per token",
    hint: "loss on the correct answers of the same 22 tasks; moves smoothly even while accuracy is near chance" },
  MMLU: { sub: () => "57 subjects, 0-shot", y: "accuracy",
    hint: "the answer whose text the model finds likeliest, of 4; chance is 0.25; higher is better" },
  "MMLU bits per byte": { sub: () => "lower is better", y: "bits per byte",
    hint: "loss on the correct answer's text, per byte; moves while accuracy is still near chance" },
  "GSM8K bits per byte": { sub: () => "lower is better", y: "bits per byte",
    hint: "loss on the reference step-by-step solutions to grade-school math problems, per byte" },
  "MATH bits per byte": { sub: () => "lower is better", y: "bits per byte",
    hint: "loss on the reference solutions to competition math problems, per byte" },
  "HumanEval bits per byte": { sub: () => "lower is better", y: "bits per byte",
    hint: "loss on the reference Python solutions to 164 programming problems, per byte" },
  Passkey: { sub: () => "1K–4K tokens", y: "accuracy",
    hint: "recalling a number hidden at a random depth in filler text: a check on the attention layers; higher is better" },
};

export function Overview({ state, colors, view, setView, theme }: {
  state: State; colors: string[]; view: View; setView: (v: View) => void; theme: string;
}) {
  return (
    <>
      <Notices state={state} />
      {state.runs.map((r, i) => <RunCard key={r.name} r={r} color={state.runs.length > 1 ? colors[i]! : null} now={state.now} />)}
      <Benchmarks state={state} colors={colors} view={view} theme={theme} />
      <h2 className="section">training</h2>
      <Controls view={view} setView={setView} runs={state.runs} colors={colors} />
      <Grid list={training(state, colors, view)} state={state} colors={colors} view={view} theme={theme} />
      <h2 className="section">throughput and hardware</h2>
      <Grid list={hardware(state, colors, view)} state={state} colors={colors} view={view} theme={theme} />
      <Composition runs={state.runs} colors={colors} />
      <Setup runs={state.runs} />
    </>
  );
}

function Notices({ state }: { state: State }) {
  const [all, setAll] = useState(false);
  const list = all ? state.notices : state.notices.slice(0, 6);
  return (
    <section className="card">
      <h3>notices</h3>
      {list.map((n, i) => (
        <div className="notice" key={i}>
          <span className="ago">{ago(n.time, state.now)}</span>
          <span className={`lvl-${n.level}`}>{state.runs.length > 1 && <span className="muted">{n.run} · </span>}{n.text}</span>
        </div>
      ))}
      {!state.notices.length && <div className="ago">none</div>}
      {state.notices.length > 6 && (
        <button className="more" onClick={() => setAll(!all)}>{all ? "show fewer" : `show all ${state.notices.length}`}</button>
      )}
    </section>
  );
}

/** The dot shows the run's status; with several runs, a swatch in its chart colour tells the lines apart. */
function RunCard({ r, color, now }: { r: Run; color: string | null; now: number }) {
  const v = r.val.at(-1)?.mean ?? null, prev = r.val.at(-2), v0 = prev?.mean ?? null;
  const e = r.evals.at(-1), core = e?.bench.CORE ?? null, core0 = r.evals.at(-2)?.bench.CORE ?? null;
  const running = r.status === "running" || r.status === "stalled";
  const elapsed = r.started ? (running ? now : r.last) - r.started : null;
  return (
    <section className="card run">
      <div className="runhead">
        <span className="runname">
          <span className={`dot ${r.status}`} title={r.status} />{color && <span className="swatch" style={{ background: color }} />}{r.title}
        </span>
        <span className={`status ${r.status}`}>{r.status}</span>
        <span className="big">step {int(r.step)}<span className="muted"> / {int(r.steps)}</span></span>
        <span className="num">{dur(elapsed)}</span>
        <span className="muted">
          started {local(r.started)}
          {running && r.step < r.schedule.bagEnd && ` · bag phase until step ${int(r.schedule.bagEnd)}`}
          {running && r.eta ? ` · training ends ~${local(now + r.eta)}` : r.status === "done" ? ` · finished ${local(r.last)}` : ""}
        </span>
      </div>
      <div className="tiles">
        <Tile label={prev ? `val loss · Δ vs step ${int(prev.step)}` : "val loss"} value={fmt(v, 4)}
          d={v != null && v0 != null ? v - v0 : null} />
        <Tile label={e ? `CORE · step ${int(e.step)}` : "CORE"} value={fmt(core, 4)} d={core != null && core0 != null ? core - core0 : null} />
        <Tile label={`tokens · step ${int(r.step)}`} value={fmt(r.tokens)} />
        <Tile label="tokens · total" value={fmt(r.target)} />
        <Tile label="throughput" value={`${fmt(r.tokS)} tok/s`} />
        <Tile label="cost so far" value={`$${r.cost.toFixed(2)}`} />
      </div>
    </section>
  );
}

function Tile({ label, value, d }: { label: string; value: string; d?: number | null }) {
  return (
    <div className="tile">
      <div className="lab">{label}</div>
      <div className="v">{value}{d != null && d !== 0 && <span className="ldelta">{d > 0 ? "▲" : "▼"}{Math.abs(d).toFixed(4)}</span>}</div>
    </div>
  );
}

/** Steps whose evaluation ran but produced no score for this benchmark (e.g. a non-finite value), for the header. */
const unscored = (evals: State["runs"][number]["evals"], key: string) => {
  const steps = evals.filter((e) => e.bench[key] == null && Object.values(e.bench).some((v) => v != null)).map((e) => int(e.step));
  return steps.length ? ` · no score at step ${steps.join(", ")}` : "";
};

function Benchmarks({ state, colors, view, theme }: { state: State; colors: string[]; view: View; theme: string }) {
  const evals = state.runs.flatMap((r) => r.evals);
  const keys = [...new Set(evals.flatMap((e) => Object.keys(e.bench)))].filter((k) => k in BENCH);
  const cores = evals.map((e) => e.bench.CORE).filter((x): x is number => x != null);
  const now = Math.max(...state.runs.map((r) => (view.x === "tokens" ? r.tokens : view.x === "step" ? r.step
    : r.started ? (r.last - r.started) / 3600 : 0))); // the axis reaches the present, not just the last score
  const live = state.runs.map((r) => r.evaluating).find((e) => e != null);
  return (
    <>
      <h2 className="section">benchmarks{live && (
        <span className="muted">scoring step {int(live.step)} now · {dur(state.now - live.started)} so far</span>
      )}</h2>
      {keys.length ? (
        <div className="grid">
          {keys.map((k) => (
            <Chart key={k} title={k} sub={(BENCH[k]?.sub(evals.at(-1)?.examples ?? -1) ?? "") + unscored(evals, k)} hint={BENCH[k]?.hint}
              series={evalSeries(state.runs, colors, k, view.x)} xName={view.x} xLabel={xLabel(view.x)} yLabel={BENCH[k]?.y ?? k}
              xFmt={xFmt(view.x)} bands={bands(state, colors, view.x)} theme={theme} delta xMax={now} zero={BENCH[k]?.core}
              refs={BENCH[k]?.core ? refsFor(cores.length ? Math.max(...cores) : null) : []} />
          ))}
        </div>
      ) : (
        <div className="card muted">No benchmark results yet. Checkpoints are scored as the run trains (eval/follow.py RUN on the Mac).</div>
      )}
    </>
  );
}
