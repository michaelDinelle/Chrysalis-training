// The overview, in the order of Xiaomi's public MiMo-V2.6 RL dashboard: notices, run cards, benchmarks, the key
// training charts, then the batch composition.
import { useState } from "react";
import type { Run, State } from "../types.ts";
import { Chart, type Ref } from "./Chart.tsx";
import { Composition } from "./Composition.tsx";
import { ago, dur, fmt, int, local } from "./format.ts";
import { Controls, evalSeries, Grid, panels, type View, xFmt } from "./Metrics.tsx";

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

const BENCH: Record<string, { sub: (examples: number) => string; refs?: boolean }> = {
  CORE: { sub: (n) => `22 tasks${n > 0 ? `, ${n} examples each` : ""} · centered accuracy`, refs: true },
  "CORE answer loss": { sub: () => "loss on the correct answers · lower is better" },
};

export function Overview({ state, colors, view, setView, theme }: {
  state: State; colors: string[]; view: View; setView: (v: View) => void; theme: string;
}) {
  return (
    <>
      <Notices state={state} />
      {state.runs.map((r, i) => <RunCard key={r.name} r={r} color={colors[i]!} now={state.now} />)}
      <Benchmarks state={state} colors={colors} view={view} theme={theme} />
      <h2 className="section">training</h2>
      <Controls view={view} setView={setView} runs={state.runs} colors={colors} />
      <Grid list={panels(state, colors, view, false)} view={view} theme={theme} />
      <Composition runs={state.runs} colors={colors} />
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

function RunCard({ r, color, now }: { r: Run; color: string; now: number }) {
  const v = r.val.at(-1)?.mean ?? null, prev = r.val.at(-2), v0 = prev?.mean ?? null;
  const e = r.evals.at(-1), core = e?.bench.CORE ?? null, core0 = r.evals.at(-2)?.bench.CORE ?? null;
  const running = r.status === "running" || r.status === "stalled";
  const elapsed = r.started ? (running ? now : r.last) - r.started : null;
  return (
    <section className="card run">
      <div className="runhead">
        <span className="runname"><span className="dot" style={{ background: color }} />{r.title}</span>
        <span className={`status ${r.status}`}>{r.status}</span>
        <span className="big">step {int(r.step)}<span className="muted"> / {int(r.steps)}</span></span>
        <span className="num">{dur(elapsed)}</span>
        <span className="muted">
          started {local(r.started)}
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

function Benchmarks({ state, colors, view, theme }: { state: State; colors: string[]; view: View; theme: string }) {
  const evals = state.runs.flatMap((r) => r.evals);
  const keys = [...new Set(evals.flatMap((e) => Object.keys(e.bench)))];
  const cores = evals.map((e) => e.bench.CORE).filter((x): x is number => x != null);
  const live = state.runs.map((r) => r.evaluating).find((e) => e != null);
  return (
    <>
      <h2 className="section">benchmarks{live && (
        <span className="muted">scoring step {int(live.step)} now · {dur(state.now - live.started)} so far</span>
      )}</h2>
      {keys.length ? (
        <div className="grid">
          {keys.map((k) => (
            <Chart key={k} title={k} sub={BENCH[k]?.sub(evals.at(-1)?.examples ?? -1)} series={evalSeries(state.runs, colors, k, view)}
              xName={view.x} xFmt={xFmt(view)} theme={theme} delta
              refs={BENCH[k]?.refs ? refsFor(cores.length ? Math.max(...cores) : null) : []} />
          ))}
        </div>
      ) : (
        <div className="card muted">No benchmark results yet. Checkpoints are scored as the run trains (eval/core.py --watch).</div>
      )}
    </>
  );
}
