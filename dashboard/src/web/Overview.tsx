import { useState } from "react";
import type { Run, State } from "./format.ts";
import { Chart } from "./Chart.tsx";
import { bands, Controls, evalSeries, Grid, hardware, training, type View, xFmt, xLabel } from "./Charts.tsx";
import { Composition } from "./Composition.tsx";
import { ago, dur, fmt, int, local } from "./format.ts";
import { Setup } from "./Setup.tsx";
import { paramLabel } from "../types.ts";

const BENCH: Record<string, { sub: string; hint: string; y: string }> = {
  CORE: { sub: "22 tasks, higher is better", y: "centered accuracy",
    hint: "Chance-adjusted accuracy averaged across 22 tasks with examples drawn per question. Zero is chance and one is perfect." },
  "MMLU bits per byte": { sub: "lower is better", y: "bits per byte",
    hint: "loss on the correct answer's text, per byte; moves while accuracy is still near chance" },
  "GSM8K bits per byte": { sub: "lower is better", y: "bits per byte",
    hint: "loss on the reference step-by-step solutions to grade-school math problems, per byte" },
  "MATH bits per byte": { sub: "lower is better", y: "bits per byte",
    hint: "loss on the reference solutions to competition math problems, per byte" },
  "HumanEval bits per byte": { sub: "lower is better", y: "bits per byte",
    hint: "loss on the reference Python solutions to 164 programming problems, per byte" },
  "Validation bits per byte": { sub: "lower is better", y: "bits per byte",
    hint: "loss on held-out rows from every training source, per byte; the mean over sources" },
};

export function Overview({ state, view, setView, theme }: {
  state: State; view: View; setView: (v: View) => void; theme: string;
}) {
  return (
    <>
      <Notices state={state} />
      {state.runs.map((r) => <RunCard key={r.name} r={r} champion={state.champion === r.name} now={state.now} />)}
      <Benchmarks state={state} view={view} theme={theme} />
      <h2 className="section">training</h2>
      <Controls view={view} setView={setView} runs={state.runs} />
      <Grid list={training(state, view)} state={state} view={view} theme={theme} />
      <h2 className="section">throughput and hardware</h2>
      <Grid list={hardware(state, view)} state={state} view={view} theme={theme} />
      <Composition runs={state.runs} />
      <Setup runs={state.runs} />
    </>
  );
}

function Notices({ state }: { state: State }) {
  const [all, setAll] = useState(false);
  const list = all ? state.notices : state.notices.slice(0, 2);
  const labels = new Map(state.runs.map(r=>[r.title,r]));
  return (
    <section className="card">
      <h3>notices</h3>
      {list.map((n, i) => (
        <div className="notice" key={i}>
          <span className="ago">{ago(n.time, state.now)}</span>
          <span className={`lvl-${n.level}`}><span className="num" title={n.run} style={{color:labels.get(n.run)?.color}}>{labels.get(n.run)?.label??n.run}</span> · {n.text}</span>
        </div>
      ))}
      {!state.notices.length && <div className="ago">none</div>}
      {state.notices.length > 2 && (
        <button className="more" onClick={() => setAll(!all)}>{all ? "show fewer" : `show all ${state.notices.length}`}</button>
      )}
    </section>
  );
}

function RunCard({ r, now, champion }: { r: Run; champion: boolean; now: number }) {
  const v = r.val.at(-1)?.mean ?? null, prev = r.val.at(-2), v0 = prev?.mean ?? null;
  const e = r.evals.at(-1), core = e?.bench.CORE ?? null, core0 = r.evals.at(-2)?.bench.CORE ?? null;
  const final=e?.bench["Validation bits per byte"];
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const remove = async () => {
    if (!window.confirm("Permanently delete run " + r.name + "?\n\n" +
      "This stops its training or evaluation and removes its logs, source snapshot, weights and scores from this rental. " +
      "Shared inputs and other runs stay.\n\n" +
      (champion ? "This is the current champion. " : "") +
      "If champion, the previous surviving winner takes its place, or there will be no champion. This cannot be undone.")) return;
    setBusy(true);
    setError("");
    try {
      const res = await fetch("/api/runs/" + encodeURIComponent(r.name),
        { method: "DELETE", headers: { "X-Confirm-Run": r.name, "If-Match": '"' + r.deletionKey + '"' } });
      if (res.status !== 204) throw new Error((await res.text()) || "Deletion failed.");
      window.location.reload();
    } catch (e) {
      setError(String(e));
      setBusy(false);
    }
  };
  const running = r.status === "running";
  const elapsed = r.started ? (running ? now : r.last) - r.started : null;
  return (
    <section className="card run">
      <div className="runhead">
        <span className="runname">
          <span className="swatch" style={{ background: r.color }} />Chrysalis {r.revision??""} · {r.name}
        </span>
        <span className={`status ${r.status}`}>{r.status}{champion && " · champion"}</span>
        <span className="big">step {int(r.step)}{r.steps>r.step && <span className="muted"> / {int(r.steps)}</span>}</span>
        <span className="num">{dur(elapsed)}</span>
        <span className="muted">
          started {local(r.started)}
          {running && !r.args.recipe?.CH_HANDOFF && r.step < r.schedule.bagEnd && ` · bag phase until step ${int(r.schedule.bagEnd)}`}
          {running && r.eta ? ` · training ends ~${local(now + r.eta)}` : r.status === "done" ? ` · finished ${local(r.last)}` : ""}
        </span>
        <button className="trash" disabled={busy} onClick={remove}
          aria-label={"Delete run " + r.name} title={"Delete run " + r.name}>
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
            strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7" />
          </svg>
        </button>
      </div>
      {!!r.params && <div className="capacity" aria-label="Model size">
        <span><b>{paramLabel(r.params)}</b> stored</span>
        {!!r.active && <span title="Block parameters per token, counting each repeated pass. Excludes lookup tables and the output head.">
          <b>{paramLabel(r.active)}</b> {r.args.recipe?.CH_GROUP?"avg. active / position":"active per token"} <small>(blocks)</small>
        </span>}
        {!!r.config.moe_experts && !!r.config.moe_topk &&
          <span>MoE <b>{r.config.moe_topk} of {r.config.moe_experts}</b> experts</span>}
        {!!r.blockUse?.extra && <span title="Repeated work is already included in the active count. Weights are shared.">
          {r.args.recipe.CH_ADAPT_DEPTH ? <>Second pass <b>{Math.round(100*r.blockUse.share)}%</b></> : <>Loop <b>×{r.blockUse.passes}</b></>} · layers {1+(r.args.recipe.CH_FROM??1)}–{r.args.recipe.CH_TO??r.config.layers-1}
        </span>}
      </div>}
      {busy && <div role="status" className="muted">Deleting {r.name}… Waiting for the current operation to finish safely.</div>}
      {error && <div role="alert" className="lvl-alert">{error}</div>}
      <div className="tiles">
        {final!=null ? <Tile label="final validation · BPB" value={fmt(final,5)} /> :
          <Tile label={prev ? `val loss · Δ vs step ${int(prev.step)}` : "val loss"} value={fmt(v,4)}
            d={v!=null && v0!=null?v-v0:null} />}
        <Tile label={e ? `CORE · step ${int(e.step)}` : "CORE"} value={fmt(core, 4)} d={core != null && core0 != null ? core - core0 : null} />
        <Tile label={running ? "tokens seen" : "tokens · total"} value={fmt(r.tokens)} />
        {r.target > 0 && r.target !== r.tokens && <Tile label="token target" value={fmt(r.target)} />}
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

const unscored = (r: Run, key: string) => {
  const steps = r.evals.filter((e) => e.bench[key] == null && Object.values(e.bench).some((v) => v != null)).map((e) => int(e.step));
  return steps.length ? ` · ${r.label} no score at step ${steps.join(", ")}` : "";
};

function Benchmarks({ state, view, theme }: { state: State; view: View; theme: string }) {
  const evals = state.runs.flatMap((r) => r.evals);
  const keys = [...new Set(evals.flatMap((e) => Object.keys(e.bench)))].filter((k) => k in BENCH);
  const ref = state.reference;
  const now = Math.max(...state.runs.map((r) => (view.x === "tokens" ? r.tokens : view.x === "step" ? r.step
    : r.started ? (r.last - r.started) / 3600 : 0)));
  const live = state.runs.filter((r) => r.evaluating);
  return (
    <>
      <h2 className="section">benchmarks{ref && !Object.keys(ref.bench).length && (
        <span className="muted">Reference hidden because GPU or training time differs</span>
      )}{live.map((r) => (
        <span key={r.name} className="muted">{r.label} scoring step {int(r.evaluating!.step)} now · {dur(state.now - r.evaluating!.started)} so far</span>
      ))}</h2>
      {keys.length ? (
        <div className="grid">
          {keys.map((k) => (
            <Chart key={k} title={k} sub={(BENCH[k]?.sub ?? "") + state.runs.map((r) => unscored(r, k)).join("")} hint={BENCH[k]?.hint}
              series={evalSeries(state.runs, k, view.x, ref)} xName={view.x} xLabel={xLabel(view.x)} yLabel={BENCH[k]?.y ?? k}
              xFmt={xFmt(view.x)} bands={bands(state, view.x)} theme={theme} delta xMax={now}
              refs={!ref?.curve && ref?.bench[k] != null ? [{ label: `${ref.label} · ${dur(ref.train_s)}`, y: ref.bench[k] }] : []} />
          ))}
        </div>
      ) : (
        <div className="card muted">No benchmark results yet. The rental GPU scores the final checkpoint after training.</div>
      )}
    </>
  );
}
