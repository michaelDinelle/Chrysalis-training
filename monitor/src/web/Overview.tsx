import type { RunSummary, State } from "../types.ts";
import { ago, dur, fmt, utc } from "./format.ts";

export function Overview({ state }: { state: State }) {
  const shown = state.runs.filter((r) => r.status === "running" || r.status === "stalled" || r.name === state.selected);
  const others = state.runs.filter((r) => !shown.includes(r));
  const bench = state.runs.filter((r) => Object.keys(r.benchmarks).length);
  return (
    <>
      <section className="card">
        <h3>notices</h3>
        {(state.notices ?? []).slice(0, 12).map((n, i) => (
          <div className="notice" key={i}>
            <span className="ago">{ago(n.time, state.now)}</span>
            <span className={`lvl-${n.level}`}>{n.text}</span>
          </div>
        ))}
        {!state.notices?.length && <div className="ago">none</div>}
      </section>

      {shown.map((r) => <RunCard key={r.name} r={r} now={state.now} />)}

      <section className="card">
        <h3>benchmarks</h3>
        {bench.length ? (
          <table>
            <thead><tr><th>run</th><th>CORE (centred accuracy)</th><th>answer loss (lower is better)</th></tr></thead>
            <tbody>{bench.map((r) => (
              <tr key={r.name}><td className="l">{r.name}</td><td>{fmt(r.benchmarks.CORE, 4)}</td>
                <td>{fmt(r.benchmarks["answer loss"], 4)}</td></tr>
            ))}</tbody>
          </table>
        ) : <div className="ago">none yet: the CORE evaluation runs when a run finishes</div>}
      </section>

      <section className="card">
        <h3>other runs</h3>
        {others.length ? (
          <table>
            <thead><tr><th>run</th><th>status</th><th>step</th><th>tokens</th><th>train loss</th><th>validation</th><th>last update</th></tr></thead>
            <tbody>{others.map((r) => (
              <tr key={r.name}>
                <td className="l"><span className={`dot ${r.status}`} />{r.name}</td><td className="l muted">{r.status}</td>
                <td>{r.step}/{r.steps}</td><td>{fmt(r.tokens)}</td><td>{fmt(r.loss, 4)}</td><td>{fmt(r.val, 4)}</td>
                <td className="l muted">{ago(r.last, state.now)}</td>
              </tr>
            ))}</tbody>
          </table>
        ) : <div className="ago">none</div>}
      </section>

      <section className="card">
        <h3>feed <span className="muted">· {state.selected}</span></h3>
        <div className="feed">
          {(state.feed ?? []).slice(0, 40).map((f, i) => (
            <div key={i}><span className="ago">{ago(f.t, state.now)}</span><span className="txt">{f.text}</span></div>
          ))}
        </div>
      </section>
    </>
  );
}

function RunCard({ r, now }: { r: RunSummary; now: number }) {
  const pct = r.steps ? `${((100 * r.step) / r.steps).toFixed(1)}%` : "";
  return (
    <section className="card">
      <div className="runhead">
        <span className="runname"><span className={`dot ${r.status}`} />{r.name}</span>
        <span className="muted">{r.status}</span>
        <span className="big">step {r.step.toLocaleString()} / {r.steps.toLocaleString()}</span>
        <span className="muted">{pct}</span>
        <span className="num">{dur(r.elapsed)}</span>
        <span className="muted">
          started {utc(r.started)}{r.eta ? ` · ETA ${dur(r.eta)} (${utc(now + r.eta)})` : ""}
        </span>
      </div>
      <div className="tiles">
        <Tile label="train loss · Δ vs step 0" value={fmt(r.loss, 4)} delta={[r.loss, r.loss0]} />
        <Tile label="validation loss · Δ vs first" value={fmt(r.val, 4)} delta={[r.val, r.val0]} />
        <Tile label="tokens · seen / target" value={`${fmt(r.tokens)} / ${fmt(r.target)}`} />
        <Tile label="tokens per second" value={fmt(r.tokS)} />
        <Tile label="MFU (bf16 peak)" value={fmt(r.mfu, 3)} />
        <Tile label="GPU time · cost so far" value={`${r.gpuHours.toFixed(2)}h · $${r.cost.toFixed(2)}`} />
        <Tile label="MoE max load (max ÷ mean)" value={fmt(r.moe, 2)} />
        <Tile label="peak GPU memory" value={`${fmt(r.mem, 1)} GB`} />
        <Tile label="params · active non-embedding" value={`${fmt(r.params)} · ${fmt(r.active)}`} />
        <Tile label="batch · sequence" value={`${fmt(r.batch)} · ${r.seq ?? "—"}`} />
        <Tile label="skipped updates" value={String(r.skipped)} />
      </div>
    </section>
  );
}

function Tile({ label, value, delta }: { label: string; value: string; delta?: [number | null, number | null] }) {
  const [a, b] = delta ?? [null, null];
  return (
    <div className="tile">
      <div className="lab">{label}</div>
      <div className="v">
        {value}{" "}
        {a != null && b != null && (
          <span className={a <= b ? "down" : "up"}>{a <= b ? "▼" : "▲"}{Math.abs(a - b).toFixed(3)}</span>
        )}
      </div>
    </div>
  );
}
