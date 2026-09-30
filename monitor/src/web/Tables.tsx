import type { State } from "../types.ts";
import { fmt } from "./format.ts";

export function DataMix({ state }: { state: State }) {
  const d = state.data;
  return (
    <section className="card">
      <h3>data mix <span className="muted">· {state.selected}</span></h3>
      {d && (
        <>
          <div className="muted sub">decay-phase mix from step {d.decayStart.toLocaleString()} · now at step {d.step.toLocaleString()}</div>
          <table>
            <thead><tr><th>source</th><th>stable mix</th><th>decay mix</th><th>pool (train tokens)</th><th>drawn so far</th><th>epochs</th><th>validation loss</th></tr></thead>
            <tbody>{d.rows.map((r) => (
              <tr key={r.source}>
                <td className="l">{r.source}</td><td>{(100 * r.stable).toFixed(1)}%</td><td>{(100 * r.decay).toFixed(1)}%</td>
                <td>{fmt(r.pool)}</td><td>{fmt(r.drawn, 0)}</td><td>{r.epochs == null ? "—" : r.epochs.toFixed(2)}</td><td>{fmt(r.val, 4)}</td>
              </tr>
            ))}</tbody>
          </table>
        </>
      )}
    </section>
  );
}

export function About({ state }: { state: State }) {
  return (
    <>
      <section className="card">
        <h3>run configuration <span className="muted">· {state.selected}</span></h3>
        <pre>{JSON.stringify(state.about ?? {}, null, 2)}</pre>
      </section>
      <section className="card">
        <h3>how this page works</h3>
        <pre>{`A read-only view of runs/*/log.jsonl, refreshed every 5 s by monitor/src/server.ts (Bun) on the GPU box.
Notices: trainer events (start, resume, decay phase, skipped updates, preemption, finish), automatic alerts
(non-finite loss, loss spikes above median + 6 MAD, two slow windows in a row under 80% of recent throughput)
and hand-written notes from runs/<run>/notices.jsonl. GPU telemetry: nvidia-smi every 10 s (runs/telemetry.jsonl).
Cost: GPU-hours of training time × the hourly price given to the server. Layout after Xiaomi's public
MiMo-V2.6 RL dashboard (mimo.xiaomi.com/rl).`}</pre>
      </section>
    </>
  );
}
