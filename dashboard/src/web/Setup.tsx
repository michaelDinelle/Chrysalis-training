import { flopsRead, type Run } from "../types.ts";
import { fmt, int, pct } from "./format.ts";

const sci = (x: number) => x.toExponential(2).replace("e+", "e");

function describe(r: Run): [string, string][] {
  const c = r.config, a = r.args, s = r.schedule, rows: [string, string][] = [];
  if (c.layers && c.d) {
    const grow = s.growStep == null ? "" : `, ${r.step > s.growStep ? "grown" : "growing"} to ${s.grownLayers} layers of width ` +
      `${c.grown_d} at step ${int(s.growStep)}`;
    rows.push(["layers", `${c.layers} layers of width ${c.d}${grow}: Gated DeltaNet in ${c.attn_every - 1} of every ` +
      `${c.attn_every}, full attention in the rest`]);
  }
  if (c.head_dim)
    rows.push(["attention", [`${c.heads ?? c.d / c.head_dim} query heads of ${c.head_dim}`, c.kv_heads && `${c.kv_heads} key-value heads`,
      c.rope_frac != null && `rotary positions on ${pct(c.rope_frac, 0)} of each head`, c.attn_gate && "output gate",
      c.sink && "attention sink"].filter(Boolean).join(", ")]);
  if (c.moe_experts > 0)
    rows.push(["feed-forward", `mixture of experts: ${c.moe_experts} per layer, each token uses ${c.moe_topk} of them plus ` +
      `${c.moe_shared} shared; in every other layer, with dense layers between`]);
  else if (c.d_ff) rows.push(["feed-forward", `dense, width ${c.d_ff}`]);
  if (c.mome_rows)
    rows.push(["memory", `MoME: ${int(c.mome_rows)} rows × ${c.mome_slots} slots added to the attention values; a hashed ` +
      "bigram table added to the embedding"]);
  if (c.residual === "dar")
    rows.push(["residual stream", "Dual Attention Residuals: two streams, each layer reads a learned mix of earlier outputs" +
      (c.gated_norm ? "; gated norms" : "")]);
  if (c.vocab) rows.push(["vocabulary", `${int(c.vocab)} tokens` + (c.softcap ? `; output logits soft-capped at ${c.softcap}` : "")]);
  if (r.params)
    rows.push(["parameters", `${fmt(r.params)} stored` +
      (r.active ? `, ${fmt(r.active)} active per token (not counting the embedding and output layers)` : "")]);
  if (s.fpt > 1)
    rows.push(["compute", `${(s.fpt / 1e9).toFixed(2)} GFLOPs per ${s.bag > 1 ? "position" : "token"}` +
      (s.growStep != null ? `, ${(s.fptGrown / 1e9).toFixed(2)} after the growth` : "") +
      `; ${sci(flopsRead(s, 0, s.steps))} FLOPs in total`]);
  if (r.target)
    rows.push(["tokens", `${fmt(r.target)} over ${int(r.steps)} steps` + (r.active ? ` (${Math.round(r.target / r.active)} per active parameter)` : "")]);
  if (a.batch_tokens && a.seq_len)
    rows.push(["batch", `${fmt(a.batch_tokens)} tokens per step: ${a.batch_tokens / a.seq_len} sequences of ${int(a.seq_len)} tokens` +
      (s.bag > 1 ? ` (${s.bag}× that in the bag phase)` : "")]);
  if (s.bag > 1)
    rows.push(["bag phase", `token superposition for the first ${int(s.bagEnd)} steps (${pct(s.bagEnd / s.steps, 0)}): each ` +
      `position is the mean embedding of ${s.bag} consecutive tokens and predicts the next ${s.bag}; plain next-token training after`]);
  if (a.lr != null)
    rows.push(["learning rate", `${a.lr}: ${a.warmup}-step warmup, constant, then a 1 − √ decay to zero over the last ${pct(a.decay_frac, 0)}`]);
  if (a.wd != null) rows.push(["optimizers", `Muon for the hidden-layer matrices, AdamW for the rest; weight decay ${a.wd}, gradient clipping at ${a.clip}`]);
  rows.push(["precision", "FP8 on the large matrix multiplies, bf16 elsewhere"]);
  if (r.sources.length)
    rows.push(["data", `${r.sources.length} sources in ${new Set(r.sources.map((x) => x.category)).size} categories; the mix ` +
      "shifts when the learning rate starts to decay (see batch composition)"]);
  rows.push(["evaluation", `validation loss on held-out data from each source every ${a.eval_every ?? "?"} steps; CORE on checkpoints as the run trains`]);
  return rows;
}

export function Setup({ runs }: { runs: Run[] }) {
  return (
    <>
      <h2 className="section">setup <span className="muted">what is being trained, and how</span></h2>
      {runs.map((r) => (
        <section className="card" key={r.name}>
          {runs.length > 1 && <h3>{r.title}</h3>}
          <dl className="setup">
            {describe(r).map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
          </dl>
          <details>
            <summary className="muted">raw configuration</summary>
            <pre>{JSON.stringify({ config: r.config, args: r.args }, null, 2)}</pre>
          </details>
        </section>
      ))}
    </>
  );
}

export function HowItWorks({ price }: { price: number }) {
  return (
    <details className="how">
      <summary>how this page works</summary>
      <ul>
        <li>It reads the champion's and the challenger's training logs (<code>runs/&lt;run&gt;/log.jsonl</code>, from train.py,
          copied from the box by run.py) and benchmark scores (<code>scores.jsonl</code>, from score.py on the Mac) every
          5 seconds, and never writes to a run.</li>
        <li>Runs: <code>runs/champion</code>, the code at the last commit, and <code>runs/challenger</code>, the working tree
          being trained.</li>
        <li>Benchmarks: CORE, the DCLM paper's 22 tasks scored the way nanochat scores them, and the loss on their correct
          answers; bits per byte on MMLU, GSM8K, MATH and HumanEval answers and on held-out rows of every training source.
          The checkpoint at each quarter of the run is scored on the Mac with Metal, never on the training GPU. Reference
          lines: GPT-2 as measured, GPT-3 as estimated, both from nanochat.</li>
        <li>Notices: trainer events, benchmark results, loss spikes (above the median + 6 MADs of the previous 20 windows),
          slowdowns (two or more windows under 80% of the rate before), and notes written to
          <code>runs/&lt;run&gt;/notices.jsonl</code>.</li>
        <li>GPU telemetry from the box's nvidia-smi every 10 seconds. Training cost is each run's GPU time at ${price} an hour.
          Times are in your time zone.</li>
        <li>Layout after Xiaomi's public MiMo-V2.6 RL dashboard (mimo.xiaomi.com/rl).</li>
      </ul>
    </details>
  );
}
