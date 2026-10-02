// The setup section (each run's configuration in plain words) and the footer's note on where the numbers come from.
import { flopsRead, type Run } from "../types.ts";
import { fmt, int, pct } from "./format.ts";

const sci = (x: number) => x.toExponential(2).replace("e+", "e");

function describe(r: Run): [string, string][] {
  const c = r.config, a = r.args, s = r.schedule, rows: [string, string][] = [];
  if (c.layers && c.d) {
    const mixer = c.linear === "gdn" ? "Gated DeltaNet" : c.linear;
    const grow = s.growStep == null ? "" : `, ${r.step > s.growStep ? "grown" : "growing"} to ${s.grownLayers} at step ${int(s.growStep)}`;
    rows.push(["layers", mixer && c.attn_every > 1
      ? `${c.layers} layers of width ${c.d}${grow}: ${mixer} in ${c.attn_every - 1} of every ${c.attn_every}, full attention in the rest`
      : `${c.layers} layers of width ${c.d}${grow}, full attention`]);
  }
  if (c.head_dim)
    rows.push(["attention", [`${c.d / c.head_dim} query heads of ${c.head_dim}`, c.kv_heads && `${c.kv_heads} key-value heads`,
      c.rope_frac != null && `rotary positions on ${pct(c.rope_frac, 0)} of each head`, c.attn_gate && "output gate",
      c.sink && "attention sink"].filter(Boolean).join(", ")]);
  if (c.moe_experts > 0)
    rows.push(["feed-forward", `mixture of experts: ${c.moe_experts} per layer, each token uses ${c.moe_topk} of them plus ` +
      `${c.moe_shared} shared` + (c.moe_dense_layers ? `; the first ${c.moe_dense_layers > 1 ? `${c.moe_dense_layers} layers are` : "layer is"} dense` : "")]);
  else if (c.d_ff) rows.push(["feed-forward", `dense, width ${c.d_ff}`]);
  if (c.engram_rows > 0)
    rows.push(["memory", `Engram n-gram table (${(c.engram_orders ?? []).join("- and ")}-grams) in layer ` +
      (c.engram_layers ?? []).map((l: number) => l + 1).join(", ")]);
  if (c.residual === "attnres")
    rows.push(["residual stream", `Attention Residuals: each layer reads a learned mix of earlier block outputs ` +
      `(${c.attnres_blocks} blocks)` + (c.gated_norm ? "; gated norms" : "")]);
  if (c.vocab) rows.push(["vocabulary", `${int(c.vocab)} tokens` + (c.softcap ? `; output logits soft-capped at ${c.softcap}` : "")]);
  if (r.params)
    rows.push(["parameters", `${fmt(r.params)} stored` +
      (r.active ? `, ${fmt(r.active)} active per token (not counting the embedding and output layers)` : "")]);
  if (s.fpt > 1) // 1: an old log without FLOP counts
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
  rows.push(["precision", a.no_fp8 ? "bf16" : "FP8 on the large matrix multiplies, bf16 elsewhere"]);
  if (r.sources.length)
    rows.push(["data", `${r.sources.length} sources in ${new Set(r.sources.map((x) => x.category)).size} categories; the mix ` +
      "shifts when the learning rate starts to decay (see batch composition)"]);
  rows.push(["evaluation", `validation loss on held-out data from each source every ${a.eval_every ?? "?"} steps; CORE on checkpoints as the run trains`]);
  return rows;
}

/** Each run's setup in plain words, as a compact grid at the bottom of the page; the raw configuration folds away. */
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

/** Where the numbers come from, folded into the footer. */
export function HowItWorks({ price }: { price: number }) {
  return (
    <details className="how">
      <summary>how this page works</summary>
      <ul>
        <li>It reads each run's training log (<code>runs/&lt;run&gt;/log.jsonl</code>, from train.py) and benchmark log
          (<code>evals.jsonl</code>, from eval/core.py) every 5 seconds, and never writes to a run.</li>
        <li>Main runs are the top-level folders in <code>runs/</code>. Experiments grouped as <code>runs/&lt;group&gt;/&lt;name&gt;</code>{" "}
          stay off this page; moving a finished run into <code>runs/archive/</code> retires it.</li>
        <li>Benchmarks: CORE, the DCLM paper's 22 tasks scored the way nanochat scores them, on checkpoints while the run
          trains, on the same GPU. Reference lines: GPT-2 as measured, GPT-3 as estimated, both from nanochat.</li>
        <li>Notices: trainer events, benchmark results, loss spikes (above the median + 6 MADs of the previous 20 windows),
          slowdowns (two or more windows under 80% of the rate before, not counting benchmark scoring), and notes written
          to <code>runs/&lt;run&gt;/notices.jsonl</code>.</li>
        <li>GPU telemetry from nvidia-smi every 10 seconds. Training cost is each run's GPU time at the hourly rate of the machine it trained on (this one: ${price}); "this box so far" is every hour since the machine was rented, idle or not. Times are in your time zone.</li>
        <li>Layout after Xiaomi's public MiMo-V2.6 RL dashboard (mimo.xiaomi.com/rl).</li>
      </ul>
    </details>
  );
}
