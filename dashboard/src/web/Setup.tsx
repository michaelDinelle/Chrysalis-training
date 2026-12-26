import { paramLabel, flopsRead, type Run } from "../types.ts";
import { fmt, int, pct } from "./format.ts";

const sci = (x: number) => x.toExponential(2).replace("e+", "e");

function describe(r: Run): [string, string][] {
  const c = r.config, a = r.args, s = r.schedule, rows: [string, string][] = [];
  const v: Record<string,number> | undefined = a.recipe;
  if (v && c.layers && c.d) {
    const detail = [c.layers+" layers of width "+c.d, v.CH_SPLIT && "separate state and prediction layers",
      v.CH_GROUP && ("learned compression over "+((r.blockUse?.group??v.CH_GROUP)+" positions per slot"+(v.CH_BOUNDARY?" · learned boundaries":""))+" · "+(c.layers-2)+" latent layers and 2 token decoder layers"),
      v.CH_HSEQ && (v.CH_HSEQ===3?"recurrent matrix state":"gated recurrence"),
      v.CH_PLE && "channel-gated lexical input at each layer", v.CH_BRIDGE && "direct state projection",
      v.CH_VRANK && ("rank-"+v.CH_VRANK+" vocabulary projection"), v.CH_PKEY && "conditional feed-forward",
      v.CH_LOOPS && v.CH_LOOPS > 1 && (v.CH_LOOPS+" passes through layers "+((v.CH_FROM??1)+1)+"–"+(v.CH_TO??c.layers-1)+
        " starting at "+pct(v.CH_LOOP_START??0.55,0)+" of timed training"),
      v.CH_GROW && "later passes train independently after "+pct(v.CH_UNTIE??0.67,0),
      v.CH_COPY && "learned local copy", v.CH_MEMORY && "causal count memory",
      v.CH_SENSE && (v.CH_SENSE+" context slots per token, 2 selected"),
      v.CH_LEX_BITS && fmt(128*2**v.CH_LEX_BITS)+" lexical parameters"];
    rows.push(["layers",detail.filter(Boolean).join(" · ")]);
  } else if (c.layers && c.d) {
    const grow = s.growStep == null ? "" : `, ${r.step > s.growStep ? "grown" : "growing"} to ${s.grownLayers} layers of width ` +
      `${c.grown_d} at step ${int(s.growStep)}`;
    rows.push(["layers", `${c.layers} layers of width ${c.d}${grow}: Gated DeltaNet in ${c.attn_every - 1} of every ` +
      `${c.attn_every}, full attention in the rest`]);
  }
  if (c.head_dim)
    rows.push(["attention", [`${c.heads ?? c.d / c.head_dim} query heads of ${c.head_dim}`, c.kv_heads && `${c.kv_heads} key-value heads`,
      c.rope_frac != null && `rotary positions on ${pct(c.rope_frac, 0)} of each head`, c.attn_gate && "output gate",
      c.sink && "attention sink"].filter(Boolean).join(", ")]);
  const experts = v?.CH_EXPERTS ?? 0;
  if (experts && v) {
    const k = v.CH_MOE_K ?? 1, every = v.CH_MOE_EVERY ?? 1, w = v.CH_MOE_WIDTH ?? 384;
    rows.push(["feed-forward", `${k} of ${experts} experts per token, width ${w} · ${every===1 ? "every layer" : "every "+every+" layers"} · ${int(2*k*c.d*w)} active FFN weights per routed layer`]);
  } else if (c.moe_experts > 0)
    rows.push(["feed-forward", `mixture of experts: ${c.moe_experts} per layer, each token uses ${c.moe_topk} of them plus ` +
      `${c.moe_shared} shared; in every other layer, with dense layers between`]);
  else if (c.d_ff) rows.push(["feed-forward", `${v?.CH_PKEY ? "conditional" : "dense"}, width ${c.d_ff}`]);
  if (c.mome_rows)
    rows.push(["memory", `MoME: ${int(c.mome_rows)} rows × ${c.mome_slots} slots added to the attention values; a hashed ` +
      "bigram table added to the embedding"]);
  if (c.residual === "dar")
    rows.push(["residual stream", "Dual Attention Residuals: two streams, each layer reads a learned mix of earlier outputs" +
      (c.gated_norm ? "; gated norms" : "")]);
  if (c.vocab) rows.push(["vocabulary", `${int(c.vocab)} tokens` + (c.softcap ? `; output logits soft-capped at ${c.softcap}` : "")]);
  if (r.params) rows.push(["parameters", paramLabel(r.params)+" stored"+
    (r.active?" · "+paramLabel(r.active)+" active block parameters per token, excluding lookups and the output head":"")]);
  if (r.blockUse) {
    const b=r.blockUse;
    if(b.extra)rows.push(["loop work",paramLabel(b.base)+" in one pass + "+paramLabel(b.extra)+" reused = "+paramLabel(b.base+b.extra)+" active per token. Storage stays fixed."]);
    rows.push(["tables and head",paramLabel(b.lookups)+" in token and lookup tables · "+paramLabel(b.output)+" in the full vocabulary projection"+
      (b.copy?" · "+paramLabel(b.copy)+" in copy and gate weights":"")+". Training can use a vocabulary shortlist."]);
  }
  if(!r.blockUse && !v && c.d && c.vocab) rows.push(["output head",paramLabel(c.d*c.vocab)+" in the full vocabulary projection"]);
  if (s.fpt > 1)
    rows.push(["compute", `${(s.fpt / 1e9).toFixed(2)} GFLOPs per ${s.bag > 1 ? "position" : "token"}` +
      (s.growStep != null ? `, ${(s.fptGrown / 1e9).toFixed(2)} after the growth` : "") +
      `; ${sci(flopsRead(s, 0, s.steps))} FLOPs in total`]);
  if (r.target)
    rows.push(["tokens", `${fmt(r.target)} over ${int(r.steps)} steps`]);
  if (a.batch_tokens && a.seq_len)
    rows.push(["batch", `${fmt(a.batch_tokens)} positions per step across ${a.batch_tokens / a.seq_len} sequences of length ${int(a.seq_len)}` +
      (s.bag > 1 ? ` (${s.bag}× that in the bag phase)` : "")]);
  if(v?.CH_HANDOFF && s.widths?.length)
    rows.push(["bag widths",s.widths.map(k=>k.width+" at step "+int(k.step)).join(" → ")]);
  else if (s.bag > 1)
    rows.push(["bag phase", `token superposition for the first ${int(s.bagEnd)} steps (${pct(s.bagEnd / s.steps, 0)}): each ` +
      `position groups ${s.bag} visible tokens and predicts the next group, then training switches to individual tokens`]);
  if (a.lr != null)
    rows.push(["learning rate", `${a.lr} peak with warm-up, then square-root decay to 5% of peak over the last ${pct(a.decay_frac ?? .45, 0)}`]);
  if (a.wd != null) rows.push(["optimizers", `${v ? ["NorMuon","ANVIL","AdamW"][v.CH_OPT??0] : "Muon"} for hidden matrices, AdamW for token tables · matrix decay ${a.wd} · gradient clipping ${a.clip}` +
    (v?.CH_INNER && v.CH_INNER > 1 ? ` · ${v.CH_INNER} optimizer steps per timed batch for projections and experts` : "")]);
  const level = v?.CH_FP4 ?? 0;
  rows.push(["precision", !v ? "Historical mixed precision · see the saved run recipe" :
    level ? (experts && (v.CH_MOE_EVERY ?? 1) === 1 ? (level>=3 ? "NVFP4 for wide attention projections" : "BF16 attention") + " · BF16 routed experts" : "NVFP4 forward on " + ["","feed-forward expansion","both feed-forward projections","both feed-forward projections and wide attention projections"][level]) + (v.CH_FP4_UNTIL ? " through "+pct(v.CH_FP4_UNTIL,0)+" of training" : "") +
    " · BF16 backward and evaluation · FP32 gradient accumulation" : "BF16 forward and backward · FP32 gradient accumulation"]);
  if (r.sources.length)
    rows.push(["data", `${r.sources.length} sources in ${new Set(r.sources.map((x) => x.category)).size} categories; the mix ` +
      "shifts when the learning rate starts to decay" + (v?.CH_MACRO ? " · byte-aware source weighting" : "")]);
  rows.push(["evaluation", "The rental evaluates the final checkpoint after training."]);
  return rows;
}

export function Setup({ runs }: { runs: Run[] }) {
  return (
    <>
      <h2 className="section">setup <span className="muted">what is being trained, and how</span></h2>
      {runs.map((r) => (
        <section className="card" key={r.name}>
          <h3>{r.title}</h3>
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
        <li>The lowest final validation BPB in <code>results.tsv</code> selects the champion. After the matched backfill, only the 60-minute result selects it. Earlier horizons have separate records.</li>
        <li>CORE reports chance-adjusted accuracy across 22 tasks. MMLU, GSM8K, MATH and HumanEval report bits per byte.
          The dotted series shows nanochat on the same training schedule.</li>
        <li>Notices include trainer events, benchmark results, loss spikes (above the median + 6 MADs of the previous 20 windows),
          slowdowns (two or more windows under 80% of the rate in the same phase), and notes written to
          <code>runs/&lt;run&gt;/notices.jsonl</code>.</li>
        <li>GPU telemetry from the box's nvidia-smi every 10 seconds. Training cost is each run's GPU time at ${price} an hour.
          Times are in your time zone.</li>
        <li>Layout after Xiaomi's public MiMo-V2.6 RL dashboard (mimo.xiaomi.com/rl).</li>
      </ul>
    </details>
  );
}
