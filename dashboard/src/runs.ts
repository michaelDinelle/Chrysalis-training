import { identity, snapshot } from "./series.ts";
import { lstatSync } from "node:fs";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { paramLabel, flopsRead, tokensRead, type EvalPoint, type Level, type Notice, type Pt, type Run as RunData, type Schedule,
  type Source, type State, type Status, type TrainPoint, type ValPoint } from "./types.ts";
import type { Telemetry } from "./telemetry.ts";

type Rec = Record<string, any>;
const startedSession = (e: Rec) => ["start", "resume", "long_start"].includes(e.event);

const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? (s.length % 2 ? s[(s.length - 1) / 2]! : (s[s.length / 2 - 1]! + s[s.length / 2]!) / 2) : 0;
};

export const SOURCES: Record<string, [name: string, category: string]> = {
  climbmix: ["ClimbMix", "web"],
  dclm: ["DCLM", "web"],
  finephrase_faq: ["FinePhrase FAQ", "rephrased web"],
  finephrase_tutorial: ["FinePhrase tutorial", "rephrased web"],
  finephrase_table: ["FinePhrase table", "rephrased web"],
  finephrase_math: ["FinePhrase math", "rephrased web"],
  ufw_qa: ["Ultra-FineWeb Q&A", "rephrased web"],
  finepdfs: ["FinePDFs-Edu", "PDFs"],
  math: ["UltraData-Math", "math"],
  tpt: ["Thinking-augmented math", "math"],
  code: ["UltraData-Code", "code"],
  code_py: ["UltraData-Code Python", "code"],
  reason_web: ["WebInstructSub", "reasoning"],
  reason_omi2: ["OpenMathInstruct-2", "reasoning"],
  reason_stem: ["Nemotron post-training STEM", "reasoning"],
  reason_nmath: ["Nemotron post-training math", "reasoning"],
  reason_ncode: ["Nemotron post-training code", "reasoning"],
  nemo_mc: ["Nemotron multiple choice", "specialized"],
  nemo_gen: ["Nemotron generative", "specialized"],
  nemo_fact: ["Nemotron fact-seeking", "specialized"],
};

const params = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)}B` : `${Math.round(n / 1e6)}M`);

export function parseLine(line: string): Rec | null {
  try {
    return JSON.parse(line.replace(/\bNaN\b|-?\bInfinity\b/g, "null"));
  } catch {
    return null;
  }
}

// V1/V2 logged block matrix work per token. Count V3 the same way:
// routed weights only when selected, repeated block visits as work, and
// token lookups and the output head separately. Reject unfamiliar layouts.
export function blockUse(v:Record<string,number> | undefined, stored:number, passes:number, live?:Rec) {
  if (!v || !stored || v.CH_GROW || v.CH_PKEY || v.CH_ADAPTIVE) return;
  const d=v.CH_WIDTH!, L=v.CH_LAYERS!, split=v.CH_SPLIT===1, cut=v.CH_GROUP?L-2:Math.floor(L/2);
  const group=live?.group??v.CH_GROUP??1, codec=v.CH_GROUP?(1+v.CH_GROUP)*d*d:0;
  const router=v.CH_ADAPT_DEPTH?d:0;
  const share=v.CH_ADAPT_DEPTH&&live?.latents?live.second_pass/live.latents:1;
  const e=v.CH_EXPERTS??0, k=v.CH_MOE_K??1, w=v.CH_MOE_WIDTH??384, every=v.CH_MOE_EVERY??1;
  if (![d,L,e,k,w,every,passes].every(Number.isSafeInteger) || d<=0 || L<1 || L>48 ||
      every<1 || (e && (k>e||k<1)) || passes<1 || passes>(v.CH_LOOPS??1)) return;
  const left=v.CH_FROM??1, right=v.CH_TO??L-1, slots=v.CH_SENSE??0, rank=v.CH_VRANK??0;
  const lookups=65536*d*(split?2:1)+128*((v.CH_LEX_BITS?2**v.CH_LEX_BITS:0)+65536*slots);
  const output=rank?rank*(65536+d)+4096*d:65536*d;
  const copy=(v.CH_COPY?128*d:0)+(v.CH_COPY||v.CH_MEMORY?d+8:0);
  let base=(slots?(slots+128)*d:0)+(v.CH_BRIDGE?d*d:0)+(v.CH_BOUNDARY?2*d:0), extra=0, inactive=0;
  let trunk=codec;
  for(let i=0;i<L;i++){
    const routed=e && (i+1)%every===0;
    const ff=routed ? e*(d+1)+2*d*w*k : 2*d*(v.CH_FF??3*d);
    const block=4*d*d+ff+(v.CH_PLE?2*128*d:0);
    base+=block;
    if(i<cut)trunk+=block;
    if(routed)inactive+=2*d*w*(e-k);
    // In the prediction tower, all passes reuse the same projected K and V.
    if(i>=left && i<right)extra+=(passes-1)*(block-(split && i>=cut?2*d*d:0))/(i<cut?group:1);
  }
  if (base+codec+router+inactive+output+copy+lookups!==stored) return;
  base+=codec-trunk+(trunk+(passes>1?router:0))/group;
  return {base,extra:extra*share,passes,output,lookups,copy,group,share};
}

export class Run {
  readonly dir: string;
  records: Rec[] = [];
  result?: Rec;

  constructor(readonly root: string, readonly name: string) {
    this.dir = join(root, name);
  }

  refresh() {
    const text = readFileSync(join(this.dir, "log.jsonl"), "utf8");
    this.records = text.slice(0, text.lastIndexOf("\n") + 1).split("\n").flatMap((line) => {
      const r = line ? parseLine(line) : null;
      return r ? [r] : [];
    });
  }

  t(i: number): number | null {
    return this.records[i]?.time ?? null;
  }

  private sessions(): { i: number; r: Rec }[] {
    return this.records.flatMap((r, i) => (startedSession(r) ? [{ i, r }] : []));
  }

  private head(): Rec {
    let saved: Rec = {};
    try { saved = JSON.parse(readFileSync(join(this.dir, "settings.json"), "utf8")); } catch { }
    const path=join(this.dir,"recipe.env");
    if (existsSync(path)) {
      const entries = readFileSync(path,"utf8").split("\n").map(line => line.split("="))
        .filter(([key,value])=>/^(CH_[A-Z0-9_]+|V3_BAG)$/.test(key??"") && Number.isFinite(Number(value)));
      saved.args = {...saved.args, recipe:Object.fromEntries(entries.map(([key,value])=>[key,Number(value)]))};
    }
    return { ...saved, ...this.sessions().at(-1)?.r };
  }

  schedule(r: Rec = this.head()): Schedule {
    const a = { ...r.schedule, ...r.args }, c = { layers: r.schedule?.layers, ...r.config }, batch = a.batch_tokens ?? 0;
    // A time budget has no fixed step count. Plot the observed span until the final count lands.
    const last = this.records.findLast(x => "tok_s" in x && "loss" in x);
    const steps = this.result?.steps ?? this.records.findLast(x => (x.event === "done" || x.event === "long_done"))?.step ?? (last ? last.step + 1 : 0);
    const bagEnd = this.records.find(x => x.phase === "tok")?.step ?? this.records.findLast(x => (x.event === "done" || x.event === "long_done"))?.bag_updates ?? 0, growStep = a.grow_at ? Math.floor(a.grow_at * steps) : null;
    const layers = c.layers ?? 0, g = c.attn_every ?? 4, grow = this.records.findLast((x) => x.event === "grow");
    const grownLayers = growStep == null ? layers : grow?.layers ?? a.grown_layers ?? 2 * layers - g;
    const fpt = this.sessions()[0]?.r.flops_per_token || 1;
    const lm = 6 * (c.d ?? 0) * (c.vocab ?? 0);
    const widths=this.records.filter(x=>x.event==="width").map(x=>({step:x.step,width:x.width}));
    return { steps, batch, widths, bag: widths[0]?.width??(bagEnd > 0 ? a.tst_bag ?? 1 : 1), bagEnd,
      decayStart: this.records.find(x => x.phase === "decay_meta")?.step ?? steps, growStep, layers, grownLayers, fpt,
      fptGrown: grow?.flops_per_token ?? a.grown_flops_per_token ?? fpt + ((fpt - lm) * (grownLayers - layers)) / (layers || 1) };
  }

  at(step: number, tr = this.train(), s = this.schedule()): Pt {
    const p = tr.findLast((q) => q.step < step && q.tokens != null);
    return { step, tokens: p ? p.tokens! + tokensRead(s, p.step + 1, step) : tokensRead(s, 0, step),
      t: step === 0 ? this.t(0) : tr.find((q) => q.step >= step - 1)?.t ?? null };
  }

  private markers(h: Rec): Rec[] {
    const events = this.records.filter(r => ["phase","grow","loop","untie","precision"].includes(r.event)
      || (r.event==="width"&&r.step>0&&!this.records.some(t=>t.event==="phase"&&t.step===r.step)));
    // Early trials recorded the loop schedule but only sampled step timings.
    if (events.some(r => r.event === "loop")) return events;
    const env = h.args?.recipe;
    if (!env) return events;
    const passes = Number(env.CH_LOOPS), at = Number(env.CH_LOOP_START) * h.budget_seconds;
    if (!(passes > 1 && Number.isFinite(at))) return events;
    const logs = this.records.filter(p => p.loss != null && Number.isFinite(p.elapsed));
    const hi = logs.find(p => p.elapsed >= at), lo = logs.findLast(p => p.elapsed < at);
    if (!lo || !hi) return events;
    const frac = (at-lo.elapsed)/(hi.elapsed-lo.elapsed);
    const step = Math.ceil(lo.step+1+frac*(hi.step-lo.step));
    events.push({ event:"loop", step, time:lo.time+frac*(hi.time-lo.time), estimated:true,
      first:Number(env.CH_FROM)+1,last:Number(env.CH_TO),passes });
    return events.sort((a,b)=>a.step-b.step);
  }

  private size(): Rec {
    return this.records.findLast((r) => startedSession(r) || r.event === "grow") ?? {};
  }

  private capacity(h:Rec,markers:Rec[]) {
    const params=this.size().params??null;
    const passes=markers.findLast(r=>r.event==="loop")?.passes??1;
    const use=blockUse(h.args?.recipe,params,passes,this.records.findLast(r=>r.group));
    const active=use?use.base+use.extra:h.active_non_embed??null;
    return {params,active,blockUse:use};
  }

  title(size?:ReturnType<Run["capacity"]>): string {
    if (!size) {
      const h=this.head();
      size=this.capacity(h,this.markers(h));
    }
    const {params:n,active}=size;
    const name="Chrysalis · "+this.name;
    return !n?name:name+" ("+paramLabel(n)+" stored"+(active?", "+paramLabel(active)+" active per token":"")+")";
  }

  train(): TrainPoint[] {
    return this.records.filter((r) => "loss" in r && "tok_s" in r).map((r) => ({ step: r.step, t: r.time ?? null,
      tokens: r.tokens_seen ?? null, loss: r.loss, lr: r.lr ?? null, gnorm: r.gnorm ?? null, tokS: r.tok_s ?? null,
      mfu: r.mfu ?? null, mem: r.mem_gb ?? null, moe: r.moe_max_load ?? null }));
  }

  val(tr = this.train()): ValPoint[] {
    const s = this.schedule();
    return this.records.filter((r) => r.val).map((r) => ({ step: r.step, t: r.time ?? null, tokens: this.at(r.step + 1, tr, s).tokens!,
      ...r.val }));
  }

  private evalRecords(): Rec[] {
    const r = this.result;
    if(r?.curve)return r.curve;
    return r?.state === "done" ? [{step: Number(r.steps), tokens: Number(r.tokens),
      bench: r.bench, diag_state: r.diag_state}] : [];
  }

  evaluating(now = Date.now() / 1000): { step: number; started: number } | null {
    const end = this.records.findLast(r => (r.event === "done" || r.event === "long_done"));
    return !this.result && end && now - end.time < 600 ? {step: end.step, started: end.time} : null;
  }

  evals(tr = this.train()): EvalPoint[] {
    const when = (step: number) => tr.findLast((p) => p.step < step)?.t ?? this.result?.finished ?? null;
    return this.evalRecords().map((r) => ({step:r.step,tokens:r.tokens,t:r.seconds!=null?this.result!.started+r.seconds:when(r.step),bench:r.bench,diagnostics:r.diag_state??r.diagnostics,horizon:r.horizon}));
  }

  notices(title = this.title(), now = Date.now() / 1000): Notice[] {
    const out: Notice[] = [];
    const add = (time: number | null, level: Level, text: string) => out.push({ time: time ?? 0, level, text, run: title });
    this.records.forEach((r, i) => {
      const t = this.t(i);
      switch (r.event) {
        case "start":
          add(t, "info", String(r.budget_seconds) + " seconds of timed training");
          break;
        case "inner": add(t, "info", `Step ${r.step} · timed training began · ${r.updates} optimizer updates per batch`); break;
        case "loop": add(t, "info", `Step ${r.step.toLocaleString()} · loop ×${r.passes} began on layers ${r.first}–${r.last}`); break;
        case "decay_mix": add(t, "info", `step ${r.step.toLocaleString()}: learning-rate decay began and the data mix switched to the decay phase`); break;
        case "grow": add(t, "info", `step ${r.step.toLocaleString()}: depth grew to ${r.layers} layers (${params(r.params ?? 0)} parameters)`); break;
        case "tst_end": add(t, "info", `step ${r.step.toLocaleString()}: the bag phase ended; plain next-token training from here`); break;
        case "skip": add(t, "alert", `step ${r.step.toLocaleString()}: update skipped (${r.reason})`); break;
        case "done": add(t, "info", `training finished at step ${r.step.toLocaleString()}, ${((r.tokens_seen ?? 0) / 1e9).toFixed(2)}B tokens`); break;
      }
    });
    const tr = this.train(), evals = this.evalRecords();
    for (let k = 20; k < tr.length; k++) {
      const w = tr.slice(k - 20, k).map((p) => p.loss!).filter((x) => x != null);
      const med = median(w), mad = median(w.map((x) => Math.abs(x - med))) || 1e-3, x = tr[k]!.loss;
      if (x == null || !Number.isFinite(x)) add(tr[k]!.t, "alert", `step ${tr[k]!.step.toLocaleString()}: non-finite loss`);
      else if (x > med + 6 * mad && x > med * 1.05)
        add(tr[k]!.t, "alert", `step ${tr[k]!.step.toLocaleString()}: loss spike ${x.toFixed(3)} (recent median ${med.toFixed(3)})`);
    }
    // Do not compare an eight-token bag rate against single-token updates,
    // or attribute the scheduled loop's cost to a stalled device.
    const boundaries=this.markers(this.head()).map(r=>r.step).filter(Number.isInteger);
    for (let k = 13; k < tr.length;) {
      const first=tr[k-13]!.step, last=tr[k]!.step;
      if(boundaries.some(step=>step>=first && step<=last)){k++;continue;}
      const base = median(tr.slice(k - 13, k - 1).map((p) => p.tokS ?? 0).filter(Boolean));
      const slow = (p: TrainPoint) => p.tokS != null && p.tokS < 0.8 * base;
      if (tr[k]!.step <= 20 || !slow(tr[k - 1]!) || !slow(tr[k]!)) { k++; continue; }
      let j = k;
      while (j + 1 < tr.length && slow(tr[j+1]!) && !boundaries.some(step=>step>last && step<=tr[j+1]!.step)) j++;
      const s = tr.slice(k - 1, j + 1), mean = s.reduce((x, p) => x + p.tokS!, 0) / s.length;
      add(s[0]!.t, "warn", `steps ${s[0]!.step.toLocaleString()}–${s.at(-1)!.step.toLocaleString()}: ` +
          `${(mean / 1e3).toFixed(0)}k tok/s, ${((100 * mean) / base).toFixed(0)}% of the rate before`);
      k = j + 13;
    }
    for (const e of evals)
      add(tr.at(-1)?.t ?? this.result?.finished ?? null, "note", "Final validation BPB " + e.bench["Validation bits per byte"] + " · " + this.result?.status);
    if (this.result?.state === "done" && this.result.diag_state !== "complete")
      add(tr.at(-1)?.t ?? null, "warn", "Benchmark diagnostics " + this.result.diag_state);
    if (this.result?.status === "failed") add(tr.at(-1)?.t ?? null, "alert", "Trial failed");
    const manual = join(this.dir, "notices.jsonl");
    if (existsSync(manual))
      for (const line of readFileSync(manual, "utf8").split("\n")) {
        const n = line ? parseLine(line) : null;
        if (n?.text) add(n.time, n.level ?? "note", n.text);
      }
    return out.sort((a, b) => b.time - a.time);
  }

  sources(tr = this.train(), va = this.val(tr)): Source[] {
    const h = this.head(), a = h.args ?? {};
    if (!a.mix) return [];
    const parse = (m?: string) => Object.fromEntries((m ?? "").split(",").filter(Boolean).map((kv) => {
      const [k, v] = kv.split("=");
      return [k!, Number(v)];
    }));
    const norm = (m: Record<string, number>) => {
      const s = Object.values(m).reduce((x, y) => x + y, 0);
      return Object.fromEntries(Object.entries(m).map(([k, v]) => [k, s ? v / s : 0]));
    };
    const stable = norm(parse(a.mix)), decayRaw = parse(a.decay_mix), decay = norm(Object.keys(decayRaw).length ? decayRaw : parse(a.mix));
    const step = this.result?.steps ?? (tr.length ? tr.at(-1)!.step + 1 : 0);
    let stableTok = 0, decayTok = 0;
    const ss = this.sessions();
    ss.forEach(({ r }, k) => {
      const from = r.step ?? 0, to = k + 1 < ss.length ? ss[k + 1]!.r.step ?? 0 : step, s = this.schedule(r);
      stableTok += tokensRead(s, from, Math.min(to, s.decayStart));
      decayTok += tokensRead(s, Math.max(from, s.decayStart), to);
    });
    return [...new Set([...Object.keys(stable), ...Object.keys(decay)])].map((key) => {
      const pool: number | null = h.pools?.[key] ?? null;
      const drawn = (stable[key] ?? 0) * stableTok + (decay[key] ?? 0) * decayTok;
      const [name, category] = SOURCES[key] ?? [key, "other"];
      return { key, name, category, stable: stable[key] ?? 0, decay: decay[key] ?? 0, pool, drawn,
        epochs: pool ? drawn / pool : null, val: (va.at(-1)?.[key] as number | undefined) ?? null };
    });
  }

  data(price: number, now = Date.now() / 1000): RunData {
    const h = this.head(), tr = this.train(), va = this.val(tr), sch = this.schedule();
    const started = this.result?.started ?? this.t(0);
    const last = this.result ? this.result.finished : this.t(this.records.length - 1) ?? now;
    const status: Status = this.result?.state ?? "running";
    const running = status === "running";
    const tokS = median(tr.slice(-12).filter((p) => p.step > 0 && p.tokS).map((p) => p.tokS!));
    const tokens = this.result?.tokens ?? tr.at(-1)?.tokens ?? 0, steps = sch.steps;
    const flopRate = median(tr.slice(-60).filter((p) => p.step > 0 && p.tokS)
      .map((p) => (flopsRead(sch, p.step, p.step + 1) * p.tokS!) / tokensRead(sch, p.step, p.step + 1)));
    const step = this.result?.steps ?? (tr.length ? tr.at(-1)!.step + 1 : 0);
    let busy = 0;
    for (let k = 1; k < tr.length; k++) {
      const a = tr[k - 1]!.t, b = tr[k]!.t;
      if (a != null && b != null && b - a < 3600) busy += Math.max(0, b - a);
    }
    if (this.result) busy = this.result.seconds;
    const markers=this.markers(h), size=this.capacity(h,markers);
    const bagEnd = this.at(sch.bagEnd, tr, sch);
    if (bagEnd.t == null && running && flopRate) bagEnd.t = last + flopsRead(sch, step, sch.bagEnd) / flopRate;
    return {
      name: this.name, revision:this.result?.label, title: this.title(size), status, deletionKey: identity(this.dir) ?? this.result?.recordKey, step, steps,
      tokens, target: this.result?.tokens ?? this.at(steps, tr, sch).tokens!, tokS,
      eta: running ? Math.max(0,h.budget_seconds - (this.records.at(-1)?.elapsed ?? 0)) : null,
      started, last, gpuHours: busy / 3600, cost: (busy / 3600) * price,
      ...size, schedule: sch,
      transitions: markers.flatMap((r) => {
        if (!Number.isInteger(r.step) || !Number.isFinite(r.time)) return [];
        const at = { ...this.at(r.step, tr, sch), t: r.time };
        if (r.event === "loop") return [{ ...at, label: `Loop ×${r.passes} · layers ${r.first}–${r.last}${r.estimated ? " (estimated start)" : ""}`, short: `Loop ${r.estimated?"~":""}×${r.passes}` }];
        if (r.event === "precision") return [{ ...at, label: String(r.mode)+" finish", short:"BF16" }];
        if (r.event === "untie") return [{ ...at, label:"Loop weights separated", short:"Untied" }];
        if (r.event === "grow") return [{ ...at, label: `Depth · ${r.layers} layers`, short: "Depth" }];
        if(r.event==="width")return [{...at,label:r.width===1?"Next token":"Bags of "+r.width,short:r.width===1?"Token":"×"+r.width}];
        if (r.event !== "phase") return [];
        const w=sch.widths?.find(t=>t.step===r.step)?.width;
        if(w&&w>1)return [{...at,label:"Bags of "+w,short:"Bags ×"+w}];
        const width = h.schedule?.tst_bag ?? sch.bag;
        const desc: Record<string, string[]> = {
          bag: [width > 1 ? `bag phase · bags of ${width}` : "Initial tokens", width > 1 ? "Bags" : "Start"],
          tok: ["Next token", "Token"], decay_meta: ["Mix + LR decay", "Decay"],
          decay: ["Untagged text", "No tags"],
        };
        const entry = desc[r.phase];
        return entry ? [{ ...at, label: entry[0]!, short: entry[1]! }] : [];
      }),
      bagPhase: sch.bagEnd > 0 ? { from: this.at(0, tr, sch), to: bagEnd } : null,
      train: tr, val: va, evals: this.evals(tr), evaluating: this.evaluating(now), sources: sch.steps > 0 ? this.sources(tr, va) : [],
      config: h.config ?? {}, args: h.args ?? {},
    };
  }
}

export class Board {
  runs = new Map<string, Run>();

  constructor(readonly root: string, readonly price: number, readonly telemetry: Telemetry) {}

  state(): State & { history: Rec[], champion: string | null } {
    const cwd = join(this.root, "..");
    const ledger = snapshot(cwd);
    this.runs.clear();
    const add = (name: string, row?: Rec) => {
      const run = new Run(this.root, name);
      run.result = row;
      if (lstatSync(run.dir, {throwIfNoEntry: false})?.isDirectory()) {
        try { run.refresh(); } catch { /* Ledger results survive missing traces. */ }
      } else if (!row) return;
      this.runs.set(name, run);
    };
    for (const row of ledger.rows) add(row.run, row);
    if (ledger.live && !this.runs.has(ledger.live)) add(ledger.live);
    const now = Date.now() / 1000;
    const active = (r: RunData) => (r.status === "running" ? 0 : 1);
    const runs = [...this.runs.values()]
      .map(r => r.data(this.price, now))
      .sort((a, b) => active(a) - active(b) || (b.started ?? 0) - (a.started ?? 0));
    const t0 = Math.min(now - 3600, ...runs.map((r) => r.started ?? now));
    const tel = this.telemetry.samples.filter((s) => s.time >= t0 - 60);
    const stride = Math.max(1, Math.floor(tel.length / 1500));
    return {
      champion: ledger.champion, records:ledger.records, history: ledger.history, reference: ledger.reference,
      now, gpu: this.telemetry.gpu, price: this.price, runs,
      notices: runs.flatMap((r) => this.runs.get(r.name)!.notices(r.title, now)).sort((a, b) => b.time - a.time).slice(0, 100),
      telemetry: tel.filter((_, i) => i % stride === 0).slice(-1500),
    };
  }
}
