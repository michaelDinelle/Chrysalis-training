// Run logs -> dashboard state. Read-only: tails runs/<run>/log.jsonl written by train.py and runs/<run>/evals.jsonl
// written by eval/core.py, never touches training.
import { existsSync, readdirSync, readFileSync, readlinkSync, statSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { flopsRead, tokensRead, type EvalPoint, type Level, type Notice, type Pt, type Run as RunData, type Schedule,
  type Source, type State, type Status, type TrainPoint, type ValPoint } from "./types.ts";
import type { Telemetry } from "./telemetry.ts";

type Rec = Record<string, any>;

const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? (s.length % 2 ? s[(s.length - 1) / 2]! : (s[s.length / 2 - 1]! + s[s.length / 2]!) / 2) : 0;
};

/** Plain names and categories of the data sources (their keys and origins are in prep/data.py). */
export const SOURCES: Record<string, [name: string, category: string]> = {
  ew_hq: ["Essential-Web HQ", "web"], // our high-quality subset of Essential-Web v1.0
  dclm: ["DCLM", "web"],
  finephrase: ["FinePhrase", "rephrased web"],
  ufw_style: ["Ultra-FineWeb styles", "rephrased web"], // web pages rewritten in several styles
  ufw_qa: ["Ultra-FineWeb Q&A", "rephrased web"], // web pages rewritten as questions and answers
  finepdfs: ["FinePDFs-Edu", "PDFs"],
  math: ["UltraData-Math", "math"],
  code: ["UltraData-Code", "code"],
  nemo_spec: ["Nemotron specialized", "specialized"], // NVIDIA's synthetic STEM and knowledge data
  nemo_hq: ["Nemotron-CC HQ", "web"],
  nemo_syn: ["Nemotron-CC synthetic", "rephrased web"],
  nemo_dqa: ["Nemotron-CC Q&A", "rephrased web"],
};

const ARCH: Record<string, string> = { chrysalis: "Chrysalis", plain: "Standard transformer", custom: "Custom model" };

const params = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)}B` : `${Math.round(n / 1e6)}M`);

/** How long a benchmark took on the shared GPU, and training's speed meanwhile relative to just before. */
function sharedCost(e: Rec, tr: TrainPoint[]): { seconds: number; speed: number | null } {
  const during = tr.filter((p) => p.t != null && p.t > e.started && p.t <= e.time && p.tokS);
  const before = median(tr.filter((p) => p.t != null && p.t <= e.started && p.tokS).slice(-12).map((p) => p.tokS!));
  return { seconds: e.time - e.started, speed: during.length && before ? during.reduce((x, p) => x + p.tokS!, 0) / during.length / before : null };
}

/** A benchmark evaluation that ran on the training GPU, slowing training while it did (not one scored on the Mac). */
const shares = (e: Rec) => e.started != null && e.where !== "mac";

/** One JSON record per line; Python writes NaN / Infinity for non-finite floats, which JSON.parse rejects. */
export function parseLine(line: string): Rec | null {
  try {
    return JSON.parse(line.replace(/\bNaN\b|-?\bInfinity\b/g, "null"));
  } catch {
    return null;
  }
}

export class Run {
  readonly dir: string;
  records: Rec[] = [];
  private stamped = new Map<number, number>(); // record index -> time, for records the trainer logged without one
  private times = new Map<string, number>(); // such a line -> the time first given to it, kept across re-reads
  private read = false;

  constructor(readonly root: string, readonly name: string) {
    this.dir = join(root, name);
  }

  /** Re-derives the run from its whole log on every call: the file is the only source of truth, so a log that was
   * rewritten, truncated or replaced (a run rolled back or branched) can never leave stale records behind. Records
   * without a `time` (logs from before train.py stamped them) get one, once: their arrival time when they appear while
   * watching, and for lines already there at the first read, a reconstruction backwards from the file's modification
   * time using each training window's tokens / tok_s. */
  refresh(now = Date.now() / 1000) {
    const path = join(this.dir, "log.jsonl");
    const text = readFileSync(path, "utf8");
    const records: Rec[] = [], untimed: (string | null)[] = [];
    for (const line of text.slice(0, text.lastIndexOf("\n") + 1).split("\n")) { // complete lines only
      const r = line ? parseLine(line) : null;
      if (!r) continue;
      records.push(r);
      untimed.push("time" in r ? null : line);
    }
    const stamped = new Map<number, number>();
    untimed.forEach((line, i) => {
      if (line == null) return;
      const t = this.times.get(line) ?? (this.read ? now : null); // new while watching: it arrived now
      if (t == null) return;
      this.times.set(line, t);
      stamped.set(i, t);
    });
    this.records = records;
    this.stamped = stamped;
    if (!this.read && records.length) {
      this.backfill(statSync(path).mtimeMs / 1000);
      untimed.forEach((line, i) => { if (line != null) this.times.set(line, this.stamped.get(i)!); });
    }
    this.read = true;
  }

  private backfill(tEnd: number) {
    let t = tEnd;
    for (let i = this.records.length - 1; i >= 0; i--) {
      const r = this.records[i]!;
      if ("time" in r || this.stamped.has(i)) {
        t = r.time ?? this.stamped.get(i)!;
        continue;
      }
      this.stamped.set(i, t);
      if (r.tok_s && "tokens_seen" in r) {
        for (let j = i - 1; j >= 0; j--) {
          const p = this.records[j]!;
          if ("tokens_seen" in p && "tok_s" in p) {
            t -= Math.max(0, r.tokens_seen - p.tokens_seen) / r.tok_s;
            break;
          }
        }
      }
    }
  }

  t(i: number): number | null {
    return this.records[i]?.time ?? this.stamped.get(i) ?? null;
  }

  /** The start record and each resume, in order: one per training session. */
  private sessions(): { i: number; r: Rec }[] {
    return this.records.flatMap((r, i) => (r.event === "start" || r.event === "resume" ? [{ i, r }] : []));
  }

  /** The current session's record: its step budget and settings are the run's now (a resume can extend a run). */
  private head(): Rec {
    return this.sessions().at(-1)?.r ?? {};
  }

  /** A session's plan (the current one's by default), as train.py works it out from the same arguments: its bag phase
   * (--tst-frac, --tst-bag), decay start and depth growth (--grow-at), and the FLOPs per position before and after. */
  schedule(r: Rec = this.head()): Schedule {
    const a = r.args ?? {}, c = r.config ?? {}, steps = r.steps ?? 0, batch = a.batch_tokens ?? 0;
    const bagEnd = Math.floor((a.tst_frac ?? 0) * steps), growStep = a.grow_at ? Math.floor(a.grow_at * steps) : null;
    const layers = c.layers ?? 0, g = c.attn_every ?? 4, grow = this.records.findLast((x) => x.event === "grow");
    const grownLayers = growStep == null ? layers : grow?.layers ?? 2 * layers - g; // the core after the first group, doubled
    const fpt = this.sessions()[0]?.r.flops_per_token || 1; // 1: an old log without it, so FLOPs count positions
    const lm = 6 * (c.d ?? 0) * (c.vocab ?? 0); // the LM head's share, which growth leaves as it is
    return { steps, batch, bag: bagEnd > 0 ? a.tst_bag ?? 1 : 1, bagEnd,
      decayStart: Math.floor(r.decay_start ?? steps * (1 - (a.decay_frac ?? 0.25))), growStep, layers, grownLayers, fpt,
      fptGrown: grow?.flops_per_token ?? fpt + ((fpt - lm) * (grownLayers - layers)) / (layers || 1) };
  }

  /** Where the run is at the start of `step`: tokens read before it (the training log's count, then the schedule's for
   * steps it hasn't logged) and when it got there (null: not yet). */
  at(step: number, tr = this.train(), s = this.schedule()): Pt {
    const p = tr.findLast((q) => q.step < step && q.tokens != null);
    return { step, tokens: p ? p.tokens! + tokensRead(s, p.step + 1, step) : tokensRead(s, 0, step),
      t: step === 0 ? this.t(0) : tr.find((q) => q.step >= step - 1)?.t ?? null };
  }

  /** The model's size now: the latest start, resume or depth-growth record. */
  private size(): Rec {
    return this.records.findLast((r) => r.event === "start" || r.event === "resume" || r.event === "grow") ?? {};
  }

  /** "Chrysalis 3 (646M, 94M active)": the run's name, as its numbered directory reads (chrysalis-3, or chrysalis-4-rerun:
   * Chrysalis 4 rerun), else its architecture; then its size now. */
  title(): string {
    const h = this.head(), n = this.size().params, m = /^([a-z]+)-(\d+)(-[a-z-]+)?$/i.exec(this.name);
    const name = m ? `${m[1]![0]!.toUpperCase()}${m[1]!.slice(1)} ${m[2]}${(m[3] ?? "").replaceAll("-", " ")}`
      : ARCH[h.arch] ?? "Model";
    if (!n) return name;
    return `${name} (${params(n)}` + ((h.config?.moe_experts ?? 0) > 0 && h.active_non_embed ? `, ${params(h.active_non_embed)} active)` : ")");
  }

  train(): TrainPoint[] {
    let out: TrainPoint[] = [];
    this.records.forEach((r, i) => {
      if (r.event === "resume") out = out.filter((p) => p.step < r.step); // steps past the checkpoint were redone
      if ("loss" in r && "tok_s" in r)
        out.push({ step: r.step, t: this.t(i), tokens: r.tokens_seen ?? null, loss: r.loss, lr: r.lr ?? null,
          gnorm: r.gnorm ?? null, tokS: r.tok_s ?? null, mfu: r.mfu ?? null, mem: r.mem_gb ?? null, moe: r.moe_max_load ?? null });
    });
    return out;
  }

  /** Validation losses, each at the tokens read through its step (it runs after that step's update). */
  val(tr = this.train()): ValPoint[] {
    const s = this.schedule();
    let out: ValPoint[] = [];
    this.records.forEach((r, i) => {
      if (r.event === "resume") out = out.filter((p) => p.step < r.step);
      if (r.val) out.push({ step: r.step, t: this.t(i), tokens: this.at(r.step + 1, tr, s).tokens!, ...r.val });
    });
    return out;
  }

  /** Benchmark evaluations of this run's checkpoints, one per step (a re-run replaces the earlier score). */
  private evalRecords(): Rec[] {
    const path = join(this.dir, "evals.jsonl");
    if (!existsSync(path)) return [];
    const byStep = new Map<number, Rec>();
    for (const line of readFileSync(path, "utf8").split("\n")) {
      const r = line ? parseLine(line) : null;
      if (r?.bench) byStep.set(r.step, r);
    }
    return [...byStep.values()].sort((a, b) => a.step - b.step);
  }

  /** The checkpoint being scored right now: eval/core.py --watch keeps a marker file while it works. */
  evaluating(now = Date.now() / 1000): { step: number; started: number; where?: string } | null {
    try {
      const e = JSON.parse(readFileSync(join(this.dir, "evaluating.json"), "utf8"));
      return now - (e.time ?? e.started) < 1800 ? e : null; // older: left behind by an evaluator that died (the Mac's
      // follower refreshes its marker's time while it scores)
    } catch {
      return null;
    }
  }

  evals(tr = this.train()): EvalPoint[] {
    const when = (step: number) => tr.findLast((p) => p.step < step)?.t ?? null; // the checkpoint is saved after step - 1
    return this.evalRecords().map((r) => ({ step: r.step, tokens: r.tokens, t: when(r.step), examples: r.examples_per_task,
      bench: r.bench, tasks: r.tasks ?? {} }));
  }

  /** Trainer events, automatic alerts, benchmark results and hand-written notes (runs/<run>/notices.jsonl). */
  notices(title = this.title(), now = Date.now() / 1000): Notice[] {
    const out: Notice[] = [];
    const add = (time: number | null, level: Level, text: string) => out.push({ time: time ?? 0, level, text, run: title });
    let budget = 0; // the step budget so far: a resume that changes it extends (or shortens) the run
    this.records.forEach((r, i) => {
      const t = this.t(i);
      switch (r.event) {
        case "start":
          add(t, "info", `run started: ${(r.steps ?? 0).toLocaleString()} steps, ${(tokensRead(this.schedule(r), 0, r.steps ?? 0) / 1e9).toFixed(2)}B tokens`);
          budget = r.steps ?? 0;
          break;
        case "resume":
          add(t, "warn", `run resumed from the checkpoint at step ${r.step.toLocaleString()}` + (budget && r.steps && r.steps !== budget
            ? `, now to ${r.steps.toLocaleString()} steps (${(tokensRead(this.schedule(r), 0, r.steps) / 1e9).toFixed(2)}B tokens)` : ""));
          budget = r.steps ?? budget;
          break;
        case "decay_mix": add(t, "info", `step ${r.step.toLocaleString()}: learning-rate decay began and the data mix switched to the decay phase`); break;
        case "grow": add(t, "info", `step ${r.step.toLocaleString()}: depth grew to ${r.layers} layers (${params(r.params ?? 0)} parameters)`); break;
        case "tst_end": add(t, "info", `step ${r.step.toLocaleString()}: the bag phase ended; plain next-token training from here`); break;
        case "skip": add(t, "alert", `step ${r.step.toLocaleString()}: update skipped (${r.reason})`); break;
        case "preempted": add(t, "warn", `step ${r.step.toLocaleString()}: stopped by signal ${r.signal}, checkpoint saved`); break;
        case "done": add(t, "info", `training finished at step ${r.step.toLocaleString()}, ${((r.tokens_seen ?? 0) / 1e9).toFixed(2)}B tokens`); break;
      }
    });
    const tr = this.train(), evals = this.evalRecords(), live = this.evaluating(now);
    for (let k = 20; k < tr.length; k++) { // loss spike: above median + 6 MAD of the previous 20 windows, and +5%
      const w = tr.slice(k - 20, k).map((p) => p.loss!).filter((x) => x != null);
      const med = median(w), mad = median(w.map((x) => Math.abs(x - med))) || 1e-3, x = tr[k]!.loss;
      if (x == null || !Number.isFinite(x)) add(tr[k]!.t, "alert", `step ${tr[k]!.step.toLocaleString()}: non-finite loss`);
      else if (x > med + 6 * mad && x > med * 1.05)
        add(tr[k]!.t, "alert", `step ${tr[k]!.step.toLocaleString()}: loss spike ${x.toFixed(3)} (recent median ${med.toFixed(3)})`);
    }
    // throughput: one notice per stretch of windows under 80% of the median before it. A single slow window follows
    // every validation and checkpoint, so it takes two in a row; stretches while a benchmark shared the GPU are
    // expected and reported with that benchmark instead.
    const sharing = (a: number | null, b: number | null) => a != null && b != null &&
      (evals.some((e) => shares(e) && e.started < b + 30 && e.time > a - 30) || (live != null && shares(live) && live.started < b + 30));
    for (let k = 13; k < tr.length;) {
      const base = median(tr.slice(k - 13, k - 1).map((p) => p.tokS ?? 0).filter(Boolean));
      const slow = (p: TrainPoint) => p.tokS != null && p.tokS < 0.8 * base;
      if (tr[k]!.step <= 20 || !slow(tr[k - 1]!) || !slow(tr[k]!)) { k++; continue; }
      let j = k;
      while (j + 1 < tr.length && slow(tr[j + 1]!)) j++;
      const s = tr.slice(k - 1, j + 1), mean = s.reduce((x, p) => x + p.tokS!, 0) / s.length;
      if (!sharing(tr[k - 2]?.t ?? s[0]!.t, s.at(-1)!.t))
        add(s[0]!.t, "warn", `steps ${s[0]!.step.toLocaleString()}–${s.at(-1)!.step.toLocaleString()}: ` +
          `${(mean / 1e3).toFixed(0)}k tok/s, ${((100 * mean) / base).toFixed(0)}% of the rate before`);
      k = j + 13; // the next baseline starts after this stretch
    }
    for (const e of evals) {
      const speed = shares(e) ? sharedCost(e, tr).speed : null, b = e.bench, min = Math.round((e.time - e.started) / 60);
      add(e.time, "note", `step ${e.step.toLocaleString()} benchmarks: CORE ${b.CORE?.toFixed(4)}` +
        (b["CORE answer loss"] != null ? `, answer loss ${b["CORE answer loss"].toFixed(3)}` : "") +
        (e.where === "mac" ? ` · scored on the Mac in ${min} min` : e.started ? ` · scored in ${min} min on the shared GPU` : "") +
        (speed ? `, training at ${Math.round(100 * speed)}% speed meanwhile` : ""));
    }
    // benchmarks falling behind: training has passed two more scoring intervals since the last score, so the scorer
    // has stopped or keeps failing (it once skipped every checkpoint after a depth growth without saying so)
    const scored = evals.map((e) => e.step), every = scored.length > 1
      ? Math.min(...scored.slice(1).map((x, k) => x - scored[k]!).filter((d) => d > 0)) : scored[0] ?? 0;
    const finished = this.records.findLastIndex((r) => r.event === "done") > (this.sessions().at(-1)?.i ?? -1);
    const late = tr.find((p) => every > 0 && p.step > scored.at(-1)! + 2 * every);
    if (late && !finished && !(live && live.step > scored.at(-1)!))
      add(late.t, "alert", `no benchmark score since step ${scored.at(-1)!.toLocaleString()} while training passed step ` +
        `${late.step.toLocaleString()}: the scorer has stopped or keeps failing`);
    const manual = join(this.dir, "notices.jsonl");
    if (existsSync(manual))
      for (const line of readFileSync(manual, "utf8").split("\n")) {
        const n = line ? parseLine(line) : null;
        if (n?.text) add(n.time, n.level ?? "note", n.text);
      }
    return out.sort((a, b) => b.time - a.time);
  }

  /** Per-source share of each batch in the stable and decay phases, tokens drawn so far, epochs of each pool and the
   * latest validation loss. The loader draws each sequence's source at these odds (chrysalis/data.py). */
  sources(tr = this.train(), va = this.val(tr)): Source[] {
    const a = this.head().args ?? {};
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
    const step = tr.length ? tr.at(-1)!.step + 1 : 0;
    // Each session draws the stable mix before its own decay start and the decay mix after: a run extended past its
    // decay switched once at its first budget and switches again at its new one.
    let stableTok = 0, decayTok = 0;
    const ss = this.sessions();
    ss.forEach(({ r }, k) => {
      const from = r.step ?? 0, to = k + 1 < ss.length ? ss[k + 1]!.r.step ?? 0 : step, s = this.schedule(r);
      stableTok += tokensRead(s, from, Math.min(to, s.decayStart));
      decayTok += tokensRead(s, Math.max(from, s.decayStart), to);
    });
    return [...new Set([...Object.keys(stable), ...Object.keys(decay)])].map((key) => {
      let pool: number | null = null;
      try {
        pool = JSON.parse(readFileSync(join(a.data ?? "/root/data", "tokens", key, "meta.json"), "utf8")).train ?? null;
      } catch { /* source not prepared on this box */ }
      const drawn = (stable[key] ?? 0) * stableTok + (decay[key] ?? 0) * decayTok;
      const [name, category] = SOURCES[key] ?? [key, "other"];
      return { key, name, category, stable: stable[key] ?? 0, decay: decay[key] ?? 0, pool, drawn,
        epochs: pool ? drawn / pool : null, val: (va.at(-1)?.[key] as number | undefined) ?? null };
    });
  }

  /** The hourly rate of the machine this run trained on, if not this box's: runs/<name>/price (e.g. moved here). */
  private rate(): number | null {
    try { return Number(readFileSync(join(this.dir, "price"), "utf8")) || null; } catch { return null; }
  }

  data(alive: Set<string>, boxPrice: number, now = Date.now() / 1000): RunData {
    const h = this.head(), tr = this.train(), va = this.val(tr), sch = this.schedule(), price = this.rate() ?? boxPrice;
    const current = this.sessions().at(-1)?.i ?? -1; // a "done" before the latest resume ended an earlier session
    const done = this.records.some((r, i) => r.event === "done" && i > current);
    const last = Math.max(0, ...this.records.map((_, i) => this.t(i) ?? 0));
    const running = alive.has(this.name) && !done;
    const status: Status = done ? "done" : running ? (now - last < 600 ? "running" : "stalled") : "stopped";
    const tokS = median(tr.slice(-12).filter((p) => p.step > 0 && p.tokS).map((p) => p.tokS!));
    const tokens = tr.at(-1)?.tokens ?? 0, steps = sch.steps;
    // ETA: the usual rate (windows with no benchmark on the GPU), plus what the benchmarks still to come will cost at
    // the rate the past ones did. Scoring the final checkpoint happens after training and isn't included.
    const evals = this.evalRecords().filter(shares), live = this.evaluating(now);
    const shared = (p: TrainPoint) => p.t != null &&
      (evals.some((e) => p.t! > e.started && p.t! <= e.time + 30) || (live != null && shares(live) && p.t > live.started));
    // The ETA is in compute, not tokens: a bag-phase step reads a bag of tokens per position for the same work, and
    // after depth growth a step costs more. Remaining FLOPs ÷ the recent FLOP rate (positions per second × FLOPs each).
    const flopRate = median(tr.slice(-60).filter((p) => p.step > 0 && p.tokS && !shared(p))
      .map((p) => (flopsRead(sch, p.step, p.step + 1) * p.tokS!) / tokensRead(sch, p.step, p.step + 1)));
    const step = tr.length ? tr.at(-1)!.step + 1 : 0, every = evals.length > 1 ? evals[1]!.step - evals[0]!.step : 0;
    const lost = evals.map((e) => sharedCost(e, tr)).filter((c) => c.speed != null).map((c) => c.seconds * (1 - c.speed!));
    const ahead = every > 0 && lost.length ? Math.floor((steps - 1) / every) - Math.floor(step / every) : 0;
    const overhead = ahead > 0 ? (ahead * lost.reduce((x, y) => x + y, 0)) / lost.length : 0;
    let busy = 0; // GPU time: gaps between logged windows, minus pauses longer than an hour (a stopped run)
    for (let k = 1; k < tr.length; k++) {
      const a = tr[k - 1]!.t, b = tr[k]!.t;
      if (a != null && b != null && b - a < 3600) busy += Math.max(0, b - a);
    }
    // the bag phase's end: when the log reached it, or for a running run, when the FLOP rate gets it there
    const bagEnd = this.at(sch.bagEnd, tr, sch);
    if (bagEnd.t == null && running && flopRate) bagEnd.t = last + flopsRead(sch, step, sch.bagEnd) / flopRate;
    return {
      name: this.name, title: this.title(), status, step, steps,
      tokens, target: this.at(steps, tr, sch).tokens!, tokS,
      eta: running && flopRate && step < steps ? flopsRead(sch, step, steps) / flopRate + overhead : null,
      started: this.t(0), last, gpuHours: busy / 3600, cost: (busy / 3600) * price,
      params: this.size().params ?? null, active: h.active_non_embed ?? null, schedule: sch,
      bagPhase: sch.bagEnd > 0 ? { from: this.at(0, tr, sch), to: bagEnd } : null,
      train: tr, val: va, evals: this.evals(tr), evaluating: this.evaluating(now), sources: this.sources(tr, va),
      config: h.config ?? {}, args: h.args ?? {},
    };
  }
}

/** Runs (paths relative to `root`) that a live train.py is writing (its --out), from /proc. */
export function aliveRuns(root: string): Set<string> {
  const out = new Set<string>();
  let pids: string[] = [];
  try {
    pids = readdirSync("/proc").filter((p) => /^\d+$/.test(p));
  } catch { return out; }
  for (const pid of pids) {
    try {
      const args = readFileSync(`/proc/${pid}/cmdline`, "utf8").split("\0");
      const i = args.indexOf("--out");
      if (i < 0 || !args.some((x) => x.endsWith("train.py")) || !args[i + 1]) continue;
      out.add(relative(root, resolve(readlinkSync(`/proc/${pid}/cwd`), args[i + 1]!)));
    } catch { /* the process exited while we looked */ }
  }
  return out;
}

export class Board {
  runs = new Map<string, Run>();

  constructor(readonly root: string, readonly price: number, readonly telemetry: Telemetry) {}

  /** Main runs only: runs/<name>/log.jsonl. Experiments grouped as runs/<group>/<name> stay off the dashboard, and
   * moving a finished run into a group (e.g. runs/archive/) retires it. */
  scan() {
    for (const name of readdirSync(this.root).sort()) {
      if (!existsSync(join(this.root, name, "log.jsonl"))) continue;
      if (!this.runs.has(name)) this.runs.set(name, new Run(this.root, name));
      try { this.runs.get(name)!.refresh(); } catch { /* being rewritten; next poll */ }
    }
    for (const name of this.runs.keys()) if (!existsSync(join(this.root, name, "log.jsonl"))) this.runs.delete(name);
  }

  state(): State {
    this.scan();
    const alive = aliveRuns(this.root), now = Date.now() / 1000;
    const active = (r: RunData) => (r.status === "running" || r.status === "stalled" ? 0 : 1);
    // runs/box.json describes the machine: {"price_per_hour": 0.497, "rented_at": "2026-10-01T15:30:00Z"}
    let box: { price_per_hour?: number; rented_at?: string } = {};
    try { box = JSON.parse(readFileSync(join(this.root, "box.json"), "utf8")); } catch { /* none: --price only */ }
    const price = box.price_per_hour ?? this.price, since = box.rented_at ? Date.parse(box.rented_at) / 1000 : null;
    const runs = [...this.runs.values()].filter((r) => r.records.length).map((r) => r.data(alive, price, now))
      .sort((a, b) => active(a) - active(b) || (b.started ?? 0) - (a.started ?? 0));
    const seen = new Map<string, number>(); // two runs of the same model: tell them apart by start date
    for (const r of runs) seen.set(r.title, (seen.get(r.title) ?? 0) + 1);
    for (const r of runs)
      if (seen.get(r.title)! > 1 && r.started) r.title += ` · ${new Date(r.started * 1000).toISOString().slice(0, 16).replace("T", " ")} UTC`;
    const t0 = Math.min(now - 3600, ...runs.map((r) => r.started ?? now));
    const tel = this.telemetry.samples.filter((s) => s.time >= t0 - 60);
    const stride = Math.max(1, Math.floor(tel.length / 1500));
    return {
      now, gpu: this.telemetry.gpu, price, runs, box: since ? { since, cost: ((now - since) / 3600) * price } : null,
      notices: runs.flatMap((r) => this.runs.get(r.name)!.notices(r.title, now)).sort((a, b) => b.time - a.time).slice(0, 100),
      telemetry: tel.filter((_, i) => i % stride === 0).slice(-1500),
    };
  }
}
