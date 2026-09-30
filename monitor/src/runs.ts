// Run logs -> dashboard state. Read-only: tails runs/<run>/log.jsonl written by train.py, never touches training.
import { closeSync, existsSync, openSync, readdirSync, readFileSync, readlinkSync, readSync, statSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import type { DataRow, Level, Notice, RunSummary, State, Status, TrainPoint, ValPoint } from "./types.ts";
import type { Telemetry } from "./telemetry.ts";

type Rec = Record<string, any>;

const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? (s.length % 2 ? s[(s.length - 1) / 2]! : (s[s.length / 2 - 1]! + s[s.length / 2]!) / 2) : 0;
};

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
  private offset = 0;
  private stamped = new Map<number, number>();

  constructor(readonly root: string, readonly name: string) {
    this.dir = join(root, name);
  }

  /** Reads lines appended since the last call. Records without a `time` (logs from before train.py stamped them)
   * get one: arrival time for lines seen live, and for lines already there, a reconstruction backwards from the
   * file's modification time using each training window's tokens / tok_s. */
  refresh(now = Date.now() / 1000) {
    const path = join(this.dir, "log.jsonl");
    const size = statSync(path).size;
    if (size <= this.offset) return;
    const buf = Buffer.alloc(size - this.offset);
    const fd = openSync(path, "r");
    readSync(fd, buf, 0, buf.length, this.offset);
    closeSync(fd);
    const end = buf.lastIndexOf(10) + 1; // complete lines only
    if (!end) return;
    this.offset += end;
    const initial = this.records.length === 0;
    for (const line of buf.subarray(0, end).toString("utf8").split("\n")) {
      const r = line ? parseLine(line) : null;
      if (!r) continue;
      if (!("time" in r) && !initial) this.stamped.set(this.records.length, now);
      this.records.push(r);
    }
    if (initial && this.records.length) this.backfill(statSync(path).mtimeMs / 1000);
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

  private head(): Rec {
    return this.records.find((r) => r.event === "start" || r.event === "resume") ?? {};
  }

  train(): TrainPoint[] {
    const out: TrainPoint[] = [];
    this.records.forEach((r, i) => {
      if ("loss" in r && "tok_s" in r)
        out.push({ step: r.step, t: this.t(i), loss: r.loss, lr: r.lr ?? null, gnorm: r.gnorm ?? null, tokS: r.tok_s ?? null,
          mfu: r.mfu ?? null, mem: r.mem_gb ?? null, moe: r.moe_max_load ?? null, tokens: r.tokens_seen ?? null });
    });
    return out;
  }

  val(): ValPoint[] {
    const out: ValPoint[] = [];
    this.records.forEach((r, i) => { if (r.val) out.push({ step: r.step, t: this.t(i), ...r.val }); });
    return out;
  }

  summary(alive: Set<string>, price: number, now = Date.now() / 1000): RunSummary {
    const head = this.head(), args = head.args ?? {}, tr = this.train(), va = this.val();
    const done = this.records.some((r) => r.event === "done");
    const times = this.records.map((_, i) => this.t(i) ?? 0);
    const last = Math.max(0, ...times);
    const running = alive.has(this.name) && !done;
    const status: Status = done ? "done" : running ? (now - last < 600 ? "running" : "stalled") : "stopped";
    const tps = tr.slice(-12).filter((p) => p.step > 0 && p.tokS).map((p) => p.tokS!);
    const tokS = median(tps);
    const lastTrain = tr.at(-1);
    const tokens = lastTrain?.tokens ?? 0, target = head.tokens ?? 0;
    let busy = 0; // GPU time: gaps between logged windows, minus pauses longer than an hour (a stopped run)
    for (let k = 1; k < tr.length; k++) {
      const a = tr[k - 1]!.t, b = tr[k]!.t;
      if (a != null && b != null && b - a < 3600) busy += Math.max(0, b - a);
    }
    const started = this.t(0);
    return {
      name: this.name, status, arch: head.arch, step: lastTrain ? lastTrain.step + 1 : 0, steps: head.steps ?? 0,
      tokens, target, tokS, eta: running && tokS && target > tokens ? (target - tokens) / tokS : null,
      started, last, elapsed: started ? last - started : 0, gpuHours: busy / 3600, cost: (busy / 3600) * price,
      loss: lastTrain?.loss ?? null, loss0: tr[0]?.loss ?? null, val: va.at(-1)?.mean ?? null, val0: va[0]?.mean ?? null,
      mfu: lastTrain?.mfu ?? null, mem: lastTrain?.mem ?? null, moe: lastTrain?.moe ?? null,
      skipped: this.records.findLast((r) => "skipped" in r)?.skipped ?? 0,
      batch: args.batch_tokens ?? null, seq: args.seq_len ?? null, params: head.params ?? null,
      active: head.active_non_embed ?? null, benchmarks: this.benchmarks(),
    };
  }

  benchmarks(): Record<string, number> {
    const out: Record<string, number> = {};
    for (const p of [join(this.root, `${this.name}-core.log`), join(this.dir, "core.log")]) {
      if (!existsSync(p)) continue;
      const text = readFileSync(p, "utf8");
      for (const [key, label] of [["CORE", "CORE"], ["ANSWER_LOSS", "answer loss"]] as const) {
        const m = text.match(new RegExp(`^${key} ([-0-9.]+)`, "m"));
        if (m) out[label] = Number(m[1]);
      }
    }
    return out;
  }

  /** Trainer events, automatic alerts and hand-written notices (runs/<run>/notices.jsonl), newest first. */
  notices(): Notice[] {
    const out: Notice[] = [];
    const add = (time: number | null, level: Level, text: string) => out.push({ time: time ?? 0, level, text });
    this.records.forEach((r, i) => {
      const t = this.t(i);
      switch (r.event) {
        case "start":
          add(t, "info", `run started: ${r.arch} ${r.config?.d}x${r.config?.layers}, ${r.steps} steps, ` +
            `${((r.tokens ?? 0) / 1e9).toFixed(2)}B tokens`);
          break;
        case "resume": add(t, "warn", `run resumed from the checkpoint at step ${r.step}`); break;
        case "decay_mix": add(t, "info", `step ${r.step}: learning-rate decay began; data switched to the decay mix`); break;
        case "skip": add(t, "alert", `step ${r.step}: update skipped (${r.reason})`); break;
        case "preempted": add(t, "warn", `step ${r.step}: stopped by signal ${r.signal}, checkpoint saved`); break;
        case "done": add(t, "info", `run finished at step ${r.step}, ${((r.tokens_seen ?? 0) / 1e9).toFixed(2)}B tokens`); break;
      }
    });
    const tr = this.train();
    for (let k = 20; k < tr.length; k++) { // loss spike: above median + 6 MAD of the previous 20 windows, and +5%
      const w = tr.slice(k - 20, k).map((p) => p.loss!).filter((x) => x != null);
      const med = median(w), mad = median(w.map((x) => Math.abs(x - med))) || 1e-3, x = tr[k]!.loss;
      if (x == null || !Number.isFinite(x)) add(tr[k]!.t, "alert", `step ${tr[k]!.step}: non-finite loss`);
      else if (x > med + 6 * mad && x > med * 1.05)
        add(tr[k]!.t, "alert", `step ${tr[k]!.step}: loss spike ${x.toFixed(3)} (recent median ${med.toFixed(3)})`);
    }
    for (let k = 13; k < tr.length; k++) { // throughput: two windows in a row under 80% of the median before them
      // (one slow window follows every evaluation and checkpoint, whose time the trainer's timing includes)
      const med = median(tr.slice(k - 13, k - 1).map((p) => p.tokS ?? 0).filter(Boolean));
      const slow = (p: TrainPoint) => p.tokS != null && p.tokS < 0.8 * med;
      if (tr[k]!.step > 20 && slow(tr[k - 1]!) && slow(tr[k]!))
        add(tr[k]!.t, "warn", `step ${tr[k]!.step}: throughput ${(tr[k]!.tokS! / 1e3).toFixed(0)}k tok/s, ` +
          `${((100 * tr[k]!.tokS!) / med).toFixed(0)}% of the recent median`);
    }
    const manual = join(this.dir, "notices.jsonl");
    if (existsSync(manual))
      for (const line of readFileSync(manual, "utf8").split("\n")) {
        const n = line ? parseLine(line) : null;
        if (n?.text) add(n.time, n.level ?? "note", n.text);
      }
    return out.sort((a, b) => b.time - a.time);
  }

  feed(n = 60) {
    const out: { t: number | null; text: string }[] = [];
    for (let i = Math.max(0, this.records.length - n); i < this.records.length; i++) {
      const r = this.records[i]!;
      let text: string;
      if (r.val) {
        text = `step ${r.step} · validation ${r.val.mean?.toFixed(4)} · ` +
          Object.entries(r.val).filter(([k]) => k !== "mean").map(([k, v]) => `${k} ${(v as number)?.toFixed(3)}`).join(" ");
      } else if ("loss" in r) {
        text = `step ${r.step} · loss ${r.loss?.toFixed(4)} · lr ${r.lr?.toExponential(2)} · grad norm ${r.gnorm?.toFixed(3)} · ` +
          `${((r.tok_s ?? 0) / 1e3).toFixed(1)}k tok/s · MFU ${r.mfu?.toFixed(3)} · MoE max load ${r.moe_max_load?.toFixed(2)}`;
      } else {
        text = Object.entries(r).filter(([k]) => !["config", "args", "time"].includes(k)).map(([k, v]) => `${k} ${v}`).join(" · ");
      }
      out.push({ t: this.t(i), text });
    }
    return out.reverse();
  }

  about() {
    const h = this.head();
    return { config: h.config, args: h.args, flops_per_token: h.flops_per_token, accum: h.accum };
  }

  /** Per-source mix (stable and decay phases), pool size, tokens drawn so far, epochs and latest validation loss. */
  data(): State["data"] {
    const h = this.head(), a = h.args ?? {};
    const parse = (m?: string) => Object.fromEntries((m ?? "").split(",").filter(Boolean).map((kv) => {
      const [k, v] = kv.split("=");
      return [k!, Number(v)];
    }));
    const norm = (m: Record<string, number>) => {
      const s = Object.values(m).reduce((x, y) => x + y, 0);
      return Object.fromEntries(Object.entries(m).map(([k, v]) => [k, s ? v / s : 0]));
    };
    const mix = norm(parse(a.mix)), decayRaw = parse(a.decay_mix), decay = norm(Object.keys(decayRaw).length ? decayRaw : parse(a.mix));
    const steps = h.steps ?? 0, batch = a.batch_tokens ?? 0, decayStart = Math.floor(steps * (1 - (a.decay_frac ?? 0.25)));
    const tr = this.train(), va = this.val(), step = tr.length ? tr.at(-1)!.step + 1 : 0;
    const stableTok = Math.min(step, decayStart) * batch, decayTok = Math.max(0, step - decayStart) * batch;
    const rows: DataRow[] = [...new Set([...Object.keys(mix), ...Object.keys(decay)])].map((source) => {
      let pool: number | null = null;
      try {
        pool = JSON.parse(readFileSync(join(a.data ?? "/root/data", "tokens", source, "meta.json"), "utf8")).train ?? null;
      } catch { /* source not prepared on this box */ }
      const drawn = (mix[source] ?? 0) * stableTok + (decay[source] ?? 0) * decayTok;
      return { source, stable: mix[source] ?? 0, decay: decay[source] ?? 0, pool, drawn, epochs: pool ? drawn / pool : null,
        val: (va.at(-1)?.[source] as number | undefined) ?? null };
    });
    return { rows, decayStart, step };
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

  /** runs/<name>/log.jsonl, plus one level of grouping: runs/<group>/<name>/log.jsonl. */
  scan() {
    const has = (...p: string[]) => existsSync(join(this.root, ...p, "log.jsonl"));
    const names: string[] = [];
    for (const name of readdirSync(this.root).sort()) {
      if (has(name)) names.push(name);
      else if (statSync(join(this.root, name)).isDirectory())
        for (const sub of readdirSync(join(this.root, name)).sort()) if (has(name, sub)) names.push(`${name}/${sub}`);
    }
    for (const name of names) {
      if (!this.runs.has(name)) this.runs.set(name, new Run(this.root, name));
      try { this.runs.get(name)!.refresh(); } catch { /* being rewritten; next poll */ }
    }
  }

  state(selected: string | null): State {
    this.scan();
    const alive = aliveRuns(this.root);
    const order = (s: RunSummary) => (s.status === "running" || s.status === "stalled" ? 0 : 1);
    const runs = [...this.runs.values()].filter((r) => r.records.length);
    const summaries = runs.map((r) => r.summary(alive, this.price)).sort((a, b) => order(a) - order(b) || b.last - a.last);
    const sel = (selected && this.runs.get(selected)) || (summaries[0] && this.runs.get(summaries[0].name));
    const t0 = (sel && sel.t(0)) ?? Date.now() / 1000 - 3600;
    const tel = this.telemetry.samples.filter((s) => s.time >= t0 - 60);
    const stride = Math.max(1, Math.floor(tel.length / 1500));
    const state: State = {
      now: Date.now() / 1000, gpu: this.telemetry.gpu, price: this.price, runs: summaries,
      totalCost: summaries.reduce((x, s) => x + s.cost, 0), telemetry: tel.filter((_, i) => i % stride === 0).slice(-1500),
    };
    if (sel)
      Object.assign(state, { selected: sel.name, train: sel.train(), val: sel.val(), notices: sel.notices().slice(0, 80),
        feed: sel.feed(), about: sel.about(), data: sel.data() });
    return state;
  }
}
