import { expect, test } from "bun:test";
import { appendFileSync, mkdirSync, mkdtempSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Run, parseLine } from "./runs.ts";

const BATCH = 262144;
const start = { event: "start", step: 0, arch: "chrysalis", steps: 100, tokens: 100 * BATCH, params: 1, active_non_embed: 1,
  config: { d: 512, layers: 8 },
  args: { batch_tokens: BATCH, seq_len: 4096, decay_frac: 0.25, mix: "a=0.75,b=0.25", decay_mix: "a=0.5,b=0.5", data: "" } };
const window = (step: number, loss: number, tokS = 100_000) =>
  ({ step, loss, lr: 0.005, gnorm: 0.3, tok_s: tokS, mfu: 0.4, mem_gb: 20, moe_max_load: 1.2, tokens_seen: (step + 1) * BATCH, skipped: 0 });

function runDir(records: object[], mtime?: number) {
  const root = mkdtempSync(join(tmpdir(), "monitor-"));
  mkdirSync(join(root, "r"));
  writeFileSync(join(root, "r", "log.jsonl"), records.map((r) => JSON.stringify(r)).join("\n") + "\n");
  if (mtime) utimesSync(join(root, "r", "log.jsonl"), mtime, mtime);
  return root;
}

test("Python's NaN and Infinity parse as null", () => {
  expect(parseLine('{"step": 3, "loss": NaN, "gnorm": Infinity, "x": -Infinity}')).toEqual({ step: 3, loss: null, gnorm: null, x: null });
});

test("records without timestamps are reconstructed backwards from the file time and tokens / tok_s", () => {
  const recs = [start, window(0, 11), window(10, 8), window(20, 6)];
  const run = new Run(runDir(recs, 1_000_000), "r");
  run.refresh();
  const window_s = (10 * BATCH) / 100_000; // 10 steps of 262k tokens at 100k tok/s
  expect(run.t(3)).toBeCloseTo(1_000_000, 0);
  expect(run.t(2)).toBeCloseTo(1_000_000 - window_s, 3);
  expect(run.t(1)).toBeCloseTo(1_000_000 - 2 * window_s, 3);
});

test("lines that arrive while watching are stamped on arrival; logged times are kept", () => {
  const root = runDir([start, window(0, 11)], 1_000_000);
  const run = new Run(root, "r");
  run.refresh(2_000_000);
  appendFileSync(join(root, "r", "log.jsonl"), JSON.stringify(window(10, 8)) + "\n" + JSON.stringify({ ...window(20, 7), time: 5 }) + "\n");
  run.refresh(2_000_100);
  expect(run.t(2)).toBe(2_000_100);
  expect(run.t(3)).toBe(5);
});

test("alerts: a loss spike, a non-finite loss, and throughput only when two windows in a row are slow", () => {
  const recs: object[] = [start];
  for (let s = 0; s < 30; s++) recs.push(window(s * 10, 3 + 0.01 * Math.sin(s)));
  recs.push(window(300, 3.6)); // spike
  recs.push(window(310, 3.0, 60_000)); // one slow window: no alert
  recs.push(window(320, 3.0));
  recs.push(window(330, 3.0, 60_000), window(340, 3.0, 60_000)); // two in a row: alert
  recs.push({ ...window(350, 0), loss: "NaN" }, { event: "skip", step: 351, reason: "non-finite gradient norm" });
  const run = new Run(runDir(recs.map((r: any) => (r.loss === "NaN" ? { ...r, loss: null } : r)), 1_000_000), "r");
  run.refresh();
  const texts = run.notices().map((n) => n.text);
  expect(texts.some((t) => t.startsWith("step 300: loss spike"))).toBe(true);
  expect(texts.some((t) => t.startsWith("step 310: throughput"))).toBe(false);
  expect(texts.some((t) => t.startsWith("step 340: throughput"))).toBe(true);
  expect(texts.some((t) => t.startsWith("step 350: non-finite loss"))).toBe(true);
  expect(texts.some((t) => t.startsWith("step 351: update skipped"))).toBe(true);
});

test("status follows the trainer process and the done event", () => {
  const now = 1_000_000;
  const run = new Run(runDir([{ ...start, time: now - 100 }, { ...window(0, 11), time: now - 10 }]), "r");
  run.refresh();
  expect(run.summary(new Set(["r"]), 1, now).status).toBe("running");
  expect(run.summary(new Set(["r"]), 1, now + 3600).status).toBe("stalled");
  expect(run.summary(new Set(), 1, now).status).toBe("stopped");
});

test("data mix: tokens drawn per source across the stable and decay phases, and epochs of each pool", () => {
  const root = runDir([start, window(89, 3)]);
  for (const [src, pool] of [["a", 100 * BATCH], ["b", 10 * BATCH]] as const) {
    mkdirSync(join(root, "data", "tokens", src), { recursive: true });
    writeFileSync(join(root, "data", "tokens", src, "meta.json"), JSON.stringify({ train: pool }));
  }
  const run = new Run(root, "r");
  run.refresh();
  run.records[0].args.data = join(root, "data");
  const rows = Object.fromEntries(run.data()!.rows.map((r) => [r.source, r]));
  // 90 steps: 75 in the stable phase (a 75%, b 25%), 15 in the decay phase (50/50)
  expect(rows.a!.drawn).toBeCloseTo((75 * 0.75 + 15 * 0.5) * BATCH, 0);
  expect(rows.b!.epochs).toBeCloseTo((75 * 0.25 + 15 * 0.5) / 10, 6);
});
