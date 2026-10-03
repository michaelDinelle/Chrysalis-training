import { expect, test } from "bun:test";
import { appendFileSync, mkdirSync, mkdtempSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Board, Run, parseLine } from "./runs.ts";
import type { Telemetry } from "./telemetry.ts";
import { flopsRead, tokensRead } from "./types.ts";

const BATCH = 262144;
const start = { event: "start", step: 0, arch: "chrysalis", steps: 100, tokens: 100 * BATCH, params: 634_765_566,
  active_non_embed: 94_870_782, config: { d: 768, layers: 12, moe_experts: 32 },
  args: { batch_tokens: BATCH, seq_len: 4096, decay_frac: 0.25, mix: "ew_hq=0.75,dclm=0.25", decay_mix: "ew_hq=0.5,dclm=0.5", data: "" } };
const window = (step: number, loss: number, tokS = 100_000, time?: number) =>
  ({ step, loss, lr: 0.005, gnorm: 0.3, tok_s: tokS, mfu: 0.4, mem_gb: 20, moe_max_load: 1.2, tokens_seen: (step + 1) * BATCH,
    skipped: 0, ...(time == null ? {} : { time }) });

function runDir(records: object[], mtime?: number, name = "r") {
  const root = mkdtempSync(join(tmpdir(), "monitor-"));
  mkdirSync(join(root, name), { recursive: true });
  writeFileSync(join(root, name, "log.jsonl"), records.map((r) => JSON.stringify(r)).join("\n") + "\n");
  if (mtime) utimesSync(join(root, name, "log.jsonl"), mtime, mtime);
  return root;
}

test("Python's NaN and Infinity parse as null", () => {
  expect(parseLine('{"step": 3, "loss": NaN, "gnorm": Infinity, "x": -Infinity}')).toEqual({ step: 3, loss: null, gnorm: null, x: null });
});

test("a run is named as its numbered directory reads (chrysalis-3: Chrysalis 3; chrysalis-4-rerun: Chrysalis 4 rerun), else by its architecture; then its size", () => {
  const run = new Run(runDir([start], undefined, "chrysalis-3"), "chrysalis-3");
  run.refresh();
  expect(run.title()).toBe("Chrysalis 3 (635M, 95M active)");
  const rerun = new Run(runDir([start], undefined, "chrysalis-4-rerun"), "chrysalis-4-rerun");
  rerun.refresh();
  expect(rerun.title()).toBe("Chrysalis 4 rerun (635M, 95M active)");
  const other = new Run(runDir([start]), "r");
  other.refresh();
  expect(other.title()).toBe("Chrysalis (635M, 95M active)");
});

test("a run that grows its depth is named by its size after the growth, with a notice", () => {
  const run = new Run(runDir([{ ...start, params: 452_936_304 }, window(0, 11), { event: "grow", step: 50, layers: 12,
    params: 646_188_840, flops_per_token: 920_935_152 }, window(50, 4)]), "r");
  run.refresh();
  expect(run.title()).toBe("Chrysalis (646M, 95M active)");
  expect(run.notices().some((n) => n.text.includes("depth grew to 12 layers (646M parameters)"))).toBe(true);
});

test("costs: each run at its own machine's rate (runs/<name>/price), the box since it was rented (runs/box.json)", () => {
  const root = runDir([start, window(0, 11, 100_000, 1000), window(1, 10, 100_000, 1000 + 1800)]);
  const board = new Board(root, 0.885, { samples: [], gpu: "test" } as unknown as Telemetry);
  writeFileSync(join(root, "box.json"), JSON.stringify({ price_per_hour: 0.5, rented_at: new Date(Date.now() - 2 * 3600e3).toISOString() }));
  expect(board.state().runs[0]!.cost).toBeCloseTo(0.25, 6);  // half an hour of training at this box's rate
  expect(board.state().box!.cost).toBeCloseTo(1.0, 2);  // two hours rented
  writeFileSync(join(root, "r", "price"), "0.885");  // a run moved here from another machine
  expect(board.state().runs[0]!.cost).toBeCloseTo(0.4425, 6);
});

test("an alert when benchmark scores fall more than two intervals behind training", () => {
  const root = runDir([start, ...[0, 10, 20, 30, 40, 50, 60, 70].map((s) => window(s, 5, 100_000, 1000 + s))]);
  writeFileSync(join(root, "r", "evals.jsonl"), [10, 20].map((step) => JSON.stringify({ step, tokens: step * BATCH,
    examples_per_task: 500, bench: { CORE: 0.1 }, tasks: {} })).join("\n") + "\n");
  const run = new Run(root, "r");
  run.refresh();
  expect(run.notices().some((n) => n.level === "alert" && n.text.includes("no benchmark score since step 20"))).toBe(true);
  appendFileSync(join(root, "r", "evals.jsonl"), JSON.stringify({ step: 60, tokens: 60 * BATCH, examples_per_task: 500,
    bench: { CORE: 0.1 }, tasks: {} }) + "\n");
  run.refresh();
  expect(run.notices().some((n) => n.text.includes("no benchmark score"))).toBe(false);
});

test("ETA in compute: token superposition's bags and depth growth's costlier steps are both priced in", () => {
  // 100 steps, bags of 8 for the first 25, the depth grows 8 -> 12 layers at step 50; 1,000 positions/s throughout
  const F = 700e6, lm = 6 * 768 * 65536, grown = F + ((F - lm) * (8 - 4)) / 8, sec = BATCH / 1000;
  const head = { ...start, flops_per_token: F, config: { d: 768, vocab: 65536, layers: 8, attn_every: 4, moe_experts: 32 },
    args: { ...start.args, tst_frac: 0.25, tst_bag: 8, grow_at: 0.5 } };
  const now = 1000 + 10 * sec;
  const run = new Run(runDir([head, ...[1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map((s) => window(s, 6, 8 * 1000, 1000 + s * sec))]), "r");
  run.refresh();
  const eta = run.data(new Set(["r"]), 0.5, now).eta!;
  const expected = ((50 - 11) * F + 50 * grown) * BATCH / (1000 * F);
  expect(Math.abs(eta - expected) / expected).toBeLessThan(0.01);
});

test("only top-level runs are main runs; grouped experiments stay off the page", () => {
  const root = runDir([start]);
  mkdirSync(join(root, "speedrun", "a"), { recursive: true });
  writeFileSync(join(root, "speedrun", "a", "log.jsonl"), JSON.stringify(start) + "\n");
  const board = new Board(root, 1, { samples: [], gpu: "test" } as unknown as Telemetry);
  expect(board.state().runs.map((r) => r.name)).toEqual(["r"]);
});

test("records without timestamps are reconstructed backwards from the file time and tokens / tok_s", () => {
  const run = new Run(runDir([start, window(0, 11), window(10, 8), window(20, 6)], 1_000_000), "r");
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

test("a log rewritten under the dashboard (a run rolled back and branched) is read afresh: nothing stale survives", () => {
  const now = 1_000_000;
  const root = runDir([{ ...start, time: now - 900 }, { ...window(50, 3), time: now - 800 }, { ...window(99, 2.5), time: now - 700 },
    { event: "done", step: 100, tokens_seen: 100 * BATCH, time: now - 690 }]);
  const run = new Run(root, "r");
  run.refresh(now);
  expect(run.data(new Set(), 1, now).status).toBe("done");
  // rolled back to step 50 and resumed toward a larger budget: the file shrinks, then grows past its old length
  const branch = [{ ...start, time: now - 900 }, { ...window(40, 3.1), time: now - 850 },
    { ...start, event: "resume", step: 50, steps: 200, tokens: 200 * BATCH, time: now - 60 }];
  for (let s = 50; s < 120; s += 10) branch.push({ ...window(s, 3), time: now - 50 + s / 10 });
  writeFileSync(join(root, "r", "log.jsonl"), branch.map((r) => JSON.stringify(r)).join("\n") + "\n");
  run.refresh(now);
  const d = run.data(new Set(["r"]), 1, now);
  expect([d.status, d.steps, d.step]).toEqual(["running", 200, 111]);
  expect(run.train().map((p) => p.loss)).not.toContain(2.5);
  expect(run.notices().map((n) => n.text).some((t) => t.startsWith("training finished"))).toBe(false);
});

test("alerts: a loss spike, a non-finite loss, and one slowdown notice per stretch of two or more slow windows", () => {
  const recs: object[] = [start];
  for (let s = 0; s < 30; s++) recs.push(window(s * 10, 3 + 0.01 * Math.sin(s)));
  recs.push(window(300, 3.6)); // spike
  recs.push(window(310, 3.0, 60_000)); // one slow window: no alert
  recs.push(window(320, 3.0));
  recs.push(window(330, 3.0, 60_000), window(340, 3.0, 60_000)); // two in a row: one alert for the stretch
  recs.push({ ...window(350, 0), loss: null }, { event: "skip", step: 351, reason: "non-finite gradient norm" });
  const run = new Run(runDir(recs, 1_000_000), "r");
  run.refresh();
  const texts = run.notices().map((n) => n.text);
  expect(texts.some((t) => t.startsWith("step 300: loss spike"))).toBe(true);
  expect(texts.filter((t) => t.startsWith("steps ")).length).toBe(1);
  expect(texts).toContain("steps 330–340: 60k tok/s, 60% of the rate before");
  expect(texts.some((t) => t.startsWith("step 350: non-finite loss"))).toBe(true);
  expect(texts.some((t) => t.startsWith("step 351: update skipped"))).toBe(true);
});

test("benchmarks: one score per step, and a slowdown while CORE shares the GPU is reported with the score", () => {
  const recs: object[] = [{ ...start, time: 1000 }];
  for (let s = 0; s <= 400; s += 10) recs.push(window(s, 3, s >= 200 && s <= 260 ? 50_000 : 100_000, 1000 + s));
  const root = runDir(recs);
  const ev = (core: number) => ({ step: 200, tokens: 200 * BATCH, started: 1195, time: 1265, examples_per_task: 500,
    bench: { CORE: core, "CORE answer loss": 4.2 }, tasks: {} });
  writeFileSync(join(root, "r", "evals.jsonl"), [ev(0.01), ev(0.05)].map((r) => JSON.stringify(r)).join("\n") + "\n");
  const run = new Run(root, "r");
  run.refresh();
  expect(run.evals()).toEqual([{ step: 200, tokens: 200 * BATCH, t: 1190, examples: 500, bench: { CORE: 0.05, "CORE answer loss": 4.2 },
    tasks: {} }]);
  const texts = run.notices().map((n) => n.text);
  expect(texts).toContain("step 200 benchmarks: CORE 0.0500, answer loss 4.200 · scored in 1 min on the shared GPU, training at 50% speed meanwhile");
  expect(texts.some((t) => t.startsWith("steps "))).toBe(false);
});

test("ETA: the usual rate, not the slowed one while a benchmark shares the GPU, plus the benchmarks still to come", () => {
  const now = 1600;
  const recs: object[] = [{ ...start, steps: 1000, tokens: 1000 * BATCH, time: 1000 }];
  for (let s = 0; s <= 590; s += 10) recs.push(window(s, 3, s >= 400 && s <= 440 ? 50_000 : 100_000, 1000 + s));
  const root = runDir(recs);
  const ev = (step: number, started: number, time: number) =>
    JSON.stringify({ step, tokens: step * BATCH, started, time, examples_per_task: 500, bench: { CORE: 0.1 } });
  writeFileSync(join(root, "r", "evals.jsonl"), ev(200, 1195, 1195) + "\n" + ev(400, 1395, 1445) + "\n"); // every 200 steps
  const run = new Run(root, "r");
  run.refresh();
  const d = run.data(new Set(["r"]), 1, now);
  // 409 steps of 262k tokens left at 100k tok/s, plus the benchmarks at steps 600 and 800, each costing 50 s at half speed
  expect(d.eta).toBeCloseTo((1000 * BATCH - 591 * BATCH) / 100_000 + 2 * 25, 0);
});

test("a benchmark still being scored (its marker file) also explains a slowdown", () => {
  const recs: object[] = [{ ...start, time: 1000 }];
  for (let s = 0; s <= 300; s += 10) recs.push(window(s, 3, s >= 200 ? 50_000 : 100_000, 1000 + s));
  const root = runDir(recs);
  const run = new Run(root, "r");
  run.refresh();
  expect(run.notices(undefined, 1300).some((n) => n.text.startsWith("steps 200–300"))).toBe(true);
  writeFileSync(join(root, "r", "evaluating.json"), JSON.stringify({ step: 200, started: 1195 }));
  expect(run.notices(undefined, 1300).some((n) => n.text.startsWith("steps "))).toBe(false);
  expect(run.evaluating(1300)).toEqual({ step: 200, started: 1195 });
  expect(run.evaluating(1195 + 3600)).toBeNull(); // a marker left behind by an evaluator that died
});

test("status follows the trainer process and the done event", () => {
  const now = 1_000_000;
  const run = new Run(runDir([{ ...start, time: now - 100 }, { ...window(0, 11), time: now - 10 }]), "r");
  run.refresh();
  expect(run.data(new Set(["r"]), 1, now).status).toBe("running");
  expect(run.data(new Set(["r"]), 1, now + 3600).status).toBe("stalled");
  expect(run.data(new Set(), 1, now).status).toBe("stopped");
});

test("a run extended after it finished: running again, toward its new budget, the extension in the resume notice", () => {
  const now = 1_000_000;
  const resume = { ...start, event: "resume", step: 100, steps: 200, tokens: 200 * BATCH };
  const root = runDir([{ ...start, time: now - 900 }, { ...window(99, 3), time: now - 800 },
    { event: "done", step: 100, tokens_seen: 100 * BATCH, time: now - 790 }, { ...resume, time: now - 100 }, { ...window(120, 3.2), time: now - 10 }]);
  const run = new Run(root, "r");
  run.refresh();
  const d = run.data(new Set(["r"]), 1, now);
  expect([d.status, d.steps, d.target]).toEqual(["running", 200, 200 * BATCH]);
  expect(run.notices().map((n) => n.text)).toContain("run resumed from the checkpoint at step 100, now to 200 steps (0.05B tokens)");
});

test("steps redone after a resume replace the earlier session's", () => {
  const run = new Run(runDir([start, window(10, 5), window(20, 4.5), { ...start, event: "resume", step: 15 }, window(20, 4.4)]), "r");
  run.refresh();
  expect(run.train().map((p) => [p.step, p.loss])).toEqual([[10, 5], [20, 4.4]]);
});

test("data mix of an extended run: each session switches to the decay mix at its own decay start", () => {
  const resume = { ...start, event: "resume", step: 100, steps: 200, tokens: 200 * BATCH };
  const root = runDir([start, window(99, 3), { event: "done", step: 100 }, resume, window(169, 3)]);
  const run = new Run(root, "r");
  run.refresh();
  const rows = Object.fromEntries(run.sources().map((r) => [r.key, r]));
  // session 1: steps 0-74 stable, 75-99 decay; session 2 (decay from 150): 100-149 stable, 150-169 decay
  expect(rows.ew_hq!.drawn).toBeCloseTo(((75 + 50) * 0.75 + (25 + 20) * 0.5) * BATCH, 0);
});

test("data mix: tokens drawn per source across the stable and decay phases, epochs of each pool, plain names", () => {
  const root = runDir([start, window(89, 3)]);
  for (const [src, pool] of [["ew_hq", 100 * BATCH], ["dclm", 10 * BATCH]] as const) {
    mkdirSync(join(root, "data", "tokens", src), { recursive: true });
    writeFileSync(join(root, "data", "tokens", src, "meta.json"), JSON.stringify({ train: pool }));
  }
  const run = new Run(root, "r");
  run.refresh();
  run.records[0].args.data = join(root, "data");
  const rows = Object.fromEntries(run.sources().map((r) => [r.key, r]));
  // 90 steps: 75 in the stable phase (75% / 25%), 15 in the decay phase (50/50)
  expect(rows.ew_hq!.drawn).toBeCloseTo((75 * 0.75 + 15 * 0.5) * BATCH, 0);
  expect(rows.dclm!.epochs).toBeCloseTo((75 * 0.25 + 15 * 0.5) / 10, 6);
  expect([rows.ew_hq!.name, rows.ew_hq!.category]).toEqual(["Essential-Web HQ", "web"]);
});

test("a validation point sits at the tokens read so far, also while token superposition reads a bag per position", () => {
  const bag = (step: number) => ({ ...window(step, 6), tokens_seen: (step + 1) * BATCH * 8 });
  const run = new Run(runDir([start, bag(10), { step: 10, val: { mean: 5.4 } }, bag(20), window(30, 3),
    { step: 40, val: { mean: 2.5 } }]), "r");
  run.refresh();
  expect(run.val().map((p) => p.tokens)).toEqual([11 * BATCH * 8, 41 * BATCH]);
});

test("a token-superposition run's planned tokens count the bag phase's extra tokens", () => {
  const run = new Run(runDir([{ ...start, args: { ...start.args, tst_frac: 0.3, tst_bag: 8 } }, window(0, 11)]), "r");
  run.refresh();
  expect(run.notices().some((n) => n.text.includes(`${((100 + 7 * 30) * BATCH / 1e9).toFixed(2)}B tokens`))).toBe(true);
});

test("tokens drawn per source count the bag phase's bags", () => {
  const run = new Run(runDir([{ ...start, args: { ...start.args, tst_frac: 0.3, tst_bag: 8 } }, window(49, 4)]), "r");
  run.refresh();
  const drawn = run.sources().reduce((x, s) => x + s.drawn, 0);
  expect(drawn).toBeCloseTo((50 + 7 * 30) * BATCH, 0);
});

test("the schedule: a bag-phase position reads a bag but costs one position's FLOPs; growth costs the grown model's", () => {
  const s = { steps: 100, batch: 10, bag: 8, bagEnd: 30, decayStart: 75, growStep: 50, layers: 8, grownLayers: 12, fpt: 2, fptGrown: 3 };
  expect(tokensRead(s, 20, 40)).toBe((20 + 7 * 10) * 10);
  expect(flopsRead(s, 0, 100)).toBe((100 * 2 + 50 * 1) * 10);
});

test("a bag-phase run's phase, planned total and validation sit on the same token counts", () => {
  const bagged = (step: number) => ({ ...window(step, 6), tokens_seen: (step + 1) * BATCH * 8 });
  const run = new Run(runDir([{ ...start, args: { ...start.args, tst_frac: 0.3, tst_bag: 8 } }, bagged(9),
    { step: 9, val: { mean: 5.4 } }]), "r");
  run.refresh();
  const d = run.data(new Set(), 1);
  expect([d.bagPhase!.from.tokens, d.bagPhase!.to.step, d.bagPhase!.to.tokens]).toEqual([0, 30, 30 * 8 * BATCH]);
  expect(d.target).toBe((30 * 8 + 70) * BATCH);
  expect(d.val[0]!.tokens).toBe(10 * 8 * BATCH);
});

test("a benchmark scored on the Mac is noted as such, and doesn't count as sharing the training GPU", () => {
  const now = 1_000_000;
  const root = runDir([{ ...start, time: now - 900 }, ...[0, 10, 20, 30, 40].map((s) => ({ ...window(s, 3), time: now - 800 + 10 * s }))]);
  writeFileSync(join(root, "r", "evals.jsonl"), JSON.stringify({ step: 20, tokens: 21 * BATCH, started: now - 700, time: now - 100,
    examples_per_task: 500, bench: { CORE: 0.15, "CORE answer loss": 2.8 }, tasks: {}, where: "mac" }) + "\n");
  const run = new Run(root, "r");
  run.refresh();
  const note = run.notices().find((n) => n.text.includes("benchmarks"))!.text;
  expect(note).toContain("scored on the Mac in 10 min");
  expect(note).not.toContain("speed meanwhile");
});

test("the Mac's marker while it scores: live while its heartbeat is fresh, quiets the scores-behind alert, explains no slowdown", () => {
  const root = runDir([start, ...[0, 10, 20, 30, 40, 50, 60, 70].map((s) => window(s, 5, 100_000, 1000 + s))]);
  writeFileSync(join(root, "r", "evals.jsonl"), [10, 20].map((step) => JSON.stringify({ step, tokens: step * BATCH,
    examples_per_task: 500, bench: { CORE: 0.1 }, tasks: {}, where: "mac" })).join("\n") + "\n");
  const marker = { step: 30, started: 100, time: 1090, where: "mac" }; // scoring for hours, heard from 10 s ago
  writeFileSync(join(root, "r", "evaluating.json"), JSON.stringify(marker));
  const run = new Run(root, "r");
  run.refresh();
  expect(run.evaluating(1100)).toEqual(marker);
  expect(run.evaluating(1090 + 1800)).toBeNull(); // a follower that stopped
  expect(run.notices(undefined, 1100).some((n) => n.text.includes("no benchmark score"))).toBe(false);
  const slow: object[] = [{ ...start, time: 1000 }];
  for (let s = 0; s <= 300; s += 10) slow.push(window(s, 3, s >= 200 ? 50_000 : 100_000, 1000 + s));
  const root2 = runDir(slow);
  writeFileSync(join(root2, "r", "evaluating.json"), JSON.stringify({ step: 200, started: 1195, time: 1290, where: "mac" }));
  const run2 = new Run(root2, "r");
  run2.refresh();
  expect(run2.notices(undefined, 1300).some((n) => n.text.startsWith("steps 200–300"))).toBe(true);
});
