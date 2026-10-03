// The /api/state payload, shared by the server (src/server.ts) and the dashboard (src/web).

export type Status = "running" | "stalled" | "done" | "stopped";
export type Level = "info" | "note" | "warn" | "alert";

export interface TrainPoint {
  step: number;
  t: number | null;
  tokens: number | null;
  loss: number | null;
  lr: number | null;
  gnorm: number | null;
  tokS: number | null;
  mfu: number | null;
  mem: number | null;
  moe: number | null;
}

/** step, t, tokens, and one validation loss per data source plus "mean". */
export type ValPoint = { step: number; t: number | null; tokens: number } & Record<string, number | null>;

/** One benchmark evaluation of a checkpoint (eval/core.py writes RUN/evals.jsonl). */
export interface EvalPoint {
  step: number;
  tokens: number;
  t: number | null; // when training reached this checkpoint
  examples: number; // per task; -1 = all
  bench: Record<string, number | null>; // null: the score came out non-finite
  tasks: Record<string, number>; // CORE's centered accuracy per task
}

export interface Source {
  key: string;
  name: string;
  category: string;
  stable: number; // share of each batch in the stable phase
  decay: number; // and in the decay phase
  pool: number | null; // training tokens available
  drawn: number; // tokens drawn so far
  epochs: number | null;
  val: number | null; // latest validation loss
}

/** A run's plan, worked out from its session's start record the way train.py works it out from its arguments. Every
 * step count, token count and FLOP count the dashboard shows comes from here. */
export interface Schedule {
  steps: number;
  batch: number; // positions per step
  bag: number; // tokens per position in the bag phase (token superposition); 1: no bag phase
  bagEnd: number; // the bag phase is steps 0 to bagEnd - 1
  decayStart: number; // the learning rate decays and the data mix switches from here
  growStep: number | null; // depth growth, from layers to grownLayers
  layers: number;
  grownLayers: number;
  fpt: number; // training FLOPs per position before growth
  fptGrown: number; // and after
}

/** Where a run is at the start of a step: tokens read before it, and when it got there (null: not yet; for a running
 * run's bag-phase end, when it should). */
export type Pt = { step: number; tokens: number | null; t: number | null };

export const bagAt = (s: Schedule, step: number) => (step < s.bagEnd ? s.bag : 1);
/** Tokens read in steps from..to-1. */
export const tokensRead = (s: Schedule, from: number, to: number) =>
  (Math.max(0, to - from) + (s.bag - 1) * Math.max(0, Math.min(to, s.bagEnd) - from)) * s.batch;
/** Training FLOPs of steps from..to-1: a position costs the same whether it holds one token or a bag. */
export const flopsRead = (s: Schedule, from: number, to: number) => (Math.max(0, to - from) * s.fpt +
  (s.growStep == null ? 0 : Math.max(0, to - Math.max(from, s.growStep)) * (s.fptGrown - s.fpt))) * s.batch;
/** The bag phase's name wherever it is shown. */
export const bagLabel = (s: Schedule) => `bag phase · bags of ${s.bag}`;

export interface Run {
  name: string; // directory under runs/; an identifier, never shown
  title: string; // plain name for people
  status: Status;
  step: number;
  steps: number;
  tokens: number;
  target: number; // tokens read by the last step: so far, then by the schedule
  tokS: number;
  eta: number | null; // seconds of training left
  started: number | null;
  last: number;
  gpuHours: number;
  cost: number;
  params: number | null;
  active: number | null;
  train: TrainPoint[];
  val: ValPoint[];
  evals: EvalPoint[];
  evaluating: { step: number; started: number; where?: string } | null; // a benchmark being scored right now
  schedule: Schedule;
  bagPhase: { from: Pt; to: Pt } | null;
  sources: Source[]; // the data mix: none for a run started without --mix
  config: Record<string, any>;
  args: Record<string, any>;
}

export interface GpuSample {
  time: number;
  power: number | null;
  powerLimit: number | null;
  smClock: number | null;
  smClockMax: number | null;
  temp: number | null;
  util: number | null;
  memUsed: number | null;
  memTotal: number | null;
  powerCapped: boolean;
}

export interface Notice {
  time: number;
  level: Level;
  text: string;
  run: string; // title of the run it belongs to
}

export interface State {
  now: number;
  gpu: string;
  price: number;
  box: { since: number; cost: number } | null; // the machine since it was rented (runs/box.json)
  runs: Run[];
  notices: Notice[];
  telemetry: GpuSample[];
}
