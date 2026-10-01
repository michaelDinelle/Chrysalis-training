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

export interface Mix {
  sources: Source[];
  step: number;
  steps: number;
  decayStart: number;
  batch: number;
}

export interface Run {
  name: string; // directory under runs/; an identifier, never shown
  title: string; // plain name for people
  status: Status;
  step: number;
  steps: number;
  tokens: number;
  target: number;
  tokS: number;
  eta: number | null; // seconds of training left
  started: number | null;
  last: number;
  gpuHours: number;
  cost: number;
  params: number | null;
  active: number | null;
  flopsPerToken: number | null;
  train: TrainPoint[];
  val: ValPoint[];
  evals: EvalPoint[];
  evaluating: { step: number; started: number } | null; // a benchmark being scored right now
  mix: Mix | null;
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
