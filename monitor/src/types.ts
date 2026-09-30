// The /api/state payload, shared by the server (src/server.ts) and the dashboard (src/web).

export type Status = "running" | "stalled" | "done" | "stopped";
export type Level = "info" | "note" | "warn" | "alert";

export interface RunSummary {
  name: string;
  status: Status;
  arch?: string;
  step: number;
  steps: number;
  tokens: number;
  target: number;
  tokS: number;
  eta: number | null;
  started: number | null;
  last: number;
  elapsed: number;
  gpuHours: number;
  cost: number;
  loss: number | null;
  loss0: number | null;
  val: number | null;
  val0: number | null;
  mfu: number | null;
  mem: number | null;
  moe: number | null;
  skipped: number;
  batch: number | null;
  seq: number | null;
  params: number | null;
  active: number | null;
  benchmarks: Record<string, number>;
}

export interface TrainPoint {
  step: number;
  t: number | null;
  loss: number | null;
  lr: number | null;
  gnorm: number | null;
  tokS: number | null;
  mfu: number | null;
  mem: number | null;
  moe: number | null;
  tokens: number | null;
}

/** step, t and one validation loss per data source plus "mean". */
export type ValPoint = { step: number; t: number | null } & Record<string, number | null>;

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
}

export interface DataRow {
  source: string;
  stable: number;
  decay: number;
  pool: number | null;
  drawn: number;
  epochs: number | null;
  val: number | null;
}

export interface State {
  now: number;
  gpu: string;
  price: number;
  totalCost: number;
  runs: RunSummary[];
  telemetry: GpuSample[];
  selected?: string;
  train?: TrainPoint[];
  val?: ValPoint[];
  notices?: Notice[];
  feed?: { t: number | null; text: string }[];
  about?: Record<string, unknown>;
  data?: { rows: DataRow[]; decayStart: number; step: number };
}
