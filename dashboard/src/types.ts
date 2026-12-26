export type Status = "running" | "done" | "stopped";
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

export type ValPoint = { step: number; t: number | null; tokens: number } & Record<string, number | null>;

export interface EvalPoint {
  step: number;
  tokens: number;
  t: number | null;
  bench: Record<string, number | null>;
}

export interface Source {
  key: string;
  name: string;
  category: string;
  stable: number;
  decay: number;
  pool: number | null;
  drawn: number;
  epochs: number | null;
  val: number | null;
}

export interface Schedule {
  steps: number;
  batch: number;
  bag: number;
  bagEnd: number;
  widths?: {step:number; width:number}[];
  decayStart: number;
  growStep: number | null;
  layers: number;
  grownLayers: number;
  fpt: number;
  fptGrown: number;
}

export type Pt = { step: number; tokens: number | null; t: number | null };

export const bagAt = (s: Schedule, step: number) => s.widths?.findLast(r=>r.step<=step)?.width ?? (step < s.bagEnd ? s.bag : 1);
export const tokensRead = (s: Schedule, from: number, to: number) => s.widths?.length ?
  s.widths.reduce((v,r,i,w)=>v+r.width*s.batch*Math.max(0,Math.min(to,w[i+1]?.step??to)-Math.max(from,r.step)),0) :
  (Math.max(0, to - from) + (s.bag - 1) * Math.max(0, Math.min(to, s.bagEnd) - from)) * s.batch;
export const flopsRead = (s: Schedule, from: number, to: number) => (Math.max(0, to - from) * s.fpt +
  (s.growStep == null ? 0 : Math.max(0, to - Math.max(from, s.growStep)) * (s.fptGrown - s.fpt))) * s.batch;
export const bagLabel = (s: Schedule) => `bag phase · bags of ${s.bag}`;

export const paramLabel = (n: number) => n >= 1e9 ? (n/1e9).toFixed(2)+"B" :
  n >= 1e6 ? (n/1e6).toFixed(n>=1e8?1:2)+"M" : n >= 1e3 ? (n/1e3).toFixed(1)+"k" : String(n);

export interface Run {
  revision?:string;
  name: string;
  title: string;
  status: Status;
  deletionKey: string;
  step: number;
  steps: number;
  tokens: number;
  target: number;
  tokS: number;
  eta: number | null;
  started: number | null;
  last: number;
  gpuHours: number;
  cost: number;
  params: number | null;
  active: number | null;
  blockUse?: {base:number; extra:number; passes:number; output:number; lookups:number; copy:number; group:number; share:number};
  train: TrainPoint[];
  val: ValPoint[];
  evals: EvalPoint[];
  evaluating: { step: number; started: number } | null;
  schedule: Schedule;
  transitions?: (Pt & { label: string; short: string })[];
  bagPhase: { from: Pt; to: Pt } | null;
  sources: Source[];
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
  run: string;
}

export interface State {
  records?:Record<number,string>;
  champion?: string | null;
  reference?: {label:string; train_s:number; bench:Record<string,number>; curve?:{step:number;tokens:number;seconds:number;horizon:number;bench:Record<string,number>}[]} | null;
  history?: { experiment: number; bpb: number }[];
  now: number;
  gpu: string;
  price: number;
  runs: Run[];
  notices: Notice[];
  telemetry: GpuSample[];
}
