import type { Run as ApiRun, State as ApiState } from "../types.ts";

export const fmt = (v: number | null | undefined, d = 3): string =>
  v == null || Number.isNaN(v) ? "—" : Math.abs(v) >= 1e9 ? `${(v / 1e9).toFixed(2)}B` : Math.abs(v) >= 1e6
    ? `${(v / 1e6).toFixed(1)}M` : Math.abs(v) >= 1e4 ? `${(v / 1e3).toFixed(1)}k` : v.toFixed(d);

export const short = (v: number | null | undefined): string => {
  if (v == null || Number.isNaN(v)) return "—";
  const a = Math.abs(v);
  return a >= 1e9 ? `${+(v / 1e9).toFixed(2)}B` : a >= 1e6 ? `${+(v / 1e6).toFixed(1)}M` : a >= 1e4 ? `${+(v / 1e3).toFixed(1)}k`
    : String(Number(v.toPrecision(5)));
};

export const val = (v: number | null | undefined): string =>
  v == null || Number.isNaN(v) ? "—" : Math.abs(v) >= 1e4 ? short(v) : String(Number(v.toPrecision(4)));

export const int = (v: number | null | undefined): string => (v == null ? "—" : Math.round(v).toLocaleString());

export const pct = (v: number, d = 1): string => `${(100 * v).toFixed(d)}%`;

export const dur = (s: number | null | undefined): string => {
  if (s == null) return "—";
  s = Math.max(0, Math.round(s));
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60);
  return d ? `${d}d ${h}h` : h ? `${h}h ${String(m).padStart(2, "0")}m` : `${m}m ${String(s % 60).padStart(2, "0")}s`;
};

export const ago = (t: number | null | undefined, now = Date.now() / 1000): string => (t ? `${dur(now - t)} ago` : "");

export const local = (t: number | null | undefined): string => {
  if (!t) return "—";
  const d = new Date(t * 1000), today = d.toDateString() === new Date().toDateString();
  return d.toLocaleString([], { ...(today ? {} : { month: "short", day: "numeric" }), hour: "numeric", minute: "2-digit",
    timeZoneName: "short" });
};

export const ema = (ys: (number | null)[], a: number): (number | null)[] => {
  if (!a) return ys;
  let last = 0, n = 0;
  return ys.map((y) => (y == null ? null : ((last = a * last + (1 - a) * y), n++, last / (1 - a ** n))));
};

export type Run = ApiRun & { label: string; color: string; dash?: number[] };
export type State = Omit<ApiState, "runs"> & { runs: Run[] };

const palette = ["#a5a5a5", "#d2a8ff", "#3fb950", "#4f8ff7", "#e3b341", "#56d4bc", "#f778ba", "#f0703c"];
const dashes = [undefined, [6, 4], [2, 3], [8, 3, 2, 3]];

export function displayState(state: ApiState): State {
  const runs = state.runs.map((r) => {
    // FNV-1a over the entire immutable ID. Use separate bits for source chart dashes.
    let hash = 2166136261;
    for (const c of r.name) hash = Math.imul(hash ^ c.charCodeAt(0), 16777619);
    hash ^= hash >>> 16;
    const label = r.name.split("-").at(-1)!;
    return { ...r, label, color: palette[(hash >>> 0) % palette.length]!, dash: dashes[(hash >>> 8) % dashes.length] };
  });
  return { ...state, runs };
}
