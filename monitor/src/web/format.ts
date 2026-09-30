// Number, duration and time formatting shared by the dashboard components.

/** Compact number: 1.23B, 45.6M, 78.9k, else fixed decimals. */
export const fmt = (v: number | null | undefined, d = 3): string =>
  v == null || Number.isNaN(v) ? "—" : Math.abs(v) >= 1e9 ? `${(v / 1e9).toFixed(2)}B` : Math.abs(v) >= 1e6
    ? `${(v / 1e6).toFixed(1)}M` : Math.abs(v) >= 1e4 ? `${(v / 1e3).toFixed(1)}k` : v.toFixed(d);

/** Five significant digits, compact above 10k: for chart readouts. */
export const val = (v: number | null | undefined): string =>
  v == null || Number.isNaN(v) ? "—" : Math.abs(v) >= 1e4 ? fmt(v) : String(Number(v.toPrecision(5)));

export const dur = (s: number | null | undefined): string => {
  if (s == null) return "—";
  s = Math.max(0, Math.round(s));
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60);
  return d ? `${d}d ${h}h` : h ? `${h}h ${String(m).padStart(2, "0")}m` : `${m}m ${String(s % 60).padStart(2, "0")}s`;
};

export const ago = (t: number | null | undefined, now = Date.now() / 1000): string => (t ? `${dur(now - t)} ago` : "");

export const utc = (t: number | null | undefined): string =>
  t ? `${new Date(t * 1000).toISOString().slice(0, 16).replace("T", " ")} UTC` : "—";

/** TensorBoard-style exponential moving average, debiased at the start. */
export const ema = (ys: (number | null)[], a: number): (number | null)[] => {
  if (!a) return ys;
  let last = 0, n = 0;
  return ys.map((y) => (y == null ? null : ((last = a * last + (1 - a) * y), n++, last / (1 - a ** n))));
};
