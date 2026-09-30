// Number, duration and time formatting shared by the dashboard components. Times are in the viewer's time zone.

/** Compact number: 1.23B, 45.6M, 78.9k, else fixed decimals. */
export const fmt = (v: number | null | undefined, d = 3): string =>
  v == null || Number.isNaN(v) ? "—" : Math.abs(v) >= 1e9 ? `${(v / 1e9).toFixed(2)}B` : Math.abs(v) >= 1e6
    ? `${(v / 1e6).toFixed(1)}M` : Math.abs(v) >= 1e4 ? `${(v / 1e3).toFixed(1)}k` : v.toFixed(d);

/** Axis labels: 100M, 1.5B, 92.5k, 0.004, without trailing zeros. */
export const short = (v: number | null | undefined): string => {
  if (v == null || Number.isNaN(v)) return "—";
  const a = Math.abs(v);
  return a >= 1e9 ? `${+(v / 1e9).toFixed(2)}B` : a >= 1e6 ? `${+(v / 1e6).toFixed(1)}M` : a >= 1e4 ? `${+(v / 1e3).toFixed(1)}k`
    : String(Number(v.toPrecision(5)));
};

/** Readouts (legends, line ends): four significant digits, compact above 10k. */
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

/** "8:52 PM MDT", with the date in front when it isn't today. */
export const local = (t: number | null | undefined): string => {
  if (!t) return "—";
  const d = new Date(t * 1000), today = d.toDateString() === new Date().toDateString();
  return d.toLocaleString([], { ...(today ? {} : { month: "short", day: "numeric" }), hour: "numeric", minute: "2-digit",
    timeZoneName: "short" });
};

/** TensorBoard-style exponential moving average, debiased at the start. */
export const ema = (ys: (number | null)[], a: number): (number | null)[] => {
  if (!a) return ys;
  let last = 0, n = 0;
  return ys.map((y) => (y == null ? null : ((last = a * last + (1 - a) * y), n++, last / (1 - a ** n))));
};
