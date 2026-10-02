// Batch composition, after MiMo's: what each step's batch is made of, by data category or by source, across the
// whole schedule (the stable-phase mix, then the decay-phase mix; a token-superposition run's bag phase marked above),
// with the tokens drawn so far and how many times each pool has been read.
import { useEffect, useRef, useState } from "react";
import { bagAt, bagLabel, tokensRead, type Run, type Source } from "../types.ts";
import { LANE } from "./Chart.tsx";
import { fmt, int, pct, short } from "./format.ts";

const CATEGORY: Record<string, string> = {
  web: "#4f8ff7", "rephrased web": "#56d4bc", PDFs: "#e3b341", math: "#d2a8ff", code: "#3fb950", specialized: "#f778ba",
  other: "#8a8a8a",
};
const ORDER = Object.keys(CATEGORY);
const byCategory = (a: { category: string }, b: { category: string }) => ORDER.indexOf(a.category) - ORDER.indexOf(b.category);

const shade = (hex: string, f: number) => "#" + [1, 3, 5].map((i) => {
  const c = parseInt(hex.slice(i, i + 2), 16);
  return Math.round(f >= 0 ? c + (255 - c) * f : c * (1 + f)).toString(16).padStart(2, "0");
}).join("");

/** Each source in its category's colour: the first as is, further ones lighter or darker. */
export function sourceColors(sources: Source[]): Record<string, string> {
  const seen: Record<string, number> = {}, out: Record<string, string> = {};
  for (const s of [...sources].sort(byCategory)) {
    const k = (seen[s.category] = (seen[s.category] ?? -1) + 1);
    out[s.key] = shade(CATEGORY[s.category] ?? CATEGORY.other!, [0, 0.4, -0.35, 0.65, -0.55][k % 5]!);
  }
  return out;
}

type Row = { key: string; name: string; color: string; sources: number; stable: number; decay: number; drawn: number;
  pool: number | null; val: number | null };

function rows(sources: Source[], by: string): Row[] {
  const colors = sourceColors(sources);
  if (by === "source")
    return [...sources].sort(byCategory).map((s) => ({ ...s, color: colors[s.key]!, sources: 1 }));
  const cats = new Map<string, Row>();
  for (const s of sources) {
    const r = cats.get(s.category) ?? { key: s.category, name: s.category, color: CATEGORY[s.category] ?? CATEGORY.other!,
      sources: 0, stable: 0, decay: 0, drawn: 0, pool: 0, val: null };
    r.sources++;
    r.stable += s.stable;
    r.decay += s.decay;
    r.drawn += s.drawn;
    r.pool = r.pool != null && s.pool != null ? r.pool + s.pool : null;
    cats.set(s.category, r);
  }
  return [...cats.values()].sort((a, b) => ORDER.indexOf(a.key) - ORDER.indexOf(b.key));
}

export function Composition({ runs, colors }: { runs: Run[]; colors: string[] }) {
  const [by, setBy] = useState("category");
  const [mode, setMode] = useState("share");
  const [pick, setPick] = useState(0);
  const i = Math.min(pick, runs.length - 1), run = runs[i];
  if (!run?.sources.length) return null;
  const s = run.schedule, list = rows(run.sources, by), phase = run.step >= s.decayStart ? "decay" : "stable";
  const bag = bagAt(s, run.step);
  const total = { stable: 1, decay: 1, drawn: list.reduce((x, r) => x + r.drawn, 0),
    pool: list.every((r) => r.pool != null) ? list.reduce((x, r) => x + r.pool!, 0) : null };
  const sequences = run.args.seq_len ? s.batch / run.args.seq_len : null;
  return (
    <>
      <h2 className="section">batch composition <span className="muted">what each step's batch is made of</span></h2>
      <div className="controls">
        <Seg label="by" options={["category", "source"]} value={by} onChange={setBy} />
        {runs.length > 1 && <Seg label="run" options={runs.map((r) => r.title)} value={runs[i]!.title}
          onChange={(t) => setPick(runs.findIndex((r) => r.title === t))} colors={colors} />}
        <Seg options={["share", "tokens"]} value={mode} onChange={setMode} />
      </div>
      <div className="split">
        <div className="chart">
          <div className="chead">
            <div className="ctitle"><b>{mode === "share" ? "share of each batch" : "tokens drawn"}</b></div>
            <span className="csub">by {by}, over the whole schedule</span>
            <div className="clegend">{list.map((r) => (
              <span key={r.key} className="lentry"><span className="ldot" style={{ background: r.color }} />{r.name}</span>
            ))}</div>
          </div>
          <Bars run={run} color={colors[i]!} list={list} mode={mode} />
        </div>
        <div className="chart">
          <div className="chead">
            <div className="ctitle"><b>step {int(run.step)}</b></div><span className="csub">{phase} phase{bag > 1 && `, bags of ${bag}`}</span>
            <div className="clegend muted">{sequences ? `${sequences} sequences × ${int(run.args.seq_len)}` : int(s.batch)}
              {bag > 1 ? ` bags of ${bag} tokens` : " tokens"} per step</div>
          </div>
          <table className="mixtable">
            <thead>
              <tr>
                <th>{by}</th>{by === "category" && <th>sources</th>}
                <th className={phase === "stable" ? "now" : ""}>stable</th>
                <th className={phase === "decay" ? "now" : ""}>decay</th>
                <th>drawn</th><th>epochs</th>{by === "source" && <th>val loss</th>}
              </tr>
            </thead>
            <tbody>
              {list.map((r) => (
                <tr key={r.key}>
                  <td className="l"><span className="ldot" style={{ background: r.color }} />{r.name}</td>
                  {by === "category" && <td>{r.sources}</td>}
                  <td className={phase === "stable" ? "now" : ""}>{r.stable ? pct(r.stable) : "—"}</td>
                  <td className={phase === "decay" ? "now" : ""}>{r.decay ? pct(r.decay) : "—"}{delta(r)}</td>
                  <td>{fmt(r.drawn, 0)}</td>
                  <td>{r.pool ? (r.drawn / r.pool).toFixed(2) : "—"}</td>
                  {by === "source" && <td>{r.val == null ? "—" : r.val.toFixed(3)}</td>}
                </tr>
              ))}
              <tr className="total">
                <td className="l">total</td>{by === "category" && <td>{run.sources.length}</td>}
                <td>100%</td><td>100%</td><td>{fmt(total.drawn, 0)}</td>
                <td>{total.pool ? (total.drawn / total.pool).toFixed(2) : "—"}</td>{by === "source" && <td />}
              </tr>
            </tbody>
          </table>
          <p className="foot">
            The decay phase starts at step {int(s.decayStart)} and shifts the mix toward PDFs, math, code and specialized
            data.{s.bag > 1 && ` Until step ${int(s.bagEnd)} each position is a bag of ${s.bag} consecutive tokens (token
            superposition), so a step reads ${s.bag}× the tokens at the same shares.`} Shares are sampling odds: each sequence in a batch comes from one source drawn at these odds, so a single
            step can differ by a few sequences. Epochs = tokens drawn ÷ the source's training pool.
          </p>
        </div>
      </div>
    </>
  );
}

const delta = (r: Row) => {
  const d = r.decay - r.stable;
  return Math.abs(d) < 1e-9 ? null : <span className="ldelta">{d > 0 ? "▲" : "▼"}{(100 * Math.abs(d)).toFixed(1)}</span>;
};

function Seg({ label, options, value, onChange, colors }: {
  label?: string; options: string[]; value: string; onChange: (v: string) => void; colors?: string[];
}) {
  return (
    <span className="segwrap">
      {label && <span className="muted">{label}</span>}
      <span className="seg">
        {options.map((o, k) => (
          <button key={o} className={o === value ? "on" : ""} onClick={() => onChange(o)}>
            {colors && <span className="ldot" style={{ background: colors[k] }} />}{o}
          </button>
        ))}
      </span>
    </span>
  );
}

/** Stacked bars across the schedule: past steps solid, future steps faint, dashed lines at the decay start and now, and
 * the bag phase marked as on every chart: a labelled bar along the x-axis, a dashed line up from where it ends. */
function Bars({ run, color, list, mode }: { run: Run; color: string; list: Row[]; mode: string }) {
  const box = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(600);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const s = run.schedule, now = run.step, bag = run.bagPhase, lane = bag ? LANE : 0;
  const H = 244 + lane, L = 64, R = 10, T = 22, B = 38 + lane, N = Math.max(12, Math.min(60, Math.floor((w - L - R) / 9)));
  const iw = Math.max(50, w - L - R), ih = H - T - B, bw = iw / N, total = tokensRead(s, 0, s.steps);
  const x = (step: number) => L + (iw * step) / s.steps;
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const every = [1, 2, 5].map((f) => f * 10 ** Math.floor(Math.log10(s.steps / 4))).find((k) => s.steps / k <= 5) ?? s.steps;
  const steps = [...Array(Math.floor(s.steps / every) + 1)].map((_, k) => k * every);
  return (
    <div ref={box} className="bars">
      <svg width={w} height={H} role="img" aria-label={`share of each batch by ${list.map((r) => r.name).join(", ")}`}>
        {ticks.map((f) => (
          <g key={f}>
            <line x1={L} x2={L + iw} y1={T + ih * (1 - f)} y2={T + ih * (1 - f)} className="gridline" />
            <text x={L - 6} y={T + ih * (1 - f) + 3.5} textAnchor="end" className="axis">{mode === "share" ? `${100 * f}%` : short(total * f)}</text>
          </g>
        ))}
        {steps.map((s) => <text key={s} x={x(s)} y={T + ih + 15 + lane} textAnchor={s ? "middle" : "start"} className="axis">{short(s)}</text>)}
        <text x={L + iw / 2} y={H - 4} textAnchor="middle" className="axislabel">step</text>
        <text transform={`translate(12 ${T + ih / 2}) rotate(-90)`} textAnchor="middle" className="axislabel">
          {mode === "share" ? "share of each batch" : "tokens drawn"}
        </text>
        {[...Array(N)].map((_, b) => {
          const a = (b * s.steps) / N, e = ((b + 1) * s.steps) / N;
          const inDecay = Math.min(1, Math.max(0, (e - s.decayStart) / (e - a)));
          const drawnBy = (r: Row) => r.stable * tokensRead(s, 0, Math.min(e, s.decayStart)) + r.decay * tokensRead(s, s.decayStart, e);
          const hs = list.map((r) => (mode === "share" ? (1 - inDecay) * r.stable + inDecay * r.decay : drawnBy(r) / total) * ih);
          let y = T + ih;
          return (
            <g key={b} opacity={a < now ? 1 : 0.35}>
              {list.map((r, k) => {
                y -= hs[k]!;
                return <rect key={r.key} x={L + b * bw + 0.75} y={y} width={Math.max(1, bw - 1.5)} height={hs[k]!} fill={r.color} />;
              })}
            </g>
          );
        })}
        {bag && (
          <>
            <rect x={x(bag.from.step)} y={T + ih + 4} width={x(bag.to.step) - x(bag.from.step)} height={LANE - 4} fill={color} opacity={0.28} />
            <line x1={x(bag.to.step)} x2={x(bag.to.step)} y1={T} y2={T + ih + LANE} className="marker" />
            <text x={x(bag.from.step) + 4} y={T + ih + 4 + (LANE - 4) / 2} dominantBaseline="central" className="axis">{bagLabel(s)}</text>
          </>
        )}
        <line x1={x(s.decayStart)} x2={x(s.decayStart)} y1={T - 12} y2={T + ih} className="marker" />
        <text x={x(s.decayStart) + 4} y={T - 4} className="axis">decay phase</text>
        {now > 0 && now < s.steps && (
          <>
            <line x1={x(now)} x2={x(now)} y1={T - 12} y2={T + ih} className="marker now" />
            <text x={x(now) + 4} y={T - 4} className="axis now">now</text>
          </>
        )}
      </svg>
    </div>
  );
}
