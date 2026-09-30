import { useCallback, useEffect, useRef, useState } from "react";
import { events } from "./sse.ts";

type Model = { id: string; title: string; step: number; tokens: number; core: number | null };
type Tok = { text: string; prob: number; top: [string, number][] };
type Out = { model: string; toks: Tok[]; state: "running" | "done" | "stopped" | "error"; error?: string;
  first?: number; rate?: number | null; finish?: string };
type Params = { temperature: number; top_p: number; top_k: number; max_tokens: number; seed: number; stop: string };

// Probes of what a base model knows: it continues text, it has not been taught to follow instructions.
const PRESETS: [string, string][] = [
  ["story", "In a shocking finding, scientists discovered a herd of unicorns living in a remote valley in the Andes. Even more surprising to the researchers was the fact that the unicorns spoke perfect English."],
  ["fact", "The capital of France is"],
  ["science", "Photosynthesis is the process by which"],
  ["code", 'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n'],
  ["arithmetic", "Question: What is 17 + 25?\nAnswer:"],
  ["wiki", "Albert Einstein (14 March 1879 – 18 April 1955) was a"],
];
const DEFAULTS: Params = { temperature: 0.8, top_p: 0.95, top_k: 50, max_tokens: 200, seed: 7, stop: "" };

const stored = <T,>(k: string, d: T): T => { try { const v = localStorage.getItem(k); return v ? { ...d, ...JSON.parse(v) } : d; } catch { return d; } };
const store = (k: string, v: unknown) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private window */ } };
const shortNum = (v: number) => (v >= 1e9 ? `${+(v / 1e9).toFixed(2)}B` : v >= 1e6 ? `${Math.round(v / 1e6)}M` : `${v}`);
const label = (m: Model) => `step ${m.step.toLocaleString()} · ${shortNum(m.tokens)} tokens${m.core != null ? ` · CORE ${m.core.toFixed(3)}` : ""}`;
const pct = (p: number) => (p >= 0.995 ? "100%" : p < 0.001 ? "<0.1%" : `${(100 * p).toFixed(p < 0.1 ? 1 : 0)}%`);
const shown = (s: string) => s.replace(/\n/g, "↵").replace(/ /g, "·") || "∅"; // make whitespace visible in the token card

/** Streams one completion, calling onTok for each token and returning the server's timing when it ends. */
async function complete(model: string, prompt: string, p: Params, signal: AbortSignal, onTok: (t: Tok, finish?: string) => void) {
  const r = await fetch("/v1/completions", {
    method: "POST", signal, headers: { "content-type": "application/json" },
    body: JSON.stringify({ model, prompt, temperature: p.temperature, top_p: p.top_p, top_k: p.top_k, max_tokens: p.max_tokens,
      seed: p.seed, stop: p.stop ? [p.stop.replace(/\\n/g, "\n")] : [], stream: true, logprobs: 5 }),
  });
  if (!r.ok || !r.body) throw new Error((await r.json().catch(() => null))?.error?.message ?? `${r.status} ${r.statusText}`);
  let timing: { first_token_ms: number; tokens_per_s: number | null } | null = null;
  for await (const ev of events(r.body)) {
    if (ev === "[DONE]") break;
    const j = JSON.parse(ev);
    if (j.error) throw new Error(j.error.message);
    if (j.timing) timing = j.timing;
    const c = j.choices?.[0];
    if (!c) continue;
    const lp = c.logprobs;
    onTok({ text: c.text, prob: Math.exp(lp?.token_logprobs?.[0] ?? 0),
      top: Object.entries((lp?.top_logprobs?.[0] ?? {}) as Record<string, number>).map(([t, l]) => [t, Math.exp(l)]) }, c.finish_reason ?? undefined);
  }
  return timing;
}

export function App() {
  const [models, setModels] = useState<Model[]>([]);
  const [dev, setDev] = useState("");
  const [pick, setPick] = useState(() => stored("pick", { a: "", b: "" }));
  const [prompt, setPrompt] = useState(() => stored("prompt", { text: PRESETS[0]![1] }).text);
  const [params, setParams] = useState<Params>(() => stored("params", DEFAULTS));
  const [shade, setShade] = useState(() => stored("view", { shade: true }).shade);
  const [theme, setTheme] = useState(() => stored("theme", { t: "dark" }).t);
  const [outs, setOuts] = useState<Out[]>([]);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => { document.documentElement.dataset.theme = theme; store("theme", { t: theme }); }, [theme]);
  useEffect(() => store("pick", pick), [pick]);
  useEffect(() => store("prompt", { text: prompt }), [prompt]);
  useEffect(() => store("params", params), [params]);
  useEffect(() => store("view", { shade }), [shade]);

  useEffect(() => { // the checkpoints the server has; newly copied ones appear within 30 s
    const get = () => fetch("/v1/models").then((r) => r.json()).then((j) => {
      const list = (j.data as Model[]).sort((x, y) => x.title.localeCompare(y.title) || x.step - y.step);
      setModels(list);
      setDev(j.device);
      setPick((p) => ({ a: list.some((m) => m.id === p.a) ? p.a : list.at(-1)?.id ?? "", b: list.some((m) => m.id === p.b) ? p.b : "" }));
      setError(null);
    }).catch((e) => setError(`inference server unreachable: ${e}`));
    get();
    const id = setInterval(get, 30000);
    return () => clearInterval(id);
  }, []);

  const running = outs.some((o) => o.state === "running");
  const run = useCallback(async () => {
    if (running || !pick.a || !prompt) return;
    const ids = [pick.a, ...(pick.b && pick.b !== pick.a ? [pick.b] : [])];
    const ctl = new AbortController();
    abort.current = ctl;
    setOuts(ids.map((model) => ({ model, toks: [], state: "running" })));
    const update = (i: number, f: (o: Out) => Out) => setOuts((all) => all.map((o, j) => (j === i ? f(o) : o)));
    await Promise.all(ids.map(async (model, i) => {
      try {
        const timing = await complete(model, prompt, params, ctl.signal,
          (t, finish) => update(i, (o) => ({ ...o, toks: [...o.toks, t], finish: finish ?? o.finish })));
        update(i, (o) => ({ ...o, state: "done", first: timing?.first_token_ms, rate: timing?.tokens_per_s }));
      } catch (e) {
        update(i, (o) => (ctl.signal.aborted ? { ...o, state: "stopped" } : { ...o, state: "error", error: String(e) }));
      }
    }));
  }, [running, pick, prompt, params]);
  const stop = () => abort.current?.abort();

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); run(); }
      if (e.key === "Escape") stop();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [run]);

  const set = (k: keyof Params) => (e: React.ChangeEvent<HTMLInputElement>) =>
    setParams({ ...params, [k]: k === "stop" ? e.target.value : Number(e.target.value) });
  const byId = Object.fromEntries(models.map((m) => [m.id, m]));
  const titles = [...new Set(models.map((m) => m.title))];
  const options = titles.map((t) => (
    <optgroup key={t} label={t}>
      {models.filter((m) => m.title === t).map((m) => <option key={m.id} value={m.id}>{label(m)}</option>)}
    </optgroup>
  ));

  return (
    <>
      <header>
        <div className="brand">Chrysalis <span className="muted">playground</span></div>
        <div className="picks">
          <label className="pick">checkpoint
            <select value={pick.a} onChange={(e) => setPick({ ...pick, a: e.target.value })}>{options}</select>
          </label>
          <label className="pick">compare with
            <select value={pick.b} onChange={(e) => setPick({ ...pick, b: e.target.value })}>
              <option value="">nothing</option>{options}
            </select>
          </label>
        </div>
        <span className="muted dev">{dev}</span>
        <button className="theme" onClick={() => setTheme(theme === "dark" ? "light" : "dark")} aria-label="toggle light and dark theme">◐</button>
      </header>
      <main>
        {error && <div className="card err">{error}</div>}
        <section className="card prompt">
          <div className="presets">
            {PRESETS.map(([name, text]) => (
              <button key={name} className={text === prompt ? "on" : ""} onClick={() => setPrompt(text)}>{name}</button>
            ))}
            <span className="muted note">a base model: it continues text, it hasn't been taught to follow instructions</span>
          </div>
          <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={4} spellCheck={false}
            aria-label="prompt" placeholder="Text for the model to continue" />
          <div className="controls">
            <Slider name="temperature" value={params.temperature} min={0} max={2} step={0.05} onChange={set("temperature")} />
            <Slider name="top-p" value={params.top_p} min={0.05} max={1} step={0.05} onChange={set("top_p")} />
            <Slider name="top-k" value={params.top_k} min={0} max={200} step={1} onChange={set("top_k")} show={(v) => (v ? `${v}` : "off")} />
            <label>max tokens <input type="number" min={1} max={2048} value={params.max_tokens} onChange={set("max_tokens")} /></label>
            <label>seed <input type="number" value={params.seed} onChange={set("seed")} /></label>
            <label>stop <input className="stop" value={params.stop} onChange={set("stop")} placeholder="\n\n" /></label>
            <label className="check"><input type="checkbox" checked={shade} onChange={(e) => setShade(e.target.checked)} /> shade by confidence</label>
            <span className="go">
              <span className="muted">{running ? "esc" : "⌘ enter"}</span>
              {running ? <button onClick={stop}>Stop</button> : <button className="primary" onClick={run} disabled={!pick.a}>Generate</button>}
            </span>
          </div>
        </section>
        <div className={outs.length > 1 ? "outs two" : "outs"}>
          {outs.map((o, i) => <Output key={i} o={o} m={byId[o.model]} prompt={prompt} shade={shade} />)}
        </div>
      </main>
    </>
  );
}

function Slider({ name, value, min, max, step, onChange, show = (v) => `${v}` }: {
  name: string; value: number; min: number; max: number; step: number;
  onChange: (e: React.ChangeEvent<HTMLInputElement>) => void; show?: (v: number) => string;
}) {
  return (
    <label className="slider">{name}
      <input type="range" min={min} max={max} step={step} value={value} onChange={onChange} />
      <span className="num">{show(value)}</span>
    </label>
  );
}

/** One checkpoint's continuation: the prompt dimmed, then each token, shaded by how unsure the model was of it.
 * Hovering a token shows the tokens the model considered at that step. */
function Output({ o, m, prompt, shade }: { o: Out; m?: Model; prompt: string; shade: boolean }) {
  const [hover, setHover] = useState<{ i: number; x: number; y: number } | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const t = hover != null ? o.toks[hover.i] : null;
  const status = o.state === "running" ? "generating…" : o.state === "error" ? o.error
    : `${o.toks.length} tokens${o.finish === "stop" ? ", stopped" : o.finish === "length" ? ", hit max tokens" : o.state === "stopped" ? ", stopped by you" : ""}`;
  return (
    <section className="card out">
      <div className="ohead">
        <span><b>{m ? `step ${m.step.toLocaleString()}` : o.model}</b>{m && <span className="muted"> · {m.title}</span>}</span>
        <span className={o.state === "error" ? "err num" : "muted num"}>
          {o.first != null && `first token ${o.first} ms · `}{o.rate != null && `${o.rate} tokens/s · `}{status}
        </span>
      </div>
      <div className="text" ref={box} onMouseLeave={() => setHover(null)}>
        <span className="p">{prompt}</span>
        {o.toks.map((tk, i) => (
          <span key={i} className="tk"
            style={shade ? { background: `color-mix(in srgb, var(--warn) ${Math.round((1 - tk.prob) * 42)}%, transparent)` } : undefined}
            onMouseEnter={(e) => {
              const r = (e.target as HTMLElement).getBoundingClientRect(), b = box.current!.getBoundingClientRect();
              setHover({ i, x: r.left - b.left, y: r.bottom - b.top + 4 });
            }}>{tk.text}</span>
        ))}
        {o.state === "running" && <span className="caret" />}
        {t && hover && (
          <div className="alts" style={{ left: Math.min(hover.x, (box.current?.clientWidth ?? 400) - 230), top: hover.y }}>
            <div className="muted">chose <b className="num">{shown(t.text)}</b> at {pct(t.prob)}</div>
            {t.top.map(([s, p]) => (
              <div key={s} className={s === t.text ? "alt on" : "alt"}>
                <span className="num">{shown(s)}</span><span className="bar" style={{ width: `${Math.max(2, 100 * p)}%` }} />
                <span className="num">{pct(p)}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
