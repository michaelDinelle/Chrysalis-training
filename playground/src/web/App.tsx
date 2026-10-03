import { useCallback, useEffect, useRef, useState } from "react";
import { events } from "./sse.ts";

type Model = { id: string; title: string; step: number; tokens: number; core: number | null; created: number };
type Tok = { text: string; prob: number; top: [string, number][] };
type Timing = { first_token_ms: number; prompt_tokens_per_s: number | null; tokens_per_s: number | null; prompt_tokens: number };
type Out = { model: string; toks: Tok[]; state: "running" | "done" | "stopped" | "error"; error?: string;
  timing?: Timing; finish?: string };
type Sampler = { temperature: number; eta: number; top_k: number; top_p: number; min_p: number; top_n_sigma: number;
  presence_penalty: number; frequency_penalty: number; dry_multiplier: number; dry_base: number; dry_allowed_length: number;
  stop_loops: boolean };
type Params = Sampler & { max_tokens: number; seed: number; stop: string };
type Presets = { defaults: Sampler; presets: Record<string, Partial<Sampler>> };

// Probes of what a base model knows: it continues text, it has not been taught to follow instructions.
const PRESETS: [string, string][] = [
  ["story", "In a shocking finding, scientists discovered a herd of unicorns living in a remote valley in the Andes. Even more surprising to the researchers was the fact that the unicorns spoke perfect English."],
  ["fact", "The capital of France is"],
  ["science", "Photosynthesis is the process by which"],
  ["code", 'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n'],
  ["arithmetic", "Question: What is 17 + 25?\nAnswer:"],
  ["wiki", "Albert Einstein (14 March 1879 – 18 April 1955) was a"],
];
// The server's defaults (its "faithful" preset) until /v1/models brings the real ones.
const SAMPLER: Sampler = { temperature: 1, eta: 0, top_k: 0, top_p: 0.98, min_p: 0, top_n_sigma: 0, presence_penalty: 0,
  frequency_penalty: 0, dry_multiplier: 0, dry_base: 1.75, dry_allowed_length: 2, stop_loops: true };
const DEFAULTS: Params = { ...SAMPLER, max_tokens: 200, seed: 7, stop: "" };
const SAMPLER_KEYS = Object.keys(SAMPLER) as (keyof Sampler)[];

const stored = <T,>(k: string, d: T): T => { try { const v = localStorage.getItem(k); return v ? { ...d, ...JSON.parse(v) } : d; } catch { return d; } };
const store = (k: string, v: unknown) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private window */ } };
const shortNum = (v: number) => (v >= 1e9 ? `${+(v / 1e9).toFixed(2)}B` : v >= 1e6 ? `${Math.round(v / 1e6)}M` : `${v}`);
// "chrysalis-4-rerun/step_0007238" -> "Chrysalis 4 rerun", as the dashboard names runs
const runOf = (m: Model) => m.id.split("/")[0]!.replaceAll("-", " ").replace(/^./, (c) => c.toUpperCase());
const label = (m: Model) => `step ${m.step.toLocaleString()} · ${shortNum(m.tokens)} tokens${m.core != null ? ` · CORE ${m.core.toFixed(3)}` : ""}`;
const pct = (p: number) => (p >= 0.995 ? "100%" : p < 0.001 ? "<0.1%" : `${(100 * p).toFixed(p < 0.1 ? 1 : 0)}%`);
const shown = (s: string) => s.replace(/\n/g, "↵").replace(/ /g, "·") || "∅"; // make whitespace visible in the token card

/** Streams one completion, calling onTok for each token and returning the server's timing when it ends. */
async function complete(model: string, prompt: string, p: Params, signal: AbortSignal, onTok: (t: Tok, finish?: string) => void) {
  const r = await fetch("/v1/completions", {
    method: "POST", signal, headers: { "content-type": "application/json" },
    body: JSON.stringify({ model, prompt, ...Object.fromEntries(SAMPLER_KEYS.map((k) => [k, p[k]])), max_tokens: p.max_tokens,
      seed: p.seed, stop: p.stop ? [p.stop.replace(/\\n/g, "\n")] : [], stream: true, logprobs: 5 }),
  });
  if (!r.ok || !r.body) throw new Error((await r.json().catch(() => null))?.error?.message ?? `${r.status} ${r.statusText}`);
  let timing: Timing | null = null;
  for await (const ev of events(r.body)) {
    if (ev === "[DONE]") break;
    const j = JSON.parse(ev);
    if (j.error) throw new Error(j.error.message);
    if (j.timing) timing = { ...j.timing, prompt_tokens: j.usage?.prompt_tokens ?? 0 };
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
  const [params, setParams] = useState<Params>(() => stored("sampling", DEFAULTS));
  const [presets, setPresets] = useState<Presets>({ defaults: SAMPLER, presets: { faithful: {} } });
  const [shade, setShade] = useState(() => stored("view", { shade: true }).shade);
  const [theme, setTheme] = useState(() => stored("theme", { t: "dark" }).t);
  const [outs, setOuts] = useState<Out[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [more, setMore] = useState(() => stored("view", { more: false }).more);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => { document.documentElement.dataset.theme = theme; store("theme", { t: theme }); }, [theme]);
  useEffect(() => store("pick", pick), [pick]);
  useEffect(() => store("prompt", { text: prompt }), [prompt]);
  useEffect(() => store("sampling", params), [params]);
  useEffect(() => store("view", { shade, more }), [shade, more]);

  useEffect(() => { // the checkpoints the server has; newly copied ones appear within 30 s
    const get = () => fetch("/v1/models").then((r) => r.json()).then((j) => {
      const list = (j.data as Model[]).sort((x, y) => runOf(x).localeCompare(runOf(y), undefined, { numeric: true }) || x.step - y.step);
      const newest = list.reduce<Model | undefined>((a, m) => (a && a.created >= m.created ? a : m), undefined);
      setModels(list);
      setDev(j.device);
      if (j.sampling) setPresets(j.sampling);
      setPick((p) => ({ a: list.some((m) => m.id === p.a) ? p.a : newest?.id ?? "", b: list.some((m) => m.id === p.b) ? p.b : "" }));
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
        update(i, (o) => ({ ...o, state: "done", timing: timing ?? undefined }));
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
    setParams({ ...params, [k]: k === "stop" ? e.target.value : k === "stop_loops" ? e.target.checked : Number(e.target.value) });
  const full = (name: string) => ({ ...presets.defaults, ...presets.presets[name] }) as Sampler;
  const active = Object.keys(presets.presets).find((name) => SAMPLER_KEYS.every((k) => full(name)[k] === params[k]));
  const byId = Object.fromEntries(models.map((m) => [m.id, m]));
  const runs = [...new Set(models.map(runOf))];
  const options = runs.map((r) => (
    <optgroup key={r} label={r}>
      {models.filter((m) => runOf(m) === r).map((m) => <option key={m.id} value={m.id}>{label(m)}</option>)}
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
            <span className="presets sampling" title="faithful: the model's own distribution minus its least likely 2% (top-p 0.98), the closest to human text. creative: flatter among the plausible tokens (temperature 1.5, top-n-sigma 2) and never a verbatim repeat (DRY)">
              {Object.keys(presets.presets).map((name) => (
                <button key={name} className={name === active ? "on" : ""} onClick={() => setParams({ ...params, ...full(name) })}>{name}</button>
              ))}
              <button className={active ? "" : "on"} onClick={() => setMore(true)}>custom</button>
            </span>
            <Slider name="temperature" value={params.temperature} min={0} max={2} step={0.05} onChange={set("temperature")} />
            <label>max tokens <input type="number" min={1} max={4096} value={params.max_tokens} onChange={set("max_tokens")} /></label>
            <label>seed <input type="number" value={params.seed} onChange={set("seed")} /></label>
            <label>stop <input className="stop" value={params.stop} onChange={set("stop")} placeholder="\n\n" /></label>
            <label className="check"><input type="checkbox" checked={shade} onChange={(e) => setShade(e.target.checked)} /> shade by confidence</label>
            <button className="more" onClick={() => setMore(!more)} aria-expanded={more}>{more ? "fewer settings" : "more settings"}</button>
            <span className="go">
              <span className="muted">{running ? "esc" : "⌘ enter"}</span>
              {running ? <button onClick={stop}>Stop</button> : <button className="primary" onClick={run} disabled={!pick.a}>Generate</button>}
            </span>
          </div>
          {more && (
            <div className="controls advanced">
              <span className="group">filters, in order</span>
              <Slider name="top-nσ" tip="keeps logits within n standard deviations of the top one, before temperature (0 = off)" value={params.top_n_sigma} min={0} max={3} step={0.1} onChange={set("top_n_sigma")} show={off} />
              <Slider name="top-k" tip="keeps the k most likely tokens (0 = off)" value={params.top_k} min={0} max={200} step={1} onChange={set("top_k")} show={off} />
              <Slider name="top-p" tip="keeps the most likely tokens until their probability reaches p (1 = off)" value={params.top_p} min={0.05} max={1} step={0.01} onChange={set("top_p")} show={(v) => (v >= 1 ? "off" : `${v}`)} />
              <Slider name="min-p" tip="keeps tokens at least this fraction as likely as the top one (0 = off)" value={params.min_p} min={0} max={0.5} step={0.01} onChange={set("min_p")} show={off} />
              <Slider name="η" tip="eta sampling: cuts tokens below min(η, √η·e^−entropy), so a confident step cuts more (0 = off)" value={params.eta} min={0} max={0.01} step={0.0001} onChange={set("eta")} show={off} />
              <span className="group">repetition</span>
              <Slider name="DRY" tip="penalizes a token that would extend a verbatim repeat of the text so far: multiplier × base^(length − allowed) (0 = off)" value={params.dry_multiplier} min={0} max={2} step={0.05} onChange={set("dry_multiplier")} show={off} />
              <Slider name="base" tip="DRY: how fast the penalty grows with the repeat's length" value={params.dry_base} min={1} max={3} step={0.05} onChange={set("dry_base")} />
              <Slider name="allowed" tip="DRY: the longest repeat that goes unpenalized, in tokens" value={params.dry_allowed_length} min={1} max={8} step={1} onChange={set("dry_allowed_length")} />
              <Slider name="presence" tip="subtracted from every token already generated (OpenAI's)" value={params.presence_penalty} min={-2} max={2} step={0.05} onChange={set("presence_penalty")} show={off} />
              <Slider name="frequency" tip="subtracted once per earlier use (OpenAI's)" value={params.frequency_penalty} min={-2} max={2} step={0.05} onChange={set("frequency_penalty")} show={off} />
              <label className="check" title="ends the text when a phrase repeats 3 times in a row over 24+ tokens"><input type="checkbox" checked={params.stop_loops} onChange={set("stop_loops")} /> stop loops</label>
            </div>
          )}
        </section>
        <div className={outs.length > 1 ? "outs two" : "outs"}>
          {outs.map((o, i) => <Output key={i} o={o} m={byId[o.model]} prompt={prompt} shade={shade} />)}
        </div>
      </main>
    </>
  );
}

const off = (v: number) => (v ? `${v}` : "off");

function Slider({ name, tip, value, min, max, step, onChange, show = (v) => `${v}` }: {
  name: string; tip?: string; value: number; min: number; max: number; step: number;
  onChange: (e: React.ChangeEvent<HTMLInputElement>) => void; show?: (v: number) => string;
}) {
  return (
    <label className="slider" title={tip}>{name}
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
    : `${o.toks.length} tokens${o.finish === "stop" ? ", stopped" : o.finish === "length" ? ", hit max tokens" : o.finish === "loop" ? ", ended a repetition loop" : o.state === "stopped" ? ", stopped by you" : ""}`;
  return (
    <section className="card out">
      <div className="ohead">
        <span><b>{m ? `${runOf(m)}, step ${m.step.toLocaleString()}` : o.model}</b>{m && <span className="muted"> · {m.title}</span>}</span>
        <span className={o.state === "error" ? "err num" : "muted num"} title="time to first token · prompt processing · decoding">
          {o.timing && `first token ${o.timing.first_token_ms} ms · `}
          {o.timing?.prompt_tokens_per_s != null && o.timing.prompt_tokens >= 256 && `prompt ${o.timing.prompt_tokens_per_s.toLocaleString()} tok/s · `}
          {o.timing?.tokens_per_s != null && `${o.timing.tokens_per_s} tok/s · `}{status}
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
