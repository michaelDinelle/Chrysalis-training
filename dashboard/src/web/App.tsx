import { useEffect, useState } from "react";
import { displayState, local, type State } from "./format.ts";
import type { View } from "./Charts.tsx";
import { Overview } from "./Overview.tsx";
import { HowItWorks } from "./Setup.tsx";

const stored = (k: string) => { try { return localStorage.getItem(k); } catch { return null; } };
const store = (k: string, v: string) => { try { localStorage.setItem(k, v); } catch { } };
const applyTheme = (t: string) => { document.documentElement.dataset.theme = t; store("theme", t); return t; };

export function App() {
  const [theme, setTheme] = useState(() => applyTheme(stored("theme") ?? "dark"));
  const [view, setView] = useState<View>({ x: "step", log: false, smooth: 0.6 });
  const [state, setState] = useState<State | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    let id: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const r = await fetch("/api/state", { signal: controller.signal });
        if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
        setState(displayState(await r.json()));
        setError(null);
      } catch (e) {
        if (!controller.signal.aborted) setError(String(e));
      }
      if (!controller.signal.aborted) id = setTimeout(poll, 5000);
    }
    poll();
    return () => { controller.abort(); clearTimeout(id); };
  }, []);

  const since = state && Math.min(...state.runs.map((r) => r.started ?? Infinity));
  return (
    <>
      <Header state={state} toggleTheme={() => setTheme(applyTheme(theme === "dark" ? "light" : "dark"))} />
      <main>
        {!state ? <div className="card muted">{error ?? "loading…"}</div> : !state.runs.length ? (
          <div className="card muted">No runs yet: this page shows each runs/&lt;name&gt;/ that train.py writes.</div>
        ) : <Overview state={state} view={view} setView={setView} theme={theme} />}
      </main>
      <footer>
        {error ? <span className="lvl-alert">connection lost: {error}</span> : state && (
          <>
            <div>
              Chrysalis pretraining{since && Number.isFinite(since) ? ` · streaming since ${local(since)}` : ""} ·{" "}
              {state.gpu.replace(/^NVIDIA (GeForce )?/, "")} at ${state.price}/h · updated {new Date(state.now * 1000).toLocaleTimeString()}
            </div>
            <HowItWorks price={state.price} />
          </>
        )}
      </footer>
    </>
  );
}

function useNow() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => { const id = setInterval(() => setNow(new Date()), 1000); return () => clearInterval(id); }, []);
  return now;
}

function Header({ state, toggleTheme }: { state: State | null; toggleTheme: () => void }) {
  const now = useNow();
  const zone = now.toLocaleTimeString([], { timeZoneName: "short" }).split(" ").at(-1);
  return (
    <header>
      <div className="brand">Chrysalis <span className="muted">pretraining</span></div>
      <div className="hstat">
        <Stat label="training cost" value={state ? `$${state.runs.reduce((x, r) => x + r.cost, 0).toFixed(2)}` : "—"} />
        <Stat label={zone ?? "local"} value={now.toLocaleTimeString([], { hour12: false })} />
        <Stat label="utc" value={now.toISOString().slice(11, 19)} />
        <button className="theme" onClick={toggleTheme} aria-label="toggle light and dark theme">◐</button>
      </div>
    </header>
  );
}

const Stat = ({ label, value }: { label: string; value: string }) => (
  <div><div className="lab">{label}</div><div className="num">{value}</div></div>
);
