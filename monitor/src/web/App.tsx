import { useCallback, useEffect, useState } from "react";
import type { State } from "../types.ts";
import type { View } from "./Charts.tsx";
import { local } from "./format.ts";
import { Overview } from "./Overview.tsx";
import { HowItWorks } from "./Setup.tsx";

const RUN_COLORS = ["#f0703c", "#4f8ff7", "#3fb950", "#d2a8ff", "#e3b341", "#56d4bc", "#f778ba", "#a5a5a5"];

const stored = (k: string) => { try { return localStorage.getItem(k); } catch { return null; } };
const store = (k: string, v: string) => { try { localStorage.setItem(k, v); } catch { /* private window */ } };
/** Applied to the page before React re-renders, so charts rebuilt for the new theme read its colours, not the old. */
const applyTheme = (t: string) => { document.documentElement.dataset.theme = t; store("theme", t); return t; };

export function App() {
  const [theme, setTheme] = useState(() => applyTheme(stored("theme") ?? "dark"));
  // step by default: runs line up by training progress (a bag phase reads several tokens per step, so on the tokens
  // axis a run in it runs ahead of where it is in training)
  const [view, setView] = useState<View>({ x: "step", log: false, smooth: 0.6 });
  const [state, setState] = useState<State | null>(null);
  const [error, setError] = useState<string | null>(null);

  const poll = useCallback(async () => {
    try {
      const r = await fetch("/api/state");
      if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
      setState(await r.json());
      setError(null);
    } catch (e) {
      setError(String(e));
    }
  }, []);

  useEffect(() => {
    poll();
    const id = setInterval(poll, 5000);
    return () => clearInterval(id);
  }, [poll]);

  const colors = state?.runs.map((_, i) => RUN_COLORS[i % RUN_COLORS.length]!) ?? [];
  const since = state && Math.min(...state.runs.map((r) => r.started ?? Infinity));
  return (
    <>
      <Header state={state} toggleTheme={() => setTheme(applyTheme(theme === "dark" ? "light" : "dark"))} />
      <main>
        {!state ? <div className="card muted">{error ?? "loading…"}</div> : !state.runs.length ? (
          <div className="card muted">No runs yet: this page shows each runs/&lt;name&gt;/ that train.py writes.</div>
        ) : <Overview state={state} colors={colors} view={view} setView={setView} theme={theme} />}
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
        {state?.box && <Stat label="this box so far" value={`$${state.box.cost.toFixed(2)}`} />}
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
