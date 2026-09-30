import { useCallback, useEffect, useState } from "react";
import type { State } from "../types.ts";
import { About } from "./About.tsx";
import { local } from "./format.ts";
import { Metrics, type View } from "./Metrics.tsx";
import { Overview } from "./Overview.tsx";

const TABS = ["overview", "metrics", "about"] as const;
type Tab = (typeof TABS)[number];
const RUN_COLORS = ["#f0703c", "#4f8ff7", "#3fb950", "#d2a8ff", "#e3b341", "#56d4bc", "#f778ba", "#a5a5a5"];

const stored = (k: string) => { try { return localStorage.getItem(k); } catch { return null; } };
const store = (k: string, v: string) => { try { localStorage.setItem(k, v); } catch { /* private window */ } };

export function App() {
  const [tab, setTab] = useState<Tab>(() => (TABS as readonly string[]).includes(stored("tab") ?? "") ? stored("tab") as Tab : "overview");
  const [theme, setTheme] = useState(stored("theme") ?? "dark");
  const [view, setView] = useState<View>({ x: "tokens", log: false, smooth: 0.6 });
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
  useEffect(() => { document.documentElement.dataset.theme = theme; store("theme", theme); }, [theme]);
  useEffect(() => store("tab", tab), [tab]);

  const colors = state?.runs.map((_, i) => RUN_COLORS[i % RUN_COLORS.length]!) ?? [];
  const since = state && Math.min(...state.runs.map((r) => r.started ?? Infinity));
  return (
    <>
      <Header state={state} tab={tab} setTab={setTab} toggleTheme={() => setTheme(theme === "dark" ? "light" : "dark")} />
      <main>
        {!state ? <div className="card muted">{error ?? "loading…"}</div> : !state.runs.length ? (
          <div className="card muted">No runs yet: this page shows each runs/&lt;name&gt;/ that train.py writes.</div>
        ) : (
          <>
            {tab === "overview" && <Overview state={state} colors={colors} view={view} setView={setView} theme={theme} />}
            {tab === "metrics" && <Metrics state={state} colors={colors} view={view} setView={setView} theme={theme} />}
            {tab === "about" && <About state={state} />}
          </>
        )}
      </main>
      <footer>
        {error ? <span className="lvl-alert">connection lost: {error}</span> : state && (
          <>Chrysalis pretraining{since && Number.isFinite(since) ? ` · streaming since ${local(since)}` : ""} · {state.gpu.replace(/^NVIDIA (GeForce )?/, "")}
            {" "}at ${state.price}/h · updated {new Date(state.now * 1000).toLocaleTimeString()}</>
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

function Header({ state, tab, setTab, toggleTheme }: {
  state: State | null; tab: Tab; setTab: (t: Tab) => void; toggleTheme: () => void;
}) {
  const now = useNow();
  const zone = now.toLocaleTimeString([], { timeZoneName: "short" }).split(" ").at(-1);
  return (
    <header>
      <nav>
        {TABS.map((t) => <button key={t} className={t === tab ? "on" : ""} onClick={() => setTab(t)}>{t}</button>)}
      </nav>
      <div className="hstat">
        <Stat label="gpu cost" value={state ? `$${state.runs.reduce((x, r) => x + r.cost, 0).toFixed(2)}` : "—"} />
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
