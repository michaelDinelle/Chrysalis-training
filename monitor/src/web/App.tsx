import { useCallback, useEffect, useState } from "react";
import type { State } from "../types.ts";
import { About, DataMix } from "./Tables.tsx";
import { Metrics, type View } from "./Metrics.tsx";
import { Overview } from "./Overview.tsx";

const TABS = ["overview", "metrics", "data", "about"] as const;
type Tab = (typeof TABS)[number];

async function load(run: string | null): Promise<State> {
  const r = await fetch("/api/state" + (run ? `?run=${encodeURIComponent(run)}` : ""));
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  return r.json();
}

const stored = (k: string) => { try { return localStorage.getItem(k); } catch { return null; } };
const store = (k: string, v: string) => { try { localStorage.setItem(k, v); } catch { /* private window */ } };

export function App() {
  const [tab, setTab] = useState<Tab>((stored("tab") as Tab) ?? "overview");
  const [theme, setTheme] = useState(stored("theme") ?? "dark");
  const [run, setRun] = useState<string | null>(null);
  const [compare, setCompare] = useState<string | null>(null);
  const [view, setView] = useState<View>({ x: "step", log: false, smooth: 0.6 });
  const [state, setState] = useState<State | null>(null);
  const [other, setOther] = useState<State | null>(null);
  const [error, setError] = useState<string | null>(null);

  const poll = useCallback(async () => {
    try {
      const s = await load(run);
      setState(s);
      setOther(compare ? await load(compare) : null);
      setError(null);
    } catch (e) {
      setError(String(e));
    }
  }, [run, compare]);

  useEffect(() => {
    poll();
    const id = setInterval(poll, 5000);
    return () => clearInterval(id);
  }, [poll]);

  useEffect(() => { document.documentElement.dataset.theme = theme; store("theme", theme); }, [theme]);
  useEffect(() => store("tab", tab), [tab]);

  return (
    <>
      <Header state={state} tab={tab} setTab={setTab} theme={theme}
        toggleTheme={() => setTheme(theme === "dark" ? "light" : "dark")} />
      <main>
        {!state ? <div className="card muted">{error ?? "loading…"}</div> : (
          <>
            {tab === "overview" && <Overview state={state} />}
            {tab === "metrics" && <Metrics state={state} other={other} view={view} setView={setView} theme={theme}
              run={state.selected ?? null} setRun={setRun} compare={compare} setCompare={setCompare} />}
            {tab === "data" && <DataMix state={state} />}
            {tab === "about" && <About state={state} />}
          </>
        )}
      </main>
      <footer>
        {error ? `connection lost: ${error}` : state &&
          `updated ${new Date(state.now * 1000).toLocaleTimeString()} · GPU price $${state.price}/h · ${state.runs.length} runs`}
      </footer>
    </>
  );
}

function useNow() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => { const id = setInterval(() => setNow(new Date()), 1000); return () => clearInterval(id); }, []);
  return now;
}

function Header({ state, tab, setTab, theme, toggleTheme }: {
  state: State | null; tab: Tab; setTab: (t: Tab) => void; theme: string; toggleTheme: () => void;
}) {
  const now = useNow();
  return (
    <header>
      <nav>
        {TABS.map((t) => <button key={t} className={t === tab ? "on" : ""} onClick={() => setTab(t)}>{t}</button>)}
      </nav>
      <div className="hstat">
        <Stat label="gpu" value={state?.gpu.replace(/^NVIDIA (GeForce )?/, "") ?? "—"} />
        <Stat label="gpu cost · all runs" value={state ? `$${state.totalCost.toFixed(2)}` : "—"} />
        <Stat label="utc" value={now.toISOString().slice(11, 19)} />
        <Stat label="local" value={now.toLocaleTimeString([], { hour12: false })} />
        <button className="theme" onClick={toggleTheme} title={`${theme} theme`} aria-label="toggle theme">◐</button>
      </div>
    </header>
  );
}

const Stat = ({ label, value }: { label: string; value: string }) => (
  <div><div className="lab">{label}</div><div className="num">{value}</div></div>
);
