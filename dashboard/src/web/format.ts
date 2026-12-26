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

// Swatches are optional presentation state for this tab. Only IDs present
// in the current response participate. Preserve survivors across reloads.
function distance(a:string,b:string) {
  const diff=(i:number)=>parseInt(a.slice(i,i+2),16)-parseInt(b.slice(i,i+2),16);
  return diff(1)**2+diff(3)**2+diff(5)**2;
}
function hue(i:number) {
  const t=(i*0.61803398875)%1;
  return "#"+[0,2,1].map(k=>Math.round(155+88*Math.cos(2*Math.PI*(t+k/3))).toString(16).padStart(2,"0")).join("");
}

export function displayState(state: ApiState): State {
  let colors = new Map<string,string>();
  try { colors=new Map(JSON.parse(sessionStorage.getItem("chrysalis.swatches")??"[]")); } catch {}
  const chosen=new Map<string,string>(), used=new Set<string>();
  // Reserve established colors first. New trials never recolor earlier ones.
  const names=state.runs.map(r=>r.name).sort();
  for(const id of names){
    const old=colors.get(id);
    if(old && /^#[0-9a-f]{6}$/.test(old) && !used.has(old)){ chosen.set(id,old); used.add(old); }
  }
  const hash=(id:string)=>{
    let n=2166136261;
    for(const c of id)n=Math.imul(n^c.charCodeAt(0),16777619);
    return (n^(n>>>16))>>>0;
  };
  for(const id of names) {
    if(chosen.has(id)) continue;
    const separation=(c:string)=>Math.min(...Array.from(used,b=>distance(c,b)));
    const pref=palette[hash(id)%palette.length]!;
    let pick=pref;
    if(pref===palette[0]||separation(pref)<155**2){
      const free=palette.filter(c=>c!==palette[0]&&!used.has(c));
      if(!free.length)for(let i=0;i<128;i++)free.push(hue(i));
      pick=free.reduce((a,b)=>separation(a)>=separation(b)?a:b);
    }
    chosen.set(id,pick);
    used.add(pick);
  }
  try { sessionStorage.setItem("chrysalis.swatches",JSON.stringify([...chosen])); } catch {}
  const runs=state.runs.map(r=>({...r,label:r.revision??r.name.split("-").at(-1)!,color:chosen.get(r.name)!,
    dash:dashes[(hash(r.name)>>>8)%dashes.length]}));
  return {...state,runs};
}
