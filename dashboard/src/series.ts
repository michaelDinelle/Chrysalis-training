/** One table owns model order, checkpoint selection and all six measurements.
 * Linux/Bun only. Read-only snapshots never enumerate run directories. */
import { dlopen, FFIType } from "bun:ffi";
import { closeSync, constants as flags, fstatSync, fsyncSync, linkSync, lstatSync, mkdirSync, mkdtempSync, openSync,
  readFileSync, readdirSync, readlinkSync, realpathSync, renameSync, rmSync, unlinkSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import {packVerified,packedName} from "./storage.ts";

export const ROOT = resolve(import.meta.dir, "../..");
export const RUN = /^\d{8}T\d{6}Z-[a-f0-9]{6}$/;
const PRIMARY = "Validation bits per byte";
const metrics = {
  core: "CORE", mmlu_bpb: "MMLU bits per byte", gsm8k_bpb: "GSM8K bits per byte",
  math_bpb: "MATH bits per byte", humaneval_bpb: "HumanEval bits per byte",
};
export const FIELDS = ["run", "parent", "status", "val_bpb", ...Object.keys(metrics), "diag_state",
  "steps", "tokens", "seconds", "wall_s", "diag_s", "positions_s", "flops", "usd_h", "cad",
  "diag_cad", "gpu", "source", "checkpoint", "geometry", "description"];
export type Row = Record<string, string>;
export type Ledger = { rows: Row[], reference: Row | null, key: string, matched?:Row[] };
const header = FIELDS.join("\t");
const measured = (row: Row) => !!row.val_bpb;

function check(ok: unknown, message: string): asserts ok {
  if (!ok) throw new Error(message);
}
function num(s: string, count = false) {
  const v = Number(s);
  check((count ? /^\d+$/.test(s) && Number.isSafeInteger(v) : /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(s))
    && Number.isFinite(v), "Invalid measurement");
  return v;
}
function timestamp(name: string) {
  const iso = name.slice(0,4)+"-"+name.slice(4,6)+"-"+name.slice(6,11)+":"+name.slice(11,13)+":"+name.slice(13,16);
  const ms = Date.parse(iso);
  check(Number.isFinite(ms) && new Date(ms).toISOString() === iso.slice(0,-1)+".000Z", "Invalid run time");
  return ms / 1000;
}
function scores(row: Row) {
  const values: Record<string,number> = {};
  for (const [field, label] of Object.entries(metrics)) {
    if (row[field]) values[label] = num(row[field]);
    else check(row.diag_state !== "complete", "Incomplete diagnostics");
  }
  if (measured(row)) values[PRIMARY] = num(row.val_bpb);
  return values;
}
export function winner(rows: Row[]) {
  return rows.findLast(r => r.status === "keep") ?? null;
}
function historical(text: string, key: string): Ledger {
  const lines = text.split(/\r?\n/);
  check(lines.shift() === header, "Invalid results header");
  const rows = lines.filter(Boolean).map(line => {
    const items = line.split("\t");
    check(items.length === FIELDS.length && !line.includes("\r"), "Malformed results row");
    return Object.fromEntries(FIELDS.map((field,i) => [field, items[i]])) as Row;
  });
  const reference = rows[0]?.status === "reference" ? rows.shift()! : null;
  if (reference) {
    const r = reference;
    check(r.run === "nanochat-d6" && !r.parent && !r.checkpoint && r.gpu && r.diag_state === "complete" &&
      num(r.val_bpb)>0 && num(r.steps,true)>0 && num(r.tokens,true)>0 && num(r.seconds)>0 && num(r.diag_s)>0,
      "Invalid external reference");
    scores(r);
  }
  let best: Row | null = null;
  const seen = new Set<string>();
  for (const r of rows) {
    const id = r.run;
    check(RUN.test(id) && !seen.has(id), "Invalid or duplicate run");
    seen.add(id);
    timestamp(id);
    check(!r.source || r.source === "runs/"+id+"/chrysalis" || r.source === "runs/"+id+"/native", "Invalid source path");
    check(!r.checkpoint || r.checkpoint === "runs/"+id+"/final", "Invalid checkpoint path");
    check(!r.parent || r.parent === best?.run, "Invalid parent");
    if (r.status === "failed") {
      check(!measured(r) && !r.checkpoint && Object.keys(metrics).every(k => !r[k]), "Failed run has scores");
      continue;
    }
    const loss = num(r.val_bpb);
    check(loss > 0 && ["pending","incomplete","complete"].includes(r.diag_state), "Invalid evaluation");
    scores(r);
    if (r.status === "keep") {
      check(r.checkpoint && (!best || loss < Number(best.val_bpb)), "Invalid champion");
      best = r;
    } else {
      // An orphaned discard must never gain a checkpoint or win after a deletion.
      check(r.status === "discard" && (!r.parent || loss >= Number(best!.val_bpb)), "Invalid discard");
    }
  }
  return { rows, reference, key };
}

export const HORIZONS=[300,900,1800,3600] as const;
export const PROTOCOL="causal-60-v1", HARDWARE="NVIDIA GeForce RTX 5090";
export type Cohort={protocol:string;gpu:string};
export const ACTIVE:Cohort={protocol:PROTOCOL,gpu:HARDWARE};
export const FRESH:Cohort={protocol:"fresh-60-v4",gpu:HARDWARE};
// The first write for a cohort is atomic. Merely preparing a fresh data stream
// never changes the incumbent, the graph, or the playground.
function published(rows:Row[]=[]):Cohort{
  return rows.some(r=>r.protocol===FRESH.protocol&&r.gpu===FRESH.gpu)?FRESH:ACTIVE;
}
export const HOUR_FIELDS=["protocol","revision","recipe","target_s","previous_s","save_s","record_at_entry","engine"];
export type Trajectory={id:string;label:string;parent:string;recipe:string;rows:Row[];reference:boolean;entry:number[];final:Row};
export function comparable(a:Cohort,b:Cohort){return a.protocol===b.protocol&&a.gpu===b.gpu}
const same=(a:Row,b:Row,k:string)=>a[k]===b[k];
function positive(s:string) { return typeof s==="string" && s!=="" && Number.isFinite(Number(s)) && Number(s)>0; }

// A trajectory occupies four tidy TSV rows with one ID. Checkpoint rows never
// become separate revisions. A strict input check also defends the write path.
export function trajectory(group:Row[],cohort:Cohort=published(group)):Trajectory|null {
  if(group.length!==HORIZONS.length)return null;
  const a=group[0]!, ref=a.status==="hour-reference";
  if(!RUN.test(a.run)||!a.recipe?.trim()||!a.engine?.trim()||!(ref||a.status==="revision")||
     !comparable({gpu:a.gpu!,protocol:a.protocol!},cohort))return null;
  if(ref?(a.revision!=="nanochat"||a.parent||a.engine!=="nanochat-d6"):(!/^V[1-9][0-9]*$/.test(a.revision)||a.engine==="nanochat-d6"))return null;
  if(a.parent && (!RUN.test(a.parent)||a.parent===a.run))return null;
  const entry:number[]=[];
  for(const [i,r] of group.entries()){
    const target=HORIZONS[i]!;
    if(["run","recipe","revision","gpu","protocol","parent","engine","status","source","geometry"].some(k=>!same(r,a,k)))return null;
    if(+r.target_s!==target || r.diag_state!=="complete" || !positive(r.val_bpb) ||
      !r.core?.trim()||!Number.isFinite(+r.core)||Object.keys(metrics).some(k=>k!=="core"&&!positive(r[k]))||
      !positive(r.diag_s)||!positive(r.save_s)||!positive(r.wall_s)||+r.wall_s<+r.seconds ||
      !positive(r.previous_s)||!positive(r.seconds)|| !(+r.previous_s<target&&+r.seconds>=target)||
      !Number.isSafeInteger(+r.steps)||+r.steps<=11||!Number.isSafeInteger(+r.tokens)||+r.tokens<+r.steps*262144 ||
      +r.tokens%262144!==0||+r.tokens>8*+r.steps*262144||
      (i>0&&(+group[i-1]!.seconds>+r.previous_s||+group[i-1]!.steps>=+r.steps||+group[i-1]!.tokens>=+r.tokens))||
      !["","1"].includes(r.record_at_entry??"") || (ref && r.record_at_entry))return null;
    if(r.source!=="runs/"+a.run+"/source" || (r.checkpoint&&r.checkpoint!=="runs/"+a.run+"/at-"+target))return null;
    if(r.record_at_entry==="1")entry.push(target);
  }
  return {id:a.run,label:a.revision,parent:a.parent,recipe:a.recipe,rows:group,reference:ref,entry,final:group[3]!};
}

// Replay the table in evaluation order. Comparisons use only the original
// unrounded validation value. Stable order gives exact ties to the incumbent.
export function decide(rows:Row[],cohort:Cohort=published(rows)) {
  const groups=new Map<string,Row[]>();
  for(const r of rows){
    if(!r.protocol||!comparable({protocol:r.protocol,gpu:r.gpu},cohort))continue;
    const g=groups.get(r.run)??[];g.push(r);groups.set(r.run,g);
  }
  const records=new Map<number,Trajectory>(), history:Trajectory[]=[], leaders:Trajectory[]=[];
  const seen=new Set<string>(), events=new Map<string,number[]>();
  let reference:Trajectory|null=null;
  for(const group of groups.values()){
    const t=trajectory(group,cohort);
    if(!t)continue;
    if(t.reference){reference??=t;continue;}
    if(seen.has(t.recipe))continue;
    seen.add(t.recipe);
    const won=HORIZONS.filter((s,i)=>{
      const incumbent=records.get(s);
      return !incumbent || +t.rows[i]!.val_bpb<+incumbent.rows[i]!.val_bpb;
    });
    for(const s of won)records.set(s,t);
    if(won.includes(3600))leaders.push(t);
    events.set(t.id,won);
    history.push(t);
  }
  const overall=records.get(3600)??null;
  return {history,reference,events,records,overall,previous:leaders.at(-2)??null};
}

export function decisionFor(rows:Row[],candidate:Row[],cohort:Cohort=published(candidate)){
  const t=trajectory(candidate,cohort);
  check(t,"Incomplete, invalid or incomparable trajectory");
  const before=decide(rows,cohort);
  check(!rows.some(r=>r.run===t.id),"Run ID already recorded");
  check(!t.parent||before.history.some(h=>h.id===t.parent),"Unknown or incomparable parent");
  const duplicate=t.reference?!!before.reference:before.history.some(r=>r.recipe===t.recipe);
  if(duplicate)return {retain:false,reason:"repeat",won:[] as number[]};
  const won=decide([...rows,...candidate],cohort).events.get(t.id)??[];
  const historical=["historical-v1","historical-v2"].includes(t.final.engine)||
    (comparable(cohort,FRESH)&&rows.some(r=>r.protocol===PROTOCOL&&r.gpu===HARDWARE&&
      r.recipe===t.recipe&&r.revision===t.label&&r.engine===t.final.engine));
  const retain=!!(t.reference||historical||won.length);
  return {retain,reason:t.reference?"reference":historical?"historical":won.length?"record":"investigate",won};
}

function parse(text:string,key:string):Ledger{
  const lines=text.replace(/\r?\n$/,"").split(/\r?\n/), fields=[...FIELDS,...HOUR_FIELDS];
  if(lines[0]===header)return historical(text,key);
  check(lines.shift()===fields.join("\t"),"Invalid results header");
  const old=[header], matched:Row[]=[], groups=new Map<string,Row[]>();
  for(const line of lines){
    const parts=line.split("\t");
    check(parts.length===fields.length && !line.includes("\r"),"Malformed result");
    const r=Object.fromEntries(fields.map((k,i)=>[k,parts[i]])) as Row;
    if(!r.protocol){
      check(HOUR_FIELDS.every(k=>!r[k]),"Missing cohort");
      old.push(parts.slice(0,FIELDS.length).join("\t"));continue;
    }
    matched.push(r);
    const group=groups.get(r.run)??[];group.push(r);groups.set(r.run,group);
  }
  const base=historical(old.join("\n")+"\n",key);
  const seen=new Map<string,string>(),unique=new Set<string>();
  for(const [id,group] of groups){
    const a=group[0]!,scope=a.protocol+" / "+a.gpu;
    check(!base.rows.some(r=>r.run===id),"Legacy run ID reused");
    timestamp(id);
    const t=trajectory(group,{protocol:a.protocol,gpu:a.gpu});
    check(t,"Bad measured trajectory "+id);
    check(!t.parent||seen.get(t.parent)===scope,"Parent unavailable in this cohort");
    check(!unique.has(scope+"#"+t.recipe)&&!unique.has(scope+"@"+t.label),"Duplicate recipe or revision");
    if(!t.reference)seen.set(id,scope);
    unique.add(scope+"#"+t.recipe);unique.add(scope+"@"+t.label);
    for (const r of t.rows)if(+r.target_s===3600||r.record_at_entry)check(r.checkpoint,"Missing checkpoint locator");
  }
  return {...base,matched};
}

export function selected(book:Ledger,cohort:Cohort=published(book.matched)) {
  if(book.matched===undefined)return winner(book.rows);
  return decide(book.matched,cohort).overall?.final??null;
}

function projectMatched(book:Ledger,cohort:Cohort){
  const standings=decide(book.matched!,cohort);
  const rows=standings.history.map(t=>{
    const r=t.final,started=timestamp(t.id),wall=+r.wall_s;
    const curve=t.rows.map(p=>({step:+p.steps,tokens:+p.tokens,seconds:+p.seconds,bench:scores(p),
       horizon:+p.target_s,diagnostics:p.diag_state}));
    return {run:t.id,experiment:Number(t.label.slice(1)),status:r.status,state:"done",bench:scores(r),
      geometry:r.geometry,diag_state:r.diag_state,started,finished:started+wall,
      steps:+r.steps,tokens:+r.tokens,gpu:r.gpu,train_s:+r.seconds,seconds:wall+
        t.rows.reduce((s,p)=>s + +p.diag_s,0),recordKey:book.key,curve,label:t.label};
  });
  const ref=standings.reference;
  const reference=ref?{label:"nanochat d6",gpu:ref.final.gpu,train_s:+ref.final.seconds,
    steps:+ref.final.steps,tokens:+ref.final.tokens,bench:scores(ref.final),
    curve:ref.rows.map(r=>({step:+r.steps,tokens:+r.tokens,seconds:+r.seconds,bench:scores(r),horizon:+r.target_s}))}:null;
  const history=rows.map(r=>({experiment:r.experiment,bpb:r.bench[PRIMARY]!}));
  const records=Object.fromEntries([...standings.records].map(([k,r])=>[k,r.id]));
  return {champion:standings.overall?.id??null,rows,attempts:rows.length,history,reference,standings,records};
}

function project(book:Ledger,cohort:Cohort=published(book.matched)){
  if(book.matched!==undefined)return projectMatched(book,cohort);
  return {...legacyView(book),standings:null,records:{} as Record<number,string>};
}

const noEntry = (e: unknown) => (e as NodeJS.ErrnoException)?.code === "ENOENT";
export function ledger(root = ROOT): Ledger {
  let fd: number;
  try { fd = openSync(join(root,"results.tsv"), flags.O_RDONLY | flags.O_NOFOLLOW); }
  catch (e) {
    if (noEntry(e)) return { rows: [], reference: null, key: "" };
    throw e;
  }
  try {
    const st = fstatSync(fd, { bigint: true });
    check(st.isFile(), "Invalid results file");
    return parse(readFileSync(fd,"utf8"), "record-"+st.ino);
  } finally { closeSync(fd); }
}

const { symbols: os } = dlopen("libc.so.6", {
  flock: { args: [FFIType.i32, FFIType.i32], returns: FFIType.i32 },
  lockf: { args: [FFIType.i32, FFIType.i32, FFIType.i64], returns: FFIType.i32 },
});
const SH = 1, EX = 2, NB = 4, F_TEST = 3;

function liveRun(root: string) {
  let fd: number;
  try { fd = openSync(join(root,"logs/trial.lock"), flags.O_RDONLY | flags.O_NOFOLLOW); }
  catch (e) { if (noEntry(e)) return null; throw e; }
  try {
    // A dead process releases both fcntl and flock. A stale name alone is never live.
    if (!os.lockf(fd,F_TEST,0n) && !os.flock(fd,SH|NB)) return null;
    const name = readFileSync(fd,"utf8").trim();
    return RUN.test(name) ? name : null;
  } finally { closeSync(fd); }
}

function legacyView({ rows, reference: ref, key }: Ledger) {
  const history: { experiment: number; bpb: number }[] = [];
  const visible = rows.map((r, i) => {
    const started = timestamp(r.run), train = num(r.seconds || "0"), wall = num(r.wall_s || "0");
    const experiment = i + 1;
    if (measured(r)) history.push({ experiment, bpb: Number(r.val_bpb) });
    return { run:r.run, experiment, status:r.status, state:measured(r) ? "done" : "stopped",
      bench:measured(r) ? scores(r) : {} as Record<string,number>, geometry:r.geometry,
      diag_state:r.diag_state, started, finished:started+wall, steps:num(r.steps||"0",true),
      tokens:num(r.tokens||"0",true), gpu:r.gpu, train_s:train, seconds:wall+num(r.diag_s||"0"), recordKey:key };
  });
  const matched = ref && visible.every(r => r.state!=="done" ||
    (r.gpu===ref.gpu && Math.trunc(r.train_s)===Math.trunc(Number(ref.seconds))));
  const reference = ref && history.length ? { label:"nanochat d6", gpu:ref.gpu, train_s:Number(ref.seconds),
    steps:Number(ref.steps), tokens:Number(ref.tokens), bench:matched ? scores(ref) : {} as Record<string,number> } : null;
  return { champion:winner(rows)?.run ?? null, rows:visible, history, attempts:rows.length, reference };
}
export function snapshot(root = ROOT,cohort?:Cohort) {
  return { ...project(ledger(root),cohort), live:liveRun(root) };
}

const INK="#14283b", MUTED="#536679", GRID="#dfe6ec", AXIS="#a5b4c0";
const GREEN="#007960", BLUE="#315bbc", OTHER="#ae5b12";
export const PANELS = [PRIMARY, ...Object.values(metrics)];
const esc = (s: string | number) => String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
const coord = (v: number) => String(Number(v.toPrecision(6)));
const f3 = (v: number) => v.toFixed(3);
function scale(values: number[], intervals: number) {
  const lo = Math.min(...values), hi = Math.max(...values);
  const mid = (lo+hi)/2, span = hi-lo;
  const target = (span || Math.max(Math.abs(mid)*.08,.02)) / intervals;
  const power = Math.max(-6,Math.floor(Math.log10(target)));
  const unit = 10**power, digits = Math.max(0,-power);
  const q = mid/unit, floor = Math.floor(q);
  const center = (q-floor === .5 && floor%2===0 ? floor : Math.round(q))*unit;
  const min = Math.max(target,(Math.max(hi-center,center-lo)+.07*span)*2/intervals);
  const step = [1,2,3,4,5,6,8,10,12,15].find(i => i*unit>=min)! *unit;
  const ticks = Array.from({length:intervals+1}, (_,i) => Number((center+(i-intervals/2)*step).toFixed(digits)));
  return { ticks,digits };
}
function positions(n: number, limit: number) {
  if (n<=limit) return Array.from({length:n},(_,i) => i+1);
  const target = n/(limit-1), unit = 10**Math.floor(Math.log10(target));
  const stride = [2,3,4,5,8,10].find(i => i*unit>=target)! * unit;
  const ids = [1];
  for (let i=stride; i<n-Math.floor(stride/2); i+=stride) ids.push(i);
  ids.push(n);
  return ids;
}
// A fixed set of budgets across revisions, plus the actual time trajectory
// of the most recent two overall leaders and the scored reference.
export function matchedChart(st:ReturnType<typeof decide>):string {
  const palette=["#c16112","#2266bf","#8a49ae","#00775f"], ink="#142c42",axis="#486071",grid="#dbe4e9";
  const width=1200,height=566;
  const s=[
    '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="566" viewBox="0 0 1200 566" role="img" aria-labelledby="title desc">',
    '<title id="title">Chrysalis · matched training trajectories</title>',
    '<desc id="desc">Each revision trained once from scratch on a continuous one-hour schedule. Each color shows a separate timed horizon. The scaling panel compares measured models by elapsed training time. Lower validation bits per byte at sixty minutes selects the champion. The five diagnostic panels do not select models.</desc>',
    '<rect width="1200" height="566" fill="#fff" rx="12"/><g font-family="Inter,Segoe UI,Helvetica,Arial,sans-serif" font-variant-numeric="tabular-nums">',
  ];
  function label(x:number,y:number,t:string,size=15,fill=ink,anchor="start",weight=500,attr=""){
    s.push(`<text x="${coord(x)}" y="${coord(y)}" fill="${fill}" font-size="${size}" text-anchor="${anchor}" font-weight="${weight}" ${attr}>${esc(t)}</text>`);
  }
  function stroke(x:number,y:number,X:number,Y:number,color=grid,sw=1,extra=""){
    s.push(`<line x1="${coord(x)}" y1="${coord(y)}" x2="${coord(X)}" y2="${coord(Y)}" stroke="${color}" stroke-width="${sw}" ${extra}/>`);
  }
  const fmt=(v:number,p:number)=>v.toFixed(p).replace(/^-0\.0+$/,x=>x.slice(1));
  const histories=st.history;
  const last=Math.max(1,...histories.map(t=>Number(t.label.slice(1))));
  const horizons=HORIZONS.map((h,i)=>({h,color:palette[i]!,name:h/60+"m"}));
  function tickIndexes(w:number,n:number) {
    const stepOptions=[1,2,5,10,20,25,50,100,200,250,500,1000,2000,5000,10000];
    if(n===1)return [1];
    const space=w<200?49:n>=100?67:61;
    const step=w<200?Math.ceil((n-1)/2):stepOptions.find(x=>x*w/(n-1)>=space)??Math.ceil(space*(n-1)/w);
    if(w<200 && n>2)return [1,Math.round(n/2),n].filter((v,i,a)=>i===0||v!==a[i-1]);
    const out=[1];
    for(let j=step;j<n;j+=step){
      if((j-out.at(-1)!)*w/(n-1)>=space && (n-j)*w/(n-1)>=space)out.push(j);
    }
    out.push(n);return out;
  }
  function separated(values:number[],top:number,bot:number,gap:number) {
    const order=values.map((v,i)=>({i,v})).sort((a,b)=>a.v-b.v);
    let cursor=top-gap;
    for(const r of order){r.v=Math.max(r.v,cursor+gap);cursor=r.v;}
    cursor=bot+gap;
    for(const r of order.reverse()){r.v=Math.min(r.v,cursor-gap);cursor=r.v;}
    return order.sort((a,b)=>a.i-b.i).map(r=>r.v);
  }
  function bounds(values:number[],count:number){
    const lo=values.length?Math.min(...values):0,hi=values.length?Math.max(...values):1;
    const span=Math.max(1e-6,hi-lo,Math.max(.01,Math.abs(hi))*.004);
    const goal=(span*1.12)/(count-1),pow=10**Math.floor(Math.log10(goal));
    let step=pow;
    for(const k of [1,1.2,1.5,2,2.5,3,3.5,4,5,6,7,8,9,10])if(k*pow>=goal){step=k*pow;break;}
    const digits=Math.max(0,Math.min(7,Math.ceil(-Math.log10(step))+1));
    const bottom=Math.floor((lo+hi-step*(count-1))/(2*10**(-digits))+.5)*10**(-digits);
    return Array.from({length:count},(_,i)=>bottom+i*step);
  }
  type Pt={x:number;y:number;n:number;value:string;id:string;rev:string;h:number;title:string};
  type Line={key:string;color:string;dash?:boolean;points:Pt[]};
  function plot(kind:number,left:number,top:number,right:number,bot:number,key:string,small:boolean,time=false) {
    const w=right-left,h=bot-top;
    const series:Line[]=[];
    const add=(line:Line,t:Trajectory,r:Row|undefined,n:number)=>{
      if(!r||r[key]===""||r[key]==null||!Number.isFinite(+r[key]))return;
      const v=r[key]!;
      const title=(t.reference?"nanochat d6":t.label)+" · "+Number(r.target_s)/60+" min · "+v+" · "+r.geometry;
      line.points.push({x:time?+r.seconds/60:n,y:+v,n,value:v,id:t.id,rev:t.label,h:+r.target_s,title});
    };
    if(time){
      const roles:[Trajectory|null,string,boolean][]=[[st.reference,"#656c77",true],[st.previous,"#8c9db2",false],[st.overall,"#1744b2",false]];
      for(const [t,color,dash] of roles)if(t){
        const line:Line={color,key:t.reference?"nanochat":t.label,dash,points:[]};
        HORIZONS.forEach((s,i)=>add(line,t,t.rows.find(r=>+r.target_s===s),i+1));
        if(line.points.length)series.push(line);
      }
    }else for(const {color,name,h} of horizons){
      const line:Line={color,key:name,points:[]};
      for(const t of histories)add(line,t,t.rows.find(r=>+r.target_s===h),Number(t.label.slice(1)));
      series.push(line);
    }
    const all=series.flatMap(l=>l.points);
    if(!all.length) {label((left+right)/2,(top+bot)/2,"No matched scores",14,axis,"middle");return;}
    const vals=all.map(pt=>pt.y);
    const ticks=bounds(vals,small?3:5);
    const lo=ticks[0]!,hi=ticks.at(-1)!;
    const py=(v:number)=>bot-h*(v-lo)/(hi-lo);
    const maxT=time?Math.max(60,...all.map(p=>p.x)):1;
    const px=(x:number)=>left+w*(time?(x-5)/(maxT-5):last===1?.5:(x-1)/(last-1));
    let prec=small?2:3;
    while(prec<7 && ticks.some((v,i)=>i&&fmt(v,prec)===fmt(ticks[i-1]!,prec)))prec++;
    for(const t of ticks){
      stroke(left,py(t),right,py(t));
      label(left-9,py(t)+5,fmt(t,prec),small?13.5:14,axis,"end",500,'data-tick="y"');
    }
    for(const i of time?[5,15,30,60]:tickIndexes(w,last)){
      const x=px(i);
      stroke(x,top,x,bot,"#eff3f6");
      label(x,bot+27,time?i+"m":"V"+i,14,axis,"middle",500,'data-tick="x"');
    }
    const pitch=w/Math.max(1,last-1);
    const r=time?3.6:Math.min(small?2.9:4,Math.max(.55,pitch*.26));
    for(const line of series) {
      let path="",lastN=-20;
      for(const p of line.points){
        const move=lastN+1===p.n?"L":"M";
        path+=move+coord(px(p.x))+" "+coord(py(p.y));
        lastN=p.n;
      }
      const thick=small?(pitch<5?1.2:1.9):line.key===st.overall?.label||line.key==="60m"?3:2.3;
      if(path.includes("L"))s.push(`<path data-series="${line.key}" d="${path}" fill="none" stroke="${line.color}" stroke-width="${thick}" stroke-linejoin="round" stroke-linecap="round"${line.dash?' stroke-dasharray="1 6"':""}/>`);
    }
    // For near-identical values use concentric, nested markers. Actual point
    // centers remain at the measured coordinates, including exact ties.
    const dots=series.flatMap(l=>l.points.map(p=>({p,l,r})));
    const sections=new Map<number,typeof dots>();
    for(const dot of dots){const chunk=sections.get(dot.p.n)??[];chunk.push(dot);sections.set(dot.p.n,chunk);}
    for(const item of dots){
      const near=sections.get(item.p.n)!.filter(d=>Math.abs(py(d.p.y)-py(item.p.y))<2*r);
      if(near.length>1){
        const ring=near.length-near.indexOf(item)-1;
        item.r=Math.min(time?7:Math.max(r,pitch*.42),r*(.62+.46*ring));
      }
    }
    for(const {p,l,r:rad} of dots.sort((a,b)=>b.r-a.r)){
      s.push(`<circle cx="${coord(px(p.x))}" cy="${coord(py(p.y))}" r="${coord(rad)}" fill="${l.color}" stroke="white" stroke-width="${rad<1.6?0:.7}" data-run="${p.id}" data-revision="${p.rev}" data-horizon="${p.h}" data-value="${p.value}"><title>${esc(p.title)}</title></circle>`);
    }
    if(!small){
      const tail=series.filter(l=>l.points.length).map(l=>({l,p:l.points.at(-1)!}));
      const y=separated(tail.map(o=>py(o.p.y)),top+12,bot-(time?17:2),time?46:24);
      for(const [i,{l,p}] of tail.entries()){
        const yy=y[i]!,x=px(p.x),k=time&&p.h!==3600?l.key+"*":l.key;
        if(!time&&p.n!==last)continue;
        s.push(`<path d="M${coord(x+3)} ${coord(py(p.y))} L${right+14} ${coord(yy)} H${right+20}" fill="none" stroke="${l.color}" stroke-width="1.2"/>`);
        if(time){
          label(right+23,yy-4,k+(k==="nanochat"?"":l.key===st.overall?.label?" · best":" · prior"),14,l.color==="#8c9db2"?"#536983":l.color,"start",650,'data-series-label="model"');
          label(right+23,yy+16,fmt(+p.value,5),14,ink,"start",550);
        }else label(right+24,yy+5,fmt(+p.value,5),15,l.color,"start",650,'data-series-label="horizon"');
      }
    }
  }
  const divider="#d9e3eb";
  stroke(767,19,767,332,divider);
  stroke(20,348,1180,348,divider);
  label(24,35,"Validation BPB ↓",22,ink,"start",700);
  label(236,35,"by revision",16,axis);
  horizons.forEach(({name,color},i)=>{
    const x=403+i*87;
    stroke(x,30,x+19,30,color,2.9);label(x+27,35,name,15,color,"start",650);
  });
  s.push('<g id="metric-0">');plot(0,77,72,647,299,"val_bpb",false);s.push("</g>");
  label(795,35,"Scaling",22,ink,"start",700);
  label(907,35,"BPB ↓   ·   training time",15,axis);
  s.push('<g id="scaling">');plot(-1,846,72,1078,299,"val_bpb",false,true);s.push("</g>");
  const names=["CORE","MMLU","GSM8K","MATH","HumanEval"];
  Object.keys(metrics).forEach((k,i)=>{
    const x=8+237*i;
    if(i)stroke(x,370,x,550,divider);
    label(x+14,386,names[i]!,17.5,ink,"start",690);
    label(x+218,386,i?"BPB ↓":"adjusted ↑",14,axis,"end",550);
    s.push(`<g id="metric-${i+1}">`);
    plot(i+1,x+64,413,x+211,514,k,true);
    s.push("</g>");
  });
  s.push("</g></svg>\n");return s.join("\n");
}


type Snapshot = ReturnType<typeof project>;
export function chart(state: Snapshot): string {
  if(state.standings)return matchedChart(state.standings);
  const {reference:ref, attempts:n} = state;
  const rows = state.rows.filter(r => r.state==="done");
  const best = rows.find(r => r.run===state.champion);
  const first = rows[0], last = rows.at(-1);
  const height = rows.length ? 540 : 108;
  const svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="'+height+'" viewBox="0 0 1080 '+height+'" role="img" aria-labelledby="title desc">',
    '<title id="title">Chrysalis model history</title>',
    '<desc id="desc">The baseline and each published champion in chronological order. Straight lines connect measured validation losses. Geometry shows layers × width, query heads, active/total routed experts and stored parameters. The five diagnostics have independent scales. A dotted line marks the separate time-matched nanochat reference when available.</desc>',
    '<rect width="1080" height="'+height+'" rx="12" fill="white"/>',
    '<g font-family="DejaVu Sans,Arial,sans-serif" style="font-variant-numeric:tabular-nums">',
  ];
  function text(x:number,y:number,label:string|number,size=15,color=MUTED,weight=400,anchor="start") {
    svg.push('<text x="'+coord(x)+'" y="'+coord(y)+'" fill="'+color+'" font-size="'+size+'" font-weight="'+weight+'" text-anchor="'+anchor+'">'+esc(label)+'</text>');
  }
  function dotted(x0:number,x1:number,y:number,metric="") {
    svg.push('<line x1="'+coord(x0)+'" x2="'+coord(x1)+'" y1="'+f3(y)+'" y2="'+f3(y)+'" stroke="'+OTHER+
      '" stroke-width="2.4" stroke-linecap="round" stroke-dasharray="0 6"'+metric+'/>');
  }
  function stats(row: {train_s:number;steps:number;tokens:number}) {
    return row.train_s.toFixed(2)+' s · '+row.steps.toLocaleString("en-US")+' steps · '+(row.tokens/1e6).toFixed(1)+'M tokens';
  }
  function line(x1:number,y1:number,x2:number,y2:number,color=GRID) {
    svg.push('<line x1="'+coord(x1)+'" y1="'+coord(y1)+'" x2="'+coord(x2)+'" y2="'+coord(y2)+'" stroke="'+color+'" stroke-width="1"/>');
  }
  if (!rows.length) text(540,63,"No completed experiments yet",22,MUTED,400,"middle");
  else { line(24,241,1056,241); line(24,385,1056,385); }

  for (const [index,key] of PANELS.entries()) {
    const primary = index===0, acc = key==="CORE", arrow = acc ? "↑" : "↓";
    const label = primary ? "Validation loss" : key.replace(/ bits per byte$/,"");
    const unit = acc ? "centered accuracy" : "bits / byte";
    const [left,top,width,limit] = primary ? [24,0,1032,11] : index<=2
      ? [24+(index-1)*534,241,498,7] : [24+(index-3)*356,385,320,5];
    const [a,b] = primary ? [102,198] : [53,107];
    const comparison = ref?.bench[key];
    svg.push('<g id="metric-'+index+'" transform="translate('+left+' '+top+')"><title>'+esc(key)+' · '+(acc?"higher":"lower")+' is better</title>');
    if (!last) { svg.push("</g>"); continue; }
    const pts = rows.filter(r => key in r.bench);
    const recent = pts.at(-1);
    if (primary) {
      text(0,30,label,24,INK,700);
      text(219,30,arrow+"  "+unit,17);
      if (best===last && first.gpu) {
        const gpu=first.gpu.replace(/^NVIDIA GeForce /,"");
        text(523,29,"1 × "+gpu+"   ·   "+coord(Math.trunc(first.train_s)/60)+" min timed",16,INK,600,"middle");
      }
      if (best!==last) text(663,30,"Latest #"+last.experiment+" · "+last.bench[key].toFixed(6),17,OTHER,400,"end");
      if (best) {
        if (best!==first && best===last && first.geometry) text(width-144,30,first.bench[key].toFixed(6)+"  →",21,MUTED,400,"end");
        else text(width-143,30,"Champion #"+best.experiment,17,GREEN,400,"end");
        text(width,31,best.bench[key].toFixed(6),23,GREEN,700,"end");
      } else text(width,30,"No champion",18,MUTED,400,"end");
      if (first.geometry) text(0,58,"Baseline #"+first.experiment+"   ·   "+first.geometry,15,INK);
      if (best && best!==first && best.geometry) text(width,58,"Champion #"+best.experiment+"   ·   "+best.geometry,15,GREEN,600,"end");
      if (first.train_s) text(0,80,stats(first),14);
      if (best && best!==first && best.train_s) text(width,80,stats(best),14,MUTED,400,"end");
      if (ref && comparison!=null) {
        dotted(436,460,53);
        text(468,58,ref.label,15,OTHER,700);
        text(516,80,stats(ref)+" · "+comparison.toFixed(6)+" BPB",14,OTHER,400,"middle");
      } else if (ref) text(516,80,"Reference budget or GPU differs",14,OTHER,400,"middle");
      text(0,b+25,"Revision",15);
    } else {
      text(0,30,label,18,INK,700);
      if (comparison!=null) {
        text(118,30,arrow+" "+(acc?unit:"BPB"),13);
        dotted(width-152,width-134,25);
        text(width-78,30,comparison.toFixed(4),13,OTHER,600,"end");
      } else text(124,30,arrow+" "+unit,14);
      if (recent) {
        text(width,30,recent.bench[key].toFixed(4),comparison!=null?17:19,BLUE,700,"end");
        if (recent!==last) text(width,47,"As of #"+recent.experiment,13,MUTED,400,"end");
      }
    }
    if (!pts.length) { text(width/2,92,"No measurement",15,MUTED,400,"middle"); svg.push("</g>"); continue; }
    const values = pts.map(r => r.bench[key]);
    if (comparison!=null) values.push(comparison);
    const {ticks,digits} = scale(values,primary?4:2);
    const labels = ticks.map(v => v?v.toFixed(digits):"0");
    const x0 = Math.max(primary?116:55,Math.max(...labels.map(t=>t.length))*10+10);
    const x1 = width-Math.max(13,5*String(n).length+4);
    const x = (i:number) => x0 + (x1-x0)*(n>1?(i-1)/(n-1):.5);
    const y = (v:number) => b-(b-a)*(v-ticks[0])/(ticks.at(-1)!-ticks[0]);
    for (const [i,v] of ticks.entries()) {
      line(x0,y(v),x1,y(v));
      text(x0-12,y(v)+5,labels[i],primary?15:14,MUTED,400,"end");
    }
    for (const i of positions(n,limit)) {
      line(x(i),a,x(i),b);
      line(x(i),b,x(i),b+4,AXIS);
      text(x(i),b+(primary?25:22),i,primary?15:14,MUTED,400,"middle");
    }
    line(x0,a,x0,b,AXIS); line(x0,b,x1,b,AXIS);
    if (ref && comparison!=null) dotted(x0,x1,y(comparison),' data-reference="'+esc(ref.label)+'" data-value="'+comparison+'"');
    const point = (r: typeof first) => f3(x(r.experiment))+" "+f3(y(r.bench[key]));
    if (primary) {
      const record = pts.filter(r => r.status==="keep").map(point);
      if (record.length>1) svg.push('<path id="record" d="M'+record.join("L")+'" fill="none" stroke="'+GREEN+'" stroke-width="3" stroke-linejoin="round"/>');
      if (n===1 && best) {
        const marker=y(first.bench[key]);
        svg.push('<rect x="'+coord(x(1)+12)+'" y="'+coord(marker-11)+'" width="89" height="22" fill="white"/>');
        text(x(1)+16,marker+5,"Baseline",16,GREEN,700);
      }
    } else {
      for (let i=1;i<pts.length;i++) if (pts[i].experiment===pts[i-1].experiment+1)
        svg.push('<path d="M'+point(pts[i-1])+'L'+point(pts[i])+'" stroke="'+BLUE+'" stroke-width="2"/>');
    }
    const radius = Math.min(primary?7:5,Math.max(primary?2.1:1,(x1-x0)*.34/n));
    for (const r of pts) {
      const i=r.experiment, v=r.bench[key], xy=' cx="'+f3(x(i))+'" cy="'+f3(y(v))+'"';
      const fill = r.status==="keep" ? (primary?GREEN:BLUE) : OTHER;
      let title = esc("#"+i+" · "+r.run+" · "+key+" · "+v+" · "+r.status);
      if (r.train_s) title+=" · "+esc(stats(r));
      if (primary && (r===first || r===best)) {
        const role=r===first?"baseline":"champion", rad=(radius+2.4).toFixed(2);
        title+=" · "+esc(r.geometry);
        svg.push('<ellipse data-role="'+role+'"'+xy+' rx="'+rad+'" ry="'+rad+'" fill="none" stroke="'+(r===first?INK:GREEN)+'" stroke-width="1.6"/>');
      }
      svg.push('<circle data-experiment="'+i+'" data-value="'+v+'"'+xy+' r="'+radius.toFixed(2)+'" fill="'+fill+
        '" stroke="white" stroke-width="'+Math.min(1.6,radius/3).toFixed(2)+'"><title>'+title+'</title></circle>');
    }
    svg.push("</g>");
  }
  svg.push("</g></svg>");
  return svg.join("\n")+"\n";
}

function exists(path: string) {
  return lstatSync(path, { bigint:true, throwIfNoEntry:false });
}
export function identity(path: string) {
  const st=exists(path);
  return st?.isDirectory() ? [st.dev, st.ino, st.birthtimeNs].join("-") : null;
}

function writer<T>(root: string, work: () => T): T {
  check(realpathSync(root)===root, "Unexpected project path");
  const logs=join(root,"logs");
  mkdirSync(logs,{recursive:true});
  check(exists(logs)?.isDirectory(), "Unsafe logs directory");
  const fd=openSync(join(logs,"trial.lock"),flags.O_RDWR | flags.O_CREAT | flags.O_NOFOLLOW,0o600);
  try {
    check(fstatSync(fd).isFile() && os.flock(fd,EX)===0, "Cannot lock history");
    return work();
  } finally { closeSync(fd); }
}
function encode(row: Row,keys=FIELDS) {
  const fields=keys.map(key => row[key] ?? "");
  check(fields.every(x => !/[\r\n\t]/.test(x)), "Invalid field");
  return fields.join("\t");
}
function stageFile(path:string, content:string, oldPath:string) {
  const mode=Number((exists(oldPath)?.mode ?? 0o644n) & 0o777n);
  const fd=openSync(path,"wx",mode);
  try { writeFileSync(fd,content); fsyncSync(fd); }
  finally { closeSync(fd); }
}
function replace(root:string, records: Ledger, drop?: {dir:string, token:string}) {
  const tsv=join(root,"results.tsv"), svg=join(root,"progress.svg");
  const keys=records.matched===undefined?FIELDS:[...FIELDS,...HOUR_FIELDS];
  const all=[...(records.reference?[records.reference]:[]),...records.rows,...(records.matched??[])];
  const body=[keys.join("\t"),...all.map(r=>encode(r,keys))].join("\n")+"\n";
  const graph=chart(project(parse(body,"")));
  const stage=mkdtempSync(join(root,".series-"));
  const saved=join(stage,"run"), before=join(stage,"old.svg");
  let moved=false, committed=false, backup=false;
  try {
    stageFile(join(stage,"results.tsv"),body,tsv);
    stageFile(join(stage,"progress.svg"),graph,svg);
    if (exists(svg)) {
      check(exists(svg)?.isFile(), "Unsafe graph path");
      linkSync(svg,before);
      backup=true;
    }
    check((exists(tsv) ? "record-"+exists(tsv)!.ino : "")===records.key, "History changed");
    if (drop) {
      renameSync(drop.dir,saved);
      moved=true;
      check(identity(saved)===drop.token, "Run changed");
      inspect(saved);
    }
    renameSync(join(stage,"progress.svg"),svg);
    try { renameSync(join(stage,"results.tsv"),tsv); }
    catch (e) {
      if (backup) renameSync(before,svg); else unlinkSync(svg);
      throw e;
    }
    committed=true;
  } finally {
    if (drop && moved && !committed) renameSync(saved,drop.dir);
    rmSync(stage,{recursive:true,force:true});
  }
}

// Commit a new result table and its projection together. The reference is
// preserved by default. Call only after the controller releases its trial lock.
export function updateRows(root:string, edit:(rows:Row[])=>Row[], reference?:Row) {
  writer(root, () => {
    const saved=ledger(root);
    check(saved.matched===undefined,"Standalone series is read-only after backfill");
    replace(root,{...saved,rows:edit(saved.rows),reference:reference??saved.reference});
  });
}
// Only complete, protected controller outputs can be admitted. Raw scoring
// files can be retried in place until admission. Published views use the TSV.
const checkpoints=(r:Row)=>r.engine==="nanochat-d6"?["model.pt"]:
  r.engine.startsWith("historical-")?["model.safetensors","meta.json"]:["model","lexical","sense"];
function plainFile(root:string,p:string) {
  const path=join(root,p);
  check(path.startsWith(root+"/") && exists(path)?.isFile() && realpathSync(path)===path &&
        lstatSync(path).size>0,"Unavailable artifact "+p);
  return path;
}
export function available(root:string,r:Row){
  check(r.checkpoint && r.checkpoint==="runs/"+r.run+(r.protocol?"/at-"+r.target_s:"/final"),"Missing checkpoint");
  const files=r.protocol?checkpoints(r):["model.safetensors","meta.json"];
  for(const f of files){
    const path=r.checkpoint+"/"+f;
    plainFile(root,exists(join(root,path))?path:packedName(path));
  }
  return join(root,r.checkpoint);
}
export function verifyEvidence(root:string,group:Row[],cohort:Cohort=published(group)) {
  const t=trajectory(group,cohort);
  check(t,"A complete four-horizon trajectory is required");
  const source=t.final.source;
  const recipe=readFileSync(plainFile(root,source+"/recipe.env"),"utf8");
  check(recipe.includes("RECIPE="+t.recipe+"\n")&&recipe.includes("ENGINE="+t.final.engine+"\n"),"Wrong recipe");
  const session=join("runs",t.id);
  const log=readFileSync(plainFile(root,session+"/log.jsonl"),"utf8").trim().split("\n").map(line=>JSON.parse(line));
  const first=log[0],last=log.at(-1),cross=log.filter(r=>r.event==="crossing");
  check(first.event==="start"&&first.protocol===cohort.protocol&&first.gpu===cohort.gpu&&first.seed===0&&
        first.world===1&&first.cold_updates===11&&first.budget_seconds===3600&&first.schedule.batch_tokens===262144&&
        last.event==="done"&&last.step===+t.final.steps&&cross.length===4&&
        !log.some(r=>r.skipped||r.event==="skip"||r.event==="failed"||r.event==="resume"),"Inconsistent training trace");
  const keys=["val_bpb",...Object.keys(metrics)];
  for (const [i,r] of group.entries()){
    const e=cross[i];
    check(e.target===+r.target_s&&e.step===+r.steps&&e.tokens_seen===+r.tokens&&
      e.previous===+r.previous_s&&e.elapsed===+r.seconds&&e.save_s===+r.save_s,"Crossing mismatch");
    const at=session+"/at-"+r.target_s;
    const fields=readFileSync(plainFile(root,at+"/scores"),"utf8").trim().split("\t");
    check(fields.length===6&&fields.every((v,k)=>v===r[keys[k]!]),"Scorer output mismatch");
    const dir=available(root,r);
    const f=plainFile(root,at+"/scores");
    for(const name of checkpoints(r)){
      const weight=join(dir,name);
      if(exists(weight))check(lstatSync(weight,{bigint:true}).mtimeNs<=lstatSync(f,{bigint:true}).mtimeNs,
        "Scores predate the snapshot");
    }
  }
  return t;
}

function sameRecipe(root:string,a:Trajectory,b:Trajectory) {
  if(a.recipe===b.recipe)return true;
  if(a.final.engine!==b.final.engine)return false;
  if(a.final.engine.startsWith("historical-")||a.reference)return true;
  // A new name alone cannot turn a repeat into a new architecture. Compare
  // the effective recipe, controller and kernel tree when both are available.
  const src=(t:Trajectory)=>join(root,t.final.source);
  const tree=(t:Trajectory)=>join(src(t),"native");
  if(!exists(tree(a))||!exists(tree(b)))return false;
  const options=(t:Trajectory)=>readFileSync(plainFile(root,t.final.source+"/recipe.env"),"utf8")
    .split("\n").filter(s=>/^(CH_|V3_BAG=)/.test(s)&&!s.startsWith("CH_PROFILE=")).sort().join("\n");
  if(options(a)!==options(b))return false;
  for(const file of ["native","main.blood","package.blood"]){
    const result=Bun.spawnSync(["diff","-qr","--",join(src(a),file),join(src(b),file)]);
    if(result.exitCode===1)return false;
    check(!result.exitCode,"Failed to compare recipe sources");
  }
  return true;
}
export function planEntry(root:string,current:Row[],group:Row[],cohort:Cohort=published(group)) {
  const t=verifyEvidence(root,group,cohort), plan=decisionFor(current,group,cohort);
  if(!plan.retain)return {...plan,rows:[] as Row[]};
  if(!t.reference && decide(current,cohort).history.some(old=>sameRecipe(root,old,t)))
    return {retain:false,reason:"repeat",won:[] as number[],rows:[] as Row[]};
  const rows=t.rows.map(r=>{
    const record=plan.won.includes(+r.target_s);
    // The historical V2 hour is a stabilized replay. Keep the original
    // five-minute recipe and its identifier intact in the legacy cohort.
    const label:Row=t.recipe==="historical-v2"&&t.final.engine==="historical-v2"?
      {geometry:r.geometry+" · V2 stabilized",description:r.description+" · peak LR × √(300/3600), zero-limit router gradient"}:{};
    return {...r,...label,record_at_entry:record?"1":"",checkpoint:record||+r.target_s===3600?r.checkpoint:""};
  });
  return {...plan,rows};
}

// The old history remains authoritative until all the matched backfill runs
// have finished. One atomic write activates a cohort, or none if any fail.
export function backfill(root:string,groups:Row[][],cohort:Cohort=published(groups[0])) {
  return writer(root,()=>{
    const book=ledger(root);
    check(!(book.matched??[]).some(r=>r.gpu===cohort.gpu&&r.protocol===cohort.protocol),"Cohort already exists");
    if(comparable(cohort,FRESH)){
      const previous=decide(book.matched??[],ACTIVE);
      check(previous.reference&&previous.overall,"Missing original comparisons");
      const need=[previous.reference,...previous.history];
      check(groups.length===need.length,"Expected every previously published recipe and the reference");
      for(const old of need)check(groups.some(g=>g[0]?.recipe===old.recipe&&
        g[0]?.engine===old.final.engine&&g[0]?.revision===old.label),"Missing V4 baseline "+old.label);
    }else{
      const engines=new Set(groups.map(g=>g[0]?.engine));
      for(const id of ["historical-v1","historical-v2","nanochat-d6","v3","adaptive"])
        check(engines.has(id),"Missing backfill engine "+id);
    }
    const next=[...(book.matched??[])], plans=[];
    // Files are emitted serially on one device. Use the measured final
    // score time, not CLI argument order or a post-hoc ranking by BPB.
    const ordered=groups.map(g=>{
      const t=trajectory(g,cohort);check(t,"Incomplete backfill");
      return {g,when:lstatSync(plainFile(root,t.final.checkpoint+"/scores"),{bigint:true}).mtimeNs};
    }).sort((a,b)=>a.when<b.when?-1:a.when>b.when?1:0);
    for (const {g:group} of ordered) {
      const plan=planEntry(root,next,group,cohort);
      plans.push(plan);
      if(plan.retain)next.push(...plan.rows);
    }
    check(decide(next,cohort).reference&&decide(next,cohort).overall,"Empty backfill");
    replace(root,{...book,matched:next});
    return plans;
  });
}

export function admit(root:string,group:Row[],cohort:Cohort=published(group)) {
  return writer(root,()=>{
    const book=ledger(root);
    check(book.matched!==undefined&&book.matched.some(r=>r.protocol===cohort.protocol&&r.gpu===cohort.gpu),
      "Complete the matched backfill first");
    const plan=planEntry(root,book.matched,group,cohort);
    if(plan.retain)replace(root,{...book,matched:[...book.matched,...plan.rows]});
    return plan;
  });
}

// Use admission-time obligations, never just today's records. Never remove
// snapshots from an incomplete run, a repeat, or an unadmitted study.
export function pruneUnneeded(root:string,id:string) {
  return writer(root,()=>{
    const book=ledger(root), group=book.matched?.filter(r=>r.run===id);
    check(group?.length,"Only a verified retained revision can release intermediate storage");
    const cohort={gpu:group[0]!.gpu,protocol:group[0]!.protocol};
    const t=trajectory(group,cohort);
    check(t,"Incomplete trajectory");
    const retained=new Set([...t.entry,3600,...(decide(book.matched!,cohort).events.get(id)??[])]);
    // Verify every obligation before unlinking a single file.
    const release:string[]=[];
    for(const r of group){
      const target=+r.target_s;
      if(r.checkpoint){available(root,r);continue;}
      if(retained.has(target))continue;
      for(const item of checkpoints(r))for(const name of [item,packedName(item)]){
        const p="runs/"+id+"/at-"+target+"/"+name;
        if(exists(join(root,p)))release.push(plainFile(root,p));
      }
    }
    for(const p of release)unlinkSync(p);
    return release.length;
  });
}

// A complete investigative trial may release only its unearned intermediate
// weights. A later winner cannot justify pruning an older record. Compare
// against the strict prefix that finished scoring before this trial.
export function releaseStudy(root:string, group:Row[]){
  return writer(root,()=>{
    const state=ledger(root),t=verifyEvidence(root,group);
    check((t.final.engine==="v3"||t.final.engine==="adaptive")&&!t.entry.length&&
      !state.rows.concat(state.matched??[]).some(r=>r.run===t.id||r.parent===t.id),
      "Cannot release a retained, historical or reference model");
    const scored=(id:string)=>lstatSync(plainFile(root,"runs/"+id+"/at-3600/scores"),{bigint:true}).mtimeNs;
    const when=scored(t.id);
    const before=decide(state.matched??[]).history.filter(x=>scored(x.id)<when);
    const prior=before.flatMap(x=>x.rows);
    const plan=decisionFor(prior,group);
    check(before.length>0&&!plan.retain&&plan.reason==="investigate","Earlier record or incomplete comparison");
    for(const arch of before)for(const row of arch.rows)if(row.checkpoint)available(root,row);
    const paths:string[]=[];
    for(const row of t.rows.slice(0,-1)){
      for(const file of checkpoints(row)){
        const name=row.checkpoint+"/"+file;
        const p=plainFile(root,exists(join(root,name))?name:packedName(name));
        check(lstatSync(p).nlink===1,"Unexpected shared snapshot");
        paths.push(p);
      }
    }
    for(const p of paths)unlinkSync(p);
    return paths.length;
  });
}

// Cold storage never makes a retention decision. Moving an evaluated
// snapshot to a reversible representation requires a bytewise read-back.
export function archiveIntermediate(root:string,group:Row[],cohort:Cohort=published(group)) {
  return writer(root,()=>{
    verifyEvidence(root,group,cohort);
    let raw=0,compressed=0;
    for(const r of group){
      if(+r.target_s===3600)continue;
      for(const item of checkpoints(r)){
        const name=r.checkpoint+"/"+item,p=join(root,name);
        if(!exists(p)||item==="meta.json")continue;
        const info=packVerified(plainFile(root,name));
        if(info.stored<info.bytes){
          unlinkSync(p);raw+=info.bytes;compressed+=info.stored;
        }else unlinkSync(packedName(p)); // keep the smaller, unmodified original
      }
    }
    for(const row of group)available(root,row);
    return {raw,compressed};
  });
}

// Legacy 300-second probes can never qualify for matched admission. After a
// complete comparison release only the named, dominated pilot weights. Keep
// their reproducible source, logs and scores. Never discover targets on disk.
export function releasePilot(root:string,id:string) {
  return writer(root,()=>{
    const state=ledger(root),prefix="runs/"+id+"/";
    check(RUN.test(id)&&!state.rows.some(r=>r.run===id)&&!state.matched?.some(r=>r.run===id||r.parent===id),
      "Protected revision");
    const read=(name:string)=>readFileSync(plainFile(root,prefix+name),"utf8").trim();
    const log=read("log.jsonl").split("\n").map(s=>JSON.parse(s));
    const first=log[0],last=log.at(-1);
    const result=read("scores").split("\t"),timings=read("times").split(/\s+/).map(Number);
    const settings=JSON.parse(read("settings.json"));
    const parent=state.rows.find(r=>r.run===settings.parent&&r.status==="keep");
    check(parent&&parent.gpu===settings.gpu&&timestamp(parent.run)<timestamp(id)&&
      first.event==="start"&&first.world===1&&first.step===0&&first.budget_seconds===300&&first.cold_updates===11&&
      last.event==="done"&&last.previous<300&&last.elapsed>=300&&last.step>11&&
      log.every(r=>!r.skipped)&&result.length===6&&result.every((f,i)=>f.trim()&&Number.isFinite(+f)&&(i===1||+f>0))&&
      +result[0]!>+parent.val_bpb&&timings.length===2&&timings[0]!>=last.elapsed&&timings[1]!>0,
      "Only complete five-minute probes worse than their historical parent are releasable");
    read("recipe.env");plainFile(root,prefix+"native/model.cu");
    const names=readdirSync(join(root,prefix,"final"));
    check(names.includes("model")&&names.every(n=>["model","sense","lexical","bank"].includes(n)),
      "Unrecognized pilot artifacts");
    const paths=names.map(n=>plainFile(root,prefix+"final/"+n));
    for(const f of paths)check(lstatSync(f).nlink===1,"Unexpected shared weight");
    const released=paths.reduce((n,f)=>n+lstatSync(f).size,0);
    for(const f of paths)unlinkSync(f);
    return released;
  });
}

export function render(root=ROOT) {
  writer(root, () => {
    const stage=mkdtempSync(join(root,".chart-"));
    try {
      stageFile(join(stage,"progress.svg"),chart(project(ledger(root))),join(root,"progress.svg"));
      renameSync(join(stage,"progress.svg"),join(root,"progress.svg"));
    } finally { rmSync(stage,{recursive:true,force:true}); }
  });
}

// Never traverse links or nested mounts. Only the two historical input links
// may occur and both are unlinked as links inside the private staging folder.
function inspect(dir:string) {
  for (const mount of readFileSync("/proc/self/mountinfo","utf8").trim().split("\n")) {
    const path = mount.split(" ")[4].replace(/\\([0-7]{3})/g,(_,octal)=>String.fromCharCode(parseInt(octal,8)));
    check(path!==dir && !path.startsWith(dir+"/"), "Mounted run subtree");
  }
  function visit(path:string) {
    for (const e of readdirSync(path,{withFileTypes:true})) {
      const file=join(path,e.name);
      if (e.isDirectory()) visit(file);
      else if (e.isSymbolicLink()) {
        check(dir===path && (e.name==="data" || e.name==="tokenizer") && readlinkSync(file)==="../../"+e.name,
          "Unexpected run symlink");
      } else check(e.isFile(), "Unexpected file in run");
    }
  }
  visit(dir);
}

// A confirmed request holds the selected directory's exclusive lock. Only
// a controller polling that directory can see cancellation. No PID guessing.
export function deleteRun(root:string, name:string, token:string) {
  check(RUN.test(name) && realpathSync(root)===root, "Invalid run");
  const runs=join(root,"runs"), dir=join(runs,name), missing=token.startsWith("record-");
  check(!exists(runs) || exists(runs)?.isDirectory(), "Unsafe runs directory");
  const fd=missing?null:openSync(dir,flags.O_DIRECTORY | flags.O_NOFOLLOW | flags.O_RDONLY);
  try {
    const active=liveRun(root)===name;
    if (fd!=null) {
      const st=fstatSync(fd,{bigint:true});
      check(token===[st.dev,st.ino,st.birthtimeNs].join("-") && token===identity(dir), "Stale confirmation");
      check(realpathSync(dir)===dir, "Unexpected run path");
      check(os.flock(fd,EX)===0,"Failed to request cancellation");
    }
    writer(root, () => {
      const table=ledger(root);
      check((table.matched??table.rows).some(r => r.run===name) || (active && !missing && exists(join(dir,"log.jsonl"))?.isFile()), "Unknown run");
      if (missing) check(!exists(dir) && token===table.key, "Stale confirmation");
      else {
        check(identity(dir)===token && realpathSync(dir)===dir, "Run changed");
        inspect(dir);
      }
      const without=(rows:Row[])=>rows.filter(r=>r.run!==name).map(r=>r.parent===name?{...r,parent:""}:r);
      if(table.matched!==undefined)table.matched=without(table.matched);
      else table.rows=without(table.rows);
      replace(root,table,missing ? undefined : {dir,token});
    });
  } finally { if (fd!=null) closeSync(fd); }
}

// Admission is always explicit and requires all original evidence. Running
// the trainer never edits the published table. The original clocks and
// sources stay protected across scoring retries.
async function review(root:string,mode:string,args:string[]){
  const {measurements,verifyInputs}=await import("./trial.ts");
  check(realpathSync(root)===ROOT,"Review must run in the checkout root");
  verifyInputs(root,ROOT);
  const [target,...members]=args;
  check(target==="check"||target==="write","Expected check or write");
  if(target==="write")check(process.stdin.isTTY&&process.stdout.isTTY,"A terminal is required");
  const base=ledger(root), draft=[...(base.matched??[])], groups:Row[][]=[];
  check(mode==="backfill"?members.length===decide(draft,ACTIVE).history.length+1:members.length===1,
    "Expected a complete V4 backfill or one new trial");
  for(const item of members){
    const [id,label,parent="",...rest]=item.split(",");
    check(!rest.length&&RUN.test(id!)&&/^V[1-9][0-9]*$|^nanochat$/.test(label!),"Expected RUN_ID,REVISION[,PARENT]");
    const rows=measurements(root,id!,label!,parent), proposal=planEntry(root,draft,rows,FRESH);
    groups.push(rows);
    if(proposal.retain)draft.push(...proposal.rows);
    console.log(id,label,proposal.reason,"records (seconds)",proposal.won.join(",")||"none","BPB",rows.map(r=>r.val_bpb).join(" "));
  }
  if(target==="check")return;
  if(mode==="backfill")backfill(root,groups,FRESH);else admit(root,groups[0]!,FRESH);
}

if (import.meta.main) {
  const args=process.argv.slice(2);
  if (!args.length) console.log(JSON.stringify(snapshot()));
  else if (args.length===1 && args[0]==="render") render();
  else if (args.length===3 && args[0]==="delete") deleteRun(ROOT,args[1],args[2]);
  else if(args[0]==="backfill"||args[0]==="admit")await review(ROOT,args[0],args.slice(1));
  else if(args.length===2&&args[0]==="prune"&&process.stdin.isTTY)console.log(pruneUnneeded(ROOT,args[1]));
  else throw new Error("Expected render, delete RUN CONFIRMATION, backfill/admit check|write RUN_ID,REVISION[,PARENT]…, or prune RUN_ID");
}
