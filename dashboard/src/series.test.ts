import { afterEach, beforeEach, expect, test } from "bun:test";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Board, Run, blockUse } from "./runs.ts";
import { ROOT, PANELS, chart, deleteRun, identity, ledger, snapshot, updateRows, type Row } from "./series.ts";
import type { Telemetry } from "./telemetry.ts";
import { displayState } from "./web/format.ts";
import type { State } from "./types.ts";

test("stored capacity stays fixed when a tied block starts executing twice", () => {
  const v={CH_WIDTH:384,CH_LAYERS:6,CH_SPLIT:1,CH_LEX_BITS:22,CH_COPY:1,CH_EXPERTS:8,
    CH_MOE_WIDTH:384,CH_MOE_K:1,CH_LOOPS:2,CH_FROM:1,CH_TO:3,CH_SENSE:8};
  const total=697292216;
  expect(blockUse(v,total,1)).toEqual({base:5379120,extra:0,passes:1,group:1,share:1,output:25165824,lookups:654311424,copy:49544});
  expect(blockUse(v,total,2)?.extra).toBe(1775632);
  expect(blockUse({...v,CH_MOE_K:2},total,2)).toMatchObject({base:7148592,extra:2365456});
  // A second cross-attention reader reuses K/V from the shared state.
  expect(blockUse({...v,CH_FROM:3,CH_TO:5},total,2)?.extra).toBe(1185808);
  expect(blockUse({...v,CH_PLE:1},total+6*2*384*128,2)).toMatchObject({base:5968944,extra:1972240});
  expect(blockUse(v,total+1,2)).toBeUndefined();
  expect(blockUse(undefined,total,1)).toBeUndefined();
});

test("run colors stay distinct through insertion, reordering, deletion and refresh", () => {
  // Simulate the tab's presentation storage. No run measurements are persisted here.
  const saved=Object.getOwnPropertyDescriptor(globalThis,"sessionStorage");
  let cache="[]";
  const tab={getItem:()=>cache,setItem:(_:string,s:string)=>{cache=s;}};
  Object.defineProperty(globalThis,"sessionStorage",{configurable:true,value:tab});
  try {
    const names=Array.from({length:14},(_,i)=>"20261226T0000"+String(i).padStart(2,"0")+"Z-"+String(i).padStart(6,"0"));
    const read=(list:string[])=>displayState({runs:list.map(name=>({name}))} as State).runs;
    const seen=read(names);
    expect(new Set(seen.map(r=>r.color)).size).toBe(names.length);
    const back=read([...names].reverse()).reverse();
    expect(back).toEqual(seen);
    const kept=read(names.slice(4));
    expect(kept).toEqual(seen.slice(4));
    expect(cache).not.toContain(names[0]!);
    expect(read([...names.slice(4),names[0]!]).slice(0,-1)).toEqual(kept);
    cache="broken";
    expect(read(names.slice(0,3))).toHaveLength(3);
  } finally {
    if(saved)Object.defineProperty(globalThis,"sessionStorage",saved);else Reflect.deleteProperty(globalThis,"sessionStorage");
  }
});

test("speed alerts compare equivalent phases and still flag an actual drop",()=>{
  const run=new Run(root,"fixture");
  for(let step=0;step<=40;step++){
    if(step===24)run.records.push({event:"phase",phase:"tok",step,time:step});
    run.records.push({step,loss:3,time:step,tok_s:step<24?800:100});
  }
  expect(run.notices().filter(n=>n.level==="warn")).toHaveLength(0);
  run.records.push({step:41,loss:3,time:41,tok_s:40},{step:42,loss:3,time:42,tok_s:41});
  expect(run.notices().filter(n=>n.level==="warn")).toHaveLength(1);
});

let root: string;
beforeEach(() => { root=mkdtempSync(join(tmpdir(),"chrysalis-board-")); });
afterEach(() => rmSync(root,{recursive:true,force:true}));
function read(name:string) { return readFileSync(join(root,name),"utf8"); }
function board(dir=root) {
  return new Board(join(dir,"runs"),.47,{gpu:"fixture", samples:[]} as unknown as Telemetry).state();
}
function row(i:number, loss:number, status="keep", parent=""):Row {
  const run = "20260101T000000Z-"+i.toString(16).padStart(6,"0");
  return { run,status,parent,gpu:"mock",geometry:"shape "+i,checkpoint:status==="keep"?"runs/"+run+"/final":"",
    val_bpb:String(loss), diag_state:"complete", core:"0.01", mmlu_bpb:"1",gsm8k_bpb:"0.5",
    math_bpb:"0.7",humaneval_bpb:"0.8", steps:"2",tokens:"100",seconds:"300.33",diag_s:"42" };
}
const ref={...row(0,.01),run:"nanochat-d6",status:"reference",checkpoint:""};
const panel=(svg:string,i:number) => svg.split('<g id="metric-'+i+'"')[1].split("</g>")[0];
const attr=(element:string,k:string)=>element.split(k+'="')[1].split('"')[0];
export function verify(dir:string) {
  const view=snapshot(dir), app=board(dir), svg=chart(view);
  // Keep benchmark values out of test output.
  expect(svg===readFileSync(join(dir,"progress.svg"),"utf8")).toBeTrue();
  expect(view.champion===app.champion && JSON.stringify(view.history)===JSON.stringify(app.history)).toBeTrue();
  expect(JSON.stringify(view.reference)===JSON.stringify(app.reference)).toBeTrue();
  if(view.standings){
    const cohort=view.standings;
    for(const [i,key] of PANELS.entries()){
      const dots=panel(svg,i).match(/<circle [^>]+>/g)??[];
      expect(dots.length===cohort.history.length*4).toBeTrue();
      for(const r of cohort.history){
        const card=app.runs.find(x=>x.name===r.id);
        expect(card?.evals.length===4).toBeTrue();
        for(const point of r.rows){
          const hit=dots.filter(tag=>attr(tag,"data-run")===r.id&&attr(tag,"data-horizon")===point.target_s);
          const actual=card?.evals.find(x=>x.step===+point.steps);
          expect(hit.length===1&&Number(attr(hit[0]!,"data-value"))===actual?.bench[key]).toBeTrue();
        }
      }
    }
    const scaling=svg.split('<g id="scaling">')[1]!.split('</g>')[0]!;
    const nodes=scaling.match(/<circle [^>]+>/g)??[];
    const expected=[cohort.overall,cohort.previous,cohort.reference].filter(Boolean);
    expect(nodes.length===4*expected.length).toBeTrue();
    for(const r of expected)for(const p of r!.rows){
      const dot=nodes.find(x=>attr(x,"data-run")===r!.id&&attr(x,"data-horizon")===p.target_s);
      expect(dot!=null&&Number(attr(dot,"data-value"))===Number(p.val_bpb)).toBeTrue();
    }
    return;
  }
  expect(view.rows.every(r=>{
    const card=app.runs.find(t=>t.name===r.run);
    return card?.step===r.steps && card.tokens===r.tokens && (r.state==="done" ?
      card.evals.length===1 && JSON.stringify(r.bench)===JSON.stringify(card.evals[0].bench) : !card.evals.length);
  })).toBeTrue();
  for (const [i,key] of PANELS.entries()) {
    const section=panel(svg,i);
    const dots=section.match(/<circle [^>]+>/g)??[];
    const expected=view.rows.filter(r=>key in r.bench);
    expect(dots.length===expected.length && dots.every((d,j)=>
      Number(attr(d,"data-value"))===expected[j].bench[key] &&
      Number(attr(d,"data-experiment"))===expected[j].experiment)).toBeTrue();
    const line=section.match(/<line [^>]*data-reference=[^>]+>/g)??[];
    const reference=view.reference?.bench[key];
    expect(reference==null ? !line.length : line.length===1 && attr(line[0],"stroke-dasharray")==="0 6" &&
        Number(attr(line[0],"data-value"))===reference && attr(line[0],"y1")===attr(line[0],"y2")).toBeTrue();
  }
}

test("published SVG, ledger and all six dashboard panels agree byte for byte", () => {
  verify(process.env.CHRYSALIS_TEST_ROOT ?? ROOT);
});

test("ties, failures and partial evaluations do not invent improvements", () => {
  const a=row(1,1), b=row(2,1,"discard",a.run), c=row(3,1-1e-11,"keep",a.run);
  const failure={run:row(4,0).run,parent:c.run,status:"failed"};
  const pending={run:row(5,0).run,status:"discard",parent:c.run,val_bpb:"2",diag_state:"pending"};
  updateRows(root,()=>[a,b,c,failure,pending],ref);
  verify(root);
  const s=snapshot(root),svg=read("progress.svg");
  expect(s.champion).toBe(c.run);
  expect(s.history.length).toBe(4);
  expect(board().runs.length).toBe(5);
  expect(panel(svg,0).split('id="record" d="M')[1].split('"')[0].split("L")).toHaveLength(2);
  expect(panel(svg,1).match(/<circle /g)).toHaveLength(3);
  expect(svg.includes("Baseline #1") && svg.includes("Champion #3")).toBeTrue();
  const invalid: Row[]=[{core:""}, {parent:a.run}, {steps:"2.5"}, {val_bpb:"NaN"}];
  for (const change of invalid)
    expect(()=>updateRows(root,rows=>rows,{...ref,...change})).toThrow();
  expect(()=>updateRows(root,rows=>[...rows,a])).toThrow();
  expect(()=>updateRows(root,()=>[a,{...b,status:"keep",checkpoint:"runs/"+b.run+"/final"}])).toThrow();
  expect(read("progress.svg")).toBe(svg);
  const unmatched: Row[]=[{gpu:"other"},{seconds:"600"}];
  for (const change of unmatched) {
    updateRows(root,rows=>rows,{...ref,...change});
    expect(read("progress.svg")).not.toContain("data-reference=");
  }
});

test("long, single, flat and empty histories have valid axes",()=>{
  for(const count of [0,1,2,11,12,302]) {
    const rows=Array.from({length:count},(_,i)=>row(i+1,1-i*1e-11));
    updateRows(root,()=>rows);
    verify(root);
    const svg=read("progress.svg");
    expect(/NaN|Infinity/.test(svg)).toBeFalse();
    expect((svg.match(/<circle /g)??[]).length).toBe(6*count);
    if (count===1) expect(svg).not.toContain("<path ");
    if (!count) expect(svg).toContain("No completed experiments");
  }
});

test("explicit deletion drops a record, clears parent links and rejects stale confirmations",()=>{
  const a=row(1,1),b=row(2,.9,"keep",a.run);
  updateRows(root,()=>[a,b],ref);
  const stale=snapshot(root).rows[0].recordKey;
  updateRows(root,rows=>rows);
  expect(()=>deleteRun(root,a.run,stale)).toThrow();
  deleteRun(root,a.run,snapshot(root).rows[0].recordKey);
  expect(ledger(root).rows[0].parent).toBe("");
  expect(read("results.tsv")).not.toContain(a.run);
  expect(read("progress.svg")).not.toContain(a.run);
  expect(snapshot(root).champion).toBe(b.run);
  const token=snapshot(root).rows[0].recordKey;
  expect(()=>deleteRun(root,"nanochat-d6",token)).toThrow();
  deleteRun(root,b.run,token);
  expect(ledger(root).reference?.run).toBe("nanochat-d6");
  expect(board().runs).toHaveLength(0);
  verify(root);
});

test("deletion rejects path changes and unrelated symlinks, retains inputs and fallback weights",()=>{
  const a=row(1,1),b=row(2,.9,"keep",a.run),dir=join(root,"runs",b.run);
  mkdirSync(join(root,"data"));writeFileSync(join(root,"data/input"),"shared");
  for(const r of [a,b]) {
    mkdirSync(join(root,r.checkpoint),{recursive:true});
    writeFileSync(join(root,r.checkpoint,"weights"),r.run);
  }
  updateRows(root,()=>[a,b],ref);
  const token=identity(dir)!;
  symlinkSync("../../data",join(dir,"escape"));
  expect(()=>deleteRun(root,b.run,token)).toThrow();
  unlinkSync(join(dir,"escape"));
  symlinkSync("../../data",join(dir,"data"));
  expect(()=>deleteRun(root,b.run,"0-0-0")).toThrow();
  expect(()=>deleteRun(root,"../data",token)).toThrow();
  deleteRun(root,b.run,token);
  expect(existsSync(dir)).toBeFalse();
  expect(read("data/input")).toBe("shared");
  expect(read(join(a.checkpoint,"weights"))).toBe(a.run);
  expect(snapshot(root).champion).toBe(a.run);
  verify(root);
});

test("a locked live run appears once, cancellation targets only that directory",async()=>{
  const name=row(9,1).run,dir=join(root,"runs",name);
  mkdirSync(dir,{recursive:true});
  mkdirSync(join(root,"logs"));
  writeFileSync(join(dir,"log.jsonl"),JSON.stringify({event:"start",step:0,budget_seconds:300})+"\n"+
    JSON.stringify({step:10,loss:2,tok_s:100,tokens_seen:1100,elapsed:1})+"\n");
  writeFileSync(join(root,"logs/trial.lock"),name);
  expect(board().runs).toHaveLength(0);
  const child=Bun.spawn([process.execPath,"-e",`
    import {dlopen,FFIType} from "bun:ffi";
    import {openSync,writeFileSync} from "node:fs";
    const lock=dlopen("libc.so.6",{flock:{args:[FFIType.i32,FFIType.i32],returns:FFIType.i32}}).symbols.flock;
    const fd=openSync("logs/trial.lock","r+"),dir=openSync("runs/"+process.env.RUN,"r");
    if(lock(fd,2)) process.exit(2);
    writeFileSync("ready","");
    for(let i=0;i<300;i++) {
      if(lock(dir,1|4)!==0) process.exit(0);
      lock(dir,8); Bun.sleepSync(10);
    }
    process.exit(3);
  `],{cwd:root,env:{...process.env,RUN:name}});
  try {
    for (let i=0;i<100 && !existsSync(join(root,"ready"));i++) await Bun.sleep(10);
    const [live]=board().runs;
    expect(live.name).toBe(name);
    expect(live.step).toBe(11);
    mkdirSync(join(root,"dashboard/src"),{recursive:true});
    for(const f of ["series.ts","storage.ts"])copyFileSync(join(import.meta.dir,f),join(root,"dashboard/src",f));
    const drop=Bun.spawn([process.execPath,join(root,"dashboard/src/series.ts"),"delete",name,live.deletionKey],{cwd:root});
    expect(await drop.exited).toBe(0);
    expect(await child.exited).toBe(0);
    expect(existsSync(dir)).toBeFalse();
    expect(board().runs).toHaveLength(0);
  } finally { if(child.exitCode===null) child.kill(); }
});


test("loop start uses the logged step and token count for this run only", () => {
  const a=row(1,1), b=row(2,.9,"keep",a.run);
  for(const item of [a,b]){
    item.steps="1000"; item.tokens=String(262144*(1000+7*100));
    const folder=join(root,"runs",item.run!);
    mkdirSync(folder,{recursive:true});
    const events=[
      {event:"start",step:0,time:10,budget_seconds:300,params:1000,schedule:{batch_tokens:262144,tst_bag:8}},
      {event:"phase",phase:"bag",step:0,time:10},
      {event:"phase",phase:"tok",step:100,time:70},
      ...(item===a?[]:[{event:"loop",step:358,elapsed:126.1,time:136.1,passes:2,first:2,last:3}]),
      {event:"phase",phase:"decay_meta",step:500,time:175},
      {event:"phase",phase:"decay",step:900,time:265},
      {event:"done",step:1000,time:310,bag_updates:100}
    ];
    writeFileSync(join(folder,"log.jsonl"),events.map(e=>JSON.stringify(e)).join("\n")+"\n");
  }
  updateRows(root,()=>[a,b],ref);
  const runs=board().runs;
  const events=runs.find(r=>r.name===b.run)!.transitions!;
  expect(events.map(t=>t.step)).toEqual([0,100,358,500,900]);
  expect(events[2]?.tokens).toBe(262144*(800+258));
  expect(events[2]?.t).toBe(136.1);
  expect(events[2]?.label).toContain("Loop ×2");
  expect(runs.find(r=>r.name===a.run)!.transitions!.length).toBe(4);
});
