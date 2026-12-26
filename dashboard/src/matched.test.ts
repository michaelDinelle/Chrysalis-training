import {afterEach,beforeEach,expect,test} from "bun:test";
import {cpSync,utimesSync,existsSync,readFileSync,mkdirSync,mkdtempSync,rmSync,writeFileSync} from "node:fs";
import {join} from "node:path";
import {tmpdir} from "node:os";
import {ACTIVE,FRESH,HORIZONS,archiveIntermediate,releasePilot,releaseStudy,matchedChart,admit,available,backfill,chart,decide,decisionFor,deleteRun,identity,ledger,
  pruneUnneeded,selected,snapshot,updateRows,verifyEvidence,type Row} from "./series.ts";
import {packVerified,packedName,restore,checkpointInfo} from "./storage.ts";
import {champion} from '../../playground/src/server.ts';
import {Board} from "./runs.ts";
import type {Telemetry} from "./telemetry.ts";

let root:string;
beforeEach(()=>{root=mkdtempSync(join(tmpdir(),"chrysalis-matched-"));});
afterEach(()=>rmSync(root,{recursive:true,force:true}));
const file=(name:string,value:string)=>writeFileSync(join(root,name),value);
const tag=(i:number)=>"20261226T000000Z-"+i.toString(16).padStart(6,"0");
const engine=(v:number)=>["nanochat-d6","historical-v1","historical-v2","v3","adaptive"][v]??"v3";
function values(i:number,losses:number[],parent=0):Row[]{
  const run=tag(i), dir="runs/"+run, source=dir+"/source", kind=engine(i);
  const recipe="model-"+i;
  mkdirSync(join(root,source),{recursive:true});
  file(source+"/recipe.env","RECIPE="+recipe+"\nENGINE="+kind+"\n");
  const log:object[]=[{event:"start",seed:0,world:1,cold_updates:11,budget_seconds:3600,...ACTIVE,
    schedule:{batch_tokens:262144},time:10,step:0}];
  const rows=HORIZONS.map((target,j)=>{
    const checkpoint=dir+"/at-"+target;
    mkdirSync(join(root,checkpoint),{recursive:true});
    for(const f of kind==="nanochat-d6"?["model.pt"]:kind.startsWith("historical-")?
        ["model.safetensors","meta.json"]:["model","lexical","sense"])file(checkpoint+"/"+f,"weights");
    const val=String(losses[j]), b=[val,String(i/1000),"1.1","2.2","3.3","4.4"];
    file(checkpoint+"/scores",b.join("\t")+"\n");
    const seconds=target+.125, previous=target-.125, step=target*2+11,tokens=step*262144;
    log.push({event:"crossing",target,previous,elapsed:seconds,step,tokens_seen:tokens,save_s:1});
    return {...ACTIVE,run,parent:parent?tag(parent):"",status:i?"revision":"hour-reference",recipe,
      revision:i?"V"+i:"nanochat",target_s:String(target),previous_s:String(previous),save_s:"1",record_at_entry:"",
      engine:kind,source,checkpoint,geometry:"control",steps:String(step),tokens:String(tokens),seconds:String(seconds),
      wall_s:String(seconds+3),diag_s:"21",diag_state:"complete",val_bpb:val,core:b[1]!,mmlu_bpb:"1.1",
      gsm8k_bpb:"2.2",math_bpb:"3.3",humaneval_bpb:"4.4"};
  });
  log.push({event:"done",step:7211,time:3610});
  file(dir+"/log.jsonl",log.map(x=>JSON.stringify(x)).join("\n")+"\n");
  return rows;
}
function cohort(){
  return [values(0,[.01,.01,.01,.01]),values(1,[1.2,1.1,1,.97]),
      values(2,[1,.95,.84,.81],1),values(3,[.98,.85,.68,.65],2),values(4,[.97,.98,.77,.72],1)];
}
const book=()=>ledger(root);
const history=()=>decide(book().matched!);
const remove=(id:string)=>deleteRun(root,id,identity(join(root,"runs",id))!);
function verify(){
  const s=snapshot(root), b=new Board(join(root,"runs"),.47,{gpu:"fixture",samples:[]} as unknown as Telemetry).state();
  expect(s.champion).toBe(selected(book())?.run??null);
  expect(s.champion).toBe(b.champion);
  expect(champion(root)?.id??null).toBe(s.champion?s.champion+"/final":null);
  expect(s.rows.length).toBe(b.runs.length);
  expect(new Set(b.runs.map(r=>r.name)).size).toBe(s.rows.length);
  expect(chart(s)===readFileSync(join(root,"progress.svg"),"utf8")).toBeTrue();
  for(const r of b.runs)expect(r.evals.length).toBe(4);
}
test("early records survive losses at 60 minutes, supersession, and real cleanup",()=>{
  const programs=cohort(), plans=backfill(root,programs);
  expect(plans[4]!.won).toEqual([300]);
  expect(history().records.get(300)?.id).toBe(tag(4));
  expect(history().overall?.id).toBe(tag(3));
  expect(history().previous?.id).toBe(tag(2));
  expect(history().history.length).toBe(4);
  expect(history().reference?.id).toBe(tag(0));
  expect(admit(root,values(5,[.99,.91,.72,.60],2)).won).toEqual([3600]);
  expect(history().overall?.id).toBe(tag(5));
  expect(history().records.get(300)?.id).toBe(tag(4));
  expect(admit(root,values(6,[.95,.82,.61,.6],1)).won).toEqual([300,900,1800]);
  expect(history().overall?.id).toBe(tag(5));
  expect(admit(root,values(7,[.93,.71,.6,.55],4)).won).toEqual([...HORIZONS]);
  expect(history().history).toHaveLength(7);
  expect(pruneUnneeded(root,tag(4))).toBe(6);
  for(const h of HORIZONS)expect(existsSync(join(root,"runs",tag(4),"at-"+h,"model"))).toBe(h===300||h===3600);
  for(const t of history().history) {
    pruneUnneeded(root,t.id);
    for(const r of t.rows)if(t.entry.includes(+r.target_s)||+r.target_s===3600)expect(available(root,r)).toContain(t.id);
  }
  expect(history().history.find(t=>t.id===tag(4))!.entry).toEqual([300]);
  expect(history().history.find(t=>t.id===tag(4))!.parent).toEqual(tag(1));
  verify();
});
test("no truncation, exact ties, duplicate confirmation, incomplete or incompatible trials",()=>{
  backfill(root,cohort());
  const tie=values(5,[.97,.85,.68,.65],2);
  expect(admit(root,tie).retain).toBeFalse();
  expect(()=>pruneUnneeded(root,tag(5))).toThrow();
  const tiny=values(6,[1,1,1,.6499999999999],1);
  expect(admit(root,tiny).won).toEqual([3600]);
  const repeat=values(7,[.1,.1,.1,.1]).map(r=>({...r,recipe:"model-6"}));
  expect(decisionFor(book().matched!,repeat).reason).toBe("repeat");
  const g=values(8,[.01,.03,.02,.01]);
  for(const patch of [{core:""},{diag_state:"pending"},{seconds:"270"},{status:"failed"},
    {gpu:"another GPU"},{protocol:"other"},{val_bpb:"NaN"},{previous_s:"300"}] as Row[]){
    expect(()=>admit(root,g.map((x,i)=>i?x:{...x,...patch}))).toThrow();
  }
  expect(()=>admit(root,g.slice(1))).toThrow();
  expect(()=>admit(root,g.map(r=>({...r,protocol:"bad"})))).toThrow();
  expect(decide(book().matched!,{...ACTIVE,gpu:"different"}).overall).toBeNull();
  expect(()=>updateRows(root,()=>[])).toThrow();
  expect(history().overall?.id).toBe(tag(6));
  verify();
});
test("backfill is atomic, missing weights never cause model substitution, deletion does",()=>{
  const gs=cohort(), before=gs[1]![0]!;
  updateRows(root,()=>[{...before,checkpoint:"runs/"+tag(1)+"/final",source:"runs/"+tag(1)+"/native",status:"keep"}]);
  const content=readFileSync(join(root,"results.tsv"),"utf8");
  expect(()=>backfill(root,gs.slice(0,4))).toThrow();
  expect(readFileSync(join(root,"results.tsv"),"utf8")).toBe(content);
  updateRows(root,()=>[]);
  backfill(root,gs);
  const t=selected(book())!;
  rmSync(join(root,t.checkpoint,"model"));
  expect(()=>available(root,t)).toThrow();
  expect(()=>champion(root)).toThrow();
  expect(history().overall?.id).toBe(tag(3));
  expect(()=>pruneUnneeded(root,t.run)).toThrow();
  remove(t.run);
  expect(history().overall?.id).toBe(tag(4));
  expect(champion(root)?.id).toBe(tag(4)+"/final");
  expect(history().history).toHaveLength(3);
  remove(tag(1));
  expect(history().history.find(h=>h.id===tag(4))?.parent).toBe("");
  expect(available(root,selected(book())!)).toContain(tag(4));
  remove(tag(4));remove(tag(2));
  expect(selected(book())).toBeNull();
  expect(history().records.size).toBe(0);
  verify();
});
test("clock and scorer evidence are bound to the retained checkpoint",()=>{
  const g=values(1,[1.2,1.1,1,.98]),r=g[0]!;
  expect(()=>verifyEvidence(root,g.map(i=>({...i,core:"1"})))).toThrow();
  expect(()=>verifyEvidence(root,g.map(i=>({...i,save_s:"2"})))).toThrow();
  file(r.checkpoint+"/scores","bad");
  expect(()=>verifyEvidence(root,g)).toThrow();
});

test("the static figure keeps all horizons, drops missing cells and scales past V100",()=>{
  for(const count of [5,20,100,150]){
    const all=Array.from({length:count},(_,j)=>values(j+1,HORIZONS.map((_,h)=>.95-.03*h-.00001*j+.004*Math.sin(j))));
    const state=decide([values(0,[1.01,.95,.91,.82]),...all].flat());
    // Renderer handles missing observations without accepting partial records for ranking.
    state.history[2]!.rows=state.history[2]!.rows.filter(p=>p.target_s!=="900");
    const img=matchedChart(state);
    expect(/NaN|undefined|Infinity/.test(img)).toBeFalse();
    for(let i=0;i<6;i++){
      const plot=img.split('<g id="metric-'+i+'">')[1]!.split("</g>")[0]!;
      expect((plot.match(/<circle /g)??[]).length).toBe(4*count-1);
      expect((plot.match(/data-series=/g)??[]).length).toBe(4);
      expect((plot.match(/data-tick="x"/g)??[]).length).toBeLessThan(12);
      const missing=plot.split('data-series="15m" d="')[1]!.split('"')[0]!;
      expect((missing.match(/M/g)??[]).length).toBe(2);
    }
    const compare=img.split('<g id="scaling">')[1]!.split("</g>")[0]!;
    expect((compare.match(/data-series=/g)??[]).length).toBeLessThanOrEqual(3);
    expect(compare).toContain('stroke-dasharray');
    expect(img).toContain('data-value="0.95"');
    expect(img).not.toContain("fixture-site");
  }
});

test("byte-exact cold storage restores large sparse, dense, and short payloads without clobbering",()=>{
  for(const [name,n] of [["lexical",4*1024*1024+33],["model",4*1024*1024],["sense",111]] as const){
    const original=Buffer.alloc(n);
    for(let j=0;j<n;j++)original[j]=(j*29+(j>>>12))&255;
    const p=join(root,name);
    writeFileSync(p,original);
    const beforeInfo=checkpointInfo(p);
    const summary=packVerified(p);
    expect(summary.bytes).toBe(n);expect(summary.stored).toBeGreaterThan(0);
    expect(()=>restore(p)).toThrow();
    rmSync(p);expect(checkpointInfo(p)).toEqual(beforeInfo);restore(p);expect(readFileSync(p).equals(original)).toBeTrue();
    const broken=readFileSync(packedName(p));writeFileSync(packedName(p),broken.subarray(0,-1));
    expect(()=>packVerified(p)).toThrow();
    expect(readFileSync(p).equals(original)).toBeTrue();
  }
});

test("cold checkpoint verification preserves an early winner's scores and fallback",()=>{
 const g=cohort();
 const r=g[3]![0]!;
 const old=Buffer.alloc(123456,15);
 writeFileSync(join(root,r.checkpoint,"model"),old);
 file(r.checkpoint+"/scores",[r.val_bpb,r.core,r.mmlu_bpb,r.gsm8k_bpb,r.math_bpb,r.humaneval_bpb].join("\t"));
 const stats=archiveIntermediate(root,g[3]!);
 expect(stats.raw).toBeGreaterThan(stats.compressed);
 backfill(root,g);
 pruneUnneeded(root,r.run);
 const saved=join(available(root,r),"model");
 expect(existsSync(packedName(saved))).toBeTrue();
 restore(saved);
 expect(readFileSync(saved).equals(old)).toBeTrue();
 expect(()=>releasePilot(root,r.run)).toThrow();
 verify();
});
test("pilot cleanup cannot discard a record, even when it is later beaten",()=>{
 const older=values(1,[1.2,1.1,1,.97])[0]!;
 updateRows(root,()=>[{...older,source:"runs/"+tag(1)+"/native",checkpoint:"runs/"+tag(1)+"/final",status:"keep",val_bpb:".95"}]);
 const prefix="runs/"+"20261226T000001Z-000002"+"/";
 mkdirSync(join(root,prefix,"final"),{recursive:true});mkdirSync(join(root,prefix,"native"));
 file(prefix+"native/model.cu","fixture");file(prefix+"recipe.env","CH_SECONDS=300");
 file(prefix+"settings.json",JSON.stringify({parent:older.run,gpu:older.gpu}));
 file(prefix+"log.jsonl",'{"event":"start","world":1,"step":0,"cold_updates":11,"budget_seconds":300}\n{"event":"done","step":99,"previous":299,"elapsed":300.1}\n');
 file(prefix+"times","303\t25");
 file(prefix+"final/model","abc");
 for(const val of [".93",".95",""]){
   file(prefix+"scores",[val,".02","1","1","2","3"].join("\t"));
   expect(()=>releasePilot(root,"20261226T000001Z-000002")).toThrow();
   expect(existsSync(join(root,prefix+"final/model"))).toBeTrue();
 }
 file(prefix+"scores",[".98",".02","1","1","2","3"].join("\t"));
 expect(releasePilot(root,"20261226T000001Z-000002")).toBe(3);
 expect(existsSync(join(root,prefix+"final/model"))).toBeFalse();
 expect(existsSync(join(root,prefix+"scores"))).toBeTrue();
});

test("evaluation chronology sets records even with permuted input and a renamed repeat",()=>{
  const gs=cohort();
  backfill(root,[gs[1]!,gs[0]!,gs[2]!,gs[3]!,gs[4]!]);
  expect(history().history.map(r=>r.label)).toEqual(["V1","V2","V3","V4"]);
  const repeated=values(5,[.4,.3,.2,.1],1);
  for(const id of [3,5]){
    const p="runs/"+tag(id)+"/source/";
    mkdirSync(join(root,p,"native"));
    file(p+"native/model.cu","same model");file(p+"main.blood","same controller");file(p+"package.blood","same package");
  }
  expect(admit(root,repeated).reason).toBe("repeat");
  expect(history().history).toHaveLength(4);
  expect(available(root,history().overall!.final)).toContain(tag(3));
});
test("a new cohort on other hardware cannot displace the current leader",()=>{
  const gs=cohort();
  backfill(root,gs);
  const other={...ACTIVE,gpu:"other"}, stronger=values(6,[.03,.02,.01,.005]).map(r=>({...r,...other}));
  const joined=[...book().matched!,...stronger];
  expect(decide(joined).overall?.id).toBe(tag(3));
  expect(decide(joined,other).overall?.id).toBe(tag(6));
  expect(decide(joined,{...ACTIVE,protocol:"unseen"}).overall).toBeNull();
});

test("study cleanup uses earlier winners only and keeps every measurement and the final model",()=>{
  const init=cohort();
  backfill(root,init);
  const later=values(5,[1.01,.97,.89,.84],2);
  const update=(g:Row[],seconds:number)=>utimesSync(join(root,g[3]!.checkpoint,"scores"),seconds,seconds);
  const now=Math.floor(Date.now()/1000)+100;
  update(later,now+2);
  expect(()=>releaseStudy(root,init[4]!)).toThrow();
  const possible=values(6,[.96,.99,.96,.83],2);
  update(possible,now+3);
  const winner=values(7,[.92,.88,.90,.60],2);
  update(winner,now+4);
  expect(admit(root,winner).retain).toBeTrue();
  expect(()=>releaseStudy(root,possible)).toThrow();
  expect(()=>releaseStudy(root,later.slice(0,3))).toThrow();
  expect(releaseStudy(root,later)).toBe(9);
  for(const r of later){
    expect(existsSync(join(root,r.checkpoint,"model"))).toBe(+r.target_s===3600);
    expect(existsSync(join(root,r.checkpoint,"scores"))).toBeTrue();
  }
  verify();
});

test("fresh inputs change neither the published champion nor the graph until complete rebaselining",()=>{
  const previous=cohort();
  backfill(root,previous);
  const original=history().overall!.id;
  const svg=readFileSync(join(root,"progress.svg"),"utf8");
  const streams=previous.map((group,i)=>{
    const next=values(20+i,[1.9,1.6,1.4,1.3+i*.01]);
    const dst=join(root,"runs",tag(20+i)),prior=join(root,"runs",tag(i));
    // Preserve the published architecture and labels, replace the cohort
    // and run ID. Scores are deliberately worse than the old experiment.
    for(const name of ["source","at-300","at-900","at-1800","at-3600"]){
      rmSync(join(dst,name),{recursive:true});
      cpSync(join(prior,name),join(dst,name),{recursive:true});
    }
    const log=readFileSync(join(dst,"log.jsonl"),"utf8").replace(ACTIVE.protocol,FRESH.protocol);
    writeFileSync(join(dst,"log.jsonl"),log);
    return next.map((row,j)=>{
      const old=group[j]!;
      const x={...row,engine:old.engine!,recipe:old.recipe!,revision:old.revision!,status:old.status!,...FRESH};
      const path=join(root,row.checkpoint,"scores");
      writeFileSync(path,[row.val_bpb,row.core,row.mmlu_bpb,row.gsm8k_bpb,row.math_bpb,row.humaneval_bpb].join("\t")+"\n");
      return x;
    });
  });
  expect(()=>backfill(root,streams.slice(0,-1),FRESH)).toThrow();
  expect(()=>admit(root,streams[1]!)).toThrow();
  expect(selected(book())!.run).toBe(original);
  expect(readFileSync(join(root,"progress.svg"),"utf8")).toBe(svg);
  backfill(root,streams,FRESH);
  expect(history().overall?.id).toBe(tag(21));
  expect(history().history.map(t=>t.id)).toContain(tag(23));
  expect(history().reference?.id).toBe(tag(20));
  expect(decide(book().matched!,ACTIVE).overall!.id).toBe(original);
  expect(selected(book())?.run).toBe(tag(21));
  verify();
});
