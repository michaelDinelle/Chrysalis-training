// One supervised runner for every matched architecture. This module never starts work on import.
import { dlopen, FFIType } from "bun:ffi";
import { closeSync, constants as F, copyFileSync, cpSync, existsSync, fstatSync, ftruncateSync,
  lstatSync, mkdirSync, openSync, readFileSync, readSync, readdirSync, realpathSync,
  statfsSync, writeFileSync, writeSync } from "node:fs";
import { join } from "node:path";
import { randomBytes } from "node:crypto";
import {existsSync as present,symlinkSync,renameSync,writeSync as rawWrite} from "node:fs";
import {ROOT as CODE, RUN, HORIZONS, FRESH, type Row} from "./series.ts";
import {stageArchived,originalCommand,archiveNames} from "./archives.ts";
import {checkpointInfo} from "./storage.ts";
const ROOT=realpathSync(process.cwd());
const PROTOCOL=FRESH.protocol, STREAM="data/v4";

const {symbols:os}=dlopen("libc.so.6",{
  flock:{args:[FFIType.i32,FFIType.i32],returns:FFIType.i32},
  lockf:{args:[FFIType.i32,FFIType.i32,FFIType.i64],returns:FFIType.i32},
});
const SH=1, EX=2, NB=4, UN=8, TLOCK=2, GPU="NVIDIA GeForce RTX 5090";
const source=["main.blood","package.blood","native"];
function check(ok:unknown,msg:string): asserts ok { if (!ok) throw Error(msg); }
function file(path:string) {
  check(lstatSync(path).isFile() && realpathSync(path)===path && lstatSync(path).size>0,"Invalid file "+path);
  return path;
}
function text(path:string) { return readFileSync(file(path),"utf8").trim(); }
function folder(path:string) {
  check(lstatSync(path).isDirectory() && realpathSync(path)===path,"Invalid directory "+path);
  return path;
}
function dirFor(root:string,id:string) {
  check(RUN.test(id),"Invalid run name");
  return join(root,"runs",id);
}
function recipe(dir:string) {
  const vars:Row={};
  for(const line of text(join(dir,"recipe.env")).split(/\r?\n/)) {
    if(!line.trim()||line.trim().startsWith("#")) continue;
    const [key,value,extra]=line.trim().split("=");
    if(key==="RECIPE"||key==="ENGINE")continue;
    check(/^(CH_[A-Z0-9_]+|V3_BAG)$/.test(key) && !/^(CH_(STEPS|RESUME|OUT|DATA|EVAL|SAVE_EVERY))$/.test(key)
      && !Object.hasOwn(vars,key) && extra===undefined && /^-?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(value)
      && Number.isFinite(+value),"Invalid recipe variable "+key);
    vars[key]=value;
  }
  check(+(vars.CH_SECONDS??3600)===3600&&!vars.CH_AT,"The matched schedule is exactly one hour");
  return vars;
}

function sameTree(a:string,b:string) {
  if(lstatSync(a).isDirectory()) {
    const names=readdirSync(folder(a)).sort();
    check(names.length && names.join("\n")===readdirSync(folder(b)).sort().join("\n"),"Source tree changed");
    for(const name of names) sameTree(join(a,name),join(b,name));
  } else {
    check(lstatSync(a).isFile()&&lstatSync(b).isFile()&&realpathSync(a)===a&&realpathSync(b)===b,"Invalid input path");
    check(Bun.spawnSync(["cmp","-s",a,b]).exitCode===0,"Protected input changed at "+a);
  }
}

export async function withTrial<T>(root:string,id:string, create:boolean, work:(dir:string,alive:()=>boolean)=>Promise<T>) {
  const dir=dirFor(root,id), logs=join(root,"logs");
  for(const path of [logs,join(root,"runs")]) { mkdirSync(path,{recursive:true});folder(path); }
  const lock=openSync(join(logs,"trial.lock"),F.O_CREAT|F.O_RDWR|F.O_NOFOLLOW,0o600);
  try {
    check(fstatSync(lock).isFile() && fstatSync(lock).nlink===1 && !os.flock(lock,EX|NB) &&
      !os.lockf(lock,TLOCK,0n),"Another run or history edit is in progress");
    if(create) mkdirSync(dir);
    const fd=openSync(folder(dir),F.O_DIRECTORY|F.O_RDONLY|F.O_NOFOLLOW);
    try {
      ftruncateSync(lock,0);
      check(writeSync(lock,Buffer.from(id),0,id.length,0)===id.length,"Cannot identify trial");
      const alive=()=>!os.flock(fd,SH|NB) && !os.flock(fd,UN);
      return await work(dir,alive);
    } finally { closeSync(fd); }
  } finally { closeSync(lock); }
}

function setup(dir:string,parent:string,usd_h:number) {
  const v=recipe(dir), d=+(v.CH_WIDTH??256), head_dim=+(v.CH_HD??64);
  const data=text(join(dir,"source/native/data.cu"));
  const names=(data.match(/\*Name\[.*?\]\s*=\s*\{([^;]*)\}/)?.[1]??"").split(",").map(s=>JSON.parse(s));
  const rows=[...(data.match(/Mix\[[^;]*?=\s*\{([^;]*)\}/)?.[1]??"").matchAll(/\{([^}]+)\}/g)]
    .map(x=>x[1].split(",").map(Number));
  check(names.length===20 && rows.length===3 && rows[2].length===20,"Check native loader source schema");
  const mix=(i:number)=>rows[i].map((n,j)=>names[j]+"="+n/1000).join(",");
  const pools:Record<string,number>={};
  for(const name of names){
    const p=folder(join(ROOT,STREAM,name));
    pools[name]=readdirSync(p).filter(f=>f.endsWith(".bin")&&f!=="val.bin")
      .reduce((n,f)=>n+lstatSync(file(join(p,f))).size/2,0);
  }
  const config={d,layers:+(v.CH_LAYERS??6),d_ff:+(v.CH_FF??3*d),vocab:65536,heads:d/head_dim,head_dim,
    kv_heads:d/head_dim,attn_every:1,moe_experts:+(v.CH_EXPERTS??0),moe_topk:+(v.CH_MOE_K??1),
    moe_every:+(v.CH_MOE_EVERY??1),moe_shared:0,softcap:15};
  const args={batch_tokens:262144,seq_len:2048,mix:mix(1),decay_mix:mix(2),lr:+(v.CH_LR??.001),
    clip:+(v.CH_CLIP??.5),wd:+(v.CH_WD??1.2)};
  return {parent,gpu:GPU,usd_h,config,args,pools};
}
function hardware() {
  const probe=Bun.spawnSync(["nvidia-smi","--query-gpu=name,memory.used","--format=csv,noheader,nounits"]);
  const [name,mem]=probe.stdout.toString().trim().split(", ");
  check(probe.exitCode===0 && name===GPU && +mem<1024,"Need one idle RTX 5090");
}


const nativeNames=["v3","adaptive"];
const geometry:Record<string,string>={
  "historical-v1":"8L × 256d · 4H · MoE 3/128 · 390.7M",
  "historical-v2":"8L × 256d · 4H · MoE 3/128 · 1.11B",
  "nanochat-d6":"6L × 384d · 3H · dense · 136.4M",
};
const nativeProtocol=["native/eval.cu","native/eval.h","native/data.cu","native/data.h","main.blood"];
const fixed=[...nativeProtocol,"prep/build.mjs","prep/stream.mjs","prep/packing/pack.blood","prep/prepare.mjs","prep/tokenizer.mjs",
 "dashboard/src/archives.ts","dashboard/src/trial.ts","lib/libeval.so"];
const inputs=[STREAM,"data/eval.bin","tokenizer"];
function protection(base:string) {
  return join(base,".cache","protocol-"+PROTOCOL);
}
export function lockInputs(base:string,code:string){
  const dest=protection(base);
  if(!existsSync(dest)){
    const tmp=dest+".building-"+process.pid;
    mkdirSync(tmp,{recursive:true});
    for(const f of [...fixed,...inputs]){
      const home=inputs.includes(f)?base:code;
      cpSync(join(home,f),join(tmp,f),{recursive:true,errorOnExist:true,force:false});
    }
    renameSync(tmp,dest);
  }
  verifyInputs(base,code);
}
export function verifyInputs(base:string,code:string){
  check(existsSync(protection(base))&&existsSync(join(base,STREAM)),
    "V4 is not ready. Complete make stream and the data audit before training.");
  for(const f of [...fixed,...inputs]){
    const home=inputs.includes(f)?base:code;
    sameTree(join(protection(base),f),join(home,f));
  }
}
function identify(dir:string){
  const pairs=text(join(dir,"source/recipe.env")).split("\n").map(v=>v.split("="));
  const vars=Object.fromEntries(pairs), kind=vars.ENGINE;
  check([...nativeNames,...archiveNames].includes(kind)&&/^[a-z0-9_-]+$/.test(vars.RECIPE),"Unknown recipe");
  return {kind,recipeId:vars.RECIPE as string,archived:archiveNames.includes(kind)};
}

function prepare(dir:string,engine:string,tree:string) {
  const src=join(dir,"source");
  const historical=archiveNames.includes(engine);
  if(historical) {
    stageArchived(ROOT,dir,engine);
    symlinkSync("../../data",join(dir,"data"));
    symlinkSync("../../tokenizer",join(dir,"tokenizer"));
  } else {
    check(nativeNames.includes(engine),"Unknown native engine");
    folder(tree);mkdirSync(src);
    for(const f of [...source,"lib/libchcuda.so","chrysalis"]) {
      cpSync(join(tree,f),join(src,f),{recursive:true,errorOnExist:true,force:false});
      sameTree(join(tree,f),join(src,f));
    }
    for(const f of nativeProtocol)sameTree(join(CODE,f),join(src,f));
    // Reject a stale wrapping binary even if its source was already replaced.
    const symbols=Bun.spawnSync(["nm","-D","--defined-only",join(src,"lib/libchcuda.so")]);
    check(!symbols.exitCode&&/\bT ch_fresh_stream_v4$/m.test(symbols.stdout.toString()),
      "V4 needs the bounded input reader. Rebuild the native library.");
    const opts=recipe(tree);
    check(opts.V3_BAG==="8"&&+opts.CH_SECONDS===3600,"Wrong cohort configuration");
    writeFileSync(join(dir,"recipe.env"),text(join(tree,"recipe.env"))+"\n",{flag:"wx"});
  }
  const name=historical?engine:text(join(tree,"identity"));
  check(/^[a-z0-9_-]+$/.test(name),"Invalid recipe name");
  writeFileSync(join(src,"recipe.env"),"ENGINE="+engine+"\nRECIPE="+name+"\n"+
    (historical?"CH_SECONDS=3600\n":text(join(dir,"recipe.env"))+"\n"),{flag:"wx"});
  const settings=historical?null:setup(dir,"",+process.env.HOURLY_USD!);
  if(settings)writeFileSync(join(dir,"settings.json"),JSON.stringify(settings),{flag:"wx"});
  cpSync(src,join(protection(ROOT),"sources",dir.split("/").at(-1)!),{recursive:true,force:false,errorOnExist:true});
}
function verifySource(dir:string){
  sameTree(join(protection(ROOT),"sources",dir.split("/").at(-1)!),join(dir,"source"));
}

async function execute(dir:string,alive:()=>boolean,at?:number){
  const {kind,archived}=identify(dir);
  const src=join(dir,"source"), out=at?join(dir,"at-"+at):dir;
  const env:Record<string,string>={
    PATH:process.env.PATH!,HOME:process.env.HOME!,LC_ALL:"C.UTF-8",
    ENGINE:kind,PROTOCOL,CH_SECONDS:"3600",CH_DATA:join(ROOT,STREAM),
    CH_EVAL:file(join(ROOT,"data/eval.bin")),CH_EVAL_LIB:file(join(CODE,"lib/libeval.so")),
    OMP_NUM_THREADS:"4",RAYON_NUM_THREADS:"10",TORCHINDUCTOR_COMPILE_THREADS:"4",
    PYTORCH_ALLOC_CONF:"expandable_segments:True",PYTHONDONTWRITEBYTECODE:"1",WANDB_MODE:"disabled",
    NANOCHAT_BASE_DIR:join(dir,".cache/nanochat"),PYTHONPATH:src+":"+join(ROOT,".cache/nanochat-d6/deps")
  };
  if(!archived)Object.assign(env,recipe(src),{CH_OUT:out,CH_RESUME:dir,
    LD_LIBRARY_PATH:join(src,"lib")+":/usr/local/cuda/lib64"},at?{CH_AT:String(at)}:{});
  const cmd=archived?originalCommand(ROOT,dir,kind,at):[file(join(src,"chrysalis")),at?"eval":"train"];
  check(alive(),"Cancelled before starting");
  const start=performance.now();
  const child=Bun.spawn(["/usr/bin/setpriv","--pdeathsig","SIGKILL","--",...cmd],{
    cwd:dir,env,stdin:"ignore",stdout:Bun.file(join(out,at?"output.log":archived?"train.log":"log.jsonl")),
    stderr:Bun.file(join(out,at?"eval.log":"profile.log"))});
  const stop=()=>{if(child.exitCode==null)child.kill("SIGKILL");};
  const watch=setInterval(()=>{ if(!alive() || performance.now()-start > (at?600:4800)*1000)stop(); },500);
  const signals=["SIGHUP","SIGTERM","SIGINT"] as const;
  for(const s of signals)process.on(s,stop);
  try {check(await child.exited===0&&alive(),"Engine failed or cancelled. Preserve "+dir);}
  finally {clearInterval(watch);for(const s of signals)process.off(s,stop);}
  return (performance.now()-start)/1000;
}

export function checkNative(dir:string,a:Record<string,any>,b:Record<string,any>,bags:number) {
  // The final model stores the five Blood counters, rank count and averaging count
  // immediately before the dense FP32 weight payload. Never load the weights into JS.
  const model=file(join(dir,"at-"+b.target+"/model")), fd=openSync(model,"r");
  try {
    const h=recipe(dir), bits=+(h.CH_LEX_BITS??0), slots=+(h.CH_SENSE??0);
    check([0,8,16,32].includes(slots),"Invalid context slot count");
    check(Number.isInteger(bits)&&(bits===0||bits>=4&&bits<=25),"Invalid lexical capacity");
    const lexical=bits?2**bits*128:0;
    const sense=slots*65536*128;
    const sparse=(name:string,count:number,log2:number,width:number,magic:bigint)=>{
      if(!count)return;
      const {header:info,bytes}=checkpointInfo(join(dir,"at-"+b.target,name));
      check(bytes===40+count*2&&info.readBigUInt64LE()===magic&&info.readBigUInt64LE(8)===BigInt(b.step)&&
          info.readUInt32LE(16)===log2&&info.readInt32LE(32)===width&&info.readInt32LE(36)===1,"Invalid checkpoint "+name);
    }
    sparse("lexical",lexical,bits,+(h.CH_WIDTH??256),0x43484c4558000001n);
    if(slots)sparse("sense",sense,16+Math.log2(slots),128,0x43484c4558000002n);
    const offset=fstatSync(fd).size-(a.params-lexical-sense)*4-48, header=Buffer.alloc(48);
    check(Number.isSafeInteger(offset) && offset>=8 && offset<4096 && a.params>0
      && readSync(fd,header,0,8,0)===8 && header.readBigUInt64LE(0)>>24n===0x4348525953n
      && readSync(fd,header,0,48,offset)===48 && header.readInt32LE(40)===1
      && [b.step,Math.round(b.elapsed*1e9),b.tokens_seen,bags,Math.round(b.previous*1e9)]
        .every((v,i)=>Number.isSafeInteger(v) && BigInt(v)===header.readBigUInt64LE(i*8)),
      "Checkpoint counters do not match final training log");
  } finally { closeSync(fd); }
}

export function trace(dir:string) {
  const log=text(join(dir,"log.jsonl")).split("\n").map(l=>JSON.parse(l));
  const a=log[0],b=log.at(-1),points=log.filter(r=>r.event==="crossing");
  check(a.event==="start"&&a.world===1&&a.seed===0&&a.cold_updates===11&&a.budget_seconds===3600&&
    a.protocol===PROTOCOL&&a.gpu===GPU&&a.schedule.batch_tokens===262144&&
    b.event==="done"&&points.length===HORIZONS.length&&b.step===points.at(-1).step&&
    log.every(r=>!r.skipped&&r.event!=="skip"&&r.event!=="resume"&&r.event!=="failed"),"Invalid trajectory");
  for(const [i,e] of points.entries()){
    const target=HORIZONS[i]!;
    check(e.target===target&&e.previous<target&&target<=e.elapsed&&e.save_s>0&&
       e.step>11&&e.tokens_seen%262144===0&&e.tokens_seen>=e.step*262144,"Invalid crossing");
  }
  const switches=log.filter(r=>r.event==="width"),phases=log.filter(r=>r.event==="phase");
  check(phases.map(x=>x.phase).join(" ")==="bag tok decay_meta decay","Invalid source phases");
  const starts=switches.length?switches:[{step:0,width:8},{step:phases[1].step,width:1}];
  check(starts[0].step===0&&starts[0].width===8&&starts.at(-1).width===1,"Invalid input ramp");
  for(const p of points){
    let units=0;
    for(let k=0;k<starts.length;k++){
      const e=starts[k];
      check([1,2,4,8].includes(e.width)&&(!k||e.step>starts[k-1].step),"Bad width event");
      units+=e.width*Math.max(0,Math.min(p.step,starts[k+1]?.step??p.step)-e.step);
    }
    check(p.tokens_seen===units*262144,"Exposure disagrees with the trace");
  }
  return {a,b,points,phases};
}
export function unscored(dir:string){
  return trace(dir).points.filter(p=>{
    const folder=join(dir,"at-"+p.target), path=join(folder,"scores");
    if(!existsSync(path))return true;
    const scores=text(path).split("\t");
    check(scores.length===6&&scores.every((x,i)=>!!x&&Number.isFinite(+x)&&(i===1||+x>0)),"Malformed score");
    return !existsSync(join(folder,"eval.seconds"));
  }).map(e=>e.target as number);
}

export function measurements(root:string,id:string,revision:string,parent:string):Row[]{
  const dir=dirFor(root,id),{kind,recipeId,archived}=identify(dir);
  const {a,points}=trace(dir);
  const v=archived?{}:recipe(join(dir,"source"));
  const geo=geometry[kind]??(v.CH_LAYERS+"L × "+v.CH_WIDTH+"d · MoE "+v.CH_MOE_K+"/"+v.CH_EXPERTS+
    " · "+(a.params/1e6).toFixed(1)+"M");
  const spend=Number(text(join(dir,"usd_h")));
  check(spend>0&&Number.isFinite(spend),"Invalid rental rate");
  const cad=(s:number)=>(s*spend*1.4339/3600).toFixed(6);
  return points.map((r,i)=>{
    const loc="runs/"+id+"/at-"+r.target;
    const fields=text(join(root,loc,"scores")).split("\t");
    const evalS=Number(text(join(root,loc,"eval.seconds")));
    const wall=i===3?Number(text(join(dir,"train.seconds"))):r.time-a.time;
    return {run:id,parent,status:kind==="nanochat-d6"?"hour-reference":"revision",
      val_bpb:fields[0]!,core:fields[1]!,mmlu_bpb:fields[2]!,gsm8k_bpb:fields[3]!,math_bpb:fields[4]!,humaneval_bpb:fields[5]!,
      steps:String(r.step),tokens:String(r.tokens_seen),seconds:String(r.elapsed),wall_s:String(wall),diag_s:String(evalS),
      positions_s:String(Math.round((r.step-11)*262144/r.elapsed)),usd_h:String(spend),cad:cad(wall),diag_cad:cad(evalS),
      source:"runs/"+id+"/source",checkpoint:loc,diag_state:"complete",gpu:GPU,geometry:geo,
      description:"Continuous hour · "+r.target/60+" min",protocol:PROTOCOL,revision,recipe:recipeId,engine:kind,
      target_s:String(r.target),previous_s:String(r.previous),save_s:String(r.save_s),record_at_entry:""};
  });
}

async function measure(engine:string,id:string,tree:string,resume:boolean){
  await withTrial(ROOT,id,!resume,async(dir,alive)=>{
    hardware();verifyInputs(ROOT,CODE);
    if(!resume){
      const usd=Number(process.env.HOURLY_USD);
      check(usd>0&&Number.isFinite(usd),"Current hourly price required");
      prepare(dir,engine,tree);
      writeFileSync(join(dir,"usd_h"),String(usd),{flag:"wx"});
      verifySource(dir);
      console.log("Training",engine,id);
      const seconds=await execute(dir,alive);
      writeFileSync(join(dir,"train.seconds"),String(seconds),{flag:"wx"});
    }
    verifySource(dir);verifyInputs(ROOT,CODE);
    const {a,points,phases}=trace(dir);
    const adapter=identify(dir);
    for(const p of points){
      if(!adapter.archived)checkNative(dir,a,p,Math.min(p.step,phases[1].step));
      else {
        const info=JSON.parse(text(join(dir,"at-"+p.target,"meta.json")));
        check(info.step===p.step&&info.tokens_seen===p.tokens_seen,"Checkpoint counters disagree");
      }
    }
    const plan=unscored(dir);
    for(const at of plan){
      const target=join(dir,"at-"+at);
      check(!existsSync(join(target,"scores")),"Timing record missing, refusing to overwrite a score");
      console.log("Evaluating",id,at);
      const s=await execute(dir,alive,at);
      writeFileSync(join(target,"eval.seconds"),String(s),{flag:"wx"});
      console.log(at,"seconds · BPB",text(join(target,"scores")).split("\t")[0],"· evaluation",s.toFixed(2));
    }
    check(!unscored(dir).length,"Unscored checkpoints");
    verifyInputs(ROOT,CODE);verifySource(dir);
    console.log("Complete",id,"· history unchanged pending review");
  });
}
if(import.meta.main){
  const [cmd,arg,id,tree,...extra]=process.argv.slice(2);
  if(cmd==="verify"&&!arg){verifyInputs(ROOT,CODE);console.log("Protected inputs intact");}
  else {
    check(process.stdin.isTTY&&process.stdout.isTTY,"An interactive rental terminal is required");
    const retry=cmd==="eval"&&RUN.test(arg)&&!id;
    const train=cmd==="run"&&[...archiveNames,...nativeNames].includes(arg)&&RUN.test(id)&&
      (archiveNames.includes(arg)?!tree:!!tree)&&!extra.length;
    check(train||retry,"Expected run ENGINE RUN_ID [NATIVE_SOURCE] or eval RUN_ID");
    await measure(retry?"":arg,retry?arg:id,tree??"",retry);
  }
}
