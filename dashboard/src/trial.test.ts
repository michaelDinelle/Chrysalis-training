import {beforeEach, afterEach, test, expect} from "bun:test";
import {existsSync, mkdtempSync, mkdirSync, rmSync, writeFileSync, readFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {checkNative, withTrial, trace, unscored, lockInputs, verifyInputs} from "./trial.ts";
import {stageArchived} from "./archives.ts";
import {ROOT, ledger, updateRows, identity, chart, snapshot, type Row} from "./series.ts";

const id="20261226T064200Z-aaaaaa";
const first="20261225T001000Z-123abc";
const record:Row={run:first, status:"keep", gpu:"NVIDIA GeForce RTX 5090",
  val_bpb:"1", checkpoint:"runs/"+first+"/final", source:"runs/"+first+"/native",
  core:"0.1",mmlu_bpb:"0.5",math_bpb:"0.6",gsm8k_bpb:"0.3",humaneval_bpb:"0.4",
  diag_state:"complete", seconds:"300.12",wall_s:"305",diag_s:"60",steps:"500",tokens:"44444444"};
const ref={...record,status:"reference",run:"nanochat-d6",source:"compare.py",checkpoint:"",val_bpb:"0.01"};
let root:string,dir:string;
function write(file:string,content:string|Buffer) {writeFileSync(join(dir,file),content);}
function read(file:string) {return readFileSync(join(root,file),"utf8");}

beforeEach(()=>{
  root=mkdtempSync(join(tmpdir(),"chrysalis-trial-"));
  dir=join(root,"runs",id);
  mkdirSync(join(dir,"final"),{recursive:true});
  for(const s of [root,dir]) {
    mkdirSync(join(s,"native"));
    for(const path of ["native/model.cu","main.blood","package.blood","recipe.env"])
      writeFileSync(join(s,path),path==="recipe.env"?"CH_WIDTH=256\nCH_MEMORY=0\nV3_BAG=8\n":"fixture");
  }
  const steps=80,bags=20, tokens=(steps+7*bags)*262144;
  const lines=[{event:"start",params:16,world:1,step:0,cold_updates:11,budget_seconds:300,
    schedule:{tst_bag:8,batch_tokens:262144,layers:6}}, ...["bag","tok","decay_meta","decay"].map(phase=>({event:"phase",phase})),
    {step:steps-1,tokens_seen:tokens,loss:2,skipped:0},
    {event:"done",step:steps,bag_updates:bags,tokens_seen:tokens,elapsed:300.01,previous:299.98}];
  write("log.jsonl",lines.map(x=>JSON.stringify(x)).join("\n")+"\n");
  const payload=Buffer.alloc(72+48+64);
  payload.writeBigUInt64LE(0x4348525953000004n);
  [steps,300010000000,tokens,bags,299980000000].forEach((n,i)=>payload.writeBigUInt64LE(BigInt(n),72+i*8));
  payload.writeInt32LE(1,72+40);
  write("final/model",payload);
  write("times","302\t42");
  write("settings.json",JSON.stringify({gpu:record.gpu,usd_h:1,parent:first}));
  write("scores","0.999999999999\t0.2\t1\t1\t1\t1");
  updateRows(root,()=>[record],ref);
});
afterEach(()=>rmSync(root,{recursive:true,force:true}));

test("controller lock lets the dashboard cancel only this candidate", async ()=>{
  const childText="import {deleteRun} from './series.ts';deleteRun(process.env.FAKE_ROOT,process.env.FAKE_ID,process.env.FAKE_TOKEN);";
  let child;
  await withTrial(root,id,false,async(dir,alive)=>{
    expect(alive()).toBeTrue();
    child=Bun.spawn([process.execPath,"-e",childText],{cwd:import.meta.dir,
      env:{...process.env, FAKE_ROOT:root, FAKE_ID:id, FAKE_TOKEN:identity(dir)!}});
    const before=performance.now();
    while(alive() && performance.now()-before<2000) await Bun.sleep(5);
    expect(alive()).toBeFalse();
  });
  expect(await child!.exited).toBe(0);
  expect(existsSync(dir)).toBeFalse();
  expect(snapshot(root).champion===first && !snapshot(root).live).toBeTrue();
});
test("piping confirmation cannot launch a paid command",()=>{
  for(const args of [[],["run"],["eval",id],["promote",id,"x"]]){
    const res=Bun.spawnSync([process.execPath,"trial.ts",...args],{cwd:import.meta.dir,stdin:Buffer.from("RUN ONCE\n")});
    expect(res.exitCode).not.toBe(0);
    expect(res.stderr.toString().includes("interactive rental terminal")).toBeTrue();
  }
});

test("the shared runner recovers scoring at missing horizons and refuses a broken clock",()=>{
  const log:any[]=[{event:"start",world:1,seed:0,cold_updates:11,protocol:"fresh-60-v4",budget_seconds:3600,
    gpu:record.gpu,schedule:{batch_tokens:262144}},
    ...["bag","tok","decay_meta","decay"].map((phase,i)=>({event:"phase",step:[0,720,1980,3060][i],phase}))];
  for(const target of [300,900,1800,3600]){
    log.push({event:"crossing",target,step:target,elapsed:target+.1,previous:target-.2,save_s:.2,
      tokens_seen:(target+7*Math.min(target,720))*262144});
    mkdirSync(join(dir,"at-"+target));
  }
  log.push({event:"done",step:3600});
  const commit=()=>write("log.jsonl",log.map(x=>JSON.stringify(x)).join("\n")+"\n");
  commit();
  expect(unscored(dir)).toEqual([300,900,1800,3600]);
  write("at-900/scores","1\t0\t1\t2\t3\t4");write("at-900/eval.seconds","30");
  expect(unscored(dir)).toEqual([300,1800,3600]);
  log[0].protocol="causal-60-v1";commit();expect(()=>trace(dir)).toThrow();
  log[0].protocol="fresh-60-v4";
  log[0].cold_updates=12;commit();expect(()=>trace(dir)).toThrow();
  log[0].cold_updates=11;log[5].tokens_seen+=262144;commit();expect(()=>trace(dir)).toThrow();
});
test("checkpoint shape and counters must describe these exact weights",()=>{
  mkdirSync(join(dir,"at-300"));write("at-300/model",readFileSync(join(dir,"final/model")));
  const a={params:16}, b={target:300,step:80,tokens_seen:(80+7*20)*262144,elapsed:300.01,previous:299.98};
  expect(()=>checkNative(dir,a,b,20)).not.toThrow();
  expect(()=>checkNative(dir,a,{...b,step:81},20)).toThrow();
  write("recipe.env","CH_WIDTH=256\nCH_SENSE=8\n");
  expect(()=>checkNative(dir,a,b,20)).toThrow();
});
test("the measurement controller, data, evaluator and tokenizer are protected",()=>{
  expect(()=>verifyInputs(root,root)).toThrow("V4 is not ready");
  for(const f of ["native/eval.cu","native/eval.h","native/data.cu","native/data.h","prep/packing/pack.blood",
    "prep/build.mjs","prep/stream.mjs","prep/prepare.mjs","prep/tokenizer.mjs",
  "dashboard/src/archives.ts","dashboard/src/trial.ts","lib/libeval.so","data/v4/one","data/eval.bin","tokenizer/t"]){
    mkdirSync(join(root,f,".."),{recursive:true});writeFileSync(join(root,f),"original");
  }
  lockInputs(root,root);
  for(const f of ["data/v4/one","native/data.cu","prep/stream.mjs","main.blood","prep/packing/pack.blood","data/eval.bin","tokenizer/t","dashboard/src/trial.ts","native/eval.cu"]){
    const previous=readFileSync(join(root,f));
    writeFileSync(join(root,f),"change!!");
    expect(()=>verifyInputs(root,root)).toThrow();
    writeFileSync(join(root,f),previous);
  }
  verifyInputs(root,root);
});

test("the hour recipe preserves V1 and V2 optimizer code and scales peaks only for V2",()=>{
  for(const [engine,pin] of [["historical-v1","370a366"],["historical-v2","87dce62"]] as const){
    const dst=join(root,engine);
    stageArchived(ROOT,dst,engine);
    const source=(path:string)=>readFileSync(join(dst,"source",path),"utf8");
    const ref=Bun.spawnSync(["git","show",pin+":chrysalis/optim.py"],{cwd:ROOT});
    expect(ref.exitCode).toBe(0);
    expect(source("chrysalis/optim.py")).toBe(ref.stdout.toString());
    expect(source("chrysalis/recipe.py")).toContain("SECONDS = 3600");
    const train=source("train.py");
    expect(train).toContain('"data/v4"');
    expect(source("chrysalis/data.py")).toContain("training input exhausted:");
    expect(source("chrysalis/data.py")).not.toContain("% len(self.files");
    expect(train.includes("v2_peak_scale")).toBe(engine==="historical-v2");
    if(engine==="historical-v2"){
      expect(train).toContain("v2_peak_scale = math.sqrt(300 / 3600)");
      expect(train).toContain("for opt in (muon, adamw, *muon.inner):");
      expect(train).toContain('group["lr_max"] *= v2_peak_scale');
      expect(source("chrysalis/model.py")).toContain("torch.sqrt(torch.where(p == 0, 1., p))");
    }
  }
});
