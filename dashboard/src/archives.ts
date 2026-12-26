// Compatibility adapters for immutable historical PyTorch implementations.
// Nothing here runs or imports the V3 training engine. The adapter supplies
// the four crossing hooks and sends logits to the same packed CUDA scorer.
import {readFileSync as read,writeFileSync as write,cpSync,existsSync,mkdirSync} from "node:fs";
import {join} from "node:path";
const pins:Record<string,string>={"historical-v1":"370a366","historical-v2":"87dce62","nanochat-d6":"4880eff"};
export const archiveNames=Object.keys(pins);
const patch=(s:string,a:string,b:string)=>{
  if(s.split(a).length!==2)throw Error("Unexpected archive source near "+a.slice(0,36));
  return s.replace(a,()=>b);
};
const capture=String.raw`# The shared hook only writes snapshots at actual synchronized updates.
def snapshot(hour_clock,step,slots,save_model):
    for horizon in (300,900,1800,3600):
        if hour_clock.previous<horizon<=hour_clock.elapsed:
            start_io=time.monotonic()
            dest="at-"+str(horizon)
            os.mkdir(dest+".partial")
            save_model(dest+".partial",step,slots)
            torch.cuda.synchronize()
            os.rename(dest+".partial",dest)
            cost=time.monotonic()-start_io
            hour_clock.origin+=cost
            emit(event="crossing",target=horizon,previous=hour_clock.previous,elapsed=hour_clock.elapsed,
                 step=step,tokens_seen=slots,save_s=cost)
`;
const startNano=String.raw`clock = Clock(synchronize)
hour_log=open("log.jsonl","x")
def emit(**record):
    record["time"]=time.time()
    hour_log.write(json.dumps(record)+"\n")
    hour_log.flush()
def save_nano(dest,n,slots):
    torch.save(orig_model.state_dict(),os.path.join(dest,"model.pt"))
    with open(os.path.join(dest,"meta.json"),"x") as f:
        json.dump(dict(step=n,tokens_seen=slots,model_config=model_config_kwargs),f)
emit(event="start",step=0,params=sum(p.numel() for p in orig_model.parameters()),
     budget_seconds=SECONDS,cold_updates=COLD,accum=ACCUM,world=1,seed=0,
     protocol=os.environ["PROTOCOL"],gpu=torch.cuda.get_device_name(),
     schedule=dict(batch_tokens=total_batch_size,tst_frac=.2,tst_bag=8,decay_frac=.45,layers=6))
prior_phase=None`;
const tickNano=String.raw`    slots=total_batch_size*(clock.steps+7*phases.get("bag",0))
    if step%10==0 or clock.elapsed>=SECONDS:
        emit(step=step,elapsed=clock.elapsed,loss=train_loss_f,lr=lrm,tokens_seen=slots,
             tok_s=int(total_batch_size*(8 if ph=="bag" else 1)/dt),skipped=0)
    snapshot(clock,clock.steps,slots,save_nano)
    if clock.elapsed>=SECONDS:
        emit(event="done",step=clock.steps,tokens_seen=slots,bag_updates=phases["bag"],
             previous=clock.previous,elapsed=clock.elapsed)
    step += 1`;
const packed=String.raw`# Historical engines only. One packed evaluator supplies inputs and aggregates
# results for every architecture. This bridge only computes the requested rows.
import ctypes as C, json, os, sys, traceback
from pathlib import Path
import numpy as np
import torch
import score
path=Path(sys.argv[1]).resolve(strict=True)
nano=os.environ["ENGINE"]=="nanochat-d6"
if nano:
    from nanochat import checkpoint_manager as cm
    from compare import Nanochat
    from chrysalis.data import BOS
    meta=json.loads((path/"meta.json").read_text())
    cm.load_checkpoint=lambda *args,**kw:(torch.load(path/"model.pt",map_location="cuda",weights_only=True),None,meta)
    cm.get_tokenizer=lambda:score.load_tokenizer("tokenizer")
    model=Nanochat(cm.build_model(str(path),meta["step"],torch.device("cuda"),"eval")[0],BOS)
else:
    model,meta=score._load_eval(path)

def forward(tokens,cu,rows,targets,exact):
    pack=score.Pack()
    for a,b in zip(cu[:-1],cu[1:]):
        pack.doc(tokens[a:b])
    pack.rows=rows
    pack.targets=targets
    pack.shared=len(np.unique(rows))<len(rows)
    with torch.inference_mode():
        return score.forward_packed(model,pack,track_hits=exact).float().cpu().numpy()

def bounded(tokens,cu,rows,targets,exact):
    # Group complete documents only. Preserve every target, original order
    # and strict document separation even for uneven right-padded prompts.
    if not nano:
        return forward(tokens,cu,rows,targets,exact)
    idx=np.searchsorted(cu[1:],rows,side="right")
    out=np.empty(len(rows),dtype=np.float32)
    a=0
    while a<len(cu)-1:
        b=a
        limit=0
        while b<len(cu)-1:
            width=max(limit,int(cu[b+1]-cu[b]))
            if b>a and width*(b+1-a)>32768:break
            limit=width
            b+=1
        ids=np.flatnonzero((idx>=a)&(idx<b))
        for j in range(0,len(ids),4096):
            take=ids[j:j+4096]
            out[take]=forward(tokens[cu[a]:cu[b]],cu[a:b+1]-cu[a],rows[take]-cu[a],targets[take],exact)
        a=b
    return out
I=C.c_int
P=C.POINTER
U=C.c_uint16
CALL=C.CFUNCTYPE(I,C.c_void_p,P(U),I,P(I),I,P(I),P(U),I,C.c_bool,P(C.c_float))
def view(p,n):
    return np.ctypeslib.as_array(p,(n,))
@CALL
def predict(ctx,x,n,cu,nd,i,y,m,exact,out):
    try:
        r=bounded(view(x,n),view(cu,nd+1).astype(np.int64),view(i,m).astype(np.int64),view(y,m),exact)
        if r.shape!=(m,) or not np.isfinite(r).all():return 101
        view(out,m)[:]=r
        return 0
    except Exception:
        traceback.print_exc()
        return 102
lib=C.CDLL(os.environ["CH_EVAL_LIB"])
lib.run_eval.argtypes=[C.c_char_p,CALL,C.c_void_p,P(C.c_double)]
lib.run_eval.restype=I
values=(C.c_double*6)()
rc=lib.run_eval(os.fsencode(os.environ["CH_EVAL"]),predict,None,values)
if rc: raise RuntimeError("Unified evaluation failed: %d"%rc)
with open(path/"scores.tmp","x") as f:
    f.write("\t".join(format(x,".17g") for x in values)+"\n")
os.rename(path/"scores.tmp",path/"scores")
`;

function historical(s:string) {
  s=patch(s,"def save(step):","def save(dest,step,slots):");
  s=patch(s,'    os.mkdir("final")\n','');
  s=patch(s,'"final/model.safetensors"','dest+"/model.safetensors"');
  s=patch(s,'"final/meta.json"','dest+"/meta.json"');
  s=patch(s,'    event="start",','    event="start",seed=0,world=1,gpu=torch.cuda.get_device_name(),protocol=os.environ["PROTOCOL"],');
  s=patch(s,'    if last:\n        break\nsave(clock.steps)','    snapshot(clock,clock.steps,tokens_seen,save)\n    if last:\n        break');
  // Record the first nonfinite tensor on an aborted historical update.
  // No update is skipped, sanitized or retried in place.
  s=patch(s,"        small.collect()",`        try:
            small.collect()
        except RuntimeError:
            print("ABORT at", step, micro, "loss", float(loss), "progress", progress, flush=True)
            for name,param in model.named_parameters():
                if param.grad is not None and not torch.isfinite(param.grad).all().item():
                    print("nonfinite",name,int(torch.isnan(param.grad).sum()),int(torch.isinf(param.grad).sum()),flush=True)
            raise`);
  return patch(s,"tsa = {}",capture+"\ntsa = {}");
}
function reference(s:string) {
  const i=s.indexOf("    # save checkpoint:"),j=s.indexOf("    # termination conditions",i);
  if(i<0||j<=i)throw Error("Missing d6 checkpoint hook");
  s=s.slice(0,i)+s.slice(j);
  s=patch(s,"clock = Clock(synchronize)",capture+"\n"+startNano);
  s=patch(s,"    phases = dataloader_state_dict", "    if ph != prior_phase:\n        emit(event='phase',step=step,elapsed=clock.elapsed,phase=ph)\n        prior_phase=ph\n    phases = dataloader_state_dict");
  return patch(s,"    step += 1",tickNano);
}

export function stageArchived(repo:string,dir:string,engine:string) {
  const ref=pins[engine];
  if(!ref)throw Error("Unknown historical recipe");
  const dest=join(dir,"source");
  mkdirSync(dest,{recursive:true});
  const run=(cmd:string[])=>{
    const ret=Bun.spawnSync(cmd,{cwd:repo,stderr:"pipe",stdout:"pipe"});
    if(ret.exitCode!==0)throw Error(ret.stderr.toString().slice(-481));
    return ret.stdout;
  };
  const files=run(["git","ls-tree","-r","--name-only",ref,"--","chrysalis","train.py"]).toString().trim().split("\n");
  for(const f of files){
    if(f.split("/").includes("..")||f.startsWith("/"))throw Error("Invalid archive path");
    mkdirSync(join(dest,f,".."),{recursive:true});
    write(join(dest,f),run(["git","show",ref+":"+f]));
  }
  // Patch the common reader in the archive, never a user's old checkpoint.
  // The producer propagates exceptions to the next batch request.
  const loader=join(dest,"chrysalis/data.py");
  write(loader,patch(read(loader,"utf8"),
    "i = self.cursor.get((n, ph), 0) % len(self.files[n, ph])",
    `i = self.cursor.get((n, ph), 0)
            if i >= len(self.files[n, ph]):
                raise RuntimeError(f"training input exhausted: {n}/{ph} at row {i}; cannot replay")`));
  const score=run(["git","show","4880eff:score.py"]).toString();
  write(join(dest,"score.py"),patch(score,'TRAIN = "data/train"','TRAIN = "data/v4"'));
  const recipe=join(dest,"chrysalis","recipe.py");
  write(recipe,patch(read(recipe,"utf8"),"SECONDS = 300","SECONDS = 3600"));
  if(engine==="historical-v2"){
    // Preserve sqrt(softplus(z)) exactly even when a negative logit
    // underflows to zero. Use its limiting zero derivative there. Taking
    // sqrt at zero before masking can yield 0/0 on unselected experts.
    const path=join(dest,"chrysalis/model.py");
    write(path,patch(read(path,"utf8"),
      "        scores = torch.sqrt(F.softplus(self.router(x).float()))",
      "        p = F.softplus(self.router(x).float())\n        scores = torch.where(p == 0, 0., torch.sqrt(torch.where(p == 0, 1., p)))"));
  }
  const runFile=join(dest,"train.py");
  if(engine==="nanochat-d6"){
    const cache=join(repo,".cache/nanochat-d6/src");
    if(!existsSync(join(cache,"scripts/clocked.py")))throw Error("Prepare the pinned matched d6 source first");
    cpSync(join(cache,"nanochat"),join(dest,"nanochat"),{recursive:true});
    cpSync(join(cache,"scripts"),join(dest,"scripts"),{recursive:true});
    const cmp=patch(run(["git","show","4880eff:compare.py"]).toString(),'ROOT / "data/train"','ROOT / "data/v4"');
    write(join(dest,"compare.py"),patch(cmp,"from series import ROOT, COLUMNS, history, write_rows","from pathlib import Path\nROOT=Path.cwd()"));
    write(runFile,reference(read(join(cache,"scripts/clocked.py"),"utf8")));
  }else {
    let train=historical(patch(read(runFile,"utf8"),'DATA, OUT = "data/train"','DATA, OUT = "data/v4"'));
    if(engine==="historical-v2"){
      // V2 stabilized. The short recipe repeatedly diverged within one hour.
      // Use the same peak ratio for all groups and leave the ramp intact.
      train=patch(train,"muon, adamw = build(model)",`muon, adamw = build(model)
v2_peak_scale = math.sqrt(300 / 3600)
for opt in (muon, adamw, *muon.inner):
    for group in opt.param_groups:
        group["lr_max"] *= v2_peak_scale`);
      train=patch(train,"lr=frac * LR,","lr=frac * LR * v2_peak_scale,");
    }
    write(runFile,train);
  }
  write(join(dest,"score_rows.py"),packed);
}
export function originalCommand(repo:string,dir:string,engine:string,at?:number) {
  const script=join(dir,"source",at?"score_rows.py":"train.py");
  const args=at?[join(dir,"at-"+at)]:engine==="nanochat-d6"?
    ["--device-batch-size=16","--total-batch-size=262144","--max-seq-len=2048","--depth=6","--window-pattern=L",
     "--eval-every=-1","--core-metric-every=-1","--sample-every=-1","--save-every=-1"]:[];
  return [join(repo,".venv/bin/python"),"-Bu",script,...args];
}
