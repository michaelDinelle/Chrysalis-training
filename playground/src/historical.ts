import {join} from "node:path";
import type {Row} from "../../dashboard/src/series.ts";

// Historical checkpoint compatibility. The native path never enters this worker.
export function historicalInference(root:string,r:Row){
  return [join(root,".venv/bin/python"),"-IBu","-c",String.raw`# Historical models always use the matching archived generation functions.
import contextlib,sys,json,time,math
from pathlib import Path
job=json.load(sys.stdin)
root,source,weights=map(Path,sys.argv[1:])
sys.path.insert(0,str(source))
with contextlib.redirect_stdout(sys.stderr):
    import score
    from chrysalis.generate import generate,Sampling,tokenizer
    tok=tokenizer(str(root/"tokenizer"))
    model,meta=score.load(weights)
if meta["step"]!=job["steps"] or meta["tokens_seen"]!=job["tokens"]:raise ValueError("Checkpoint counters disagree")
opts=Sampling(**job["s"],max_tokens=job["max"],seed=job["seed"],stop=job["stop"])
def reply(**kw):
    v=dict(id="cmpl-"+str(job["start"]),object="text_completion",model=job["model"],created=job["start"]//1000,**kw)
    print(("data: " if job["stream"] else "")+json.dumps(v)+("\n" if job["stream"] else ""),flush=True)
def result(steps):
    lp=lambda p:math.log(max(p,1e-30))
    logprobs=None
    if job["want"] is not None:
        logprobs=dict(tokens=[s.text for s in steps],token_logprobs=[lp(s.prob) for s in steps],
            top_logprobs=[{k:lp(v) for k,v in s.top[:job["want"]]} for s in steps])
    return [dict(index=0,text="".join(s.text for s in steps),finish_reason=steps[-1].finish,logprobs=logprobs)]
steps=[]
n=len(tok.encode(job["prompt"]).ids)
start=time.monotonic()
for item in generate(model,tok,job["prompt"],opts):
    if not steps:first=time.monotonic()
    steps.append(item)
    if job["stream"]:reply(choices=result([item]))
timing=dict(first_token_ms=round(time.time()*1000-job["start"]-1000*(time.monotonic()-first)),
    prompt_tokens_per_s=n/max(first-start,.001),tokens_per_s=(len(steps)-1)/max(time.monotonic()-first,.001))
reply(choices=[] if job["stream"] else result(steps),timing=timing,
    usage=dict(prompt_tokens=n,completion_tokens=len(steps),total_tokens=n+len(steps)))
if job["stream"]:print("data: [DONE]\n",flush=True)
`,root,
    r.protocol?join(root,r.source):root,join(root,r.checkpoint)];
}
