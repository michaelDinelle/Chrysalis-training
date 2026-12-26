import { dlopen, FFIType } from "bun:ffi";
import { closeSync, constants, lstatSync, mkdirSync, openSync, realpathSync } from "node:fs";
import { join } from "node:path";
import { available, ledger, ROOT, selected } from "../../dashboard/src/series.ts";
import { parse, sampling } from "./generate.ts";
import index from "./web/index.html";
import {historicalInference} from "./historical.ts";

// Only the ledger can select the deployed model. Listing it never loads CUDA.
export function champion(root=ROOT) {
  const row=selected(ledger(root));
  if(!row)return null;
  const dir=available(root,row);
  return {id:row.run+"/final",object:"model",owned_by:"chrysalis",
    title:"Chrysalis "+(row.revision??"")+" · champion",created:Math.floor(lstatSync(dir).mtimeMs/1000),
    step:Number(row.steps),tokens:Number(row.tokens),core:row.core?Number(row.core):null};
}

function error(status:number, message:string) {
  return Response.json({error:{message,type:status<500?"invalid_request_error":"server_error"}},{status});
}

const {symbols:{flock}}=dlopen("libc.so.6",{
  flock:{args:[FFIType.i32,FFIType.i32],returns:FFIType.i32},
});
let busy=false;

export async function api(req: Request) {
  try { return await dispatch(req); }
  catch(e) { return error(503,e instanceof Error?e.message:"Champion unavailable"); }
}
async function dispatch(req: Request) {
  const {pathname,host}=new URL(req.url);
  if (req.method==="GET" && pathname==="/v1/models") {
    const current=champion();
    return Response.json({object:"list",data:current?[current]:[],device:"cuda",sampling},
      {headers:{"cache-control":"no-store"}});
  }
  if (req.method!=="POST" || pathname!=="/v1/completions") return error(404,"Unknown route");
  if (!/^(localhost|127\.0\.0\.1)(:\d+)?$/.test(host) ||
      (req.headers.has("origin") && req.headers.get("origin")!=="http://"+host))
    return error(403,"Local playground only");
  let job;
  try { job=parse(await req.json()); }
  catch (e) { return error(400,e instanceof Error?e.message:"Invalid request"); }
  if (busy) return error(409,"Generation already in progress");
  const lock=join(ROOT,"logs","trial.lock");
  mkdirSync(join(ROOT,"logs"),{recursive:true});
  const fd=openSync(lock,constants.O_CREAT|constants.O_RDONLY|constants.O_NOFOLLOW,0o600);
  let handedOff=false;
  try {
    if (flock(fd,1|4)) return error(409,"GPU reserved for training or scoring");
    const current=champion();
    if (!current || current.id!==job.model) return error(404,"Refresh the champion list");
    if (req.signal.aborted) return error(499,"Cancelled");
    const folder=join(ROOT,"runs",current.id.split("/")[0]);
    const body={...job,steps:current.step,tokens:current.tokens,start:Date.now()};
    // Keep a shared lease until the GPU worker exits, including on client cancellation.
    const r=selected(ledger(ROOT))!;
    const archived=r.engine?.startsWith("historical-")||!r.protocol;
    const cmd=archived?historicalInference(ROOT,r):[process.execPath,join(import.meta.dir,"generate.ts")];
    const proc=Bun.spawn(["flock","-snF",lock,...cmd],{
      cwd:ROOT, stdin:new Blob([JSON.stringify(body)]), stdout:"pipe", stderr:"inherit",
      env:{PATH:process.env.PATH, HOME:process.env.HOME,LD_LIBRARY_PATH:"/usr/local/cuda/lib64",
        OMP_NUM_THREADS:"4",PYTHONDONTWRITEBYTECODE:"1",CH_OUT:folder,CH_RESUME:folder,
        CH_LIB:join(folder,"source/lib/libchcuda.so"),CH_SECONDS:r.protocol?"3600":"300",
        CH_AT:r.protocol?"3600":"",WORLD_SIZE:"1",RANK:"0",LOCAL_RANK:"0"},
    });
    busy=true;
    handedOff=true;
    const abort=()=>proc.kill();
    req.signal.addEventListener("abort",abort,{once:true});
    void proc.exited.finally(()=>{
      req.signal.removeEventListener("abort",abort);
      closeSync(fd);
      busy=false;
    });
    if (job.stream) return new Response(proc.stdout,{headers:{
      "content-type":"text/event-stream","cache-control":"no-cache",
    }});
    const result=await new Response(proc.stdout).text();
    if (!result) return error(500,"Inference worker exited");
    return new Response(result,{status:(await proc.exited)===0?200:500,headers:{"content-type":"application/json"}});
  } finally { if (!handedOff) closeSync(fd); }
}

if (import.meta.main) {
  const opts={hostname:"127.0.0.1",idleTimeout:255,development:false,maxRequestBodySize:1<<20} as const;
  Bun.serve({...opts,port:8687,fetch:api});
  const server=Bun.serve({...opts,port:8688,routes:{"/":index,"/v1/*":api}});
  console.log("playground on "+server.url);
}
