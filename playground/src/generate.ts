import { dlopen, FFIType as F, ptr } from "bun:ffi";
import { join } from "node:path";

const VOCAB = 65536, CONTEXT = 4096;
const defaults = {
  temperature: 1, top_p: .98, top_k: 0, min_p: 0, top_n_sigma: 0, eta: 0,
  frequency_penalty: 0, presence_penalty: 0, dry_multiplier: 0, dry_base: 1.75,
  dry_allowed_length: 2, stop_loops: true,
};
export const sampling = { defaults, presets: {
  faithful: { temperature: 1, top_p: .98 },
  creative: { temperature: 1.5, top_p: 1, top_n_sigma: 2, dry_multiplier: .8 },
} };

type Input = Record<string, unknown>;
export function parse(input: Input) {
  if (!input || typeof input.prompt !== "string" || !input.prompt || typeof input.model !== "string")
    throw Error("Provide a model and a non-empty prompt");
  const preset = input.preset ?? "faithful";
  if (preset !== "faithful" && preset !== "creative") throw Error("Unknown sampling preset");
  const s = { ...defaults, ...sampling.presets[preset] };
  for (const k of Object.keys(defaults) as (keyof typeof defaults)[]) {
    const v = input[k];
    if (v == null) continue;
    if (k === "stop_loops") {
      if (typeof v !== "boolean") throw Error("Expected boolean stop_loops");
      s.stop_loops = v;
    } else {
      if (typeof v !== "number" || !Number.isFinite(v)) throw Error("Invalid " + k);
      s[k] = v;
    }
  }
  if (!Number.isInteger(s.top_k) || s.top_k<0 || s.top_k>VOCAB || s.temperature<0 ||
      [s.top_p,s.min_p,s.eta].some(v => v<0 || v>1) || s.top_n_sigma<0 ||
      !Number.isInteger(s.dry_allowed_length) || s.dry_allowed_length<1 ||
      s.dry_multiplier<0 || s.dry_base<1) throw Error("Sampling parameter out of range");
  const stop = typeof input.stop === "string" ? [input.stop] : input.stop ?? [];
  if (!Array.isArray(stop) || stop.some(x=>typeof x!=="string")) throw Error("Invalid stop sequence");
  function integer(k:string, fallback:number) {
    const x = input[k] ?? fallback;
    if (typeof x !== "number" || !Number.isSafeInteger(x)) throw Error("Expected integer " + k);
    return x;
  }
  const max = integer("max_tokens", 16), want = integer("logprobs", 0);
  if (max<1 || max>CONTEXT || want<0) throw Error("Invalid max_tokens or logprobs");
  return { model: input.model, prompt: input.prompt, seed: integer("seed", crypto.getRandomValues(new Uint32Array(1))[0]),
    stop: stop.filter(Boolean) as string[], max, want: input.logprobs==null ? null : Math.min(want,5),
    stream: input.stream===true, s };
}

type RequestData = ReturnType<typeof parse>;
type Codec = {
  encode(texts:string[]): Uint16Array[];
  decode(ids: ArrayLike<number>, skipSpecial?: boolean): string;
  tokenBytes(id:number): Uint8Array;
};

function looping(ids: number[]) {
  const n = ids.length;
  for (let k=1; k<=Math.min(64,n/3); k++) {
    const m = Math.max(24, 3*k);
    if (m>n || ids[n-1]!==ids[n-1-k]) continue;
    let i = n-m;
    while (i<n-k && ids[i]===ids[i+k]) i++;
    if (i===n-k) return true;
  }
  return false;
}

// Compute probabilities from the penalized distribution. The API reports the
// original model log probabilities, even for a greedy or truncated sample.
function sampler(req: RequestData, codec: Codec) {
  const {s} = req;
  const p = new Float64Array(VOCAB), ordered = new Float64Array(VOCAB);
  let state = req.seed;
  const breakers = new Map<number, boolean>();
  function breaker(id:number) {
    if (!breakers.has(id)) breakers.set(id, /[\n:"*]/.test(codec.decode([id])));
    return breakers.get(id);
  }
  return (raw: Float32Array, ids: Int32Array, out:number[]) => {
    p.set(raw);
    if (s.frequency_penalty || s.presence_penalty) {
      for (const id of out) p[id]-=s.frequency_penalty;
      for (const id of new Set(out)) p[id]-=s.presence_penalty;
    }
    if (s.dry_multiplier>0) {
      const penalties = new Map<number, number>();
      for (let i=1; i<ids.length; i++) {
        let j=0;
        while (j<i && j<64+s.dry_allowed_length && ids[i-1-j]===ids[ids.length-1-j] &&
               !breaker(ids[i-1-j])) j++;
        if (j>=s.dry_allowed_length) penalties.set(ids[i], Math.max(penalties.get(ids[i])??0,
          Math.min(1e4,s.dry_multiplier*s.dry_base**(j-s.dry_allowed_length))));
      }
      for (const [id,penalty] of penalties) p[id]-=penalty;
    }
    let best=0, sum=0, ss=0, finite=0;
    for (let i=0;i<VOCAB;i++) {
      if (p[i]===-Infinity) continue;
      if (!Number.isFinite(p[i])) throw Error("Non-finite model output");
      if (p[i]>p[best]) best=i;
      if (s.top_n_sigma>0) { sum+=p[i]; ss+=p[i]*p[i]; finite++; }
    }
    if (!Number.isFinite(p[best])) throw Error("Empty distribution");
    if (!s.temperature || s.top_k===1 || !s.top_p) return best;

    const peak=p[best], low=s.top_n_sigma>0
      ? peak-s.top_n_sigma*Math.sqrt(Math.max(0,ss/finite-(sum/finite)**2)) : -Infinity;
    let total=0, entropy=0;
    for(let i=0;i<VOCAB;i++) {
      const mass = p[i]<low ? 0 : Math.exp((p[i]-peak)/s.temperature);
      total+=mass; p[i]=mass;
      if (s.eta>0 && mass) entropy-=mass*Math.log(mass);
    }
    const threshold=Math.max(s.min_p,Math.min(s.eta*total,Math.sqrt(s.eta)*Math.exp(-entropy/total)));
    // Sort doubles natively only when a rank cutoff applies. Resolve ties by ID.
    let cutoff=threshold, ties=VOCAB, mass=total;
    if (s.top_k || s.top_p<1 || threshold>0) {
      ordered.set(p); ordered.sort();
      mass=0; ties=0;
      for (let j=0;j<(s.top_k||VOCAB);j++) {
        const value=ordered[VOCAB-1-j];
        if (j>0 && (mass>=s.top_p*total || value<threshold || value===0)) break;
        ties=value===cutoff ? ties+1 : 1; cutoff=value; mass+=value;
      }
    }
    state=(Math.imul(state,1664525)+1013904223)>>>0;
    let target=mass*(state/4294967296);
    for(let i=0;i<VOCAB;i++) {
      if (p[i]<cutoff || (p[i]===cutoff && --ties<0)) continue;
      if ((target-=p[i])<0) return i;
    }
    return best;
  };
}

function alternatives(raw: Float32Array, limit:number, codec:Codec) {
  const top:number[]=[];
  if (limit) for (let i=0;i<VOCAB;i++) {
    if (top.length===limit && raw[top[limit-1]]>=raw[i]) continue;
    let t=top.length;
    while (t>0 && raw[top[t-1]]<raw[i]) t--;
    top.splice(t,0,i);
    if (top.length>limit) top.pop();
  }
  return Object.fromEntries(top.map(id=>[codec.decode([id],false),Math.max(Math.log(1e-30), raw[id])]));
}

type Job = RequestData & { steps:number; tokens:number; start:number };
const write=(item:unknown)=>process.stdout.write("data: "+JSON.stringify(item)+"\n\n");
function complete(job: Job, tok: Codec, forward:(ids:Int32Array, n:number, raw:Float32Array)=>void) {
  const id="cmpl-"+crypto.randomUUID().replaceAll("-","").slice(0,16);
  const base={id, object:"text_completion",created:Math.floor(Date.now()/1000),model:job.model};
  const start=performance.now(), prompt=tok.encode([job.prompt])[0], ids=new Int32Array(CONTEXT);
  const n=Math.min(prompt.length,CONTEXT-1), max=Math.min(job.max,CONTEXT-n);
  ids.set(prompt.subarray(-n));
  const pick=sampler(job,tok), raw=new Float32Array(VOCAB), decoder=new TextDecoder(), out:number[]=[];
  const tokens:string[]=[],token_logprobs:number[]=[],top_logprobs:Record<string,number>[]=[];
  let finish:string|null=null, first=0, pending="";
  for(let i=0;i<max;i++) {
    const len=n+i;
    forward(ids,len,raw);
    const choice=pick(raw,ids.subarray(0,len),out);
    ids[len]=choice; out.push(choice);
    if (!i) first=performance.now();
    finish=choice===0?"stop":i===max-1?"length":job.s.stop_loops && looping(out)?"loop":null;
    pending+=decoder.decode(tok.tokenBytes(choice),{stream:!finish});
    let cut=pending.length;
    for (const stop of job.stop) {
      const at=pending.indexOf(stop);
      if (at>=0) { finish="stop";cut=Math.min(cut,at); }
    }
    if (!finish) for (const stop of job.stop) {
      // Avoid emitting part of a stop sequence split across several tokens.
      for (let k=Math.min(stop.length-1,pending.length);k>0;k--) {
        if (pending.endsWith(stop.slice(0,k))) {cut=Math.min(cut,pending.length-k);break;}
      }
    }
    const text=pending.slice(0,cut);
    pending=pending.slice(cut);
    const lp=Math.max(Math.log(1e-30),raw[choice]);
    const top=job.want===null?null:alternatives(raw, job.want, tok);
    if (job.stream) {
      const logprobs=top ? {tokens:[text],token_logprobs:[lp],top_logprobs:[top]} : null;
      write({...base,choices:[{index:0,text,finish_reason:finish,logprobs}]});
    } else {
      tokens.push(text);
      if (top) { token_logprobs.push(lp); top_logprobs.push(top); }
    }
    if (finish) break;
  }
  const usage={prompt_tokens:prompt.length,completion_tokens:out.length,total_tokens:prompt.length+out.length};
  const timing={first_token_ms:Math.round(first+performance.timeOrigin-job.start),
    prompt_tokens_per_s:Math.round(n*1000/Math.max(.001,first-start)),
    tokens_per_s:out.length<2 ? null : Math.round((out.length-1)*1e4/Math.max(.001,performance.now()-first))/10};
  if (job.stream) {
    write({...base,choices:[],usage,timing});
    process.stdout.write("data: [DONE]\n\n");
  } else {
    const logprobs=job.want===null ? null : {tokens,token_logprobs,top_logprobs};
    console.log(JSON.stringify({...base,choices:[{index:0,text:tokens.join(""),finish_reason:finish,logprobs}],usage,timing}));
  }
}

// The worker process owns the CUDA context only for a single request.
// Termination on abort also releases GPU allocations and the shared trial lock.
if (import.meta.main) {
  const job: Job = await Bun.stdin.json();
  try {
    const tok: Codec = await import(join(process.cwd(),"prep","tokenizer.mjs"));
    const {symbols: gpu}=dlopen(process.env.CH_LIB??join(process.cwd(),"lib","libchcuda.so"),{
      ch_init:{args:[F.i32],returns:F.i32},
      ch_restore:{args:[F.ptr,F.u64],returns:F.i32},
      ch_logits:{args:[F.ptr,F.i32,F.ptr],returns:F.i32},
      ch_close:{args:[],returns:F.i32},
    });
    if (gpu.ch_init(2)) throw Error("Cannot load this champion");
    try {
      const state=new BigUint64Array(5);
      if (gpu.ch_restore(ptr(state),5n) || Number(state[0])!==job.steps || Number(state[2])!==job.tokens)
        throw Error("Checkpoint and results.tsv disagree");
      complete(job,tok,(ids,n,raw)=>{
        if (gpu.ch_logits(ptr(ids),n,ptr(raw))) throw Error("CUDA inference failed");
      });
    } finally { gpu.ch_close(); }
  } catch (e) {
    const details={error:{type:"server_error",message:e instanceof Error?e.message:"Generation failed"}};
    if (job.stream) write(details);
    else console.log(JSON.stringify(details));
    process.exitCode=1;
  }
}
