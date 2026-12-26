// Cold path for V4. The online reader never reaches the network or the tokenizer.
import {strict as check} from "node:assert";
import {join} from "node:path";
import {existsSync as exists,lstatSync,readFileSync as read,writeFileSync as write,renameSync,unlinkSync,mkdirSync,statSync,
        openSync,closeSync,writeSync,readSync,fsyncSync,readdirSync,rmSync,copyFileSync} from "node:fs";
import {pools,revisions,readRows,extract,netloc,chars,blocker,pack,library,phases,width,validationFiles} from "./build.mjs";
import {decode,encode,trim} from "./tokenizer.mjs";

const names=Object.keys(pools).sort(), training=phases.slice(1);
const hold="data/train",dest="data/v4",cache=".cache/v4",stage="data/.v4-incoming";
const words=1<<25;
const hash=bytes=>Bun.hash.xxHash64(bytes)||1n;

function ids16(b){check(b.length%2===0);return new Uint16Array(b.buffer,b.byteOffset,b.length/2)}
export function *segments(ids,span){
  for(let i=0;i<ids.length;i+=span){
    const row=ids.subarray(i,i+span);
    for(let j=0;j<row.length;){
      if(row[j]===3){while(j<row.length&&row[j]!==4)j++;j++;continue}
      if(row[j]<16){j++;continue}
      const a=j;while(j<row.length&&row[j]>=16)j++;
      yield row.subarray(a,j);
    }
  }
}

export function guard(native,includeTasks=true){
  const table=new BigUint64Array(1<<22);
  const documents=new Set();
  const index=includeTasks?blocker(native,words):null;
  const overlap=(tokens,insert=false)=>{
    const result=native.prep_guard(tokens,tokens.length,+insert,table,table.length);
    check(result===1||result===2,"invalid or full validation passage index");
    return result===2;
  };
  let row=0;
  if(index)for(const f of validationFiles()){
    for(const line of read(f,"utf8").trimEnd().split("\n"))index(JSON.parse(line),++row);
  }
  for(const name of names){
    const val=ids16(read(join(hold,name,"val.bin")));
    check.equal(val.length,32*2049);
    overlap(val,true);
    for(const tokens of segments(val,2049)){
      documents.add(hash(tokens));
      if(index)index(decode(tokens),++row);
    }
  }
  return {text:index,tokens:t=>overlap(t)||documents.has(hash(t)),overlap,documents};
}

// Capacity in actual content targets, before loss weighting. Give each active
// source its own row reserve. The mixed-width pilot used 5.1B slots in phase 2.
export const supply=[10_400_000_000,6_550_000_000,2_200_000_000,1_000_000_000];
const loader=read("native/data.cu","utf8");
const streams=JSON.parse("["+loader.match(/\*Name\[.*?\]\s*=\s*\{([^;]*)\}/)[1]+"]");
const mix=Array.from(loader.match(/Mix\[[^;]*?=\s*\{([^;]*)\}/)[1].matchAll(/\{([^}]+)\}/g),m=>m[1].split(",").map(Number));
check.deepEqual(streams.toSorted(),names);
check.equal(mix.length,3);
export function quota(name,phase){
  const p=training.indexOf(phase),i=streams.indexOf(name);
  check(p>=0&&i>=0);
  const row=mix[Math.min(p,2)];
  return Math.ceil(supply[p]*(row[i]??0)/row.reduce((a,b)=>a+b));
}

export function targets(ids,phase){
  const stride=phase==="bag"?8:1,span=2049*stride;
  check(ids.length%span===0);
  let n=0;
  for(let offset=0;offset<ids.length;offset+=span){
    let meta=false;
    for(let pos=0;pos<span;pos+=stride){
      let bos=false;
      for(let k=0;k<stride;k++){
        const x=ids[offset+pos+k];
        if(x===0)bos=true;
        if(x===3)meta=true;
        if(pos>0&&x>=16&&!meta&&!(stride>1&&bos))n++;
        if(x===4)meta=false;
      }
    }
  }
  return n;
}

// Full public revision listings are small. Recover the same immutable source
// order from the pin and format, never resume by consuming a moving branch.
export function order(name,listing){
  const [repo,format,,pinned]=pools[name];
  const prefix=f=>f.slice(0,1+f.lastIndexOf("/"));
  const starts=name==="dclm"?["global-shard_"]:name==="reason_omi2"?["data/train-"]:
    name==="tpt"?["math-thinking-qwen/math_qwen_no_think_dataset_filtered."]:
    format==="message"?["data/"+pinned[0].split("/")[1].split("-")[0]+"-"]:
    [...new Set(pinned.map(prefix))];
  const allowed=f=>starts.some(s=>f.startsWith(s))&&
    f.endsWith(name==="dclm"?".jsonl.zst":".parquet")&&!f.includes("..");
  const files=new Map(listing.filter(([f])=>allowed(f)));
  for(const f of pinned)check(files.has(f),"missing pinned file "+name+" "+f);
  // An original single-file source shares a container across splits. It gets
  // the same document, text and token exclusion checks as every other source.
  const first=pinned.length===1?pinned:pinned.slice(1);
  const extra=[...files.keys()].filter(f=>!pinned.includes(f)).sort();
  return [...first,...extra].map(f=>{
    const n=files.get(f);
    check(Number.isSafeInteger(n)&&n>0);
    return {f,n,url:"https://huggingface.co/datasets/"+repo+"/resolve/"+revisions[repo]+"/"+f};
  });
}

async function list(name){
  const repo=pools[name][0],pin=revisions[repo],catalog=cache+"/catalog/"+pin;
  if(!exists(catalog)){
    const r=await fetch("https://huggingface.co/api/datasets/"+repo+"/revision/"+pin+"?blobs=true",{signal:AbortSignal.timeout(60000)});
    check(r.ok,"listing unavailable for "+repo+" ("+r.status+")");
    const j=await r.json();
    check.equal(j.sha,pin);
    write(catalog+".part",JSON.stringify(j.siblings.map(f=>[f.rfilename,f.size])));
    renameSync(catalog+".part",catalog);
  }
  return order(name,JSON.parse(read(catalog,"utf8")));
}

// Stage one bounded upstream file at a time and prefetch its successor.
// A failed fetch never substitutes a source, restarts a cursor or emits a row.
async function fetchFile(file,path){
  const temp=path+".part";
  if(exists(path)){check.equal(statSync(path).size,file.n);return;}
  for(let attempt=0;attempt<6;attempt++){
    const p=Bun.spawn(["curl","-fsSL","--proto","=https","--proto-redir","=https","--connect-timeout","18","--max-time","600",
      "-o",temp,file.url+"?download=true&attempt="+attempt],{stdout:"ignore",stderr:"pipe"});
    const err=await p.stderr.text();
    if(await p.exited===0&&statSync(temp).size===file.n){
      renameSync(temp,path);return;
    }
    if(exists(temp))unlinkSync(temp);
    console.warn("retry",path,attempt,err.slice(0,150));
    await Bun.sleep(1500*(attempt+1)**2);
  }
  throw Error("Could not retrieve complete shard "+file.f);
}
async function* upstream(name) {
  const files=await list(name),format=pools[name][1],filePath=i=>cache+"/inbox/"+name+"_"+i;
  let ahead;
  function start(i){return fetchFile(files[i],filePath(i)).then(()=>null,e=>e)}
  try{
    ahead=start(0);
    for(let i=0;i<files.length;i++){
      const err=await ahead; if(err)throw err;
      ahead=undefined;
      const path=filePath(i),file=Bun.file(path);
      // Keep a small lookahead while fetch and CPU packing overlap.
      if(i+1<files.length)ahead=start(i+1);
      console.log("shard",name,i,files[i].f);
      const buf={byteLength:file.size,slice:(a,b)=>file.slice(a,b).arrayBuffer()};
      for await(const row of readRows(buf,files[i].f,format)){
        const doc=extract(row,format);
        if(!doc)continue;
        check.equal(typeof doc,"string");
        const n=chars(doc);
        if(n>40&&n<200000)yield {doc,host:netloc(row.url)};
      }
      unlinkSync(path);
      Bun.gc(false);
    }
  }finally{if(ahead)await ahead}
}

// The scratch index only lives through preparation. A single ordered acceptor
// handles all pools and phases. A retry replays completed sources' accepted
// token sequences in the same order, including unused bin candidates.
function unique(size=1<<27){
  const keys=new BigUint64Array(size);
  let used=0;
  return k=>{
    let i=Number(k&BigInt(size-1));
    while(keys[i]!==0n&&keys[i]!==k)i=(i+1)&(size-1);
    if(keys[i]===k)return false;
    check(++used<.85*size,"training uniqueness index full");
    keys[i]=k;
    return true;
  };
}
function put(fd,bytes){
  const b=Buffer.from(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  let n=0;
  while(n<b.length){
    const written=writeSync(fd,b,n,b.length-n);
    check(written>0);n+=written;
  }
}

async function fill(input,native,filter,accept,name,phase,folder,state){
  const span=width(phase),tagged=phase!=="decay",wanted=quota(name,phase);
  const fd=openSync(folder+"/"+phase+".bin","wx");
  let count=0,rows=0,excluded=0,duplicate=0,seen=0;
  try{
    while(count<wanted){
      const num=Math.min(8192/(phase==="bag"?8:1),Math.max(1,Math.ceil((wanted-count)/span)));
      const parts=[];
      let length=0;
      while(length<num*span){
        const chunk=[];
        let chars=0;
        while(chars<1200000&&chunk.length<1024){
          const {value,done}=await input.next();
          if(done){check(chunk.length,name+" exhausted at "+phase+" "+count+"/"+wanted);break;}
          seen++;
          if(filter.text(value.doc)){excluded++;continue}
          chunk.push(value);chars+=value.doc.length;
          if(length+Math.floor(chars/5)>=num*span)break;
        }
        const ids=encode(chunk.map(x=>x.doc));
        const tags=tagged?encode(chunk.map(x=>trim(name+" "+x.host))):[];
        for(let i=0;i<ids.length;i++){
          const body=ids[i].subarray(1);
          if(!body.length||filter.tokens(body)){excluded++;continue;}
          if(!accept(body)){duplicate++;continue;}
          const prefix=tagged?Uint16Array.of(0,3,...tags[i].subarray(1),4):Uint16Array.of(0);
          const step=span-prefix.length;
          check(step>0);
          for(let j=0;j<body.length;j+=step){
            const part=body.subarray(j,j+step);
            if(step<body.length&&(filter.tokens(part)||!accept(part))){duplicate++;continue;}
            const piece=new Uint16Array(prefix.length+part.length);
            piece.set(prefix);piece.set(part,prefix.length);
            parts.push(piece);length+=piece.length;
          }
        }
      }
      const output=pack(native,parts,state,phase,num);
      check(!filter.overlap(output),"validation overlap after packing");
      const good=targets(output,phase);check(good>0,"no usable text");
      put(fd,output);rows+=num;count+=good;
      console.log("pack",name,phase,count,wanted,rows,seen,excluded,duplicate,Math.round(performance.now()/1000));
    }
    fsyncSync(fd);
  }finally{closeSync(fd)}
  return count;
}

export async function prepare(){
  check(!exists(dest),"V4 already installed");
  for(const p of [stage,cache+"/inbox",cache+"/catalog",cache+"/resume"])mkdirSync(p,{recursive:true});
  const lib=library(),native=lib.symbols;
  const filter=guard(native),add=unique();
  // Work through scarce subsets first so shortages fail early.
  const keys=["nemo_gen","reason_web","reason_omi2","nemo_mc","nemo_fact",...names.filter(k=>!k.startsWith("nemo_")&&!["reason_web","reason_omi2"].includes(k))];
  check.equal(new Set(keys).size,names.length);
  try{
    for(const name of keys){
      const folder=join(stage,name),partial=folder+".partial",log=cache+"/resume/"+name;
      if(exists(folder)){
        const ids=read(log);
        check(ids.length>0&&ids.length%8===0);
        const values=new BigUint64Array(ids.buffer,ids.byteOffset,ids.length/8);
        for(const key of values)check(add(key),"invalid checkpointed index");
        console.log("resume",name,values.length);continue;
      }
      rmSync(partial,{recursive:true,force:true});mkdirSync(partial);
      const ledger=openSync(log,"w"),batch=new BigUint64Array(65536);
      let n=0,used=0;
      const flush=()=>{put(ledger,batch.subarray(0,n));n=0};
      const accept=ids=>{
        const key=hash(ids);
        if(!add(key))return false;
        batch[n++]=key;if(n===batch.length)flush();
        return true;
      };
      const docs=upstream(name),state=new BigUint64Array(4);
      try{
        copyFileSync(join(hold,name,"val.bin"),join(partial,"val.bin"));
        for(const ph of training)if(quota(name,ph)>0)used+=await fill(docs,native,filter,accept,name,ph,partial,state);
        flush();fsyncSync(ledger);
      }finally{closeSync(ledger);await docs.return()}
      renameSync(partial,folder);
      for(const f of readdirSync(cache+"/inbox"))if(f.startsWith(name+"_")&&/^\d+(\.part)?$/.test(f.slice(name.length+1)))unlinkSync(cache+"/inbox/"+f);
      console.log("ready",name,used,Math.round(performance.now()/1000));Bun.gc(true);
    }
  }finally{lib.close()}
}


// Validate the exact scored rows and targets, not just a directory name or
// file length. Only the first twenty CVE3 groups are validation text.
export function verifyHoldout(folder){
  const b=read("data/eval.bin"),u=new Uint32Array(b.buffer,b.byteOffset,b.byteLength/4);
  check(u[0]===0x33455643&&u[1]===46,"invalid evaluation header");
  let offset=2,scored=0;
  for(const name of names){
    const raw=read(join(folder,name,"val.bin")),ids=ids16(raw);
    check(raw.equals(read(join(hold,name,"val.bin"))),"changed holdout "+name);
    check(ids.length===32*2049&&u[offset+1]===32);
    const packs=u[offset+2];offset+=6;
    let start=0;
    for(let k=0;k<packs;k++){
      const [n,docs,num,count]=u.subarray(offset,offset+4);offset+=4;
      check(n===count*2048&&count>0&&count<=8);
      const t=new Uint16Array(b.buffer,b.byteOffset+offset*4,n+num);
      offset+=((n+num+1)>>1)+docs+1;
      let idx=0;
      for(let row=0;row<count;row++){
        let tag=0;
        for(let i=0;i<=2048;i++){
          const id=ids[(start+row)*2049+i];
          if(i<2048)check(t[row*2048+i]===id,"wrong evaluation input "+name);
          tag+=(id===3)-(id===4);
          if(!i||tag>0||id===4||id===2)continue;
          check(u[offset+idx]===row*2048+i-1&&t[n+idx]===id,"wrong validation target "+name);
          idx++;
        }
      }
      check.equal(idx,num);start+=count;scored+=num;
      offset+=num+3*count;
    }
    check.equal(start,32);
  }
  return scored;
}

// Read at most 8 MiB at a time even when a stream is several GiB.
function *blocks(path,span){
  const fd=openSync(path,"r");
  try{
    check(lstatSync(path).isFile(),"stream must be a regular file");
    const size=statSync(path).size;
    check(size>0&&size%(span*2)===0,"missing or truncated rows in "+path);
    const chunk=Buffer.alloc(2*span*Math.floor((4<<20)/span));
    for(let off=0;off<size;){
      const n=Math.min(size-off,chunk.length);
      let pos=0;
      while(pos<n){
        const r=readSync(fd,chunk,pos,n-pos,null);
        check(r>0,"short read in "+path);pos+=r;
      }
      yield ids16(chunk.subarray(0,n));
      off+=n;
    }
  }finally{closeSync(fd)}
}

export function audit(folder,only=names){
  const full=only===names;
  if(full)check.deepEqual(readdirSync(folder).sort(),names);
  const scored=verifyHoldout(full?folder:hold);
  const lib=library(),exclude=guard(lib.symbols,false),accept=unique();
  const summary={scored,files:0,slots:0,text:0,pieces:0,phases:[0,0,0,0]};
  try{
    for(const name of only){
      const root=join(folder,name);
      const expected=["val.bin"];
      check(read(join(root,"val.bin")).equals(read(join(hold,name,"val.bin"))));
      for(const [i,ph] of training.entries()){
        const limit=quota(name,ph);
        if(!limit)continue;
        expected.push(ph+".bin");
        const path=join(root,ph+".bin"),span=width(ph);
        let text=0;
        for(const ids of blocks(path,span)){
          check(!exclude.overlap(ids),"validation passage found in "+path);
          for(let k=0;k<ids.length;k+=span)check(ids[k]===0,"invalid row boundary in "+path);
          for(const s of segments(ids,span)){
            const k=hash(s);
            check(!exclude.documents.has(k),"held-out document in "+path);
            check(accept(k),"duplicate segment in "+path);
            summary.pieces++;
          }
          text+=targets(ids,ph);
          summary.slots+=ids.length/2049*2048;
        }
        check(text>=limit,"short source "+path+" "+text+"/"+limit);
        summary.text+=text;summary.phases[i]+=text;summary.files++;
      }
      check.deepEqual(readdirSync(root).sort(),expected.sort());
      console.log("verified",name,summary.text);
    }
    if(full)check(summary.text>=20_000_000_000&&summary.files===72,"incomplete release");
    return summary;
  }finally{lib.close()}
}

// Only the complete, audited directory can become a training input. A failed
// or interrupted seal is invisible to the trial runner until its atomic rename.
async function install(){
  verifyHoldout(hold);
  if(!exists(dest))await prepare();
  const dir=exists(dest)?dest:stage;
  const summary=audit(dir);
  console.log("V4 full stream scan",JSON.stringify(summary));
  const probe=process.env.CH_STREAM_CHECK;
  check(probe,"use make stream to build the native sampler check");
  // An envelope above every observed single-5090 phase length. The training
  // reader still enforces the exact bounds on every draw.
  const result=Bun.spawnSync([probe,dir,"3600","9000","5500","2000"],{stdout:"inherit",stderr:"inherit"});
  check.equal(result.exitCode,0,"V4 sampler verification failed");
  if(dir===stage)renameSync(stage,dest);
  const {lockInputs}=await import("../dashboard/src/trial.ts");
  lockInputs(process.cwd(),process.cwd());
  rmSync(cache+"/resume",{recursive:true,force:true});
  console.log("V4 ready. No training was started.");
}
if(import.meta.main){
  const arg=process.argv.slice(2);
  check.equal(arg.length,1,"use --prepare or --audit");
  if(arg[0]==="--prepare")await install();
  else if(arg[0]==="--audit")console.log(JSON.stringify(audit(dest)));
  else throw Error("expected --prepare or --audit");
}
