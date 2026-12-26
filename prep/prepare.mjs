// One-time conversion of the fixed 20-source validation split and full diagnostic tasks.
// Run from the checkout with the project's Bun. The trainer only reads the binary.
import { closeSync, openSync, readFileSync, readdirSync, renameSync, writeSync, unlinkSync } from "node:fs";
import { strict as check } from "node:assert";
import { encode, decode, trim, nbytes } from "./tokenizer.mjs";

const bundle = "data/eval_bundle";
const text = p => readFileSync(p, "utf8");
const jsonl = path => text(bundle + "/eval_data/" + path).trimEnd().split("\n").map(s => JSON.parse(s));
function decodedBytes(ids){
  return Buffer.byteLength(decode(ids));
}

// Same integer seeding, getrandbits rejection, shuffle and ordered sample as random.Random.
function random(seed) {
  const mt=new Uint32Array(624);
  mt[0]=19650218;
  for(let i=1;i<624;i++) mt[i]=Math.imul(mt[i-1]^(mt[i-1]>>>30),1812433253)+i;
  let i=1;
  for(const [steps,mult,first] of [[624,1664525,true],[623,1566083941,false]]) {
    for(let j=0;j<steps;j++){
      mt[i]=(mt[i]^Math.imul(mt[i-1]^(mt[i-1]>>>30),mult))+(first?seed:-i);
      if(++i===624) {mt[0]=mt[623];i=1;}
    }
  }
  mt[0]=0x80000000; i=624;
  function word() {
    if(i===624){
      for(i=0;i<624;i++){
        const v=(mt[i]&0x80000000)|(mt[(i+1)%624]&0x7fffffff);
        mt[i]=mt[(i+397)%624]^(v>>>1)^((v&1)?0x9908b0df:0);
      }
      i=0;
    }
    let y=mt[i++];
    y^=y>>>11; y^=(y<<7)&0x9d2c5680; y^=(y<<15)&0xefc60000; y^=y>>>18;
    return y>>>0;
  }
  function below(n) {
    let r;
    do { r=word()>>>Math.clz32(n); } while (r>=n);
    return r;
  }
  return {word,below};
}
function shuffle(data){
  const rng=random(1337);
  for(let i=data.length-1;i>0;--i){
    const j=rng.below(i+1);
    [data[i],data[j]]=[data[j],data[i]];
  }
  return data;
}
function picks(n,i,k) {
  if(!k) return [];
  const rng=random(1234+i), count=n-1, chosen=[];
  if(count<=21+(k>5?4**Math.ceil(Math.log(3*k)/Math.log(4)):0)){
    const pool=Array.from({length:count},(_,x)=>x);
    for(let t=0;t<k;t++){
      const j=rng.below(count-t); chosen.push(pool[j]);pool[j]=pool[count-t-1];
    }
  } else {
    while(chosen.length<k){const j=rng.below(count);if(!chosen.includes(j))chosen.push(j);}
  }
  return chosen.map(j=>j+(j>=i?1:0));
}
check.equal(random(0).word(),3626764237);
check.equal(random(1234).word(),4150886329);
check.deepEqual(shuffle([0,1,2,3,4,5,6,7,8,9]),[0,3,7,2,1,6,4,5,8,9]);

const VAL=0, CHOICE=1, EXACT=2, BPB=3;
const cap=16384, stats={packs:0,n:0,ndoc:0,nscore:0,max_len:0,tokens:0,targets:0,documents:0,examples:0,groups:0};
let fd, cursor=0;
function write(a,at=cursor) {
  const n=writeSync(fd,a,0,a.byteLength,at);
  check.equal(n,a.byteLength); if(at===cursor)cursor+=n;
}
function group(kind,n,baseline=0) {
  const here=cursor, h=Buffer.alloc(24);
  write(h);
  let packs=0,bytes=0,items=0;
  let tok=[], cu=[0], rows=[],targets=[],segments=[];
  function flush() {
    if(!tok.length) return;
    const size=cu.at(-1), nt=targets.length;
    const words=new Uint32Array(4+((size+nt+1)>>1)+cu.length+nt+segments.length);
    words.set([size,tok.length,nt,segments.length/3]);
    const u=new Uint16Array(words.buffer,16);
    let p=0;
    for(const doc of tok){u.set(doc,p);p+=doc.length;}
    u.set(targets,p);
    let pos=4+((size+nt+1)>>1);
    words.set(cu,pos); pos+=cu.length;
    words.set(rows,pos); pos+=nt;
    words.set(segments,pos);
    write(words);
    packs++;stats.packs++;
    stats.n=Math.max(stats.n,size); stats.ndoc=Math.max(stats.ndoc,tok.length);
    stats.nscore=Math.max(stats.nscore,nt);stats.tokens+=size; stats.targets+=nt;stats.documents+=tok.length;
    tok=[];cu=[0];targets=[];rows=[];segments=[];
  }
  function document(t) {
    if(cu.at(-1)+t.length>cap) flush();
    const at=cu.at(-1);tok.push(t);cu.push(at+t.length);
    stats.max_len=Math.max(stats.max_len,t.length);
    return at;
  }
  return {
    val(x,y,starts) {
      if(cu.at(-1)+x.length>cap)flush();
      const base=cu.at(-1), before=targets.length;
      for(let i=0;i<starts.length;i++)document(x.subarray(starts[i],starts[i+1]));
      for(let i=0;i<y.length;i++) if(y[i]>=0){
        targets.push(y[i]); rows.push(base+i); bytes+=nbytes[y[i]];
      }
      check(targets.length>before);
      segments.push(targets.length-before,1,0);
      items++;
    },
    add(options,starts,gold=0,oneDoc=false,nb=0) {
      let base;
      for(let i=0;i<options.length;++i){
        const t=options[i],s=starts[i];
        check(s>=1&&s<=t.length);
        if(!oneDoc||!i)base=document(t);
        for(let j=s;j<t.length;j++){rows.push(base+j-1);targets.push(t[j]);}
        segments.push(t.length-s,i===0?options.length:0,gold);
      }
      bytes+=nb;
      items++;
    },
    finish() {
      flush(); check.equal(items,n);
      h.writeUInt32LE(kind,0);h.writeUInt32LE(items,4);h.writeUInt32LE(packs,8);h.writeUInt32LE(bytes,12);
      h.writeDoubleLE(baseline,16);
      write(h,here);
      stats.examples+=items;stats.groups++;
      return bytes;
    }
  };
}

function validation() {
  const sources=readdirSync("data/train").sort();
  check.equal(sources.length,20);
  let bytes=0, bosTargets=0, count=0;
  for(const name of sources) {
    const file=readFileSync("data/train/"+name+"/val.bin");
    check.equal(file.byteLength,32*2049*2);
    const ids=new Uint16Array(file.buffer,file.byteOffset,file.byteLength/2);
    const g=group(VAL,32);
    for(let row=0;row<32;row++) {
      const r=ids.subarray(row*2049,(row+1)*2049), y=new Int32Array(2048), starts=[0];
      let meta=0;
      for(let i=0;i<r.length;++i) {
        const tag=r[i]; meta+=(tag===3)-(tag===4);
        if(i===0)continue;
        y[i-1]=meta>0||tag===4||tag===2?-1:tag;
        if(tag===0&&i<2048)starts.push(i);
        if(y[i-1]===0)bosTargets++;
        if(y[i-1]>=0)count++;
      }
      g.val(r.subarray(0,2048),y,starts);
    }
    bytes+=g.finish();
  }
  console.log('validation',sources.length*32,'rows',count,'targets',bosTargets,'BOS',bytes,'bytes');
}
function shared(tokens,reverse=false) {
  const n=Math.min(...tokens.map(t=>t.length));
  for(let j=0;j<n;j++) {
    const v=tokens[0][reverse?tokens[0].length-1-j:j];
    for(let k=1;k<tokens.length;k++){
      const t=tokens[k];
      if(t[reverse?t.length-1-j:j]!==v)return j;
    }
  }
  return n;
}

function core() {
  const tasks=Bun.YAML.parse(text(bundle+"/core.yaml")).icl_tasks;
  const base=new Map(text(bundle+"/eval_meta_data.csv").split("\n").map(l=>{const a=l.split(",");return [a[0],Number(a[5])*0.01];}));
  check.equal(new Set(tasks.map(t=>t.label)).size,22);
  let questions=0;
  for(const task of tasks) {
    const data=shuffle(jsonl(task.dataset_uri)), k=task.num_fewshot[0], sep=task.continuation_delimiter??" ";
    const lm=task.icl_task_type==="language_modeling", right=task.icl_task_type==="schema";
    check(lm||right||task.icl_task_type==="multiple_choice");
    const strings=d=>{
      if(lm){const p=trim(d.context)+sep;return [trim(p),p+d.continuation];}
      if(right)return d.context_options.map(c=>c+sep+d.continuation);
      return d.choices.map(c=>d.query+sep+c);
    };
    const baseScore=base.get(task.label);
    check(Number.isFinite(baseScore)&&baseScore>=0&&baseScore<1);
    const g=group(lm?EXACT:CHOICE,data.length,baseScore);
    const demos=k?encode(data.map(d=>strings(d)[lm?1:d.gold]+"\n\n")).map(t=>t.subarray(1)):[];
    for(let lo=0;lo<data.length;lo+=512) {
      const qs=data.slice(lo,lo+512).map(strings), enc=encode(qs.flat());
      let pos=0;
      for(let a=0;a<qs.length;a++){
        const i=lo+a, prefix=picks(data.length,i,k).map(j=>demos[j]);
        const off=1+prefix.reduce((s,x)=>s+x.length,0);
        let toks=qs[a].map(()=>enc[pos++].subarray(1));
        let start;
        if(lm) {
          check(toks[0].length<toks[1].length&&shared(toks)===toks[0].length);
          start=[toks[0].length];toks=[toks[1]];
        } else {
          const m=shared(toks,right);
          start=toks.map(t=>right?t.length-m:m);
        }
        const one=!lm&&!right&&toks.every((x,j)=>x.length===start[j]+1);
        const docs=toks.map(t=>{
          const seq=new Uint16Array(off+t.length);let p=1;
          for(const demo of prefix){seq.set(demo,p);p+=demo.length;}
          seq.set(t,off);return seq;
        });
        g.add(docs,start.map(s=>s+off),lm?0:data[i].gold,one);
      }
    }
    g.finish();questions+=data.length;
    console.log('task',stats.groups-20,'questions',data.length,'total token positions',stats.tokens,'max_len',stats.max_len);
  }
  check.equal(questions,91037);
}
function extra() {
  const mmlu=shuffle(jsonl("world_knowledge/mmlu.jsonl")).slice(0,1000);
  const g=group(BPB,1000);
  for(let i=0;i<mmlu.length;i+=128) {
    const qs=mmlu.slice(i,i+128).map(d=>{
      const parts=d.query.split("\nChoices\n");check.equal(parts.length,2);
      return parts[1].split("\n").map(c=>parts[0]+"\nAnswer: "+[...c].slice(3).join(""));
    });
    const enc=encode(qs.flat());
    let j=0;
    for(let k=0;k<qs.length;k++) {
      const toks=qs[k].map(()=>enc[j++]), start=shared(toks), t=toks[mmlu[i+k].gold];
      const cut=Math.max(t.length-4096,0);
      g.add([t.subarray(cut)],[start-cut],0,false,decodedBytes(t.subarray(start)));
    }
  }
  g.finish();
  function bpb(data,pair) {
    const rows=data.map(pair), ids=encode(rows.map(([p,c])=>p+c));
    const q=group(BPB,rows.length);
    for(let i=0;i<ids.length;++i) {
      // A token beginning inside a UTF-8 character belongs to that character.
      // The prefix boundary is a complete text offset, so byte comparison is exact.
      const t=ids[i], boundary=Buffer.byteLength(rows[i][0]);
      let at=0,s=1;
      while(at<boundary&&s<t.length)at+=nbytes[t[s++]];
      check(s<t.length);
      const cut=Math.max(t.length-4096,0);
      q.add([t.subarray(cut)],[s-cut],0,false,decodedBytes(t.subarray(s)));
    }
    q.finish();
  }
  const gsm=shuffle(jsonl("symbolic_problem_solving/gsm8k.jsonl")).slice(0,500);
  const math=shuffle(jsonl("symbolic_problem_solving/math.jsonl")).slice(0,500);
  check.equal(gsm.length,500);check.equal(math.length,500);
  bpb(gsm,d=>["Question: "+d.context+"\nAnswer: "," "+d.chain_of_thought+"\n#### "+d.answer]);
  bpb(math,d=>["Problem: "+d.context+"\nSolution: "," "+d.chain_of_thought]);
  const human=jsonl("programming/human_eval.jsonl");check.equal(human.length,164);
  bpb(human,d=>[d.prompt,d.canonical_solution]);
}
export { text, bundle };
if (import.meta.main) {
  const path=process.argv[2];
  check(path,"pass an output path");
  const tmp=path+".tmp."+process.pid;
  fd=openSync(tmp,"wx",0o600);
  try{
    write(Uint32Array.of(0x33455643,46));
    validation();core();extra();
    check.equal(stats.groups,46);
    check.equal(stats.examples,640+91037+1000+500+500+164);
    console.log("packed",JSON.stringify(stats),cursor,"bytes");
    closeSync(fd); renameSync(tmp,path);
  }catch(err){try{closeSync(fd);unlinkSync(tmp);}catch{}throw err;}
}

