import {test,expect} from "bun:test";
import {readFileSync as read, writeFileSync as write, mkdirSync,mkdtempSync,rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {library,pools,phases} from "./build.mjs";
import {guard,order,quota,segments,supply,targets,verifyHoldout} from "./stream.mjs";

test("every active source and phase has a reserve from the native mix",()=>{
  const names=Object.keys(pools);
  expect(names.length).toBe(20);
  const totals=phases.slice(1).map((ph,i)=>{
    let n=0;
    for(const name of names){
      const tokens=quota(name,ph);
      expect(tokens>0).toBe(pools[name][2][i]>0);
      n+=tokens;
    }
    expect(n).toBeGreaterThanOrEqual(supply[i]);
    return n;
  });
  expect(totals.reduce((a,b)=>a+b)).toBeGreaterThanOrEqual(20e9);
});

test("source ordering excludes held-out files and other configurations",()=>{
  const pinned=pools.reason_omi2[3];
  const names=["data/train_1M-01.parquet","data/train-00030-of-00032.parquet",
    "data/train-00005-of-00032.parquet",...pinned];
  const entries=names.map(s=>[s,17]);
  const expected=[pinned[1],names[2],names[1]];
  expect(order("reason_omi2",entries).map(x=>x.f)).toEqual(expected);
  expect(order("reason_omi2",entries.toReversed()).map(x=>x.f)).toEqual(expected);
  expect(()=>order("reason_omi2",entries.slice(0,-1))).toThrow();
});

test("content budgets exclude padding, metadata and targets masked at bag boundaries",()=>{
  const tok=new Uint16Array(2049).fill(2);
  tok.set([0,3,712,4,123,222,0,3,99,4,122]);
  expect(targets(tok,"tok")).toBe(3);
  expect(Array.from(segments(tok,2049),s=>Array.from(s))).toEqual([[123,222],[122]]);
  const bag=new Uint16Array(2049*8).fill(2);
  bag.set([0,17,18,19,20,21,22,23,24,25,0,26,27,28,29,30, 3,31,4,32]);
  expect(targets(bag,"bag")).toBe(3);
  expect(()=>targets(bag.subarray(1),"bag")).toThrow();
});

test("the original scored rows and targets match, and a changed label is rejected",()=>{
  expect(verifyHoldout("data/train")).toBe(1269717);
  const root=mkdtempSync(join(tmpdir(),"stream-holdout-"));
  try{
    const name=Object.keys(pools).sort()[0];
    const val=read("data/train/"+name+"/val.bin");
    val[100]^=1;
    mkdirSync(join(root,name));
    write(join(root,name,"val.bin"),val);
    expect(()=>verifyHoldout(root)).toThrow("changed holdout");
  }finally{rmSync(root,{recursive:true,force:true})}
});

test("the exact token filter catches held-out snippets in unrelated documents",()=>{
  const lib=library();
  try{
    const filter=guard(lib.symbols,false);
    const val=read("data/train/nemo_gen/val.bin");
    const body=Array.from(segments(new Uint16Array(val.buffer,val.byteOffset,val.byteLength/2),2049)).find(t=>t.length>180);
    expect(body).toBeDefined();
    const match=body.slice(29,93);
    const padded=Uint16Array.of(517,37,...match,98);
    expect(filter.tokens(padded)).toBeTrue();
    expect(filter.overlap(Uint16Array.of(...match.slice(0,31),0,...match.slice(31)))).toBeFalse();
    const tiny=Array.from(segments(new Uint16Array(val.buffer,val.byteOffset,val.byteLength/2),2049)).find(t=>t.length>0&&t.length<64);
    if(tiny)expect(filter.tokens(tiny)).toBeTrue();
  }finally{lib.close()}
});
