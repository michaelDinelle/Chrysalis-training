// Cold provisioning only. Run from the checkout root, after building packing/pack.blood.
// Network transport, dataset schemas and the Rust tokenizer use Bun's native bindings.
// Blood owns the overlap filter, compression ranking, packing and seeded shuffle.
import { strict as check } from "node:assert";
import { existsSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { Readable } from "node:stream";
import { createInterface } from "node:readline";
import { createZstdDecompress, zstdDecompressSync, gunzipSync, brotliDecompressSync } from "node:zlib";
import { dlopen } from "bun:ffi";
import { parquetMetadataAsync, parquetReadObjects } from "hyparquet";
import { bundle, text } from "./prepare.mjs";
import { encode, trim } from "./tokenizer.mjs";

// Revisions and ordered shard prefixes frozen with the 20-source recipe.
// Sizes are the exact 760-step PCG64(0) plan with 4% headroom, in phase order.
export const revisions = {
  "HuggingFaceFW/finepdfs-edu":"9cfabe2127faca99b3d5c4dc6d1fcb397399ebde",
  "HuggingFaceFW/finephrase":"78cf4a5ed0099214979c094c963e699c19163838",
  "IFM/Math-Reasoning":"e249295774c3a66943e1483dbf53e0c811bc41dd",
  "TIGER-Lab/WebInstructSub":"559b33b6bcd34da3da047bb235532941026955a4",
  "karpathy/climbmix-400b-shuffle":"915333b4f8b8684f39aeaafea600fea6f43fb703",
  "mlfoundations/dclm-baseline-1.0":"a3b142c183aebe5af344955ae20836eb34dcf69b",
  "nvidia/Nemotron-Post-Training-Dataset-v1":"74e23eb6f830fef4a9e96a92f6f6262214cbb9a8",
  "nvidia/Nemotron-Pretraining-Specialized-v1.2":"26596ceb5e32355d31efb6703c6b960eeab0c275",
  "nvidia/OpenMathInstruct-2":"469216e3f46f4dacf476b382e192485ea51a143e",
  "openbmb/Ultra-FineWeb-L3":"bc3b1ba986fcaef6871b9790a413b16267c2de0f",
  "openbmb/UltraData-Code":"8ce985cfd4522832c8b986e05968c87fffa0c66a",
  "openbmb/UltraData-Math":"fe10db8efd35597fd7fcff8ff576b5ec4ea5ff87"
};
export const pools = {
  climbmix: ["karpathy/climbmix-400b-shuffle", "text", [4020, 7109, 3068, 1565], [
    "shard_00194.parquet",
    "shard_04384.parquet",
    "shard_00182.parquet"]],
  code: ["openbmb/UltraData-Code", "full_content", [3052, 2383, 2482, 1185], [
    "data/UltraData-Code-L3/java/UltraData-Code-L3-java-part-00092-of-00137.parquet",
    "data/UltraData-Code-L3/java/UltraData-Code-L3-java-part-00041-of-00137.parquet"]],
  code_py: ["openbmb/UltraData-Code", "full_content", [0, 2907, 3054, 1525], [
    "data/UltraData-Code-L3/py/UltraData-Code-L3-py-part-00061-of-00147.parquet",
    "data/UltraData-Code-L3/py/UltraData-Code-L3-py-part-00124-of-00147.parquet"]],
  dclm: ["mlfoundations/dclm-baseline-1.0", "text", [3112, 5544, 3033, 1531], [
    "global-shard_06_of_10/local-shard_6_of_10/shard_00000000_processed.jsonl.zst",
    "global-shard_04_of_10/local-shard_2_of_10/shard_00000251_processed.jsonl.zst"]],
  finepdfs: ["HuggingFaceFW/finepdfs-edu", "pdf", [1440, 2472, 3052, 1546], [
    "data/eng_Latn/train/000_00023.parquet",
    "data/eng_Latn/train/000_00008.parquet"]],
  finephrase_faq: ["HuggingFaceFW/finephrase", "finephrase", [802, 1479, 896, 452], [
    "faq/000_00011_11.parquet",
    "faq/000_00010_2.parquet"]],
  finephrase_math: ["HuggingFaceFW/finephrase", "finephrase", [976, 1755, 1183, 590], [
    "math/001_00013_13.parquet",
    "math/001_00057_29.parquet",
    "math/000_00020_2.parquet"]],
  finephrase_table: ["HuggingFaceFW/finephrase", "finephrase", [1101, 1807, 927, 449], [
    "table/001_00066_14.parquet",
    "table/001_00066_4.parquet",
    "table/001_00039_10.parquet",
    "table/000_00081_1.parquet"]],
  finephrase_tutorial: ["HuggingFaceFW/finephrase", "finephrase", [832, 1434, 972, 416], [
    "tutorial/001_00069_17.parquet",
    "tutorial/000_00097_10.parquet"]],
  math: ["openbmb/UltraData-Math", "content", [2447, 2902, 3061, 1511], [
    "data/UltraData-Math-L3/QA-Synthetic/UltraData-Math-L3-QA-Synthetic-part-0031-of-50.parquet",
    "data/UltraData-Math-L3/Textbook-Exercise-Synthetic/UltraData-Math-L3-Textbook-Exercise-Synthetic-part-0031-of-50.parquet"]],
  nemo_fact: ["nvidia/Nemotron-Pretraining-Specialized-v1.2", "text", [0, 0, 591, 308], [
    "Nemotron-Pretraining-Fact-Seeking/part_000060.parquet",
    "Nemotron-Pretraining-Fact-Seeking/part_000024.parquet"]],
  nemo_gen: ["nvidia/Nemotron-Pretraining-Specialized-v1.2", "text", [0, 0, 617, 269], [
    "Nemotron-Pretraining-Generative/part_000000.parquet"]],
  nemo_mc: ["nvidia/Nemotron-Pretraining-Specialized-v1.2", "text", [0, 0, 613, 331], [
    "Nemotron-Pretraining-Multiple-Choice/part_000010.parquet",
    "Nemotron-Pretraining-Multiple-Choice/part_000014.parquet"]],
  reason_ncode: ["nvidia/Nemotron-Post-Training-Dataset-v1", "message", [141, 217, 591, 282], [
    "data/code-00177-of-00183.parquet",
    "data/code-00165-of-00183.parquet"]],
  reason_nmath: ["nvidia/Nemotron-Post-Training-Dataset-v1", "message", [120, 215, 600, 323], [
    "data/math-00095-of-00159.parquet",
    "data/math-00012-of-00159.parquet"]],
  reason_omi2: ["nvidia/OpenMathInstruct-2", "solution", [303, 508, 886, 470], [
    "data/train-00029-of-00032.parquet",
    "data/train-00012-of-00032.parquet"]],
  reason_stem: ["nvidia/Nemotron-Post-Training-Dataset-v1", "message", [165, 281, 578, 290], [
    "data/stem-00630-of-00660.parquet",
    "data/stem-00421-of-00660.parquet"]],
  reason_web: ["TIGER-Lab/WebInstructSub", "question", [291, 565, 808, 449], [
    "data/train-00001-of-00013.parquet",
    "data/train-00010-of-00013.parquet"]],
  tpt: ["IFM/Math-Reasoning", "text", [0, 1435, 1797, 970], [
    "math-thinking-qwen/math_qwen_no_think_dataset_filtered.chunk0-c5b2085db4-00026.parquet",
    "math-thinking-qwen/math_qwen_no_think_dataset_filtered.chunk0-c5b2085db4-00114.parquet"]],
  ufw_qa: ["openbmb/Ultra-FineWeb-L3", "content", [1440, 2406, 1553, 724], [
    "data/ultrafineweb_en_l3/qa/part-00490-37dc9f21-f87f-4f43-8dd2-134424f1537a-c000.snappy.parquet",
    "data/ultrafineweb_en_l3/qa/part-00468-37dc9f21-f87f-4f43-8dd2-134424f1537a-c000.snappy.parquet"]],
};

export const phases = ["val","bag","tok","decay_meta","decay"];
export const width = ph => ph === "bag" ? 16392 : 2049;
const columns = {
  text:["text"], full_content:["full_content"], content:["content"], pdf:["text","url"],
  finephrase:["rollout_results","url"], message:["messages"],
  question:["question","answer"], solution:["problem","generated_solution"],
};
const compressors = { GZIP: x=>gunzipSync(x), ZSTD: x=>zstdDecompressSync(x), BROTLI: x=>brotliDecompressSync(x) };
const sha = s => Bun.CryptoHasher.hash("sha256",s,"hex");
export const chars = s => s.length - (s.match(/[\udc00-\udfff]/g)?.length ?? 0);
const qa = (q,a) => q && a ? "Question: "+trim(q)+"\nAnswer: "+trim(a) : "";
export const netloc = s => (s??"").replace(/^[\0-\x20]+/,"").replace(/[\r\n\t]/g,"")
  .match(/^(?:[A-Za-z][A-Za-z0-9+.-]*:)?\/\/([^/?#]*)/)?.[1] ?? "";

export function extract(row,format){
  if(format==="finephrase")return row.rollout_results?.find(x=>x.finish_reason==="stop" && chars(x.text??"")>200)?.text;
  if(format==="question")return qa(row.question,row.answer);
  if(format==="solution")return qa(row.problem,row.generated_solution);
  if(format==="message"){
    // Pinned releases contain both nested structs and quoted lists of dictionaries.
    let m=row.messages;
    if(typeof m==="string")m=Bun.JSON5.parse(m.replace(/'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|\b(None|True|False)\b/g,
      (s,k)=>k?({None:"null",True:"true",False:"false"})[k]:s));
    return qa(m.find(t=>t.role==="user")?.content,
              m.find(t=>t.role==="assistant")?.content?.split("</think>").at(-1));
  }
  return row[format==="pdf"?"text":format];
}

// Immutable range reads. A server returning an unrequested full file is rejected
// before buffering it. The response end is inclusive, the AsyncBuffer end exclusive.
export async function remote(url) {
  let size=0;
  async function get(start,end) {
    const part=start+"-"+(end-1);
    for(let attempt=0;;attempt++){
      try {
        const resp=await fetch(url+"?download=true&part="+part,{
          headers:{Range:"bytes="+part,"Accept-Encoding":"identity"},signal:AbortSignal.timeout(75000)
        });
        const range=resp.headers.get("content-range")?.split("/");
        if(resp.status!==206 || range?.[0]!=="bytes "+part){
          await resp.body?.cancel();
          throw Error("Invalid range "+part+" for "+url+" (HTTP "+resp.status+")");
        }
        const total=Number(range[1]);
        check(Number.isSafeInteger(total) && total>=end && (!size||size===total));
        const buf=await resp.arrayBuffer();
        check.equal(buf.byteLength,end-start);
        size=total;
        return buf;
      } catch(e) {
        if(attempt===7)throw e;
        await Bun.sleep((2*attempt+1)*1000);
      }
    }
  }
  await get(0,1);
  return {byteLength:size, slice:(a,b=size)=>a===b?new ArrayBuffer(0):get(a,b)};
}

export async function* readRows(file,path,format) {
  if(path.endsWith(".parquet")){
    const metadata=await parquetMetadataAsync(file);
    let rowStart=0;
    for(const group of metadata.row_groups){
      const rowEnd=rowStart+Number(group.num_rows);
      const rows=await parquetReadObjects({file,metadata,columns:columns[format],rowStart,rowEnd,compressors});
      check.equal(rows.length,rowEnd-rowStart);
      yield* rows;
      rowStart=rowEnd;
    }
    check.equal(rowStart,Number(metadata.num_rows));
  } else {
    check(path.endsWith(".jsonl.zst"));
    async function* chunks() {
      const block=16<<20;
      for(let p=0;p<file.byteLength;p+=block)
        yield Buffer.from(await file.slice(p,Math.min(p+block,file.byteLength)));
    }
    const stream=Readable.from(chunks());
    const z=createZstdDecompress();
    stream.on("error",e=>z.destroy(e));
    const lines=createInterface({input:stream.pipe(z),crlfDelay:Infinity});
    try { for await(const line of lines) yield JSON.parse(line); }
    finally { lines.close();stream.destroy();z.destroy(); }
  }
}

async function* documents(spec,validation) {
  const [repo,format,,files]=spec;
  for(const file of validation||files.length===1?files.slice(0,1):files.slice(1)) {
    const url="https://huggingface.co/datasets/"+repo+"/resolve/"+revisions[repo]+"/"+file;
    for await(const row of readRows(await remote(url),file,format)) {
      const doc=extract(row,format);
      if(!doc) continue;
      check.equal(typeof doc,"string");
      const length=chars(doc);
      if(length>40&&length<200000)yield {doc,length,host:netloc(row.url)};
    }
  }
}

export function library() {
  const slice=["ptr","u64"];
  return dlopen(process.env.CH_PACK_LIB ?? ".cache/pack.so", {
    prep_guard:{args:[...slice,"u8",...slice],returns:"i32"},
    prep_overlap:{args:[...slice,"u32",...slice,...slice],returns:"i32"},
    prep_pack:{args:[...slice,...slice,...slice,"u8",...slice],returns:"i32"}
  });
}

export function blocker(native,size=1<<25) {
  const keys=new BigUint64Array(size),meta=new Uint32Array(size);
  function index(value,row=0){
    if(typeof value==="string"){
      if(value.length<13)return false;
      const input=Buffer.from(value.toLowerCase());
      const result=native.prep_overlap(input,input.length,row,keys,size,meta,size);
      check(result===1||result===2,"invalid or full overlap table");
      return result===2;
    }
    if(value && typeof value==="object") for(const v of Object.values(value))index(v,row);
    return false;
  }
  return index;
}

async function ensureBundle(tmp) {
  if(!existsSync(bundle)) {
    const url="https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip";
    const res=await fetch(url);check(res.ok);
    const b=new Uint8Array(await res.arrayBuffer());
    check.equal(sha(b),"90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200");
    writeFileSync(tmp+"/bundle.zip",b);
    const proc=Bun.spawnSync(["unzip","-q",tmp+"/bundle.zip","-d",tmp]);
    check.equal(proc.exitCode,0);
    renameSync(tmp+"/eval_bundle",bundle);
  }
}

export function validationFiles(){
  const tasks=Bun.YAML.parse(text(bundle+"/core.yaml")).icl_tasks;
  check.equal(tasks.length,22);
  const files=new Set(tasks.map(t=>t.dataset_uri));
  for(const f of ["world_knowledge/mmlu","symbolic_problem_solving/gsm8k",
                  "symbolic_problem_solving/math","programming/human_eval"])files.add(f+".jsonl");
  return Array.from(files).sort().map(f=>bundle+"/eval_data/"+f);
}

export function pieces(documents,name,width,tagged) {
  const ids=encode(documents.map(d=>d.doc));
  const tags=tagged?encode(documents.map(d=>trim(name+" "+d.host))):[];
  const result=[];
  for(let i=0;i<ids.length;i++) {
    const prefix=tagged?Uint16Array.of(0,3,...tags[i].subarray(1),4):Uint16Array.of(0);
    const body=ids[i].subarray(1), stride=width-prefix.length;
    check(stride>0);
    for(let p=0;p<Math.max(1,body.length);p+=stride){
      const chunk=body.subarray(p,p+stride), row=new Uint16Array(prefix.length+chunk.length);
      row.set(prefix);row.set(chunk,prefix.length);
      result.push(row);
    }
  }
  return result;
}

export function pack(native,pieces,state,ph,num){
  const off=new Uint32Array(pieces.length+1);
  for(let i=0;i<pieces.length;i++)off[i+1]=off[i]+pieces[i].length;
  const src=new Uint16Array(off.at(-1)),out=new Uint16Array(num*width(ph));
  for(let i=0;i<pieces.length;i++)src.set(pieces[i],off[i]);
  const status=native.prep_pack(src,src.length,off,off.length,state,state.length,+(ph==="bag"),out,out.length);
  check.equal(status,1,"packing failed with status "+status);
  return out;
}

export async function build(folder,name,spec,native,overlaps,stream=documents) {
  mkdirSync(folder+"/"+name);
  const state=new BigUint64Array(4),seen=new Set();
  for(const validation of [true,false]) {
    const docs=stream(spec,validation);
    try {
      for(const [idx,ph] of phases.entries()) {
        const n=idx===0?32:spec[2][idx-1];
        if(!n || (idx===0)!==validation)continue;
        const wanted=width(ph)*n, parts=[];
        let got=0;
        while(got<wanted){
          const chunk=[];
          let size=0;
          while(size<1200000&&chunk.length<1024) {
            const {value,done}=await docs.next();
            check(!done,name+" exhausted its pinned shards during "+ph);
            const digest=sha(value.doc);
            if(seen.has(digest))continue;
            seen.add(digest);
            if(overlaps(value.doc))continue;
            chunk.push(value);
            size+=value.length;
            if(got+Math.floor(size/5)>=wanted)break;
          }
          for(const part of pieces(chunk,name,width(ph),ph!=="val"&&ph!=="decay")) {
            parts.push(part); got+=part.length;
          }
        }
        const output=pack(native,parts,state,ph,n);
        writeFileSync(folder+"/"+name+"/"+ph+".bin",output);
      }
    } finally { await docs.return(); }
  }
}

function file(path,expected=0) {
  const st=lstatSync(path);
  check(st.isFile()&&st.size>0&&(!expected||st.size===expected),"unexpected file: "+path);
}
export function verify(folder) {
  check(lstatSync(folder).isDirectory());
  for(const f of [bundle+"/eval_meta_data.csv",bundle+"/core.yaml",...validationFiles(),
                  "tokenizer/tokenizer.json","tokenizer/mome_rows.npy","tokenizer/scaffold.npz"])file(f);
  check.deepEqual(readdirSync(folder).sort(),Object.keys(pools).sort());
  let files=0;
  for(const [name,[repo,format,sizes]] of Object.entries(pools)){
    check(revisions[repo]&&columns[format]);
    const path=folder+"/"+name;
    check(lstatSync(path).isDirectory(),path);
    const want=[];
    for(const [i,n] of [32,...sizes].entries())if(n) {
      const f=phases[i]+".bin";
      file(path+"/"+f,n*width(phases[i])*2);want.push(f);files++;
    }
    check.deepEqual(readdirSync(path).sort(),want.sort());
  }
  check.equal(files,92);
}

async function provision(){
  const native=library();
  mkdirSync("data",{recursive:true});
  const tmp=mkdtempSync("data/.packing-");
  const dest=tmp+"/train";
  try {
    await ensureBundle(tmp);
    if(existsSync("data/train")){verify("data/train");return;}
    mkdirSync(dest);
    const filter=blocker(native.symbols);
    let row=0;
    for(const f of validationFiles()){
      for(const line of text(f).trimEnd().split("\n"))filter(JSON.parse(line),++row);
    }
    console.log("Indexed",row,"rows for overlap exclusion");
    const jobs=Object.keys(pools);
    const size=k=>pools[k][2].reduce((a,n,i)=>a+n*width(phases[i+1]),0);
    jobs.sort((a,b)=>size(b)-size(a));
    // Bounded concurrent transfers. Source order and RNG are local to each pool.
    let error;
    async function worker(){
      try {
        while(jobs.length&&!error) {
          const name=jobs.shift();
          await build(dest,name,pools[name],native.symbols,filter);
          console.log("Packed",name);
        }
      } catch(e) {error??=e;}
    }
    await Promise.all([worker(),worker(),worker()]);
    if(error) throw error;
    verify(dest);
    check(!existsSync("data/train"));
    renameSync(dest,"data/train");
  } finally {rmSync(tmp,{recursive:true,force:true});native.close();}
}

if(import.meta.main) {
  const [,,mode,...rest]=process.argv;
  check(!rest.length&&(mode==="--verify"||mode==="--prepare"),"pass --verify or --prepare");
  if(mode==="--prepare")await provision();
  verify("data/train");
  console.log("Checked all 20 pools and 92 file sizes");
}
