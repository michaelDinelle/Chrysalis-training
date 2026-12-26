// Shared by data preparation, checkpoint evaluation input packing and the playground.
import { readFileSync } from "node:fs";
import { strict as check } from "node:assert";
import { Tokenizer, setMaxThreads } from "tokenizers";
const text = p => readFileSync(p, "utf8");
const tokdir = "tokenizer", hf = Tokenizer.fromFile(tokdir+"/tokenizer.json");
const vocab = JSON.parse(text(tokdir+"/tokenizer.json")).model.vocab;
setMaxThreads(8);

// Numpy's three uncompressed, little-endian arrays, including ZIP64 local sizes.
function scaffold() {
  const archive = readFileSync(tokdir+"/scaffold.npz");
  const out = {};
  for (let p=0; archive.readUInt32LE(p)===0x04034b50;) {
    check.equal(archive.readUInt16LE(p+8),0);
    const nameLen=archive.readUInt16LE(p+26), extra=archive.readUInt16LE(p+28);
    const name=archive.toString("ascii",p+30,p+30+nameLen).replace(/\.npy$/,"");
    const at=p+30+nameLen+extra;
    let n=archive.readUInt32LE(p+18);
    if (n===0xffffffff) n=Number(archive.readBigUInt64LE(p+30+nameLen+4));
    check.equal(archive.toString("ascii",at+1,at+6),"NUMPY");
    check.equal(archive[at+6],1);
    const start=at+10+archive.readUInt16LE(at+8);
    const header=archive.toString("ascii",at+10,start);
    const size=Number(header.match(/'<[iu]([48])'/)[1]);
    const len=Number(header.match(/'shape': \((\d+),\)/)[1]);
    check.equal(start+size*len,at+n);
    out[name]=Uint32Array.from({length:len}, (_,i)=>archive.readUInt32LE(start+i*size));
    p=at+n;
  }
  return out;
}
const {off,flat,to_hf}=scaffold();
check.equal(off.at(-1),flat.length);
check.equal(to_hf.length,65536);
check.equal(off.length,Object.keys(vocab).length+1);
const spelling=[];
for (const [word,id] of Object.entries(vocab)) spelling[id]=word;
export const nbytes = Uint32Array.from(to_hf,(h,i)=>i<16?0:[...spelling[h]].length);
check.equal(vocab["<|bos|>"],0);
for(let i=0;i<to_hf.length;++i) {
  const h=to_hf[i];
  check.equal(flat[off[h]],i);
  check.equal(off[h+1]-off[h],1);
}
function unpack(ids) {
  let size=0;
  for(let i=0;i<ids.length;i++) size+=off[ids[i]+1]-off[ids[i]];
  const out=new Uint16Array(size);
  let at=0;
  for(let i=0;i<ids.length;i++) {
    const h=ids[i];
    for(let j=off[h];j<off[h+1];j++) out[at++]=flat[j];
  }
  check.equal(out[0],0);
  return out;
}
const options={addSpecialTokens:true,encodeSpecialTokens:true};
export function encode(texts) {
  return hf.encodeBatch(texts,options).map(enc=>unpack(enc.ids));
}

export function decode(ids, skipSpecial=true) {
  return hf.decode(Uint32Array.from(ids,i=>{
    check(Number.isInteger(i)&&i>=0&&i<to_hf.length);
    return to_hf[i];
  }),skipSpecial);
}

// Invert ByteLevel without a lossy round-trip through UTF-8 for single-token fragments.
const raw=[];
for(let b=0,next=256;b<256;b++) {
  const visible=(33<=b&&b<=126)||(161<=b&&b<=172)||(174<=b);
  raw[visible?b:next++]=b;
}
export function tokenBytes(id, skipSpecial=true) {
  check(Number.isInteger(id)&&id>=0&&id<to_hf.length);
  if(skipSpecial&&id<16)return Buffer.alloc(0);
  return Buffer.from([...spelling[to_hf[id]]].map(c=>raw[c.codePointAt(0)]));
}
export function trim(s){return s.replace(/^[\p{White_Space}\u001c-\u001f]+|[\p{White_Space}\u001c-\u001f]+$/gu,"");}
