// Lossless cold storage for large checkpoint files. The name records the
// number of byte planes. Each frame is an independent standard Zstd stream.
// Only the order of bytes changes. No float conversion or re-quantization.
import {dlopen,FFIType,ptr} from "bun:ffi";
import {openSync,closeSync,readSync,writeSync,fsyncSync,lstatSync,fstatSync,constants as fs,
  existsSync,linkSync,unlinkSync,realpathSync} from "node:fs";
import {dirname} from "node:path";

const BLOCK=4*1024*1024, MAX=BLOCK+131072;
const {symbols:{ZSTD_findFrameCompressedSize:frame,ZSTD_getFrameContentSize:logical}}=dlopen("libzstd.so.1",{
  ZSTD_findFrameCompressedSize:{args:[FFIType.ptr,FFIType.u64],returns:FFIType.u64},
  ZSTD_getFrameContentSize:{args:[FFIType.ptr,FFIType.u64],returns:FFIType.u64}
});
function check(x:unknown,msg:string): asserts x {if(!x)throw Error(msg);}
function open(path:string) {
  check(realpathSync(path)===path&&lstatSync(path).isFile(),"Expected a regular checkpoint");
  return openSync(path,fs.O_RDONLY|fs.O_NOFOLLOW);
}
function put(fd:number,x:Uint8Array) {
  let at=0;
  while(at<x.length){const k=writeSync(fd,x,at,x.length-at);check(k,"Short checkpoint write");at+=k;}
}
function load(fd:number,at:number,x:Buffer,bytes:number) {
  let i=0;
  while(i<bytes){const k=readSync(fd,x,i,bytes-i,at+i);check(k,"Truncated checkpoint");i+=k;}
  return x.subarray(0,i);
}
function transpose(a:Uint8Array,b:Buffer,n:number,undo=false){
  const count=Math.floor(a.length/n);
  for(let k=0;k<n;k++){
    const start=k*count;
    if(undo)for(let j=0;j<count;j++)b[j*n+k]=a[start+j]!;
    else for(let j=0;j<count;j++)b[start+j]=a[j*n+k]!;
  }
  for(let j=count*n;j<a.length;j++) b[j]=a[j]!;
  return b.subarray(0,a.length);
}
function atomic(to:string,fn:(fd:number)=>void) {
  const tmp=to+".partial-"+process.pid;
  const fd=openSync(tmp,"wx",0o600);
  try{
    try{fn(fd);fsyncSync(fd);}finally{closeSync(fd);}
    linkSync(tmp,to); // refuse to replace any path
    const dir=openSync(dirname(to),fs.O_RDONLY|fs.O_DIRECTORY);try{fsyncSync(dir);}finally{closeSync(dir);}
  }finally{unlinkSync(tmp);}
}
export function packedName(path:string){
  return path+(/\/(lexical|sense)$/.test(path)?".p2.zst":".p4.zst");
}
function decode(path:string,consume:(part:Buffer,offset:number)=>void) {
  const from=open(packedName(path)),n=packedName(path).endsWith(".p2.zst")?2:4;
  try{
    const input=Buffer.alloc(MAX), out=Buffer.alloc(BLOCK),size=fstatSync(from).size;
    let bytes=0,off=0;
    while(off<size){
      const buf=load(from,off,input,Math.min(size-off,MAX)), count=Number(frame(ptr(buf),BigInt(buf.length)));
      check(count>0&&count<=buf.length,"Invalid compressed checkpoint");
      const raw=Bun.zstdDecompressSync(buf.subarray(0,count));
      check(raw.length>0&&raw.length<=BLOCK && (raw.length===BLOCK || off+count===size),"Bad frame");
      consume(transpose(raw,out,n,true),bytes);
      bytes+=raw.length;off+=count;
    }
    check(bytes>0,"Empty checkpoint");
    return bytes;
  }finally{closeSync(from);}
}
export function packVerified(path:string) {
  const input=open(path),dest=packedName(path),n=dest.endsWith(".p2.zst")?2:4;
  try{
    const buf=Buffer.alloc(BLOCK),tmp=Buffer.alloc(BLOCK);
    const st=fstatSync(input,{bigint:true}),size=Number(st.size);
    check(size>0,"Empty checkpoint");
    if(!existsSync(dest))atomic(dest,fd=>{
      for(let pos=0;pos<size;pos+=BLOCK){
        const raw=load(input,pos,buf,Math.min(BLOCK,size-pos));
        put(fd,Bun.zstdCompressSync(transpose(raw,tmp,n),{level:3}));
      }
    });
    const bytes=decode(path,(part,at)=>{
      check(part.equals(load(input,at,buf,part.length)),"Checkpoint round-trip mismatch");
    });
    const after=lstatSync(path,{bigint:true});
    check(bytes===size&&after.ino===st.ino&&after.dev===st.dev&&after.mtimeNs===st.mtimeNs,"Checkpoint changed");
    return {bytes,stored:lstatSync(dest).size};
  }finally{closeSync(input);}
}
export function restore(path:string){
  atomic(path,fd=>decode(path,part=>put(fd,part)));
}

// The verifier checks the native header and exact *logical* byte length.
// Walk every frame, without an 8 GiB scratch copy. The model loader performs
// the full decompression on the way to the GPU.
export function checkpointInfo(path:string) {
  const header=Buffer.alloc(40);
  if(existsSync(path)){
    const fd=open(path);
    try{load(fd,0,header,40);return {header,bytes:fstatSync(fd).size};}
    finally{closeSync(fd);}
  }
  const fd=open(packedName(path)), buf=Buffer.alloc(MAX);
  try{
    const size=fstatSync(fd).size;
    let pos=0,bytes=0;
    while(pos<size){
      const block=load(fd,pos,buf,Math.min(MAX,size-pos));
      const len=Number(frame(ptr(block),BigInt(block.length)));
      check(len>0&&len<=block.length,"Truncated Zstd frame");
      const n=Number(logical(ptr(block),BigInt(len)));
      check(n>=1&&n<=BLOCK&&(n===BLOCK||pos+len===size),"Bad checkpoint frame size");
      if(!pos){
        const piece=Bun.zstdDecompressSync(block.subarray(0,len));
        check(piece.length===n&&n>=40,"Invalid header");
        transpose(piece,Buffer.alloc(n),packedName(path).endsWith(".p2.zst")?2:4,true).copy(header,0,0,40);
      }
      pos+=len;bytes+=n;
    }
    check(bytes>=40,"Empty compressed checkpoint");
    return {header,bytes};
  } finally {closeSync(fd);}
}
