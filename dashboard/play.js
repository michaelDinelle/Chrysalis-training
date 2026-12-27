import {e,h,input,read,$,patch} from "./dom.js"

function command(name,x="",i=0) {
  return read(input(name,(a,b)=>input(x,(c,d)=>e.dash_play(h,a,b,c,d,i))))
}
let active,initialized=false,node,lastList="",pending=false,requestAt=0
const shell=document.createElement("div")
shell.className="studio"
function show(name,x="",i=0) {
  const reply=command(name,x,i),a=reply.indexOf("\n"),b=reply.indexOf("\n",a+1)
  if(a<0||b<0)throw Error("Invalid view")
  const stored=JSON.parse(reply.slice(0,a))
  if(name!=="models"||!active){
    for(const [key,value] of Object.entries(stored)){
      try{localStorage.setItem("play."+key,JSON.stringify(value))}catch{}
    }
  }
  shell.innerHTML=reply.slice(b+1)
  if(node?.isConnected)patch(node,shell)
  const jobs=JSON.parse(reply.slice(a+1,b))
  if(jobs.length){
    const job=active=new AbortController()
    compare(jobs,job).finally(()=>{if(active===job)active=null})
  }
}
async function compare(jobs,job) {
  // Each stream releases its GPU lease before starting the next one.
  for(const [index,body] of jobs.entries()){
    if(job.signal.aborted)return
    await complete(body,index,job)
  }
}
export function generating(){return !!active}
function stop(){active?.abort();active=null;show("cancel")}
async function complete(body,index,ctl) {
  try {
    const r=await fetch("/v1/completions",{method:"POST",body:JSON.stringify(body),headers:{"Content-Type":"application/json"},signal:ctl.signal})
    if(!r.ok||!r.body)throw Error((await r.json().catch(()=>null))?.error?.message||r.statusText)
    const reader=r.body.pipeThrough(new TextDecoderStream()).getReader()
    let buffer="",finished=false
    for(;;){
      const {done,value}=await reader.read()
      if(ctl.signal.aborted)return
      if(done){if(!finished)throw Error("Generation interrupted");show("done","",index);return}
      buffer=(buffer+value).replaceAll("\r\n","\n")
      for(let end;(end=buffer.indexOf("\n\n"))!==-1;){
        const text=buffer.slice(0,end).split("\n").filter(s=>s.startsWith("data:")).map(s=>s.slice(5).trimStart()).join("\n")
        buffer=buffer.slice(end+2)
        if(!text)continue
        if(text==="[DONE]"){finished=true;continue}
        const token=command("event",text,index)
        if(token&&node?.isConnected)$('[data-result="'+index+'"] .caret')?.insertAdjacentHTML("beforebegin",token)
        if(text.includes('"error"')&&JSON.parse(text).error){show("done","",index);await reader.cancel();return}
      }
    }
  }catch(err){if(!ctl.signal.aborted)show("error",String(err),index)}
}

async function list(){
  if(pending)return
  pending=true
  try{
    const r=await fetch("/v1/models",{cache:"no-store",signal:AbortSignal.timeout(12000)})
    const value=await r.text()
    if(lastList!==value){show("models",value);lastList=value}
  }catch(err){lastList=""; show("offline","Model list unavailable. Retrying…")}
  finally{pending=false}
}
export function playground(){
  const root=$("[data-console] .studio")
  if(!root)return
  if(node!==root){
    node=root
    bind(root)
    if(!initialized){
      const prefs={}
      for(const key of ["prompt","pick","sampling","view","format"]){
        try{prefs[key]=JSON.parse(localStorage.getItem("play."+key)??localStorage.getItem(key)??"null")}catch{}
      }
      show("init",JSON.stringify(prefs));initialized=true
    }else show("reopen")
    lastList=""
    requestAt=0
  }
  if(performance.now()>=requestAt){
    requestAt=performance.now()+2000
    list()
  }
}
window.addEventListener("keydown",event=>{
  if(!node?.isConnected)return
  if(event.key==="Escape")stop()
  if(event.key==="Enter"&&(event.metaKey||event.ctrlKey)){event.preventDefault();show("generate")}
})
function bind(root){
root.addEventListener("input",event=>{
  event.stopPropagation()
  const el=event.target
  if(el.dataset.option)show(el.dataset.option,el.type==="checkbox"?String(el.checked):el.value)
})
root.addEventListener("click",event=>{
  event.stopPropagation()
  const button=event.target.closest("button")
  if(button?.dataset.copy!==undefined){
    const value=command("copy","",+button.dataset.copy)
    navigator.clipboard.writeText(value).then(()=>{button.textContent="Copied";setTimeout(()=>button.textContent="Copy",1400)}).catch(()=>{button.textContent="Select to copy"})
    return
  }
  const action=button?.dataset.action
  if(action==="cancel")stop()
  else if(action)show(action)
})
root.addEventListener("pointerover",e=>{
  const token=e.target.closest(".tk")
  if(!token)return
  const box=token.closest(".text"),r=token.getBoundingClientRect(),b=box.getBoundingClientRect()
  $(".alts",box)?.remove()
  const hint=document.createElement("div")
  hint.className="alts"
  hint.style.left=Math.max(0,Math.min(r.left-b.left,b.width-230))+"px"
  hint.style.top=(r.bottom-b.top+4)+"px"
  hint.innerHTML=command("hint",token.dataset.token,+box.closest("[data-result]").dataset.result)
  box.append(hint)
})
root.addEventListener("pointerout",e=>{
  const el=e.target.closest(".text")
  if(el&&!el.contains(e.relatedTarget))$(".alts",el)?.remove()
})
}
