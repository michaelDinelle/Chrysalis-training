import {e,h,input,read,$,patch} from "./dom.js"

function command(name,x="",i=0) {
  return read(input(name,(a,b)=>input(x,(c,d)=>e.dash_play(h,a,b,c,d,i))))
}
let active,initialized=false,node,lastList="",pending=false,requestAt=0
let following=true,holdsGPU=false
const shell=document.createElement("div")
function release(force=false){
  if(!holdsGPU&&force!==true)return
  holdsGPU=false
  fetch("/v1/unload",{method:"POST",keepalive:true}).then(()=>{lastList="";list()}).catch(()=>{})
}
window.addEventListener("pagehide",release)
function follow(){
  const el=node?.querySelector("[data-transcript]")
  if(el&&following)el.scrollTop=el.scrollHeight
}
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
  if(node?.isConnected){
    patch(node,shell)
    if(name==="generate"||name==="retry"||name==="reopen"||name==="a"||name==="b")following=true
    follow()
  }
  const jobs=JSON.parse(reply.slice(a+1,b))
  if(jobs.length){
    holdsGPU=!!jobs[0].keep_warm
    if(node?.isConnected&&stored.format==="repl")$("textarea",node)?.focus({preventScroll:true})
    const job=active=new AbortController()
    compare(jobs,job).finally(()=>{
      if(active!==job)return
      active=null
      if(!node?.isConnected)release()
      lastList="";requestAt=0;list()
    })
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
function stop(){if(active){active.abort();active=null;show("cancel");release()}}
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
      let html=""
      for(let end;(end=buffer.indexOf("\n\n"))!==-1;){
        const text=buffer.slice(0,end).split("\n").filter(s=>s.startsWith("data:")).map(s=>s.slice(5).trimStart()).join("\n")
        buffer=buffer.slice(end+2)
        if(!text)continue
        if(text==="[DONE]"){finished=true;continue}
        const token=command("event",text,index)
        html+=token
        if(text.includes('"error"')&&JSON.parse(text).error){show("done","",index);await reader.cancel();return}
      }
      if(html&&node?.isConnected){
        $('[data-result="'+index+'"] .caret',node)?.insertAdjacentHTML("beforebegin",html)
        follow()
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
  if(!root){if(!active)release();return}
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
function submit(){
  if(active)return
  if($(".repl textarea",node)?.value.trim()==="/clear")release()
  show("generate")
}
window.addEventListener("keydown",event=>{
  if(!node?.isConnected||event.isComposing||event.defaultPrevented)return
  if(event.key==="Escape"){stop();return}
  const el=event.target,repl=el.matches(".repl textarea")
  if(event.key==="Enter"&&(event.metaKey||event.ctrlKey||repl&&!event.shiftKey&&!event.altKey)){
    event.preventDefault()
    if(!event.repeat)submit()
  }else if(repl&&(event.key==="ArrowUp"||event.key==="ArrowDown")&&
      !event.ctrlKey&&!event.shiftKey&&!event.altKey&&!event.metaKey&&el.selectionStart===el.selectionEnd){
    const back=event.key==="ArrowUp"
    if((back?el.value.slice(0,el.selectionStart):el.value.slice(el.selectionEnd)).includes("\n"))return
    event.preventDefault()
    show(back?"up":"down")
    el.setSelectionRange(el.value.length,el.value.length)
  }
})
function bind(root){
root.addEventListener("scroll",event=>{
  const el=event.target
  if(el.hasAttribute?.("data-transcript"))following=el.scrollHeight-el.scrollTop-el.clientHeight<32
},true)
root.addEventListener("input",event=>{
  event.stopPropagation()
  const el=event.target,k=el.dataset.option
  if(el.matches(".repl textarea")){
    // Keep the text in Wasm without rebuilding scrollback on each keystroke.
    const ready=command("draft",el.value)==="1"
    const send=$('[data-action="generate"]',root),retry=$('[data-action="retry"]',root)
    if(send)send.disabled=!ready
    if(retry)retry.disabled=!!el.value
    const undo=$('[data-action="undo"]',root)
    if(undo)undo.disabled=!!el.value
    return
  }
  if(k==="a"||k==="b"||k==="warm"&&!el.checked)release()
  if(k)show(k,el.type==="checkbox"?String(el.checked):el.value)
})
root.addEventListener("click",event=>{
  event.stopPropagation()
  const button=event.target.closest("button")
  if(button?.matches("[data-copy],[data-past]")){
    const value=button.dataset.copy!==undefined?command("copy","",+button.dataset.copy):command("past","",+button.dataset.past)
    navigator.clipboard.writeText(value).then(()=>{button.textContent="Copied";setTimeout(()=>button.textContent="Copy",1400)}).catch(()=>{button.textContent="Select to copy"})
    return
  }
  const action=button?.dataset.action
  if(action==="cancel")stop()
  else if(action==="generate")submit()
  else if(action){
    if(active&&(button.closest(".seg,.examples")||action==="clear"))return
    if(button.closest(".seg")||action==="clear"||action==="unload")release(action==="unload")
    show(action)
    if(action==="repl"||action==="undo"||action==="clear")$("textarea",root)?.focus({preventScroll:true})
  }
})
root.addEventListener("pointerover",e=>{
  const token=e.target.closest(".tk")
  if(!token)return
  const box=token.closest(".repl")||token.closest(".out")
  const r=token.getBoundingClientRect(),b=box.getBoundingClientRect()
  $(".alts",root)?.remove()
  const hint=document.createElement("div")
  hint.className="alts"
  hint.style.left=Math.max(0,Math.min(r.left-b.left,b.width-230))+"px"
  hint.innerHTML=command("hint",token.dataset.token,+token.closest("[data-result]").dataset.result)
  box.append(hint)
  const y=r.bottom+hint.offsetHeight+5<=innerHeight?r.bottom+4:r.top-hint.offsetHeight-4
  hint.style.top=(Math.max(2,y)-b.top)+"px"
})
root.addEventListener("pointerout",e=>{
  if(e.target.closest(".tk"))$(".alts",root)?.remove()
})
root.addEventListener("scroll",()=>$(".alts",root)?.remove(),true)
}
