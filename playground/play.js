import {e,h,input,read,root,shell,$,patch} from "./dom.js"

function command(name,x="",i=0) {
  return read(input(name,(a,b)=>input(x,(c,d)=>e.dash_play(h,a,b,c,d,i))))
}
let active
function show(name,x="",i=0) {
  const reply=command(name,x,i),a=reply.indexOf("\n"),b=reply.indexOf("\n",a+1)
  if(a<0||b<0)throw Error("Invalid view")
  const stored=JSON.parse(reply.slice(0,a))
  document.documentElement.dataset.theme=stored.theme.t
  if(name!=="models"||!active){
    for(const [key,value] of Object.entries(stored)){
      try{localStorage.setItem(key,JSON.stringify(value))}catch{}
    }
  }
  shell.innerHTML=reply.slice(b+1)
  patch(root,shell)
  const jobs=JSON.parse(reply.slice(a+1,b))
  if(jobs.length){
    const job=active=new AbortController()
    Promise.all(jobs.map((x,i)=>complete(x,i,job))).finally(()=>{if(active===job)active=null})
  }
}
function stop(){active?.abort();active=null;show("cancel")}
async function complete(body,index,ctl) {
  try {
    const r=await fetch("/v1/completions",{method:"POST",body:JSON.stringify(body),headers:{"Content-Type":"application/json"},signal:ctl.signal})
    if(!r.ok||!r.body)throw Error((await r.json().catch(()=>null))?.error?.message||r.statusText)
    const reader=r.body.pipeThrough(new TextDecoderStream()).getReader()
    let buffer=""
    for(;;){
      const {done,value}=await reader.read()
      if(ctl.signal.aborted)return
      if(done)throw Error("Generation interrupted")
      buffer=(buffer+value).replaceAll("\r\n","\n")
      for(let end;(end=buffer.indexOf("\n\n"))!==-1;){
        const text=buffer.slice(0,end).split("\n").filter(s=>s.startsWith("data:")).map(s=>s.slice(5).trimStart()).join("\n")
        buffer=buffer.slice(end+2)
        if(!text)continue
        if(text==="[DONE]"){show("done","",index);await reader.cancel();return}
        const token=command("event",text,index)
        if(token)$('[data-result="'+index+'"] .caret')?.insertAdjacentHTML("beforebegin",token)
        if(text.includes('"error"')&&JSON.parse(text).error){show("done","",index);await reader.cancel();return}
      }
    }
  }catch(err){if(!ctl.signal.aborted)show("error",String(err),index)}
}

const prefs={}
for(const key of ["theme","prompt","pick","sampling","view"]){
  try{prefs[key]=JSON.parse(localStorage.getItem(key)||"null")}catch{}
}
show("init",JSON.stringify(prefs))
async function list(){
  try{
    const r=await fetch("/v1/models",{cache:"no-store",signal:AbortSignal.timeout(12000)})
    show("models",await r.text())
  }catch(err){show("offline","inference server unreachable: "+err)}
}
list();setInterval(list,30000)
root.addEventListener("input",event=>{
  const el=event.target
  if(el.dataset.option)show(el.dataset.option,el.type==="checkbox"?String(el.checked):el.value)
})
root.addEventListener("click",event=>{
  const action=event.target.closest("button")?.dataset.action
  if(action==="cancel")stop()
  else if(action)show(action)
})
window.addEventListener("keydown",e=>{
  if(e.key==="Escape")stop()
  if(e.key==="Enter"&&(e.metaKey||e.ctrlKey)){e.preventDefault();show("generate")}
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
