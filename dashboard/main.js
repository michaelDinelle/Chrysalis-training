import {playground} from "./play.js"
import {app,e,h,input,read,root,shell,$,all,patch} from "./dom.js"
import {EV,STRIDE} from "./abi.js"
import {createStrokePainter} from "./render.js"
import {mount} from "./wing.js"
let started=0,wing=false,frameQueued=0,mouse=null,drag=null,online=false
function show(cmd,x=""){
  const data=read(input(cmd,(ptr,n)=>input(x,(q,k)=>e.dash_view(h,ptr,n,q,k))))
  if(!data){if(cmd==="data")throw Error("Invalid telemetry response");return}
  const end=data.indexOf("\n"),theme=data.slice(0,end)
  const doc=document.documentElement
  if(doc.dataset.theme!==theme) {
    doc.dataset.theme=theme
    try{localStorage.setItem("theme",theme)}catch{}
  }
  shell.innerHTML=data.slice(end+1)
  patch(root,shell)
  playground()
  for(const t of all("[data-date],[data-tip],[data-full]")){
    const d=new Date(Number(t.dataset.date??t.dataset.tip??t.dataset.full)*1000)
    const text=d.toLocaleString([],t.hasAttribute("data-full")?undefined:{
      ...(d.toDateString()===new Date().toDateString()?{}:{month:"short",day:"numeric"}),hour:"numeric",minute:"2-digit",timeZoneName:"short"})
    if(t.hasAttribute("data-tip"))t.title=text
    else t.textContent=text
  }
  if(cmd==="data"){
    started=performance.now()
    try{sessionStorage.setItem("chrysalis.swatches",read(e.dash_colors(h)))}catch{}
  }
  if(!wing){mount(e,h).catch(err=>console.error(err));wing=true}
  clock()
  repaint()
}
function clock(){
  if(!document.querySelector(".clock"))return
  const utc=new Date().toISOString().slice(11,19)+" UTC"
  if($(".clock").textContent!==utc)$(".clock").textContent=utc
  const delta=(performance.now()-started)/1000
  for(const el of all(".signal[data-age]")){
    const age=Number(el.dataset.age)+delta
    const seconds=Math.floor(age)
    if(el.dataset.seconds===String(seconds))continue
    el.dataset.seconds=String(seconds)
    el.title="Last worker observation "+seconds+" s ago"
    el.classList.toggle("late",age>10)
  }
  const data=read(e.dash_tick(h,delta))
  if(!data)return
  const [time,left,pct,note,stale,status,price,title]=data.split("\n")
  $(".meter b").textContent=time;$(".meter").title=title
  $(".meter .push").textContent=left;$(".track i").style.width=pct
  const tag=$(".ticknote")
  if(tag){tag.textContent=note;tag.classList.toggle("worse",stale==="true")}
  const caption=$(".savedpoints>.caption")
  if(caption)caption.textContent=status
  const receipt=$(".summary>.ledgerline")
  if(receipt)receipt.title=status
  $(".ledgerline span:last-child").textContent=price
}
function draw(el){
  const c=$("canvas",el),width=el.clientWidth,height=el.clientHeight,scale=devicePixelRatio
  if(!width||!height)return
  const w=Math.round(width*scale),ht=Math.round(height*scale)
  if(c.width!==w||c.height!==ht){c.width=w;c.height=ht}
  const ctx=c.getContext("2d")
  ctx.setTransform(scale,0,0,scale,0,0)
  ctx.clearRect(0,0,width,height)
  $(".axes",el).innerHTML=read(e.dash_plot(h,+el.dataset.plot,width))
  const frame=app.step(performance.now(),EV.resize,0,16*width,16*height)
  const paint=createStrokePainter(ctx,frame,new DataView(frame.strokes.buffer,frame.strokes.byteOffset,frame.strokes.byteLength),frame.clipCount)
  for(let i=0;i<frame.strokeCount;i++)paint(i*STRIDE.stroke)
}
function readouts(origin,pos){
  for(const el of all("[data-plot]")){
    const data=read(e.dash_read(h,+el.dataset.plot,+origin.dataset.plot,pos))
    if(!data)continue
    const [html,time,...ys]=data.split("\n")
    $(".hair",el).innerHTML=html
    const legend=el.nextElementSibling
    $("[data-cursor]",legend).textContent=time
    all("b",legend).forEach((b,i)=>{if(b.textContent!==ys[i])b.textContent=ys[i]})
  }
}
function repaint(){
  if(frameQueued)return
  frameQueued=requestAnimationFrame(()=>{
    frameQueued=0
    for(const el of all("[data-plot]"))draw(el)
    if(mouse?.el.isConnected)readouts(mouse.el,mouse.x)
  })
}
function at(e,el){return e.clientX-el.getBoundingClientRect().left}
root.addEventListener("pointermove",ev=>{
  const el=ev.target.closest("[data-plot]")
  if(!el)return
  const x=at(ev,el)
  mouse={el,x};readouts(el,x)
  if(drag&&el===drag.el){
    const bar=document.createElement("i");bar.className="selection"
    bar.style.left=Math.min(x,drag.x)+"px";bar.style.width=Math.abs(x-drag.x)+"px"
    $(".hair",el).append(bar)
  }
})
root.addEventListener("pointerdown",ev=>{
  const el=ev.target.closest("[data-plot]")
  if(!el||ev.button!==0)return
  drag={x:at(ev,el),el}
  el.setPointerCapture(ev.pointerId)
})
root.addEventListener("pointerup",ev=>{
  if(!drag)return
  const {el,x}=drag;drag=null
  if(el.isConnected&&e.dash_zoom(h,+el.dataset.plot,x,at(ev,el)))repaint()
})
root.addEventListener("pointercancel",()=>{drag=null;mouse=null;repaint()})
root.addEventListener("dblclick",ev=>{
  const el=ev.target.closest("[data-plot]")
  if(el&&e.dash_zoom(h,+el.dataset.plot,0,0))repaint()
})
for(const ev of ["pointerover","pointerout"])root.addEventListener(ev,event=>{
  const out=ev==="pointerout"
  const plot=event.target.closest("[data-plot]")
  if(out&&plot&&!plot.contains(event.relatedTarget)&&!drag){mouse=null;readouts(plot,-1)}
  const label=event.target.closest("[data-focus]")
  if(label&&!label.contains(event.relatedTarget)){
    const el=label.parentNode.previousElementSibling
    input(out?"":label.dataset.focus,(p,n)=>e.dash_highlight(h,+el.dataset.plot,p,n))
    draw(el)
  }
})
let compared="",comparisonRequest,book=""
async function comparison(id){
  comparisonRequest?.abort()
  compared=id
  if(!id){show("compare-data","");return}
  const ctl=comparisonRequest=new AbortController()
  try{
    const resp=await fetch("/api/state?cohort="+encodeURIComponent(id),{signal:AbortSignal.any([ctl.signal,AbortSignal.timeout(12000)])})
    if(!resp.ok)throw Error("comparison unavailable")
    const data=new Uint8Array(await resp.arrayBuffer())
    if(!ctl.signal.aborted)show("compare-data",data)
  }catch(err){if(!ctl.signal.aborted){compared="";show("compare-error")}}
}
let cohort="",abort,timer,etag="",cursor="",interval=1000
async function poll(){
  const ctl=abort=new AbortController()
  try{
    const r=await fetch("/api/state?cohort="+encodeURIComponent(cohort),{
      signal:AbortSignal.any([ctl.signal,AbortSignal.timeout(12000)]),headers:{...(etag?{"If-None-Match":etag}:{}),...(cursor?{"X-Chrysalis-After":cursor}:{})}})
    if(r.status!==304){
      if(!r.ok)throw Error(r.statusText)
      const data=new Uint8Array(await r.arrayBuffer())
      if(ctl.signal.aborted)return
      show("data",data)
      const key=r.headers.get("X-Chrysalis-Book")||""
      if(key!==book&&compared)comparison(compared)
      book=key
      cursor=r.headers.get("X-Chrysalis-After")||""
      interval=cursor?250:1000
      etag=r.headers.get("etag")||""
    }else if(!online)show("online")
    if(r.status===304)playground()
    online=true
  }catch(err){
    if(ctl.signal.aborted)return
    etag="";cursor="";interval=1000
    if(online){online=false;show("offline")}
    if(!wing)root.textContent="Connection interrupted · retrying…"
    console.error(err)
  }
  if(!ctl.signal.aborted)timer=setTimeout(poll,document.hidden?10000:interval)
}
root.addEventListener("input",ev=>{
  const x=ev.target,k=x.dataset.option
  if(!k)return
  if(k==="compare"){comparison(x.value);return}
  if(k==="cohort"){
    cohort=x.value;abort?.abort();clearTimeout(timer);etag="";cursor="";mouse=null;drag=null;poll()
  }else show(k,x.type==="checkbox"?String(x.checked):x.value)
})
root.addEventListener("click",async ev=>{
  const button=ev.target.closest("button")
  if(!button)return
  const {action,delete:id,confirm:msg,version}=button.dataset
  if(id){
    if(!confirm(msg))return
    button.disabled=true
    try {
      const r=await fetch("/api/runs/"+encodeURIComponent(id),{method:"DELETE",headers:{"X-Confirm-Run":id,"If-Match":'"'+version+'"'}})
      if(!r.ok)throw Error(await r.text()||"Delete failed")
      location.reload()
    }catch(err){alert(String(err));button.disabled=false}
  }else if(action){
    const navigation=button.closest("header") && action!=="theme" && button.getAttribute("aria-pressed")!=="true"
    show(action)
    if(navigation)scrollTo(0,0)
  }
})
window.addEventListener("resize",repaint,{passive:true})
try{show("palette",sessionStorage.getItem("chrysalis.swatches")||"[]")}catch{}
try{if(localStorage.getItem("theme")==="light")show("theme")}catch{}
document.addEventListener("visibilitychange",()=>{
  if(document.hidden)return
  abort?.abort();clearTimeout(timer);poll()
})
setInterval(()=>{if(!document.hidden)clock()},250)
poll()
