// Thin DOM and Canvas host. The Wasm app owns the view, scales, curves, selection and clock.
import {openWindow} from "./window.js"

const root=document.querySelector("#root"),$=(s,el=document)=>el.querySelector(s)
const all=(s,el=document)=>el.querySelectorAll(s)
const app=await openWindow(fetch("/board.wasm?v="+document.documentElement.dataset.build),620,211,matchMedia("(prefers-reduced-motion: reduce)").matches)
const {handle:h,e}=app,encoder=new TextEncoder(),decoder=new TextDecoder()
function input(x,f) {
  const data=typeof x==="string"?encoder.encode(x):x,size=data.length||1,p=e.blood_alloc(size,16)
  if(!p)throw Error("Blood input allocation failed")
  try{new Uint8Array(e.memory.buffer,p,size).set(data);return f(p,data.length)}
  finally{e.blood_free(p,size)}
}
function read(len) {
  if(!len)return ""
  const p=e.blood_alloc(len,16)
  if(!p)throw Error("Blood frame allocation failed")
  try{
    if(e.dash_copy(h,p,len)!==len)throw Error("Missing frame")
    return decoder.decode(new Uint8Array(e.memory.buffer,p,len))
  }finally{e.blood_free(p,len)}
}

// Preserve focus, drag, open disclosure state and scroll while updating telemetry.
function patch(a,b) {
  if(a.nodeType===3){if(a.data!==b.data)a.data=b.data;return}
  if(a.hasAttribute("data-preserve")||a.tagName==="CANVAS")return
  for(const k of a.getAttributeNames())if(!b.hasAttribute(k)&&k!=="open"&&!(k==="disabled"&&a.dataset.delete)&&k!=="style")a.removeAttribute(k)
  for(const attr of b.attributes)if(a.getAttribute(attr.name)!==attr.value)a.setAttribute(attr.name,attr.value)
  if(b.tagName==="TEXTAREA"){if(a.value!==b.value)a.value=b.value;return}
  if(b.tagName==="INPUT"){a.checked=b.checked;if(a.value!==b.value&&(document.activeElement!==a||a.type!=="number"))a.value=b.value}
  let n=a.firstChild
  for(let m=b.firstChild;m;){
    const next=m.nextSibling
    if(!n)a.appendChild(m)
    else {
      const prev=n;n=n.nextSibling
      if(prev.nodeName!==m.nodeName||prev.dataset?.key!==m.dataset?.key)prev.replaceWith(m)
      else patch(prev,m)
    }
    m=next
  }
  while(n){const next=n.nextSibling;n.remove();n=next}
  if(a.tagName==="SELECT"){
    const selected=$('option[selected]',a)
    if(selected&&a.value!==selected.value)a.value=selected.value
  }
}
const shell=document.createElement("div")
shell.id=root.id

export {app,e,h,input,read,root,shell,$,all,patch}
