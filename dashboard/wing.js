const sceneSize=102,ringLimit=16
const logo="/logo.svg",pad=44,W=660+pad*2,H=473+pad*2,glyphs=" ·:~≈+*#·:+*≈#%@"
async function silhouette(e){
  const image=new Image();image.src=logo;await image.decode()
  const mask=document.createElement("canvas");mask.width=W;mask.height=H
  const ctx=mask.getContext("2d");ctx.drawImage(image,pad,pad,660,473)
  const alpha=ctx.getImageData(0,0,W,H).data,p=e.blood_alloc(alpha.byteLength,16)
  try{
    new Uint8Array(e.memory.buffer,p,alpha.byteLength).set(alpha)
    if(!e.dash_sdf(p,W*H,W))throw Error("Invalid mask")
    return new Uint8Array(new Uint32Array(e.memory.buffer,p,W*H))
  }finally{e.blood_free(p,alpha.byteLength)}
}
// Evaluate the animated field once per cell, then draw the glyph atlas at
// device resolution. Each pass needs only one full-screen triangle.
const vertex=`#version 300 es
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0.,1.);}`;
const fieldShader=`#version 300 es
precision highp float;
uniform vec2 cell,center;
uniform float width,t,light;
uniform sampler2D sdf;
uniform vec3 pointer;
uniform int waveCount;
uniform vec4 waves[16];
uniform float inverseLength[16];
out vec4 result;
float random(vec2 p){
  vec3 u=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
  u+=dot(u,u.yzx+33.33);
  return fract((u.x+u.y)*u.z);
}
float noise(vec2 p){
  vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
  return mix(mix(random(i),random(i+vec2(1,0)),f.x),mix(random(i+vec2(0,1)),random(i+1.),f.x),f.y);
}
void main(){
  vec2 p=gl_FragCoord.xy*cell;
  vec4 ink;
  vec2 hoverOffset=p-pointer.xy;
  float hover=pointer.z*exp(-dot(hoverOffset,hoverOffset)/3600.);
  // Analytic surface gradient refracts both the butterfly and the surrounding glyphs.
  vec2 slope=vec2(0.);
  float wave=0.;
  for(int i=0;i<waveCount;i++){
    vec4 ring=waves[i];
    vec2 delta=p-ring.xy;
    float r=length(delta),u=(r-ring.z)*inverseLength[i],v=u+.6;
    if(abs(v)>3.)continue;
    float envelope=ring.w*exp(-.9*v*v),z=cos(6.2832*u);
    slope+=delta/max(r,4.)*envelope*(-6.2832*sin(6.2832*u)-1.8*v*z)*inverseLength[i];
    wave+=envelope*z;
  }
  wave=clamp(wave,-1.,1.);
  vec2 bend=30.*slope*inversesqrt(1.+12.*dot(slope,slope));
  vec2 q=p-center-bend;
  q.x/=1.+.018*sin(.9*t);
  vec2 tex=q*660./(width*vec2(${W}.,${H}.))+.5;
  float d=any(lessThan(tex,vec2(0)))||any(greaterThan(tex,vec2(1)))?-64.:(texture(sdf,tex).r*255.-128.)*.5;
  float glow=exp(-pow(max(0.,-d)/29.,2.));
  float shine=exp(-pow(abs(tex.x+.35*tex.y-1.7*fract(t*.11)),2.)*82.);
  vec2 water=p-3.*bend;
  float n=noise(water*.005+vec2(.06*t,.03*t));
  vec2 flow=water*vec2(.004,.010)+vec2(n*2.,-.12*t);
  float sea=pow(max(0.,1.-abs(2.*noise(flow)-1.)),3.);
  float x=.7*sea+.3*noise(flow*2.+n)+.14*wave+.24*hover;
  int glyph=0;
  if(d>=-1.5){
    float depth=clamp((d+1.5)/12.,0.,1.);
    float roundness=sqrt(depth*(2.-depth));
    glyph=9+int(round(6.*roundness));
    float hi=clamp(.57*roundness+.51*shine+.1*wave+.38*hover+.09*sin(t+q.y*.04),0.,1.);
    vec3 rose=mix(vec3(.86,.20,.44),vec3(1.,.83,.90),hi);
    ink=vec4(mix(rose,vec3(.68,.07,.31),.65*light),(.72+.28*roundness)*smoothstep(-1.5,1.2,d));
  }else{
    glyph=int(clamp(floor(4.8*x+glow*1.2),0.,7.));
    float dim=1.-.55*light;
    vec3 tone=mix(vec3(.76,.74,.80)-light*.55,vec3(.91,.34,.57),clamp(glow+n*.19,0.,1.));
    ink=vec4(tone,dim*(.06+.30*x*x+.25*glow+.15*abs(wave)+.17*hover));
  }
  result=vec4((float(glyph)+.5)/16.,ink.g,ink.a,ink.r);
}`;
const fragment=`#version 300 es
precision highp float;
uniform sampler2D atlas,cells;
uniform vec2 px;
uniform float height;
out vec4 color;
void main(){
  vec2 p=vec2(gl_FragCoord.x,height-gl_FragCoord.y)/px;
  vec4 cell=texelFetch(cells,ivec2(p),0);
  int glyph=int(cell.r*16.);
  if(glyph==0)discard;
  vec2 uv=(vec2(glyph%8,glyph/8)+fract(p))/vec2(8.,2.);
  float a=smoothstep(.015,.69,texture(atlas,uv).a)*cell.b;
  float blue=glyph>=8?mix(.41,.92,cell.g):mix(cell.g,cell.a,.5);
  color=vec4(vec3(cell.a,cell.g,blue)*a,a);
}`;

function shader(gl,code){
  const program=gl.createProgram();
  for(const [kind,source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,code]]){
    const shader=gl.createShader(kind);
    gl.shaderSource(shader,source);gl.compileShader(shader);gl.attachShader(program,shader);gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program)??"Butterfly shader");
  return program;
}
function renderer(gl,d){
  const field=shader(gl,fieldShader),inkProgram=shader(gl,fragment);
  const loc=(name)=>gl.getUniformLocation(field,name);
  const rings=new Float32Array(4*ringLimit),freq=new Float32Array(ringLimit);
  const waveCount=loc("waveCount"),waves=loc("waves[0]"),inverseLength=loc("inverseLength[0]");
  gl.useProgram(field);gl.uniform1i(loc("sdf"),1);
  gl.useProgram(inkProgram);
  gl.uniform1i(gl.getUniformLocation(inkProgram,"atlas"),0);
  gl.uniform1i(gl.getUniformLocation(inkProgram,"cells"),2);
  const ink=document.createElement("canvas");
  ink.width=8*18;ink.height=2*30;
  const ctx=ink.getContext("2d");
  ctx.font="bold 24px ui-monospace, monospace";ctx.textAlign="center";ctx.textBaseline="middle";
  [...glyphs].forEach((g,i)=>ctx.fillText(g,(i%8+.5)*18,(Math.floor(i/8)+.5)*30,16));
  for(const [i,name] of ["atlas","sdf"].entries()){
    gl.activeTexture(gl.TEXTURE0+i);
    gl.bindTexture(gl.TEXTURE_2D,gl.createTexture());
    if(i)gl.texImage2D(gl.TEXTURE_2D,0,gl.R8,W,H,0,gl.RED,gl.UNSIGNED_BYTE,d);
    else gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,ink);
    for(const p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,p,gl.LINEAR);
    for(const p of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,p,gl.CLAMP_TO_EDGE);
  }
  const fb=gl.createFramebuffer(),cells=gl.createTexture();
  gl.activeTexture(gl.TEXTURE2);gl.bindTexture(gl.TEXTURE_2D,cells);
  for(const min of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,min,gl.NEAREST);
  let cols=0,rows=0,pending=null;
  return (s)=>{
    if(pending){
      if(gl.clientWaitSync(pending,0,0)===gl.TIMEOUT_EXPIRED)return;
      gl.deleteSync(pending);
    }
    const dx=s.dx,dy=dx*1.69;
    gl.bindFramebuffer(gl.FRAMEBUFFER,fb);
    if(cols!==Math.ceil(s.width/dx)||rows!==Math.ceil(s.height/dy)){
      cols=Math.ceil(s.width/dx);rows=Math.ceil(s.height/dy);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,cols,rows,0,gl.RGBA,gl.UNSIGNED_BYTE,null);
      gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,cells,0);
    }
    gl.useProgram(field);gl.viewport(0,0,cols,rows);gl.uniform2f(loc("cell"),dx,dy);
    gl.uniform2f(loc("center"),s.x,s.y);gl.uniform1f(loc("width"),s.wing);
    gl.uniform1f(loc("t"),s.time);gl.uniform1f(loc("light"),+s.light);
    gl.uniform3f(loc("pointer"),s.px,s.py,s.hover);
    gl.uniform1i(waveCount,s.count);
    if(s.count){
      rings.set(s.values.subarray(22,86));freq.set(s.values.subarray(86));
      gl.uniform4fv(waves,rings);gl.uniform1fv(inverseLength,freq);
    }
    gl.drawArrays(gl.TRIANGLES,0,3);
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.useProgram(inkProgram);
    gl.viewport(0,0,gl.drawingBufferWidth,gl.drawingBufferHeight);
    gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform2f(gl.getUniformLocation(inkProgram,"px"),dx*gl.drawingBufferWidth/s.width,dy*gl.drawingBufferHeight/s.height);
    gl.uniform1f(gl.getUniformLocation(inkProgram,"height"),gl.drawingBufferHeight);
    gl.drawArrays(gl.TRIANGLES,0,3);
    pending=gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE,0);
  };
}
// WebGL-free browsers receive visible glyphs from Blood.
function fallback(canvas,d,e,scene){
  const ctx=canvas.getContext("2d"),mask=e.blood_alloc(d.length,16)
  new Uint8Array(e.memory.buffer,mask,d.length).set(d)
  let cap=0,ptr=0
  return ({width:w,height:h,dx,light})=>{
    const dy=1.65*dx,want=5*Math.ceil(w/dx)*Math.ceil(h/dy)
    if(want>cap){
      if(ptr)e.blood_free(ptr,cap*4)
      cap=want;ptr=e.blood_alloc(cap*4,16)
    }
    const n=e.dash_cells(scene,sceneSize,+light,mask,d.length,ptr,cap)
    const cells=new Float32Array(e.memory.buffer,ptr,n)
    ctx.setTransform(canvas.width/w,0,0,canvas.height/h,0,0);ctx.clearRect(0,0,w,h)
    ctx.textAlign="center";ctx.textBaseline="middle";ctx.font="bold "+dy+"px ui-monospace, monospace"
    for(let i=0;i<n;i+=5){
      const q=cells[i+4]
      ctx.fillStyle=q===-1?"#f56b9d":q===-2?(light?"#71656a":"#bbb0bc"):light?"#b3255a":"rgb("+(214+41*q)+","+(45+152*q)+","+(110+110*q)+")"
      ctx.globalAlpha=cells[i+3];ctx.fillText(glyphs[cells[i+2]],cells[i],cells[i+1],dx)
    }
  }
}

export async function mount(e,handle){
  const layer=document.querySelector(".ocean"),d=await silhouette(e),scene=e.blood_alloc(sceneSize*8,16)
  new Float64Array(e.memory.buffer,scene,sceneSize).fill(0)
  const motion=matchMedia("(prefers-reduced-motion: reduce)")
  let canvas=document.createElement("canvas"),gl=canvas.getContext("webgl2",{antialias:false,alpha:true,depth:false}),render
  try{render=gl?renderer(gl,d):fallback(canvas,d,e,scene)}
  catch{canvas=document.createElement("canvas");gl=null;render=fallback(canvas,d,e,scene)}
  layer.replaceChildren(canvas)
  canvas.dataset.renderer=gl?"WebGL2":"Canvas"
  let mx=0,my=0,inside=false,drag=null,dirty=true,frame=0
  const request=()=>{if(!frame&&!document.hidden)frame=requestAnimationFrame(draw)}
  const resize=()=>{dirty=true;request()}
  const pointer=event=>{
    if(motion.matches)return
    mx=event.clientX;my=event.clientY;inside=event.pointerType!=="touch"
    const water=event.target.closest?.(".flight")
    if(event.type==="pointerdown"&&event.isPrimary&&event.button===0&&water){
      drag=event.pointerId
      water.setPointerCapture(drag)
      e.dash_splash(handle,mx,my,performance.now(),1)
      resize()
    }else if(drag===event.pointerId&&event.type==="pointermove"){
      if(event.buttons&1)e.dash_splash(handle,mx,my,performance.now(),0)
      else drag=null
    }
    const card=event.target.closest?.(".panel")
    if(card){
      const r=card.getBoundingClientRect()
      card.style.setProperty("--gleam-x",Math.round(mx-r.left)+"px")
      card.style.setProperty("--gleam-y",Math.round(my-r.top)+"px")
    }
  }
  for(const type of ["pointermove","pointerdown"])window.addEventListener(type,pointer,{passive:true})
  for(const type of ["pointerup","pointercancel","lostpointercapture"])window.addEventListener(type,event=>{
    if(drag!==event.pointerId)return
    if(type==="pointerup"&&!motion.matches)e.dash_splash(handle,event.clientX,event.clientY,performance.now(),0)
    drag=null
  })
  window.addEventListener("blur",()=>{inside=false;drag=null})
  document.documentElement.addEventListener("pointerleave",()=>{inside=false})
  window.addEventListener("resize",resize,{passive:true})
  const reset=()=>{inside=false;drag=null;resize()}
  document.addEventListener("visibilitychange",reset)
  motion.addEventListener("change",reset)
  const change=new MutationObserver(resize)
  change.observe(document.documentElement,{attributes:true,attributeFilter:["data-theme"]})
  new ResizeObserver(resize).observe(document.querySelector("header"))
  canvas.addEventListener("webglcontextlost",ev=>ev.preventDefault())
  canvas.addEventListener("webglcontextrestored",()=>{if(gl){render=renderer(gl,d);resize()}})
  function draw(ms){
    frame=0
    if(document.hidden)return
    if(motion.matches)dirty=true
    else request()
    const r=document.querySelector(".flight")?.getBoundingClientRect()
    if(!r?.width||!r.height)return
    const w=layer.clientWidth,h=layer.clientHeight
    const p=new Float64Array(e.memory.buffer,scene,sceneSize)
    p.set([w,h,r.left,r.top+scrollY,r.width,r.height,ms,mx,my,+inside,+motion.matches,+!!gl,+dirty])
    if(!e.dash_scene(handle,scene,sceneSize))return
    dirty=false
    const ratio=Math.min(devicePixelRatio||1,2,Math.sqrt(4e6/(w*h)))
    if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(h*ratio)){
      canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio)
    }
    const values=new Float64Array(e.memory.buffer,scene,sceneSize)
    const [wing,x,y,time,px,py,hover,dx,count]=values.subarray(13,22)
    render({width:w,height:h,x,y,wing,time,px,py,hover,dx,count,values,light:document.documentElement.dataset.theme==="light"})
  }
  request()
}
