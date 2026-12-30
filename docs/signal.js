"use strict";

// The public SDK's i32 arena ABI. Only the host draws the graph.
function runSignal(mod, samples, threshold) {
  const input = new Int32Array(mod.memory.buffer, 64, 256);
  if (samples.length > input.length) throw new RangeError("At most 256 samples");
  input.set(samples);
  const n = mod.run(64, samples.length, 4096, threshold);
  return Array.from(new Int32Array(mod.memory.buffer, 4096, n));
}

function checkSignal(key, mod) {
  const cases = [[], [0], [0,25], [26,0], [25,25,24,50], [100,0,100],
    Array.from({length:256}, (_,i) => i%101)];
  for (const a of cases) {
    const expected = key==="stats" ? [a.length, a.reduce((s,x)=>s+x,0), a.length?Math.min(...a):0, a.length?Math.max(...a):0]
      : key==="filter" ? a.filter(x=>x>=25)
      : a.flatMap((x,i)=>i && Math.abs(x-a[i-1])>25 ? [i] : []);
    const actual = runSignal(mod,a,25);
    if (actual.length!==expected.length || actual.some((v,i)=>v!==expected[i])) {
      throw new Error("Unexpected output for ["+a.join(", ")+"]");
    }
  }
  return cases.length;
}

function startSignal() {
  const wave=$("wave"), limit=$("limit"), buttons=$("modes").querySelectorAll("button");
  const clamp = n => Math.max(0,Math.min(100,Math.round(n)));
  const generate = phase => Array.from({length:96},(_,i) => clamp(
    45+10*Math.sin(i*.25+phase)+5*Math.cos(i*.61-phase)+3*Math.sin(i*2.1)
    + (i===22 || i===68 ? 43 : i===49 ? -34 : 0)));
  let a=generate(0), selected=22, key, mod;
  function render() {
    const t=Number(limit.value), result=runSignal(mod,a,t);
    $("level").textContent=t;
    const jumps=key==="jumps", stats=key==="stats";
    $("request").textContent=stats ? "Return the count, sum, lowest and highest readings."
      : jumps ? "Flag every jump or drop greater than "+t+"."
      : "Keep every reading of "+t+" or more.";
    $("signalAnswer").textContent=stats ? result[0]+" readings" :
      result.length+(jumps ? (result.length===1?" change":" changes") : " kept");
    $("signalValues").textContent=stats ? "Sum "+result[1]+" · Min "+result[2]+" · Max "+result[3]
      : result.length ? (jumps?"Positions ":"Values ")+result.slice(0,7).join(", ")+(result.length>7?" …":"")
      : "No matches";
    $("timeResult").textContent="";
    const w=wave.clientWidth || 480;
    const x=i=>10+i*(w-20)/(a.length-1), y=v=>146-v*1.15;
    const points=a.map((v,i)=>x(i)+","+y(v)).join(" ");
    const markers=jumps ? result : stats ? [] : a.flatMap((v,i)=>v>=t?[i]:[]);
    const guides=stats ? [result[2],result[3]] : jumps ? [] : [t];
    const text="["+selected+"]  "+a[selected];
    wave.setAttribute("viewBox","0 0 "+w+" 160");
    wave.setAttribute("aria-valuenow",a[selected]);
    wave.setAttribute("aria-valuetext","Reading "+selected+", value "+a[selected]);
    // Every interpolated coordinate and label is numeric.
    wave.innerHTML=`
      <defs><linearGradient id="wash" x1="0" y1="0" x2="0" y2="1">
      <stop stop-color="var(--blue)" stop-opacity=".2"/><stop offset="1" stop-color="var(--blue)" stop-opacity="0"/></linearGradient></defs>
      <path d="${[0,25,50,75,100].map(v=>"M10 "+y(v)+"H"+(w-10)).join(" ")}" stroke="var(--line)"/>
      <polygon points="10,146 ${points} ${w-10},146" fill="url(#wash)"/>
      <polyline points="${points}" stroke="var(--blue)" stroke-width="2" stroke-linejoin="round" fill="none"/>
      ${guides.map(v=>`<path stroke="var(--green)" stroke-dasharray="5 4" d="M10 ${y(v)}H${w-10}"/>`).join("")}
      ${markers.map(i=>`<circle cx="${x(i)}" cy="${y(a[i])}" r="4" fill="var(--sun)" stroke="var(--panel)"/>`).join("")}
      <path stroke="var(--muted)" stroke-dasharray="2 3" d="M${x(selected)} 23V146"/>
      <circle cx="${x(selected)}" cy="${y(a[selected])}" r="7" stroke="var(--blue)" stroke-width="2" fill="none"/>
      <text x="${Math.max(46,Math.min(w-46,x(selected)))}" y="16" text-anchor="middle" fill="var(--text)">${text}</text>`;
  }
  function select(mode) {
    key=mode;
    mod=load(key,signalPrograms);
    buttons.forEach(b=>b.setAttribute("aria-pressed",b.dataset.mode===key));
    $("limitRow").hidden=key==="stats";
    $("moduleLink").href=mod.url;
    $("moduleLink").download=key+".wasm";
    $("moduleLink").textContent="Wasm · "+mod.size+" B ↓";
    $("choices").textContent=signalPrograms[key].instructions.join("  ");
    $("listing").textContent=signalPrograms[key].listing;
    $("explain").textContent={
      jumps:"Compare neighboring readings. If the absolute difference exceeds the threshold, emit the second index. Positions start at zero.",
      stats:"Scan once and return four integers. An empty signal returns four zeros.",
      filter:"Compare each reading with the threshold. Write matching values in the original order, including duplicates."
    }[key];
    $("checkResult").textContent="";
    render();
  }
  function edit(e) {
    const box=wave.getBoundingClientRect();
    selected=Math.min(a.length-1,Math.max(0,Math.round((e.clientX-box.left-10)*(a.length-1)/(box.width-20))));
    a[selected]=clamp((146-(e.clientY-box.top)*160/box.height)/1.15);
    render();
  }
  wave.onpointerdown=e=>{wave.setPointerCapture(e.pointerId);edit(e);};
  wave.onpointermove=e=>{if(wave.hasPointerCapture(e.pointerId))edit(e);};
  wave.onkeydown=e=>{
    switch(e.key) {
      case "ArrowLeft":selected=Math.max(0,selected-1);break;
      case "ArrowRight":selected=Math.min(a.length-1,selected+1);break;
      case "ArrowUp":a[selected]=clamp(a[selected]+1);break;
      case "ArrowDown":a[selected]=clamp(a[selected]-1);break;
      case "Home":a[selected]=0;break;
      case "End":a[selected]=100;break;
      default:return;
    }
    e.preventDefault();render();
  };
  limit.oninput=render;
  buttons.forEach(b=>b.onclick=()=>select(b.dataset.mode));
  $("restore").onclick=()=>{a=generate(0);selected=22;limit.value=25;render();};
  $("shuffle").onclick=()=>{a=generate(Math.random()*6.28);render();};
  $("spike").onclick=()=>{
    selected=(selected+17)%a.length;
    a[selected]=a[selected]===100?0:100;
    render();
  };
  $("challenge").onclick=()=>{
    try {
      $("checkResult").textContent=checkSignal(key,mod)+" edge cases passed, including empty and 256 readings. "+(key==="stats"?"":"Test threshold 25. ")+"Sample checks only.";
    } catch (error) { $("checkResult").textContent=error.message; }
  };
  $("speed").onclick=()=>{
    const t=Number(limit.value);
    runSignal(mod,a,t);
    const start=performance.now();
    for(let i=0;i<10000;i++) mod.run(64,a.length,4096,t);
    const elapsed=performance.now()-start;
    $("timeResult").textContent="10,000 warm calls × "+a.length+" readings in "+(elapsed<.1?"under 0.1":elapsed.toFixed(1))+" ms here. Includes the JS loop. Excludes compilation, input setup and reading results.";
  };
  $("instrument").hidden=false;
  select("jumps");
  new ResizeObserver(render).observe(wave);
}

if (typeof module !== "undefined") module.exports={runSignal,checkSignal};
if (typeof document !== "undefined") {
  try { startSignal(); }
  catch {
    $("instrument").hidden=true;
    $("signalError").textContent="The signal demo needs WebAssembly. Try the local examples below.";
  }
}
