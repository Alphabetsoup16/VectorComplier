"use strict";
const $ = id => document.getElementById(id);
const cache = new Map();
function load(key, catalog = programs) {
  const entry = catalog[key];
  if (!cache.has(entry)) {
    const bytes = Uint8Array.from(entry.hex.match(/../g), x => parseInt(x,16));
    const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes));
    const url = URL.createObjectURL(new Blob([bytes], {type:"application/wasm"}));
    cache.set(entry, {...instance.exports, url, size:bytes.length});
  }
  return cache.get(entry);
}

function draw(steps) {
  const flow = $("flow");
  flow.replaceChildren();
  steps.forEach(step => {
    const node = document.createElement("span");
    node.textContent = step;
    flow.append(node);
  });
}

let active;
function show(key) {
  const d = demos[key], file = d.file+".wasm", mod = load(key);
  active = key;
  $("lab").dataset.example = key;
  for (const button of $("tabs").children) button.setAttribute("aria-pressed", button.dataset.key === key);
  $("question").textContent = d.title;
  $("unit").textContent = d.unit;
  $("hint").textContent = d.hint;
  $("units").textContent = d.units;
  $("wat").textContent = programs[key].wat;
  $("hex").textContent = programs[key].hex.match(/../g).join(" ");
  Object.assign($("download"), {href:mod.url, download:file, textContent:"↓ "+file});
  $("size").textContent = mod.size+" bytes";
  $("share").href = "#"+key;
  $("fields").replaceChildren();
  const inputs = d.fields.map(([name, initial, max, step=1]) => {
    const label = document.createElement("label"), input = document.createElement("input");
    if (key === "flags") Object.assign(input, {type:"checkbox", checked:Boolean(initial)});
    else if (max === undefined) Object.assign(input, {type:"text", maxLength:64, value:initial});
    else Object.assign(input, {type:"number", min:0, max, step, required:true, value:initial});
    label.append(name, input);
    $("fields").append(label);
    input.oninput = update;
    return input;
  });
  function update() {
    const values = inputs.map(x => x.type==="checkbox" ? +x.checked : x.type==="text" ? x.value : x.valueAsNumber);
    const reset = values.every((v,i) => v===d.preset[1][i]);
    $("preset").textContent = reset ? "Reset example" : d.preset[0];
    $("preset").onclick = () => {
      inputs.forEach((x,i) => {
        const v = reset ? d.fields[i][1] : d.preset[1][i];
        if (x.type==="checkbox") x.checked = Boolean(v);
        else x.value = v;
      });
      update();
    };
    const bad = inputs.find(x => !x.validity.valid);
    for (const field of inputs) {
      field.removeAttribute("aria-invalid");
      field.removeAttribute("aria-describedby");
    }
    const args = bad ? null : d.args ? d.args(values, mod.memory) : values;
    $("command").hidden = !!mod.memory || !args;
    if (!args) {
      draw([]);
      $("answer").textContent = "—";
      const field = bad || inputs[0];
      field.setAttribute("aria-invalid", "true");
      field.setAttribute("aria-describedby", "hint");
      $("hint").textContent = bad ? bad.parentNode.textContent+" must be between 0 and "+bad.max+
        (bad.step==="1" ? " in whole numbers." : " in steps of "+bad.step+".") : d.hint;
      return;
    }
    const result = mod.run(...args);
    $("answer").classList.toggle("long-total",key==="tickets" && result>=100000);
    draw(d.steps(values,args));
    $("answer").textContent = d.format ? d.format(result) : result;
    $("hint").textContent = reset && d.presetHint ? d.presetHint : d.hint;
    $("command").textContent = "wasmtime --invoke run "+file+" "+args.join(" ")+"\n# "+result;
  }
  update();
}
function route() {
  const key = location.hash.slice(1);
  if (Object.hasOwn(demos,key)) {
    $("examples").open = true;
    if (active!==key) show(key);
    $("examples").scrollIntoView({block:"start"});
  } else if (!active) show("tickets");
}
function start() {
  try {
    route();
    $("lab").hidden = false;
    if (Object.hasOwn(demos,location.hash.slice(1))) route();
  } catch {
    $("lab").hidden = true;
    $("error").textContent = "WebAssembly couldn’t start. Try the local instructions below.";
  }
}
for (const [key,d] of Object.entries(demos)) {
  const b = document.createElement("button");
  b.dataset.key = key;
  b.textContent = d.tab;
  b.onclick = () => {location.hash = key;};
  $("tabs").append(b);
}
addEventListener("hashchange",start);
start();

const rule = $("rule"), prices = [...$("prices").querySelectorAll("input")];
const money = cents => "$"+(cents/100).toFixed(2);
let invoice, policy, copy, stage;

function calculate() {
  const valid = prices.every(input => input.validity.valid);
  $("priceError").hidden = valid;
  $("total").textContent = "—";
  $("breakdown").textContent = $("invoke").textContent = "";
  if (!valid || !invoice) return;
  const args = prices.map(input => Math.round(input.valueAsNumber*100));
  const [sum,discount,tax,total] = invoice.run(...args);
  $("total").textContent = money(total);
  $("breakdown").textContent = money(sum)+" − "+money(discount)+" discount + "+money(tax)+" tax";
  $("invoke").textContent = "wasmtime --invoke run invoice.wasm "+args.join(" ")+"\n# "+[sum,discount,tax,total].join(" ");
}

function compare() {
  const {threshold, inclusive} = policy;
  if (!stage) copy = compileInvoice({...policy,inclusive:!inclusive});
  const discount = (program,x) => program.run(x,0,0)[1];
  const pair = [threshold-1,threshold,threshold+1];
  const x = stage ? pair.find(v => discount(invoice,v)!==discount(copy,v)) : pair[2];
  if (stage===2) {
    copy = compileInvoice(policy);
    if (!pair.every(v => discount(invoice,v)===discount(copy,v))) throw Error("Retest failed");
  }
  $("boundary").textContent = "One item at "+money(x)+". Your rule discounts items "+(inclusive?"at least ":"over ")+money(threshold)+".";
  $("correct").textContent = money(discount(invoice,x));
  $("wrong").textContent = money(discount(copy,x));
  $("verdict").textContent = [
    "Both agree here. Check one cent below, at and above the threshold.",
    "The copy "+(inclusive?"excludes":"includes")+" the exact threshold. Your rule "+(inclusive?"includes":"excludes")+" it.",
    "The copy now uses your comparison. Both agree on all three test prices."
  ][stage];
  $("witness").textContent = ["Find a counterexample","Use my rule and retest","Start again"][stage];
}
$("witness").onclick = () => {
  stage = (stage+1)%3;
  compare();
};

function build() {
  if (invoice) {
    URL.revokeObjectURL($("invoice").href);
    URL.revokeObjectURL($("pythonFile").href);
  }
  $("pythonFile").removeAttribute("href");
  $("wasmFile").removeAttribute("href");
  $("invoice").removeAttribute("href");
  invoice = copy = null;
  policy = parseRule(rule.value);
  rule.setAttribute("aria-invalid",!policy);
  $("offer").disabled = !policy || policy.percent === 30;
  $("witness").textContent = "Find a counterexample";
  $("ruleError").hidden = !!policy;
  $("files").hidden = $("artifact").hidden = $("witness").disabled = !policy;
  if (!policy) {
    $("correct").textContent = $("wrong").textContent = "—";
    $("boundary").textContent = "Fix the invoice rule above to compare programs.";
    $("verdict").textContent = "";
    $("ruleError").textContent = "Use the pattern “Take 20% off items over $100, then add 10% tax.” Use whole numbers for the discount (1–100%), threshold ($1–9,999) and tax (0–100%).";
  } else {
    invoice = compileInvoice(policy);
    const {bytes,module} = invoice;
    const href = URL.createObjectURL(new Blob([bytes], {type:"application/wasm"}));
    Object.assign($("invoice"), {href,download:"invoice.wasm",textContent:"↓ Download invoice.wasm"});
    const source = invoicePython(policy);
    $("pythonFile").href = URL.createObjectURL(new Blob([source], {type:"text/plain"}));
    $("sourcePreview").textContent = source.trim();
    $("wasmFile").href = href;
    const test = policy.inclusive ? "≥" : ">";
    $("binaryPreview").textContent = `price ${test} ${money(policy.threshold)} → ${policy.percent}% off → ${policy.tax}% tax\n${bytes.length} bytes · Valid module · Exports run`;
    $("weight").textContent = bytes.length+" bytes";
    $("imports").textContent = "Valid WebAssembly · "+WebAssembly.Module.imports(module).length+" imports · No external functions required.";
    $("digest").textContent = "Unavailable";
    crypto.subtle?.digest("SHA-256",bytes).then(hash => {
      if (invoice?.bytes===bytes) $("digest").textContent = Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,"0")).join("");
    });
    stage = 0;
    compare();
  }
  calculate();
}
for (const price of prices) Object.assign(price,{min:0,max:10000,step:0.01,oninput:calculate});
rule.oninput = build;
$("offer").onclick = () => {
  rule.value = rule.value.replace(/\d+%/, "30%");
  build();
};
$("reset").onclick = () => {
  for (const input of [rule,...prices]) input.value = input.defaultValue;
  build();
};
try {
  build();
  $("builder").hidden = false;
} catch {
  $("error").textContent = "The invoice compiler needs a browser with multi-value WebAssembly.";
}

// Replay an illustration, never invent model traces or per-stage timings.
function walkthrough() {
  const play = $("play"), progress = $("progress");
  const lanes = $("paths").querySelectorAll("ol");
  const captions = ["1 / 3 · Source or instructions", "2 / 3 · Prepare the program", "3 / 3 · Check against $50"];
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let step = -1, timer;
  function advance() {
    step = (step+1)%captions.length;
    for (const lane of lanes) [...lane.children].forEach((item,index) => {
      item.classList.toggle("current",index===step);
      item.classList.toggle("pending",index>step);
    });
    progress.textContent = "Illustration · "+captions[step];
    if (step===2) {
      try {
        const answer = load("tickets").run(8,6,2);
        $("ticketResult").textContent = "$"+answer+(answer===50 ? " ✓" : " ✕");
      } catch {
        $("ticketResult").textContent = "Unavailable";
      }
      play.textContent = "↻ Replay";
    } else if (reduced.matches) {
      play.textContent = "Next step →";
    } else {
      play.textContent = "Ⅱ Pause";
      schedule(2200);
    }
  }
  let deadline, remaining;
  function schedule(ms) {
    deadline = performance.now()+ms;
    timer = setTimeout(() => {timer = undefined; advance();}, ms);
  }
  play.onclick = () => {
    if (timer) {
      remaining = deadline-performance.now();
      $("paths").classList.add("paused");
      clearTimeout(timer);
      timer = undefined;
      play.textContent = "Continue →";
    } else if ($("paths").classList.contains("paused")) {
      $("paths").classList.remove("paused");
      play.textContent = "Ⅱ Pause";
      schedule(remaining);
    } else advance();
  };
  if (typeof WebAssembly !== "undefined") play.hidden = false;
  const metric = arm=>results.find(row=>row[1]===arm);
  const py=metric("raw_python"), wasm=metric("native_wasm_head_rloo");
  for (const [label,row] of [["Python",py],["Execution head",wasm]]) {
    const line = document.createElement("span");
    line.textContent = label+" · "+row[3]+" ms · "+row[4]+" text tokens";
    $("evidence").append(line);
  }
  $("evidence").append("Median build + test time and average text tokens.");
}
walkthrough();

const metrics = [
  ["accuracy", " / 136", "First attempt on ExecutableBench-136. Higher is better."],
  ["time", " ms", "Median per task, rounded to milliseconds. Lower is better. Excludes warmup and chat."],
  ["tokens", "", "Average text tokens generated per task. Excludes the prompt and internal instructions."]
];
function chart(index) {
  metrics.forEach(([id],i) => $(id).setAttribute("aria-pressed",i===index));
  $("chart").replaceChildren();
  const max = index===0 ? 136 : Math.max(...results.map(row=>row[index+2]));
  for (const [name,,...values] of results) {
    const label = document.createElement("div"), bar = document.createElement("div");
    label.className = "line";
    label.textContent = name;
    const value = document.createElement("strong");
    value.textContent = values[index]+metrics[index][1];
    label.append(value);
    bar.className = "bar";
    bar.style.width = values[index]/max*100+"%";
    $("chart").append(label,bar);
  }
  $("caption").textContent = metrics[index][2];
}
metrics.forEach(([id],i) => $(id).onclick = () => chart(i));
chart(0);
$("theme").onclick = () => {
  const root = document.documentElement;
  root.dataset.theme = getComputedStyle(root).colorScheme==="dark" ? "light" : "dark";
  $("theme").setAttribute("aria-pressed",root.dataset.theme==="dark");
};
