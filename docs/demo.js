"use strict";
const $ = id => document.getElementById(id);
const cache = new Map();
function load(key) {
  if (!cache.has(key)) {
    const bytes = Uint8Array.from(programs[key].hex.match(/../g), x => parseInt(x,16));
    const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes));
    const url = URL.createObjectURL(new Blob([bytes], {type:"application/wasm"}));
    cache.set(key, {...instance.exports, url, size:bytes.length});
  }
  return cache.get(key);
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
    if (active!==key) show(key);
    $("demo").scrollIntoView({block:"nearest"});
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
document.querySelector('.intro .primary').addEventListener('click', () => {
  requestAnimationFrame(() => $("fields").querySelector("input")?.focus());
});
addEventListener("hashchange",start);
start();

// Deliberately small exhaustive search over whole-dollar pairs.
const a = (x,y) => x-y, b = (x,y) => y-x;
function compare() {
  const x = $("sales").valueAsNumber, y = $("cost").valueAsNumber;
  const valid = $("sales").validity.valid && $("cost").validity.valid;
  $("correct").textContent = valid ? dollars(a(x,y)) : "—";
  $("wrong").textContent = valid ? dollars(b(x,y)) : "—";
  $("verdict").textContent = !valid ? "Enter whole dollars from 0 to 10,000." :
    a(x,y)===b(x,y) ? "They agree on this input." : "B gets the sign wrong. A subtracts expenses from revenue.";
  $("witness").textContent = valid && x!==y ? "Reset example" : "Find a counterexample";
}
$("sales").oninput = $("cost").oninput = compare;
$("witness").disabled = false;
$("witness").onclick = () => {
  let pair = [50,50];
  if ($("witness").textContent !== "Reset example") {
    const cases = [50,100,150].flatMap(x => [50,100,150].map(y => [x,y]));
    pair = cases.find(([x,y]) => a(x,y)!==b(x,y));
  }
  [$("sales").value,$("cost").value] = pair;
  compare();
};
compare();

function chart(time) {
  $("accuracy").setAttribute("aria-pressed", !time);
  $("time").setAttribute("aria-pressed", time);
  $("chart").replaceChildren();
  for (const [name,,solved,ms] of results) {
    const label = document.createElement("div"), bar = document.createElement("div");
    label.className = "line";
    label.textContent = name;
    const value = document.createElement("strong");
    value.textContent = time ? ms+" ms" : solved+" / 136";
    label.append(value);
    bar.className = "bar";
    bar.style.width = (time ? ms/Math.max(...results.map(row=>row[3])) : solved/136)*100+"%";
    $("chart").append(label,bar);
  }
  $("caption").textContent = time ? "Median per task, rounded to milliseconds. Lower is better. Excludes warmup and chat." :
    "First attempt on ExecutableBench-136. Higher is better.";
}
$("accuracy").onclick = () => chart(false);
$("time").onclick = () => chart(true);
chart(false);
$("theme").onclick = () => {
  const root = document.documentElement;
  root.dataset.theme = getComputedStyle(root).colorScheme==="dark" ? "light" : "dark";
  $("theme").setAttribute("aria-pressed",root.dataset.theme==="dark");
};
