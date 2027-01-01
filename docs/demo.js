"use strict";
const $ = id => document.getElementById(id);

function revealTest() {
  const target = document.getElementById(location.hash.slice(1));
  if ($("examples").contains(target)) $("examples").open = true;
  if (location.hash === "#verify") $("verify").open = true;
}
window.addEventListener("hashchange", revealTest);
revealTest();

const rule = $("rule");
const prices = [...$("prices").querySelectorAll("input")];
const money = cents => "$" + (cents / 100).toFixed(2);
let invoice, policy, copy, stage;

function calculate() {
  const valid = prices.every(input => input.validity.valid);
  $("priceError").hidden = valid;
  $("total").textContent = "—";
  $("breakdown").textContent = $("invoke").textContent = "";
  $("sampleCall").hidden = !valid || !invoice;
  if (!valid || !invoice) return;
  const args = prices.map(input => Math.round(input.valueAsNumber * 100));
  const [sum, discount, tax, total] = invoice.run(...args);
  $("sampleCall").textContent = `>>> run(${args.join(", ")})\n(${[sum, discount, tax, total].join(", ")})`;
  $("total").textContent = money(total);
  $("breakdown").textContent = money(sum) + " - " + money(discount) + " discount + " + money(tax) + " tax";
  $("invoke").textContent =
    "wasmtime --invoke run invoice.wasm " +
    args.join(" ") +
    "\n# " +
    [sum, discount, tax, total].join(" ");
}

function compare() {
  const { threshold, inclusive } = policy;
  if (!stage) copy = compileInvoice({ ...policy, inclusive: !inclusive });
  const discount = (program, x) => program.run(x, 0, 0)[1];
  const pair = [threshold - 1, threshold, threshold + 1];
  const x = stage ? pair.find(v => discount(invoice, v) !== discount(copy, v)) : pair[2];
  if (stage === 2) {
    copy = compileInvoice(policy);
    if (!pair.every(v => discount(invoice, v) === discount(copy, v))) throw Error("Retest failed");
  }
  $("boundary").textContent =
    "One item at " +
    money(x) +
    ". Your rule discounts items " +
    (inclusive ? "at least " : "over ") +
    money(threshold) +
    ".";
  $("correct").textContent = money(discount(invoice, x));
  $("wrong").textContent = money(discount(copy, x));
  $("verdict").textContent = [
    "Both agree here. Check one cent below, at and above the threshold.",
    "The copy " +
      (inclusive ? "excludes" : "includes") +
      " the exact threshold. Your rule " +
      (inclusive ? "includes" : "excludes") +
      " it.",
    "The copy now uses your comparison. Both agree on all three test prices."
  ][stage];
  $("witness").textContent = ["Find the difference", "Use my rule and retest", "Start again"][stage];
}

$("witness").addEventListener("click", () => {
  stage = (stage + 1) % 3;
  compare();
});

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
  rule.setAttribute("aria-invalid", String(!policy));
  $("offer").disabled = !policy || policy.percent === 30;
  $("witness").textContent = "Find the difference";
  $("verify").hidden = !policy;
  $("ruleError").hidden = !!policy;
  $("files").hidden = $("artifact").hidden = $("witness").disabled = !policy;
  if (!policy) {
    $("correct").textContent = $("wrong").textContent = "—";
    $("boundary").textContent = "Fix the invoice rule above to compare programs.";
    $("verdict").textContent = "";
    $("ruleError").textContent =
      "Use the pattern “Take 20% off items over $100, then add 10% tax.” Use whole numbers for the discount (1 to 100%), threshold ($1 to $9,999) and tax (0 to 100%).";
  } else {
    invoice = compileInvoice(policy);
    const { bytes, module } = invoice;
    const href = URL.createObjectURL(new Blob([bytes], { type: "application/wasm" }));
    Object.assign($("invoice"), { href, download: "invoice.wasm", textContent: "↓ Download invoice.wasm" });
    const source = invoicePython(policy);
    $("pythonFile").href = URL.createObjectURL(new Blob([source], { type: "text/plain" }));
    $("sourcePreview").textContent = source.trim();
    $("wasmFile").href = href;
    const test = policy.inclusive ? "≥" : ">";
    $("binaryPreview").textContent =
      `price ${test} ${money(policy.threshold)} -> ${policy.percent}% off -> ${policy.tax}% tax\n` +
      `${bytes.length} bytes · Valid module · Exports run`;
    $("weight").textContent = bytes.length + " bytes";
    $("imports").textContent =
      "Valid WebAssembly · " +
      WebAssembly.Module.imports(module).length +
      " imports · No external functions required.";
    $("digest").textContent = "Unavailable";
    crypto.subtle?.digest("SHA-256", bytes).then(hash => {
      if (invoice?.bytes === bytes) {
        $("digest").textContent = Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, "0")).join("");
      }
    });
    stage = 0;
    compare();
  }
  calculate();
}

for (const price of prices) {
  Object.assign(price, { min: 0, max: 10000, step: 0.01 });
  price.addEventListener("input", calculate);
}
rule.addEventListener("input", build);
$("offer").addEventListener("click", () => {
  rule.value = rule.value.replace(/\d+%/, "30%");
  build();
});
$("reset").addEventListener("click", () => {
  for (const input of [rule, ...prices]) input.value = input.defaultValue;
  build();
});
try {
  build();
  $("builder").hidden = false;
} catch {
  $("error").textContent = "The invoice compiler needs a browser with multi-value WebAssembly.";
}

const metrics = [
  ["accuracy", " / 136", "First attempt on ExecutableBench-136. Higher is better."],
  ["time", " ms", "Median per task, rounded to milliseconds. Lower is better. Excludes warmup and chat."],
  ["tokens", "", "Average text tokens generated per task. Excludes the prompt and internal instructions."]
];
function chart(index) {
  metrics.forEach(([id], i) => $(id).setAttribute("aria-pressed", String(i === index)));
  $("chart").replaceChildren();
  const max = index === 0 ? 136 : Math.max(...results.map(row => row[index + 2]));
  for (const [name, , ...values] of results) {
    const label = document.createElement("div");
    const bar = document.createElement("div");
    label.className = "line";
    label.textContent = name;
    const value = document.createElement("strong");
    value.textContent = values[index] + metrics[index][1];
    label.append(value);
    bar.className = "bar";
    bar.style.width = (values[index] / max) * 100 + "%";
    $("chart").append(label, bar);
  }
  $("caption").textContent = metrics[index][2];
}
metrics.forEach(([id], i) => $(id).addEventListener("click", () => chart(i)));
chart(0);

$("theme").addEventListener("click", () => {
  const root = document.documentElement;
  root.dataset.theme = getComputedStyle(root).colorScheme === "dark" ? "light" : "dark";
  $("theme").setAttribute("aria-pressed", String(root.dataset.theme === "dark"));
});
