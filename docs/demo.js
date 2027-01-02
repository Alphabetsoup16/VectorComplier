"use strict";
const $ = id => document.getElementById(id);
const theme = $("theme");
document.documentElement.dataset.theme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
theme.setAttribute("aria-pressed", String(document.documentElement.dataset.theme === "dark"));
theme.onclick = () => {
  const dark = theme.getAttribute("aria-pressed") !== "true";
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  theme.setAttribute("aria-pressed", String(dark));
};

// Old links land on the single current demo or its evidence.
const links = new Map([
  ["results", ["arena-v3", "scale", "start"]],
  ["how", ["studio", "trace", "proofLab", "verify", "research"]],
  ["demo", ["pipeline", "payroll", "examples", "tickets", "cloud"]],
]);
function legacyLink() {
  for (const [id, names] of links) {
    if (names.includes(location.hash.slice(1))) $(id).scrollIntoView();
  }
}
window.addEventListener("hashchange", legacyLink);
legacyLink();

function mount() {
  const bytes = Uint8Array.from(recording.wasm.match(/../g), pair => parseInt(pair, 16));
  const {run} = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
  const input = $("sold");
  const usd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });
  const buttons = document.querySelectorAll("[data-count]");
  const seats = Array.from({length: 100}, (_, i) => {
    const seat = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    const column = i % 20;
    const x = 12 + column * 20 + (column >= 10 ? 16 : 0);
    const y = 43 + Math.floor(i / 20) * 22 + 18 * (1 - ((x - 210) / 200) ** 2);
    seat.setAttribute("x", x - 7);
    seat.setAttribute("y", y);
    seat.setAttribute("rx", 4);
    seat.setAttribute("width", 14);
    seat.setAttribute("height", 14);
    $("seats").append(seat);
    return seat;
  });
  function play() {
    const n = input.valueAsNumber;
    const profit = run(n, 25, 1500);
    seats.forEach((seat, i) => seat.classList.toggle("filled", i < n));
    buttons.forEach(button => button.setAttribute("aria-pressed", String(+button.dataset.count === n)));
    $("count").textContent = n + " of 100";
    $("outcome").textContent = profit < 0 ? "Loss" : profit === 0 ? "Break even" : "Profit";
    $("ticket").classList.toggle("loss", profit < 0);
    $("amount").textContent = usd.format(profit);
    $("math").textContent = n + " × $25 − $1,500";
  }
  play();
  input.disabled = false;
  input.oninput = play;
  for (const button of buttons) {
    button.disabled = false;
    button.onclick = () => { input.value = button.dataset.count; play(); };
  }
  $("wasm").href = URL.createObjectURL(new Blob([bytes], {type:"application/wasm"}));
  const python = "return" + recording.expression;
  $("python").textContent = python;
  $("source").href = URL.createObjectURL(new Blob(["def run(x, y, z):\n    " + python + "\n"], {type:"text/plain"}));
  $("status").textContent = "Running Wasm";
}
try {
  mount();
} catch {
  $("status").textContent = "Wasm unavailable";
  $("math").textContent = "Try a browser with WebAssembly enabled.";
  $("wasm").hidden = $("source").hidden = true;
}
