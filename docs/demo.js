// Prepared modules from spaces/demo/app.py. No weights, runtime downloads or remote calls.
const demos = {
  tickets: {
    name: "mul-add",
    hex: "0061736d0100000001080160037f7f7f017f030201000707010372756e00000a0d010b00200020016c20026a0f0b",
    question: "What does the whole order cost?",
    fields: [["Tickets", 8, 10000], ["Price ($)", 6, 10000], ["Flat fee ($)", 2, 10000]],
    hint: "The booking fee applies once to the entire order.",
    preset: ["Try 12 tickets", [12, 6, 2]],
    display: (n, [a, b, c]) => ["$" + n.toLocaleString("en-US"), a + " × $" + b + " + $" + c],
    units: "All prices are in whole dollars."
  },
  fee: {
    name: "capped-fee",
    hex: "0061736d0100000001080160037f7f7f017f030201000707010372756e00000a1d011b01017f200020016c4190ce006d21032003200220032002481b0f0b",
    question: "When does a fee hit its cap?",
    fields: [["Amount ($)", 2500, 20000], ["Rate (bps)", 35, 1000], ["Cap ($)", 10, 10000]],
    hint: "35 basis points means 0.35%. The program drops fractions of a cent before applying the cap.",
    preset: ["Try $5,000", [5000, 35, 10]],
    args: ([a, b, c]) => [100 * a, b, 100 * c],
    display: (n, [a, b, c]) => ["$" + (n / 100).toFixed(2), (b / 100).toFixed(2) + "% of $" + a + " · $" + c + " limit"],
    units: "Wasmtime takes the amount in cents, the rate in basis points and the cap in cents. It returns cents."
  },
  flags: {
    name: "changed-flags",
    hex: "0061736d0100000001070160027f7f017f030201000707010372756e00000a0a01080020002001730f0b",
    question: "Which permissions changed?",
    fields: [["Read", 1], ["Write", 0], ["Share", 1]],
    hint: "Start with Read and Write enabled. Toggle the new permissions to compare them with that starting set.",
    preset: ["Change only Share", [1, 1, 1]],
    args: ([a, b, c]) => [3, a + 2 * b + 4 * c],
    display: (n, inputs, args) => {
      const names = ["Read", "Write", "Share"].filter((_, i) => n & (1 << i));
      return [names.join(", ") || "No changes", args.map(binary).join(" XOR ") + " = " + binary(n)];
    },
    units: "Read, Write and Share use bits 1, 2 and 4. XOR returns a mask of changed bits in decimal. It does not decide whether to grant access."
  }
};

const binary = n => n.toString(2).padStart(3, "0");
const byId = id => document.getElementById(id);
const buttons = [...document.querySelectorAll("[data-key]")];
const modules = new Map();
let current;

function show(key) {
  if (!Object.hasOwn(demos, key)) key = "tickets";
  if (key === current) return;
  const demo = demos[key];
  if (!modules.has(key)) {
    const bytes = Uint8Array.from(demo.hex.match(/../g), pair => parseInt(pair, 16));
    const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes));
    const url = URL.createObjectURL(new Blob([bytes], {type: "application/wasm"}));
    modules.set(key, {run: instance.exports.run, size: bytes.length, url, runs: 0});
  }
  const program = modules.get(key);
  const flags = key === "flags";
  const filename = demo.name + ".wasm";
  current = key;
  for (const button of buttons) button.setAttribute("aria-pressed", button.dataset.key === key);
  byId("question").textContent = demo.question;
  byId("hint").textContent = demo.hint;
  byId("filename").textContent = filename;
  byId("size").textContent = program.size + " bytes";
  byId("download").href = program.url;
  byId("download").download = filename;
  byId("units").textContent = demo.units;
  byId("answer").classList.toggle("flags", flags);
  byId("fields").replaceChildren();
  const inputs = demo.fields.map(([name, initial, max]) => {
    const label = document.createElement("label");
    const input = document.createElement("input");
    if (flags) {
      input.type = "checkbox";
      input.checked = Boolean(initial);
    } else {
      Object.assign(input, {type: "number", min: 0, max, step: 1, required: true, value: initial});
    }
    label.append(name, input);
    byId("fields").append(label);
    input.oninput = update;
    return input;
  });

  function update() {
    const invalid = inputs.findIndex(input => !input.validity.valid);
    const values = inputs.map(input => flags ? Number(input.checked) : input.valueAsNumber);
    const reset = values.every((v, i) => v === demo.preset[1][i]);
    byId("preset").textContent = reset ? "Reset example" : demo.preset[0];
    byId("preset").onclick = () => {
      inputs.forEach((input, i) => {
        const value = reset ? demo.fields[i][1] : demo.preset[1][i];
        if (flags) input.checked = Boolean(value);
        else input.value = value;
      });
      update();
    };
    if (invalid >= 0) {
      byId("answer").textContent = "—";
      byId("equation").textContent = "Enter a whole number from 0 to " + inputs[invalid].max + " for " + demo.fields[invalid][0] + ".";
      byId("command").textContent = "Check the inputs above.";
      return;
    }
    const args = demo.args ? demo.args(values) : values;
    const [result, explanation] = demo.display(program.run(...args), values, args);
    byId("answer").textContent = result;
    byId("equation").textContent = explanation;
    byId("command").textContent = "wasmtime --invoke run " + filename + " " + args.join(" ");
    byId("runs").textContent = "Runs · " + ++program.runs;
  }
  update();
}

try {
  show(location.hash.slice(1));
  byId("lab").hidden = false;
  const openExample = () => {
    const key = location.hash.slice(1);
    if (Object.hasOwn(demos, key)) {
      show(key);
      byId("demo").scrollIntoView();
    }
  };
  for (const button of buttons) button.onclick = () => {
    show(button.dataset.key);
    history.replaceState(null, "", "#" + button.dataset.key);
  };
  window.addEventListener("hashchange", openExample);
  openExample();
} catch {
  byId("error").textContent = "This browser could not start WebAssembly. Use the local compiler instructions below.";
}
