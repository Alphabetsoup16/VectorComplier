"use strict";

// Public model recordings are immutable. This host supplies the policy and data.
const studio = (() => {
  const bytes = (hex) => Uint8Array.from(hex.match(/../g), (pair) => parseInt(pair, 16));
  const load = (data) => new WebAssembly.Instance(new WebAssembly.Module(data)).exports.run;
  const money = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
  const dollars = (cents) => money.format(cents / 100);
  const operations = (body) =>
    body.map((i) => (i.op === "local_get" ? "xyz"[i.index] : i.op.replace("i32_", "")));
  const reference = {
    pay: (x, y, z) => (Math.imul(x, y) + z) | 0,
    subtract: (x, y) => (x - y) | 0,
    cap: Math.min,
    add: (x, y) => (x + y) | 0,
    floor: Math.max,
  };

  function payroll(ops, hours, rate, bonus, limit, percent) {
    const regular = ops.cap(hours, limit);
    const extra = ops.floor(0, ops.subtract(hours, limit));
    const gross = ops.add(ops.pay(regular, rate, bonus), ops.pay(extra, Math.ceil((3 * rate) / 2), 0));
    return ops.subtract(gross, Math.floor((gross * percent + 50) / 100));
  }

  // Both timed loops read the same interleaved rows in Wasm memory.
  function prepareBatch(hex) {
    const {memory, sum} = new WebAssembly.Instance(new WebAssembly.Module(bytes(hex))).exports;
    return {
      allocate(count) {
        if (!Number.isInteger(count) || count < 0 || count > 1000000) throw RangeError("Invalid row count");
        const more = count * 12 - memory.buffer.byteLength;
        if (more > 0) memory.grow(Math.ceil(more / 65536));
        return new Int32Array(memory.buffer, 0, count * 3);
      },
      run(rows, limit, percent) {
        return Number(sum(rows.byteLength, limit, percent));
      },
    };
  }

  function jsGross(h, r, bonus, limit) {
    return Math.min(h, limit) * r + bonus + Math.max(0, h - limit) * Math.ceil(3 * r / 2);
  }

  function jsTotal(rows, limit, percent) {
    let total = 0;
    for (let i = 0; i < rows.length; i += 3) {
      const h = rows[i], r = rows[i + 1];
      const gross = jsGross(h, r, rows[i + 2], limit);
      total += gross - Math.floor((gross * percent + 50) / 100);
    }
    return total;
  }

  const header = "department,hours,rate_cents,bonus_cents";
  function parseCSV(text) {
    const lines = text.trim().split(/\r?\n/);
    if (lines.shift() !== header || !lines.length || lines.length > 10000)
      throw Error("Use the sample header and 1 to 10,000 rows.");
    return lines.map((line, i) => {
      const [dept, hours, rate, bonus] = line.split(",").map(Number);
      if (
        !/^\d{1,7}(,\d{1,7}){3}$/.test(line) ||
        dept < 1 ||
        dept > 4 ||
        hours > 80 ||
        rate < 1 ||
        rate > 100000 ||
        bonus > 1000000
      )
        throw Error("Check row " + (i + 2) + ". Previous data retained.");
      return [dept, hours, rate, bonus];
    });
  }
  function sample(i) {
    return [1 + (i % 4), 24 + ((i * 17) % 33), 1800 + ((i * 37) % 4201), i % 7 === 0 ? 7500 : 0];
  }
  function pythonPay(count, limit, percent, custom) {
    return `from statistics import median
from time import perf_counter

def net(hours, rate, bonus):
    base = min(hours, ${limit}) * rate + bonus
    extra = max(0, hours - ${limit})
    gross = base + extra * ((3 * rate + 1) // 2)
    return gross - (gross * ${percent} + 50) // 100

rows = ${
      custom
        ? JSON.stringify(custom)
        : `[(1+i%4, 24+(17*i)%33, 1800+(37*i)%4201,
         7500 if i%7 == 0 else 0) for i in range(${count})]`
    }

def batch():
    return sum(net(h, r, b) for _, h, r, b in rows)

print("Net cents:", batch())
times = []
for _ in range(5):
    start = perf_counter()
    total = batch()
    times.append((perf_counter()-start)*1000)
print("Median ms:", median(times))
`;
  }

  function mount(data) {
    const $ = (id) => document.getElementById(id);
    const ops = {};
    const choices = $("requestChoice");
    for (const [id, ex] of Object.entries(data.examples)) {
      ops[id] = load(bytes(ex.wasm));
      choices.add(new Option(ex.prompt, id));
    }
    function download(id, content, name, type = "text/plain") {
      const a = $(id);
      if (a.href.startsWith("blob:")) URL.revokeObjectURL(a.href);
      a.href = URL.createObjectURL(new Blob(Array.isArray(content) ? content : [content], { type }));
      a.download = name;
    }

    let frame;
    function show(animate = false) {
      clearTimeout(frame);
      const ex = data.examples[choices.value];
      const names = "xyz".slice(0, ex.args.length).split("");
      const isPay = choices.value === "pay";
      const opsList = operations(ex.body);
      const pieces = ex.expression.match(/ *\S+/g);
      const prefix = "return";
      const play = animate && !matchMedia("(prefers-reduced-motion: reduce)").matches;
      const length = Math.max(opsList.length, pieces.length);
      function step(n) {
        $("pyLine").textContent = prefix + pieces.slice(0, n).join("");
        $("opsLine").textContent = opsList.slice(0, n).join(" → ");
        $("playStatus").textContent =
          n < length ? "Replaying · illustrative pace" : "Recorded outputs · illustrative pace";
        if (n < length) frame = setTimeout(() => step(n + 1), 350);
      }
      step(play ? 1 : length);
      if (animate) return;
      $("pyCount").textContent = ex.tokenIds.length + " expression tokens";
      const bin = bytes(ex.wasm);
      $("size").textContent = bin.length + " bytes";
      const source = "def run(" + names.join(", ") + "):\n    return" + ex.expression + "\n";
      download("saveWasm", bin, choices.value + ".wasm", "application/wasm");
      download("savePython", source, choices.value + ".py");
      $("rawTrace").textContent =
        source +
        "\nRecorded IR\n" +
        ex.body.map((o) => o.op + (o.index === undefined ? "" : " " + o.index)).join("\n") +
        "\n\nWasm SHA-256\n" +
        ex.sha256;
      const fields = names.map((name, i) => {
        const label = document.createElement("label");
        const input = document.createElement("input");
        const currency = isPay && i > 0;
        Object.assign(input, {
          type: "number",
          required: true,
          min: isPay ? 0 : -999999,
          max: isPay ? (currency ? 10000 : 80) : 999999,
          step: currency ? 0.01 : 1,
          value: currency ? (ex.args[i] / 100).toFixed(2) : ex.args[i],
        });
        label.append(isPay ? ["Hours (x)", "Rate $ (y)", "Bonus $ (z)"][i] : name, input);
        return label;
      });
      $("operands").replaceChildren(...fields);
      calculate();
    }
    function calculate() {
      const inputs = Array.from($("operands").querySelectorAll("input"));
      const ok = inputs.every((x) => x.validity.valid);
      const args = inputs.map((x, i) =>
        choices.value === "pay" && i > 0 ? Math.round(100 * x.valueAsNumber) : x.valueAsNumber,
      );
      const answer = ok ? ops[choices.value](...args) : null;
      $("value").textContent = !ok ? "—" : choices.value === "pay" ? dollars(answer) : answer;
      $("equation").textContent = ok
        ? "run(" + args.join(", ") + ") → " + answer + (choices.value === "pay" ? " cents" : "")
        : choices.value === "pay"
          ? "Use 0–80 whole hours and $0–$10,000 with up to two decimal places."
          : "Enter whole numbers from " + inputs[0].min + " to " + inputs[0].max + ".";
    }
    choices.onchange = () => show();
    $("playTrace").onclick = () => show(true);
    $("operands").oninput = calculate;
    show();

    let faulty = false;
    function challenge() {
      const program = (h, r, b) => ops.pay(h, r, faulty ? -b : b);
      const bonus = [0, 7500].find((b) => program(40, 2500, b) !== reference.pay(40, 2500, b)) ?? 7500;
      $("bugFormula").textContent = "40 hours × $25 " + (faulty ? "−" : "+") + " $75 bonus";
      $("actual").textContent = dollars(program(40, 2500, bonus));
      $("expected").textContent = dollars(reference.pay(40, 2500, bonus));
      $("caseNote").textContent = faulty
        ? "The zero-bonus test passed. A $75 bonus exposed a $150 underpayment."
        : "Both test cases pass. Change the sign of the bonus to test the checker.";
      $("caseNote").classList.toggle("failed", faulty);
      $("breakPay").textContent = faulty ? "Restore and retest" : "Introduce a bug";
    }
    $("breakPay").onclick = () => {
      faulty = !faulty;
      challenge();
    };
    challenge();

    const batch = prepareBatch(data.batch);
    let rows,
      count,
      limit,
      percent,
      custom,
      totals,
      version = 0;
    function previewShift() {
      const inputs = [...$("shift").querySelectorAll("input")];
      const valid = inputs.every(input => input.validity.valid);
      $("weekly").textContent = "—";
      $("shiftBreakdown").textContent = "Use 0–80 whole hours, $0.01–$1,000 per hour and a bonus up to $10,000.";
      if (!valid) return;
      const [hours, rate, bonus] = inputs.map((input, i) => Math.round(input.valueAsNumber * (i ? 100 : 1)));
      const cutoff = Number($("cutoff").value);
      const deduction = Number($("deduct").value);
      const gross = jsGross(hours, rate, bonus, cutoff);
      const net = payroll(ops, hours, rate, bonus, cutoff, deduction);
      $("weekly").textContent = dollars(net);
      $("shiftBreakdown").textContent = Math.max(0, hours - cutoff) + " h at 1.5× · " +
        dollars(gross) + " gross − " + dollars(gross - net);
    }
    $("shift").oninput = previewShift;
    previewShift();

    function update() {
      version++;
      $("raceResult").replaceChildren();
      $("runRace").disabled = false;
      count = custom ? custom.length : Number($("staff").value);
      $("runRace").textContent = "Run " + count.toLocaleString("en-US") + (count === 1 ? " paycheck" : " paychecks");
      limit = Number($("cutoff").value);
      percent = Number($("deduct").value);
      rows = batch.allocate(count);
      totals = [0, 0, 0, 0];
      let gross = 0;
      for (let i = 0; i < count; i++) {
        const [dept, h, r, b] = custom ? custom[i] : sample(i);
        rows[3 * i] = h;
        rows[3 * i + 1] = r;
        rows[3 * i + 2] = b;
        const net = payroll(ops, h, r, b, limit, percent);
        if (net !== payroll(reference, h, r, b, limit, percent))
          throw Error("Arithmetic mismatch on row " + (i + 1));
        totals[dept - 1] += net;
        gross += jsGross(h, r, b, limit);
      }
      const total = totals.reduce((a, b) => a + b, 0);
      if (batch.run(rows, limit, percent) !== total) throw Error("Batch total mismatch");
      $("net").textContent = dollars(total);
      $("gross").textContent =
        count.toLocaleString("en-US") + " rows matched JS · " + dollars(gross - total) + " deducted";
      $("departments").replaceChildren(
        ...totals.map((amount, i) => {
          const row = document.createElement("div"),
            value = document.createElement("strong");
          row.className = "line";
          value.textContent = dollars(amount);
          row.append("Department " + (i + 1), value);
          return row;
        }),
      );
      const py = pythonPay(count, limit, percent, custom);
      $("paySource").textContent = py.split("\nrows =")[0];
      download("payPython", py, "payroll.py");
      if ($("exportPayroll").href.startsWith("blob:")) URL.revokeObjectURL($("exportPayroll").href);
      $("exportPayroll").href = "#payroll";
    }
    $("exportPayroll").onclick = () => {
      if ($("exportPayroll").href.startsWith("blob:")) return;
      const parts = [header + ",net_cents\n"];
      let chunk = [];
      for (let i = 0; i < count; i++) {
        const row = custom ? custom[i] : sample(i);
        const [, h, r, b] = row;
        chunk.push(row.join(",") + "," + payroll(ops, h, r, b, limit, percent) + "\n");
        if (chunk.length === 4096 || i === count - 1) {
          parts.push(chunk.join(""));
          chunk = [];
        }
      }
      download("exportPayroll", parts, "payroll.csv", "text/csv");
    };
    $("settings").ontoggle = () => {
      if ($("settings").open && !rows) update();
    };
    $("cutoff").onchange = $("deduct").onchange = () => {
      previewShift();
      if (rows) update();
    };
    $("staff").onchange = () => {
      custom = null;
      $("csv").value = $("csvNote").textContent = "";
      $("staff").querySelector("[value=custom]")?.remove();
      update();
    };
    $("csv").onchange = async () => {
      const file = $("csv").files[0];
      if (!file) return;
      try {
        if (file.size > 400000) throw Error("Choose a file under 400 KB.");
        const text = await file.text();
        if (file !== $("csv").files[0]) return;
        custom = parseCSV(text);
        $("staff").querySelector("[value=custom]")?.remove();
        $("staff").add(new Option("CSV · " + custom.length, "custom", true, true));
        $("csvNote").textContent = custom.length + " local rows. Select a staff size to reset.";
        update();
      } catch (e) {
        $("csvNote").textContent = e.message;
      }
    };
    $("runRace").onclick = async () => {
      if (!rows) update();
      const startVersion = version;
      const result = $("raceResult");
      $("runRace").disabled = true;
      result.textContent = "Checking both totals…";
      const expected = totals.reduce((a, b) => a + b, 0);
      const times = [[], []];
      const passes = Math.min(1000, Math.ceil(1000000 / count));
      const runners = [batch.run, jsTotal];
      for (let n = 0; n < 8; n++) {
        await new Promise((resolve) => setTimeout(resolve, 16));
        if (version !== startVersion) return;
        for (const index of n % 2 ? [0, 1] : [1, 0]) {
          const run = runners[index];
          let answer = 0;
          const start = performance.now();
          for (let pass = 0; pass < passes; pass++) answer += run(rows, limit, percent);
          const elapsed = performance.now() - start;
          if (answer !== expected * passes) {
            result.textContent = "Mismatch. Timings discarded.";
            $("runRace").disabled = false;
            return;
          }
          if (n >= 3) times[index].push(elapsed / passes);
        }
      }
      const medians = times.map((t) => t.sort((a, b) => a - b)[2]);
      result.textContent = count.toLocaleString("en-US") + " rows · " + dollars(expected) + " in both runs";
      medians.forEach((ms, i) => {
        const line = document.createElement("div"),
          value = document.createElement("strong"),
          bar = document.createElement("div");
        line.className = "line";
        bar.className = "bar";
        line.append(i ? "JavaScript" : "Wasm", value);
        value.textContent = !ms ? "Below timer resolution" : ms < 0.01 ? "<0.01 ms" : ms.toFixed(2) + " ms";
        bar.style.width = (100 * ms) / (Math.max(...medians) || 1) + "%";
        result.append(line, bar);
      });
      $("runRace").disabled = false;
    };
  }
  return { mount, load, bytes, prepareBatch, jsTotal, payroll, parseCSV, sample, pythonPay, reference };
})();
if (typeof module !== "undefined") module.exports = studio;
if (typeof document !== "undefined") {
  try {
    studio.mount(recordings);
  } catch (error) {
    document.getElementById("studio").textContent =
      "Could not load the recorded WebAssembly. Try a browser with Wasm enabled.";
    for (const id of ["payroll", "proofLab"]) document.getElementById(id).hidden = true;
  }
}
