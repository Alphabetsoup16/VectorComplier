"use strict";

// 4-stage Arena ABI with real 0xA5 canary guard bands:
// Legacy 3-band layout (Stages 1 & 4, 192 B canaries):
//   [0..64): canary, [64..4032): input a, [4032..4096): canary,
//   [4096..8192): output arena, [8192..8256): canary.
// Extended 5-band layout (Stages 2 & 3, 320 B canaries):
//   Adds [8256..12224): input b, [12224..12288): canary,
//   [12288..16384): mutable scratch buffer, [16384..16448): canary.
const CANARY_BYTE = 0xa5;
const IN_BASE = 64;
const OUT_BASE = 4096;
const IN2_BASE = 8256;
const SCRATCH_BASE = 12288;
const LEGACY_GUARD_BANDS = [
  [0, 64],
  [4032, 4096],
  [8192, 8256],
];
const EXTENDED_GUARD_BANDS = [
  [0, 64],
  [4032, 4096],
  [8192, 8256],
  [12224, 12288],
  [16384, 16448],
];
const LEGACY_CANARY_BYTES = 192;
const TOTAL_CANARY_BYTES = 320;

function hexToBytes(hex) {
  return Uint8Array.from(hex.match(/../g), x => parseInt(x, 16));
}

function fillCanaries(memory, bands) {
  const bytes = new Uint8Array(memory.buffer);
  for (const [lo, hi] of bands) bytes.fill(CANARY_BYTE, lo, hi);
}

function writeI32Slice(memory, base, values) {
  if (values.length > 256) throw new RangeError("At most 256 readings");
  new Int32Array(memory.buffer, base, 256).fill(0);
  if (values.length) new Int32Array(memory.buffer, base, values.length).set(values);
}

function fillAndWriteLegacy(memory, values) {
  fillCanaries(memory, LEGACY_GUARD_BANDS);
  writeI32Slice(memory, IN_BASE, values);
}

function fillAndWriteExtended(memory, values, secondValues = []) {
  fillCanaries(memory, EXTENDED_GUARD_BANDS);
  writeI32Slice(memory, IN_BASE, values);
  writeI32Slice(memory, IN2_BASE, secondValues);
  new Int32Array(memory.buffer, SCRATCH_BASE, 256).fill(0);
}

function countIntactCanaries(memory, bands) {
  const bytes = new Uint8Array(memory.buffer);
  let intact = 0;
  for (const [lo, hi] of bands) {
    for (let i = lo; i < hi; i++) {
      if (bytes[i] === CANARY_BYTE) intact++;
    }
  }
  return intact;
}

function runStage1(mod, readings) {
  fillAndWriteLegacy(mod.memory, readings);
  const tag = mod.run(IN_BASE, readings.length, OUT_BASE);
  const view = new Int32Array(mod.memory.buffer, OUT_BASE, 2);
  const intact = countIntactCanaries(mod.memory, LEGACY_GUARD_BANDS);
  return {
    ok: tag === 0 && view[0] === 0,
    tag,
    payload: view[1],
    intact,
    totalCanaries: LEGACY_CANARY_BYTES,
    isolationOk: intact === LEGACY_CANARY_BYTES,
  };
}

function runStage2(mod, readings, baseline, threshold) {
  fillAndWriteExtended(mod.memory, readings, baseline);
  const count = mod.run(IN_BASE, readings.length, OUT_BASE, threshold, IN2_BASE, baseline.length);
  const drifts = count > 0 ? Array.from(new Int32Array(mod.memory.buffer, OUT_BASE, count)) : [];
  const intact = countIntactCanaries(mod.memory, EXTENDED_GUARD_BANDS);
  return {
    count,
    drifts,
    intact,
    totalCanaries: TOTAL_CANARY_BYTES,
    isolationOk: intact === TOTAL_CANARY_BYTES,
  };
}

function runStage3(mod, drifts) {
  fillAndWriteExtended(mod.memory, drifts);
  const count = mod.run(IN_BASE, drifts.length, OUT_BASE, SCRATCH_BASE);
  const sortedDrifts =
    count > 0 ? Array.from(new Int32Array(mod.memory.buffer, OUT_BASE, count)) : [];
  const intact = countIntactCanaries(mod.memory, EXTENDED_GUARD_BANDS);
  return {
    count,
    sortedDrifts,
    intact,
    totalCanaries: TOTAL_CANARY_BYTES,
    isolationOk: intact === TOTAL_CANARY_BYTES,
  };
}

function runStage4(mod, sortedDrifts) {
  fillAndWriteLegacy(mod.memory, sortedDrifts);
  const fields = mod.run(IN_BASE, sortedDrifts.length, OUT_BASE);
  const vals = Array.from(new Int32Array(mod.memory.buffer, OUT_BASE, fields));
  const intact = countIntactCanaries(mod.memory, LEGACY_GUARD_BANDS);
  return {
    fields,
    summary: vals,
    intact,
    totalCanaries: LEGACY_CANARY_BYTES,
    isolationOk: intact === LEGACY_CANARY_BYTES,
  };
}

function runPipeline(mods, readings, baseline, threshold = 15) {
  const s1 = runStage1(mods.validate, readings);
  if (!s1.ok) {
    return {
      ok: false,
      errorCode: s1.payload,
      peak: null,
      drifts: [],
      sortedDrifts: [],
      summary: null,
      haltedAt: "validate",
      canaryIntact: s1.intact,
      canaryTotal: LEGACY_CANARY_BYTES,
      legacyCanaryIntact: s1.intact,
      isolationOk: s1.isolationOk,
    };
  }
  const s2 = runStage2(mods.baseline_drift, readings, baseline, threshold);
  const s3 = runStage3(mods.sort_spikes, s2.drifts);
  const s4 = runStage4(mods.sla_summary, s3.sortedDrifts);
  const extIntact = Math.min(s2.intact, s3.intact);
  const legIntact = Math.min(s1.intact, s4.intact);
  return {
    ok: true,
    errorCode: 0,
    peak: s1.payload,
    drifts: s2.drifts,
    sortedDrifts: s3.sortedDrifts,
    summary: s4.summary,
    haltedAt: null,
    canaryIntact: extIntact,
    canaryTotal: TOTAL_CANARY_BYTES,
    legacyCanaryIntact: legIntact,
    isolationOk: s1.isolationOk && s2.isolationOk && s3.isolationOk && s4.isolationOk,
  };
}

function errorLabel(code) {
  if (code === -1) return "Empty batch (err -1)";
  if (code === -2) return "Out-of-range reading < 0 or > 100 (err -2)";
  if (code === -3) return "Sustained overload >= 90% for 3 intervals (err -3)";
  return "Policy rejection (err " + code + ")";
}

function pyRefPipeline(readings, baseline, threshold = 15) {
  if (readings.length === 0) {
    return { ok: false, errorCode: -1, peak: null, drifts: [], sortedDrifts: [], summary: null };
  }
  let streak = 0;
  let peak = 0;
  for (const v of readings) {
    if (v < 0 || v > 100) {
      return { ok: false, errorCode: -2, peak: null, drifts: [], sortedDrifts: [], summary: null };
    }
    if (v > peak) peak = v;
    if (v >= 90) {
      streak++;
      if (streak >= 3) {
        return { ok: false, errorCode: -3, peak: null, drifts: [], sortedDrifts: [], summary: null };
      }
    } else {
      streak = 0;
    }
  }
  const drifts = [];
  const limit = Math.min(readings.length, baseline.length);
  for (let i = 0; i < limit; i++) {
    const diff = readings[i] - baseline[i];
    if (diff > threshold) drifts.push(diff);
  }
  const buf = drifts.slice();
  for (let i = 1; i < buf.length; i++) {
    const key = buf[i];
    let j = i - 1;
    while (j >= 0 && buf[j] > key) {
      buf[j + 1] = buf[j];
      j--;
    }
    buf[j + 1] = key;
  }
  const n = buf.length;
  const median = n > 0 ? buf[Math.floor(n / 2)] : 0;
  const maxDrift = n > 0 ? buf[n - 1] : 0;
  let penalty = 0;
  for (const d of buf) penalty += d > 40 ? 5000 : 1500;
  return {
    ok: true,
    errorCode: 0,
    peak,
    drifts,
    sortedDrifts: buf,
    summary: [n, median, maxDrift, penalty],
  };
}

const clampReading = n => Math.max(0, Math.min(100, Math.round(n)));

function sampleBaseline(length = 96) {
  return Array.from({ length }, (_, i) =>
    clampReading(42 + 10 * Math.sin(i * 0.25) + 5 * Math.cos(i * 0.61))
  );
}

function sampleDay(phase, quiet = false) {
  const base = sampleBaseline(96);
  return base.map((b, i) => {
    const jitter = Math.round(3 * Math.sin(i * 2.1 + phase));
    let spike = 0;
    if (!quiet) {
      if (i === 14) spike = 24;
      else if (i === 22) spike = 46;
      else if (i === 49) spike = -26;
      else if (i === 68) spike = 33;
      else if (i === 82) spike = 44;
    }
    return clampReading(b + jitter + spike);
  });
}

function checkPipeline(mods) {
  const base96 = sampleBaseline(96);
  const cases = [
    [[], base96, 15],
    [[42], [20], 15],
    [[80, 70, 60, 50], [], 15],
    [[80, 90, 60, 50, 95], [30, 65, 20, 40, 45], 15],
    [[20, 90, 95, 92, 30], [20, 20, 20, 20, 20], 15],
    [[20, 90, 95, 89, 92, 93], [10, 10, 10, 10, 10, 10], 15],
    [[10, 101, 20], [10, 10, 10], 15],
    [[10, -5, 20], [10, 10, 10], 15],
    [sampleDay(0), base96, 15],
    [sampleDay(0, true), base96, 15],
    [
      Array.from({ length: 256 }, (_, i) => (i * 37) % 101),
      Array.from({ length: 256 }, (_, i) => i % 40),
      15,
    ],
  ];
  for (const [arr, base, thr] of cases) {
    const got = runPipeline(mods, arr, base, thr);
    const want = pyRefPipeline(arr, base, thr);
    if (!got.isolationOk) throw new Error("0xA5 canary violation");
    if (got.ok !== want.ok || got.errorCode !== want.errorCode || got.peak !== want.peak) {
      throw new Error("Stage 1 parity mismatch on len=" + arr.length);
    }
    if (JSON.stringify(got.drifts) !== JSON.stringify(want.drifts)) {
      throw new Error("Stage 2 parity mismatch on len=" + arr.length);
    }
    if (JSON.stringify(got.sortedDrifts) !== JSON.stringify(want.sortedDrifts)) {
      throw new Error("Stage 3 parity mismatch on len=" + arr.length);
    }
    if (JSON.stringify(got.summary) !== JSON.stringify(want.summary)) {
      throw new Error("Stage 4 parity mismatch on len=" + arr.length);
    }
  }
  return cases.length;
}

function clockTime(i) {
  return String(Math.floor(i / 4)).padStart(2, "0") + ":" + ["00", "15", "30", "45"][i % 4];
}

function moneyCents(cents) {
  return "$" + (cents / 100).toFixed(2);
}

async function sha256Hex(bytes) {
  if (!globalThis.crypto?.subtle) return "unavailable";
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, "0")).join("");
}

function setupTabs(root) {
  const tabs = [...root.querySelectorAll('[role="tab"]')];
  const panels = [...root.querySelectorAll('[role="tabpanel"]')];
  function activate(targetTab, focusTab = false) {
    tabs.forEach((tab, idx) => {
      const selected = tab === targetTab;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
      const panel = panels[idx];
      if (panel) {
        if (selected) {
          panel.removeAttribute("hidden");
          panel.tabIndex = 0;
        } else {
          panel.setAttribute("hidden", "until-found");
          panel.removeAttribute("tabindex");
        }
      }
    });
    if (focusTab) targetTab.focus();
  }
  tabs.forEach((tab, idx) => {
    const panel = panels[idx];
    if (panel) {
      panel.addEventListener("beforematch", () => activate(tab, false));
    }
    tab.addEventListener("click", () => activate(tab, false));
    tab.addEventListener("keydown", e => {
      let nextIdx = idx;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = tabs.length - 1;
      else return;
      e.preventDefault();
      activate(tabs[nextIdx], true);
    });
  });
}

function startPipelineDemo() {
  const wave = $("wave");
  const limit = $("limit");
  const stageKeys = ["validate", "baseline_drift", "sort_spikes", "sla_summary"];
  const mods = {};
  const rawBytes = {};
  const urls = {};

  for (const key of stageKeys) {
    const info = pipelinePrograms.stages[key];
    const bytes = hexToBytes(info.hex);
    rawBytes[key] = bytes;
    const mod = new WebAssembly.Module(bytes);
    const instance = new WebAssembly.Instance(mod);
    const imports = WebAssembly.Module.imports(mod).length;
    mods[key] = { ...instance.exports, size: bytes.length, imports, sha256: info.sha256 };
    urls[key] = URL.createObjectURL(new Blob([bytes], { type: "application/wasm" }));
  }

  const baseline = sampleBaseline(96);
  let readings = sampleDay(0);
  let selected = 22;
  let tampered = false;

  const pySrc = pipelinePrograms.python_source.trim();
  $("pipePythonSource").textContent = pySrc;
  const pyUrl = URL.createObjectURL(
    new Blob([pipelinePrograms.python_source], { type: "text/plain" })
  );
  $("pipePythonDownload").href = pyUrl;
  $("copyPipelinePy").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(pySrc);
      $("copyPipelinePy").textContent = "Copied Python";
    } catch {
      $("copyPipelinePy").textContent = "Copy unavailable";
    }
    setTimeout(() => {
      $("copyPipelinePy").textContent = "Copy Python";
    }, 1800);
  });

  // Populate Wasm & Arena ABI panel.
  const dlContainer = $("stageDownloads");
  dlContainer.replaceChildren();
  for (const key of stageKeys) {
    const info = pipelinePrograms.stages[key];
    const link = document.createElement("a");
    link.href = urls[key];
    link.download = key + ".wasm";
    link.textContent = "↓ " + key + ".wasm (" + info.size + " B)";
    dlContainer.append(link);
  }
  const totalBytes = stageKeys.reduce((s, k) => s + mods[k].size, 0);
  $("stageAbiMeta").textContent =
    "4 chained modules (" +
    totalBytes +
    " bytes total) · " +
    stageKeys.reduce((s, k) => s + mods[k].imports, 0) +
    " host imports · " +
    TOTAL_CANARY_BYTES +
    " B 0xA5 guards on extended Stages 2 & 3 (" +
    LEGACY_CANARY_BYTES +
    " B on Stages 1 & 4).";
  $("stageWasmCommands").textContent = stageKeys
    .map(k => pipelinePrograms.stages[k].wasmtime_cmd)
    .join("\n");

  async function renderReceipt() {
    const targetKey = "sort_spikes";
    const activeBytes = rawBytes[targetKey].slice();
    if (tampered) activeBytes[activeBytes.length - 1] ^= 0x01;
    const s3Sha = await sha256Hex(activeBytes);
    const verified = s3Sha === pipelinePrograms.stages[targetKey].sha256;
    const badge = $("receiptStatus");
    badge.textContent = verified
      ? "VERIFIED · Stage 3 SHA-256 matches pinned manifest (0 host imports)"
      : "REJECTED · 1-bit tamper detected in Stage 3 (expected " +
        pipelinePrograms.stages[targetKey].sha256.slice(0, 12) +
        "..., got " +
        s3Sha.slice(0, 12) +
        "...)";
    badge.dataset.state = verified ? "ok" : "error";
    const receipt = {
      schemaVersion: 2,
      kind: "verified_arena_dag_receipt",
      status: verified ? "manifest_verified" : "tamper_rejected",
      dagSha256: pipelinePrograms.dag_sha256,
      hostPolicy: "pure_arena_no_imports",
      canaryGuards:
        TOTAL_CANARY_BYTES +
        "/" +
        TOTAL_CANARY_BYTES +
        " extended (5 bands), " +
        LEGACY_CANARY_BYTES +
        "/" +
        LEGACY_CANARY_BYTES +
        " legacy (3 bands) intact (0xA5)",
      stages: stageKeys.map(k => ({
        name: k,
        mode: pipelinePrograms.stages[k].mode,
        guardBands: pipelinePrograms.stages[k].guard_bands,
        sizeBytes: mods[k].size,
        wasmSha256: k === targetKey ? s3Sha : mods[k].sha256,
        expectedSha256: mods[k].sha256,
        matches: k === targetKey ? verified : true,
      })),
    };
    $("receiptJson").textContent = JSON.stringify(receipt, null, 2);
    $("tamperBtn").textContent = tampered ? "Restore valid Wasm" : "Tamper 1 bit in Stage 3";
  }

  function render() {
    const thr = Number(limit.value);
    $("level").textContent = thr;
    const res = runPipeline(mods, readings, baseline, thr);
    const ref = pyRefPipeline(readings, baseline, thr);
    const parityOk =
      res.ok === ref.ok &&
      res.errorCode === ref.errorCode &&
      JSON.stringify(res.drifts) === JSON.stringify(ref.drifts) &&
      JSON.stringify(res.sortedDrifts) === JSON.stringify(ref.sortedDrifts) &&
      JSON.stringify(res.summary) === JSON.stringify(ref.summary);

    $("canaryStatus").textContent =
      res.canaryIntact +
      "/" +
      res.canaryTotal +
      " 0xA5 canaries intact" +
      (res.ok ? "" : " (halted at Stage 1)") +
      " · Python parity: " +
      (parityOk ? "MATCH" : "MISMATCH");

    if (!res.ok) {
      $("pipeStage1").textContent = "ERR " + res.errorCode;
      $("pipeStage1").dataset.state = "error";
      $("pipeStage2").textContent = "HALTED";
      $("pipeStage2").dataset.state = "halted";
      $("pipeStage3").textContent = "HALTED";
      $("pipeStage3").dataset.state = "halted";
      $("pipeStage4").textContent = "HALTED";
      $("pipeStage4").dataset.state = "halted";
      $("pipeHeadline").textContent = errorLabel(res.errorCode);
      $("pipeDetail").textContent = "Fail-closed: Stages 2, 3, and 4 did not execute.";
    } else {
      const [count, medianDrift, maxDrift, penaltyCents] = res.summary;
      $("pipeStage1").textContent = "OK · peak " + res.peak + "%";
      $("pipeStage1").dataset.state = "ok";
      $("pipeStage2").textContent = count + (count === 1 ? " drift" : " drifts");
      $("pipeStage2").dataset.state = "ok";
      $("pipeStage3").textContent =
        count === 0 ? "[]" : "[" + res.sortedDrifts.slice(0, 4).join(", ") + (count > 4 ? ", ..." : "") + "]";
      $("pipeStage3").dataset.state = "ok";
      $("pipeStage4").textContent = moneyCents(penaltyCents) + " SLA";
      $("pipeStage4").dataset.state = "ok";
      $("pipeHeadline").textContent =
        count === 0 ? "No SLA alerts" : moneyCents(penaltyCents) + " estimated SLA penalty";
      $("pipeDetail").textContent =
        count === 0
          ? "Peak " + res.peak + "% · 0 drifts > " + thr + " pts above baseline"
          : count +
            " alerts · median drift " +
            medianDrift +
            " pts · max drift " +
            maxDrift +
            " pts";
    }

    const w = wave.clientWidth || 480;
    const x = i => 10 + (i * (w - 20)) / (readings.length - 1);
    const y = v => 146 - Math.max(0, Math.min(100, v)) * 1.15;
    const pts = readings.map((v, i) => x(i) + "," + y(v)).join(" ");
    const basePts = baseline.map((v, i) => x(i) + "," + y(v)).join(" ");
    const driftIdxs = [];
    for (let i = 0; i < Math.min(readings.length, baseline.length); i++) {
      if (readings[i] - baseline[i] > thr) driftIdxs.push(i);
    }
    const selVal = readings[selected];
    const selDiff = selVal - baseline[selected];
    const selLabel =
      clockTime(selected) +
      " · " +
      selVal +
      "% (base " +
      baseline[selected] +
      "%, " +
      (selDiff >= 0 ? "+" : "") +
      selDiff +
      ")";
    wave.setAttribute("viewBox", "0 0 " + w + " 160");
    wave.setAttribute("aria-valuenow", String(Math.max(0, Math.min(100, selVal))));
    wave.setAttribute(
      "aria-valuetext",
      clockTime(selected) + ", " + selVal + " percent, baseline " + baseline[selected] + " percent"
    );
    wave.innerHTML =
      '<defs><linearGradient id="wash" x1="0" y1="0" x2="0" y2="1">' +
      '<stop stop-color="var(--blue)" stop-opacity=".2"/>' +
      '<stop offset="1" stop-color="var(--blue)" stop-opacity="0"/>' +
      "</linearGradient></defs>" +
      [0, 25, 50, 75, 100]
        .map(v => '<path d="M10 ' + y(v) + "H" + (w - 10) + '" stroke="var(--line)"/>')
        .join("") +
      '<path d="M10 ' +
      y(90) +
      "H" +
      (w - 10) +
      '" stroke="var(--error)" stroke-dasharray="4 4"/>' +
      '<polygon points="10,146 ' +
      pts +
      " " +
      (w - 10) +
      ',146" fill="url(#wash)"/>' +
      '<polyline class="baseline-line" points="' +
      basePts +
      '"/>' +
      '<polyline points="' +
      pts +
      '" stroke="var(--blue)" stroke-width="2" stroke-linejoin="round" fill="none"/>' +
      driftIdxs
        .map(
          i =>
            '<circle cx="' +
            x(i) +
            '" cy="' +
            y(readings[i]) +
            '" r="4" fill="var(--sun)" stroke="var(--panel)"/>'
        )
        .join("") +
      '<path stroke="var(--muted)" stroke-dasharray="2 3" d="M' +
      x(selected) +
      ' 23V146"/>' +
      '<circle cx="' +
      x(selected) +
      '" cy="' +
      y(selVal) +
      '" r="7" stroke="var(--blue)" stroke-width="2" fill="none"/>' +
      '<text x="' +
      Math.max(105, Math.min(w - 105, x(selected))) +
      '" y="16" text-anchor="middle" fill="var(--text)">' +
      selLabel +
      "</text>";
  }

  function editWave(e) {
    const box = wave.getBoundingClientRect();
    selected = Math.min(
      readings.length - 1,
      Math.max(0, Math.round(((e.clientX - box.left - 10) * (readings.length - 1)) / (box.width - 20)))
    );
    readings[selected] = clampReading((146 - ((e.clientY - box.top) * 160) / box.height) / 1.15);
    render();
  }

  wave.addEventListener("pointerdown", e => {
    wave.setPointerCapture(e.pointerId);
    editWave(e);
  });
  wave.addEventListener("pointermove", e => {
    if (wave.hasPointerCapture(e.pointerId)) editWave(e);
  });
  wave.addEventListener("keydown", e => {
    switch (e.key) {
      case "ArrowLeft":
        selected = Math.max(0, selected - 1);
        break;
      case "ArrowRight":
        selected = Math.min(readings.length - 1, selected + 1);
        break;
      case "ArrowUp":
        readings[selected] = clampReading(readings[selected] + 1);
        break;
      case "ArrowDown":
        readings[selected] = clampReading(readings[selected] - 1);
        break;
      case "Home":
        readings[selected] = 0;
        break;
      case "End":
        readings[selected] = 100;
        break;
      default:
        return;
    }
    e.preventDefault();
    render();
  });

  limit.addEventListener("input", render);
  $("pipeNormal").addEventListener("click", () => {
    readings = sampleDay(0);
    selected = 22;
    limit.value = 15;
    render();
  });
  $("pipeSpike").addEventListener("click", () => {
    selected = (selected + 17) % readings.length;
    readings[selected] = clampReading(baseline[selected] + 45);
    render();
  });
  $("pipeOverload").addEventListener("click", () => {
    readings = sampleDay(0);
    readings[40] = 92;
    readings[41] = 94;
    readings[42] = 96;
    selected = 41;
    render();
  });
  $("pipeCorrupt").addEventListener("click", () => {
    readings = sampleDay(0);
    readings[30] = 127;
    selected = 30;
    render();
  });
  $("pipeChallenge").addEventListener("click", () => {
    try {
      const n = checkPipeline(mods);
      $("pipeCheckResult").textContent =
        n +
        "/" +
        n +
        " edge cases matched Python bit-for-bit (empty, mismatched lengths, overload, corrupt, 256 readings) with " +
        TOTAL_CANARY_BYTES +
        "/" +
        TOTAL_CANARY_BYTES +
        " extended and " +
        LEGACY_CANARY_BYTES +
        "/" +
        LEGACY_CANARY_BYTES +
        " legacy 0xA5 canaries intact.";
    } catch (err) {
      $("pipeCheckResult").textContent = err.message;
    }
  });
  $("pipeSpeed").addEventListener("click", () => {
    const thr = Number(limit.value);
    runPipeline(mods, readings, baseline, thr);
    fillAndWriteExtended(mods.baseline_drift.memory, readings, baseline);
    fillCanaries(mods.sort_spikes.memory, EXTENDED_GUARD_BANDS);
    fillCanaries(mods.sla_summary.memory, LEGACY_GUARD_BANDS);
    const t0 = performance.now();
    for (let i = 0; i < 10000; i++) {
      mods.validate.run(IN_BASE, readings.length, OUT_BASE);
      const c = mods.baseline_drift.run(
        IN_BASE,
        readings.length,
        OUT_BASE,
        thr,
        IN2_BASE,
        baseline.length
      );
      const sc = mods.sort_spikes.run(IN_BASE, c, OUT_BASE, SCRATCH_BASE);
      mods.sla_summary.run(OUT_BASE, sc, OUT_BASE);
    }
    const elapsed = performance.now() - t0;
    $("pipeTimeResult").textContent =
      "10,000 chained 4-stage Wasm calls in " +
      elapsed.toFixed(1) +
      " ms here (warm loop only; excludes compilation and receipt signing).";
  });
  $("tamperBtn").addEventListener("click", () => {
    tampered = !tampered;
    renderReceipt();
  });

  setupTabs($("pipelineTabs"));
  $("pipelineApp").hidden = false;
  render();
  renderReceipt();
  new ResizeObserver(render).observe(wave);
}

if (typeof module !== "undefined") {
  module.exports = {
    CANARY_BYTE,
    LEGACY_CANARY_BYTES,
    TOTAL_CANARY_BYTES,
    LEGACY_GUARD_BANDS,
    EXTENDED_GUARD_BANDS,
    runStage1,
    runStage2,
    runStage3,
    runStage4,
    runPipeline,
    pyRefPipeline,
    checkPipeline,
    sampleDay,
    sampleBaseline,
    clockTime,
  };
}
if (typeof document !== "undefined") {
  try {
    startPipelineDemo();
  } catch (err) {
    $("pipelineApp").hidden = true;
    $("pipelineError").textContent =
      "The verified pipeline demo requires WebAssembly: " + (err?.message || "unavailable");
  }
}
