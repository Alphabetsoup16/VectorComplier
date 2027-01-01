// Offline. Run from the checkout with Node 20 or newer.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";
import { parseRule, compileInvoice, invoicePython } from "../docs/invoice.js";
import pipelinePrograms from "../docs/pipeline-programs.js";
import {
  TOTAL_CANARY_BYTES,
  runPipeline,
  checkPipeline,
  sampleDay,
  clockTime,
} from "../docs/pipeline.js";
import site from "../docs/programs.js";

const { results } = site;
const root = new URL("../", import.meta.url);
const read = path => readFileSync(new URL(path, root), "utf8");
const page = read("docs/index.html");
const readme = read("README.md");
const js = read("docs/demo.js") + read("docs/pipeline.js");

execFileSync(process.execPath, ["--check", fileURLToPath(new URL("docs/demo.js", root))]);
execFileSync(process.execPath, ["--check", fileURLToPath(new URL("docs/pipeline.js", root))]);
execFileSync(process.execPath, ["--check", fileURLToPath(new URL("docs/invoice.js", root))]);

const ids = [...page.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
assert.equal(ids.length, new Set(ids).size, "duplicate IDs");
for (const [, id] of js.matchAll(/\$\("([^"]+)"\)/g)) assert(ids.includes(id), "missing id: " + id);
for (const [, path] of readme.matchAll(/\]\((?!https?:|#)([^)#]+)(?:#[^)]+)?\)/g)) {
  statSync(new URL(path, root));
}
for (const [, path] of page.matchAll(/(?:src|href)="(?!https?:|#|\.\/)([^"]+)"/g)) {
  readFileSync(new URL("docs/" + path, root));
}
JSON.parse(page.match(/application\/ld\+json">([^<]+)/)[1]);

const hero = page.match(/<h1>(.*?)<\/h1>/)[1].replace(/<[^>]*>/g, "");
for (const name of ["execution-models", "social-preview"]) {
  assert(read("docs/assets/" + name + ".svg").includes(hero));
}
const preview = readFileSync(new URL("docs/assets/social-preview.png", root));
assert.deepEqual([preview.readUInt32BE(16), preview.readUInt32BE(20)], [1280, 640]);

const goal = read("docs/ROADMAP.md").split(/\r?\n/).find(line => line.startsWith("Our goal "));
assert(goal?.includes("one model") && goal.includes("zero source-code tokens"));
for (const copy of [readme, page]) {
  assert(copy.includes(goal), "Keep the project goal in sync with the roadmap");
  assert(/prepared WebAssembly examples/i.test(copy));
  assert(/zero source-code tokens/i.test(copy));
  assert(!/zero (output )?tokens/i.test(copy));
}

// Check 3-stage pipeline Wasm modules, SHA-256 manifest, 0 imports, 0xA5 canaries, and real Python parity.
const stageKeys = ["validate", "filter_spikes", "sla_summary"];
const mods = {};
for (const key of stageKeys) {
  const st = pipelinePrograms.stages[key];
  assert(st, "missing stage: " + key);
  const bytes = Buffer.from(st.hex, "hex");
  assert.equal(bytes.length, st.size, key + " size");
  const digest = createHash("sha256").update(bytes).digest("hex");
  assert.equal(digest, st.sha256, key + " sha256");
  const mod = new WebAssembly.Module(bytes);
  assert.deepEqual(WebAssembly.Module.imports(mod), [], key + " imports");
  mods[key] = new WebAssembly.Instance(mod).exports;
}
const canonicalManifest = pipelinePrograms.manifest.map(entry =>
  Object.fromEntries(Object.keys(entry).sort().map(k => [k, entry[k]]))
);
const expectedDagSha = createHash("sha256")
  .update(JSON.stringify(canonicalManifest))
  .digest("hex");
assert.equal(expectedDagSha, pipelinePrograms.dag_sha256, "dag_sha256 mismatch");
assert.equal(checkPipeline(mods), 10);

const testInputs = [
  [[], 25],
  [[42], 25],
  [sampleDay(0), 25],
  [sampleDay(0, true), 25],
  [[20, 90, 95, 92, 30], 25],
  [[10, 127, 20], 25],
  [[10, -3, 20], 25],
  [Array.from({ length: 256 }, (_, i) => i % 101), 25],
];
const pyCheckScript =
  pipelinePrograms.python_source +
  "\nimport json\n" +
  `cases = json.loads(${JSON.stringify(JSON.stringify(testInputs))})\n` +
  "out = [run_pipeline(arr, thr) for arr, thr in cases]\n" +
  "print(json.dumps(out))\n";
const pyOutputs = JSON.parse(execFileSync("python3", ["-I", "-c", pyCheckScript], { encoding: "utf8" }));
for (let i = 0; i < testInputs.length; i++) {
  const [arr, thr] = testInputs[i];
  const got = runPipeline(mods, arr, thr);
  const want = pyOutputs[i];
  assert.equal(got.isolationOk, true);
  assert.equal(got.canaryIntact, TOTAL_CANARY_BYTES);
  assert.equal(got.ok, want.ok);
  assert.equal(got.errorCode, want.error_code);
  assert.deepEqual(got.deltas, want.deltas);
  assert.deepEqual(got.summary, want.summary);
}
assert.equal(clockTime(95), "23:45");

// Check live invoice rule compiler & Python equivalence.
const sentence = page.match(/<textarea id="rule"[^>]*>([^<]+)</)[1];
const rule = parseRule(sentence);
const invoice = compileInvoice(rule);
assert.deepEqual(WebAssembly.Module.imports(invoice.module), []);
assert.deepEqual(invoice.run(15000, 5000, 30000), [50000, 9000, 4100, 45100]);
const offer = compileInvoice({ ...rule, percent: 30 });
assert.deepEqual(offer.run(15000, 5000, 30000), [50000, 13500, 3650, 40150]);
for (const bad of [
  "",
  sentence + " plus shipping",
  sentence.replace("20%", "101%"),
  sentence.replace("$100", "$0"),
  sentence.replace("10%", "-1%"),
]) {
  assert.equal(parseRule(bad), null);
}
for (const inclusive of [true, false]) {
  const policy = { ...rule, inclusive };
  const inputs = [rule.threshold - 1, rule.threshold, rule.threshold + 1];
  const program = invoicePython(policy) + `print(*run(${inputs.join(",")}))`;
  const actual = execFileSync("python3", ["-I", "-c", program], { encoding: "utf8" });
  assert.deepEqual(actual.trim().split(" ").map(Number), compileInvoice(policy).run(...inputs));
}

const runtime = JSON.parse(read("benchmarks/results/invoice_runtime.json"));
assert.deepEqual(runtime.rule, rule);
assert.equal(runtime.count, 1_000_000);
for (const row of [runtime.cpython, runtime.wasm]) {
  assert.equal(row.timings.length, 9);
  assert.equal([...row.timings].sort((a, b) => a - b)[4], row.median);
  assert(page.includes(row.median + " ms"));
}
assert(page.includes((runtime.cpython.median / runtime.wasm.median).toFixed(1) + "×"));
assert(read("docs/site.css").includes("100% * " + runtime.wasm.median + " / " + runtime.cpython.median));
for (const label of [runtime.cpu, runtime.python, runtime.node.slice(1)]) assert(page.includes(label));

const source = "benchmarks/results/m3_sealed_and_paired_qwen3_4b_results.json";
const run = JSON.parse(read(source));
assert.equal(run.backbone, "Qwen/Qwen3-4B");
const figure = read("docs/assets/decoder-comparison.svg");
for (const [, arm, n, ms, tokens] of results) {
  const r = run.executable_bench_136_paired_1shot_greedy[arm];
  assert.deepEqual([r.total, r.solved, Math.round(r.p50_ms), r.mean_text_tokens], [136, n, ms, tokens], arm);
  assert(figure.includes(">" + n + "</text>"));
  assert(
    figure.includes(r.p50_ms.toLocaleString("en-US", { maximumFractionDigits: 2, minimumFractionDigits: 2 }) + " ms")
  );
}
const head = run.executable_bench_136_paired_1shot_greedy.native_wasm_head_rloo;
assert(page.includes(head.mean_ir_tokens + " internal instruction tokens"));
for (const copy of [page, readme]) {
  assert(copy.includes(source));
  assert(copy.includes("On " + head.total + " small tasks"));
  assert(copy.includes(head.valid + " programs that passed structural checks"));
  assert(copy.includes(head.solved + " passed every supplied test"));
}
console.log("Consolidated pipeline demo, Python parity, links, metadata and benchmarks checked.");
