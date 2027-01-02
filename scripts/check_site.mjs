// Offline. Run from the checkout with Node 20 or newer.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readFileSync, statSync, writeFileSync, mkdtempSync, rmSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";
import recording from "../docs/recordings.js";

const root = new URL("../", import.meta.url);
const read = path => readFileSync(new URL(path, root), "utf8");
const page = read("docs/index.html");
const readme = read("README.md");
const js = read("docs/demo.js");
execFileSync(process.execPath, ["--check", fileURLToPath(new URL("docs/demo.js", root))]);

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

assert(readme.includes(read("docs/ROADMAP.md").split(/\r?\n/).find(line => line.startsWith("Our goal "))));
for (const copy of [readme, page]) {
  assert(/zero source-code tokens/i.test(copy));
  assert(!/zero (output )?tokens/i.test(copy));
}
for (const [, id] of page.matchAll(/href="#([^"]+)"/g)) assert(ids.includes(id), id);

const bytes = Buffer.from(recording.wasm, "hex");
assert.equal(createHash("sha256").update(bytes).digest("hex"), recording.wasm_sha256);
const module = new WebAssembly.Module(bytes);
assert.deepEqual(WebAssembly.Module.imports(module), []);
const {run} = new WebAssembly.Instance(module).exports;
assert.equal(recording.code_tokens, 0);
assert.equal(recording.expression, " x * y - z");
assert.equal(recording.tokenIds.length, 5);
assert(page.includes(recording.prompt) && page.includes("return" + recording.expression));
assert(page.includes(bytes.length + " bytes"));
const pythonSource = "def run(x, y, z):\n    return" + recording.expression;
const expected = JSON.parse(execFileSync("python3", ["-I", "-"], {
  input: pythonSource + "\nprint([run(x, 25, 1500) for x in range(101)])",
  encoding: "utf8",
}));
for (let n = 0; n <= 100; n++) {
  assert.equal(run(n, 25, 1500), expected[n]);
  assert.equal(expected[n], (n - 60) * 25);
}
for (const x of [-2147483648, -1, 0, 1, 2147483647]) {
  for (const y of [-1, 0, 1, x]) {
    for (const z of [0, x, 1500]) assert.equal(run(x, y, z), (Math.imul(x, y) - z) | 0);
  }
}

if (process.argv.includes("--proof")) {
  const dir = mkdtempSync(join(tmpdir(), "vc-proof-"));
  try {
    // Independent formula x*y + (0-z), equivalent under i32 wraparound.
    const body = [
      {op:"local_get",index:0}, {op:"local_get",index:1}, {op:"i32_mul"},
      {op:"i32_const",value:0}, {op:"local_get",index:2}, {op:"i32_sub"}, {op:"i32_add"}, {op:"return"}
    ];
    const spec = join(dir, "spec.json"), cand = join(dir, "candidate.json"), wasm = join(dir, "concert.wasm");
    writeFileSync(spec, JSON.stringify({...recording.ir, func:{...recording.ir.func, body}}));
    writeFileSync(cand, JSON.stringify(recording.ir));
    execFileSync("vectorc", ["compile", "-i", cand, "-o", wasm]);
    assert.deepEqual(readFileSync(wasm), bytes);
    const proof = JSON.parse(execFileSync("manifold", [
      "verify", "--spec-ir", spec, "--cand-ir", cand, "--solver", "z3", "--json"
    ]));
    assert(proof.proven_formal && proof.formal_equivalent && proof.logic === "QF_BV" && proof.solver === "z3");
  } finally {
    rmSync(dir, {recursive:true, force:true});
  }
}

const source = "benchmarks/results/m3_sealed_and_paired_qwen3_4b_results.json";
const benchmark = JSON.parse(read(source));
assert.equal(benchmark.backbone, "Qwen/Qwen3-4B");
const figure = read("docs/assets/decoder-comparison.svg");
const arms = benchmark.executable_bench_136_paired_1shot_greedy;
for (const arm of [arms.native_wasm_head_rloo, arms.raw_python, arms.lora_wasm_text_constrained]) {
  assert.equal(arm.total, 136);
  assert(figure.includes(">" + arm.solved + "</text>"));
  assert(figure.includes(arm.p50_ms.toLocaleString("en-US", {
    minimumFractionDigits:2, maximumFractionDigits:2
  }) + " ms"));
}
const head = arms.native_wasm_head_rloo;
const python = arms.raw_python;
const directMs = Math.round(head.p50_ms);
const pythonMs = Math.round(python.p50_ms);
assert(read("docs/site.css").includes("100% * " + directMs + " / " + pythonMs));
assert(page.includes("passed " + head.solved + " tasks") && page.includes("passed " + python.solved + "."));
for (const copy of [page, readme]) {
  assert(copy.includes(source) && copy.includes(head.total + " small tasks"));
  assert(copy.includes(directMs + " ms") && copy.includes(pythonMs + " ms"));
}
assert(readme.includes(python.mean_text_tokens + " | **" + head.mean_text_tokens));
assert(readme.includes(head.mean_ir_tokens + " internal instruction tokens"));
console.log("Concert Wasm, Python parity, links, metadata and benchmark evidence checked.");
