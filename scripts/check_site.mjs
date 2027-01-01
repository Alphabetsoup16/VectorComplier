// Offline. Run from the checkout with Node 20 or newer.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readFileSync, statSync, writeFileSync, mkdtempSync, rmSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";
import { parseRule, compileInvoice, invoicePython } from "../docs/invoice.js";
import pipelinePrograms from "../docs/pipeline-programs.js";
import {
  LEGACY_CANARY_BYTES,
  TOTAL_CANARY_BYTES,
  runPipeline,
  checkPipeline,
  sampleMonth,
  pythonReplay,
  sampleDay,
  sampleBaseline,
  clockTime,
} from "../docs/pipeline.js";
import recordings from "../docs/recordings.js";
import studio from "../docs/studio.js";
import site from "../docs/programs.js";

const { results } = site;
const root = new URL("../", import.meta.url);
const read = path => readFileSync(new URL(path, root), "utf8");
const page = read("docs/index.html");
const readme = read("README.md");
const js = read("docs/studio.js") + read("docs/demo.js") + read("docs/pipeline.js");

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

// Recorded execution heads. Verify byte identity, then run each module independently.
const kernels = {};
for (const [key, ex] of Object.entries(recordings.examples)) {
  const bytes = studio.bytes(ex.wasm);
  assert.equal(createHash("sha256").update(bytes).digest("hex"),ex.sha256);
  assert.equal(WebAssembly.Module.imports(new WebAssembly.Module(bytes)).length,0);
  const fn = kernels[key] = studio.load(bytes);
  assert.equal(fn(...ex.args),ex.answer);
  const python = "x,y,z=" + JSON.stringify([...ex.args,0].slice(0,3)) + "\nprint(" + ex.expression + ")";
  assert.equal(Number(execFileSync("python3",["-I","-"],{input:python})),ex.answer);
  assert.equal(ex.expression.trim().split(/ +/).length,ex.tokenIds.length);
  for (const x of [-2147483648,-1,0,1,2147483647]) {
    for (const y of [-1,0,1,x]) {
      const args = [x,y,71].slice(0,ex.args.length);
      assert.equal(fn(...args),studio.reference[key](...args),key);
    }
  }
}
assert.equal(recordings.code_tokens,0);
assert(page.includes(studio.bytes(recordings.examples.pay.wasm).length+"-byte program"));
const csv = "department,hours,rate_cents,bonus_cents\n";
const custom=studio.parseCSV(csv+"1,40,2500,7500\r\n2,41,2501,0\n4,80,100000,1000000");
for (const invalid of ["", "5,40,2500,0","1,81,1,0","3,0,-1,0","1,40,1.1,0","1,0,1,=1"])
  assert.throws(()=>studio.parseCSV(csv+invalid));
const batch = studio.prepareBatch(recordings.batch);
assert.equal(batch.run(batch.allocate(0),40,10),0);
assert.throws(()=>batch.allocate(1000001), RangeError);
const million = batch.allocate(1000000);
for (let i=0; i<million.length; i+=3) {
  million[i]=80;
  million[i+1]=100000;
  million[i+2]=1000000;
}
assert.equal(batch.run(million,35,0),11250000000000);
assert.equal(batch.run(million,35,20),studio.jsTotal(million,35,20));
for (const [limit,percent,input] of [[40,10,null],[35,0,custom],[40,20,custom],[45,10,custom]]) {
  const rows = input || Array.from({length:10000},(_,i)=>studio.sample(i));
  let total=0;
  for (const [,h,r,b] of rows) {
    const net=studio.payroll(kernels,h,r,b,limit,percent);
    assert.equal(net,studio.payroll(studio.reference,h,r,b,limit,percent));
    total+=net;
  }
  const packed=batch.allocate(rows.length);
  rows.forEach((row,i)=>packed.set(row.slice(1),3*i));
  assert.equal(batch.run(packed,limit,percent),total);
  assert.equal(studio.jsTotal(packed,limit,percent),total);
  const script=studio.pythonPay(rows.length,limit,percent,input);
  const result=execFileSync("python3",["-I","-"],{input:script,encoding:"utf8"});
  assert.equal(result.split("\n")[0],"Net cents: "+total);
}

// Optional full replay on hosts with the compiler and Z3 installed.
if (process.argv.includes("--proof")) {
  const dir = mkdtempSync(join(tmpdir(),"vc-proof-"));
  try {
    const formulas = {pay:"zyx*+",subtract:"x0y-+",cap:"yxyx<s",add:"yx+",floor:"yxyx>s"};
    const opcode = {"*":"i32_mul","+":"i32_add","-":"i32_sub","<":"i32_lt_s",">":"i32_gt_s",s:"select"};
    for (const [key,ex] of Object.entries(recordings.examples)) {
      const ops = [...formulas[key]].map(c=>opcode[c] ? {op:opcode[c]} :
        c==="0" ? {op:"i32_const",value:0} : {op:"local_get",index:"xyz".indexOf(c)});
      const ir = body => JSON.stringify({program_ir_version:2,export_name:"run",func:{
        body,locals:[],sig:{params:ex.args.map(()=>"i32"),results:["i32"]}}});
      const spec=join(dir,"spec.json"), cand=join(dir,"candidate.json"), wasm=join(dir,key+".wasm");
      writeFileSync(spec,ir([...ops,{op:"return"}]));
      writeFileSync(cand,ir(ex.body));
      execFileSync("vectorc",["compile","-i",cand,"-o",wasm]);
      assert.equal(readFileSync(wasm).toString("hex"),ex.wasm);
      const proof=JSON.parse(execFileSync("manifold",["verify","--spec-ir",spec,"--cand-ir",cand,"--solver","z3","--json"]));
      assert(proof.proven_formal && proof.formal_equivalent && proof.logic==="QF_BV" && proof.solver==="z3",key);
    }
  } finally { rmSync(dir,{recursive:true,force:true}); }
}

// Check 4-stage stateful pipeline Wasm modules, SHA-256 manifest, 0 imports, 0xA5 canaries, and real Python parity.
const stageKeys = ["validate", "baseline_drift", "sort_spikes", "sla_summary"];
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
assert.equal(TOTAL_CANARY_BYTES, 320, "expected 320-byte 5-band canary total");
assert.equal(LEGACY_CANARY_BYTES, 192, "expected 192-byte 3-band canary total");
assert.equal(checkPipeline(mods), 11);

const base96 = sampleBaseline(96);
// Replay the actual browser download, including edits and rejected days.
const month = sampleMonth();
assert.equal(month.length, 30);
assert(month.every(day => day.length === 96));
function checkMonth(threshold, expected) {
  const results = month.map(day => runPipeline(mods, day, base96, threshold));
  assert(results.every(r => r.isolationOk));
  const rejected = results.findIndex(r => !r.ok);
  const output = rejected >= 0
    ? `Stopped on day ${rejected + 1} ${results[rejected].errorCode}`
    : `Day 30: ${results.at(-1).summary[3]}\nMonth: ${results.reduce((n,r) => n+r.summary[3],0)}`;
  const script = pythonReplay(pipelinePrograms.python_source, month, base96, threshold);
  assert.equal(execFileSync("python3", ["-I", "-"], {input:script, encoding:"utf8"}).trim(), output);
  if (expected) assert.equal(output, expected);
}
checkMonth(15, "Day 30: 13000\nMonth: 284000");
month[29][0] = base96[0] + 45;
checkMonth(15, "Day 30: 18000\nMonth: 289000");
checkMonth(40);
checkMonth(100, "Day 30: 0\nMonth: 0");
month[29][0] = 127;
checkMonth(15, "Stopped on day 30 -2");

const testInputs = [
  [[], base96, 15],
  [[42], [20], 15],
  [[80, 90, 60, 50, 95], [30, 65, 20, 40, 45], 15],
  [[80, 70, 60], [], 15],
  [sampleDay(0), base96, 15],
  [sampleDay(0, true), base96, 15],
  [[20, 90, 95, 92, 30], [20, 20, 20, 20, 20], 15],
  [[10, 127, 20], [10, 10, 10], 15],
  [[10, -3, 20], [10, 10, 10], 15],
  [
    Array.from({ length: 256 }, (_, i) => (i * 37) % 101),
    Array.from({ length: 256 }, (_, i) => i % 40),
    15,
  ],
];
const pyCheckScript =
  pipelinePrograms.python_source +
  "\nimport json\n" +
  `cases = json.loads(${JSON.stringify(JSON.stringify(testInputs))})\n` +
  "out = [run_pipeline(arr, base, thr) for arr, base, thr in cases]\n" +
  "print(json.dumps(out))\n";
const pyOutputs = JSON.parse(execFileSync("python3", ["-I", "-c", pyCheckScript], { encoding: "utf8" }));
for (let i = 0; i < testInputs.length; i++) {
  const [arr, base, thr] = testInputs[i];
  const got = runPipeline(mods, arr, base, thr);
  const want = pyOutputs[i];
  assert.equal(got.isolationOk, true);
  if (got.ok) {
    assert.equal(got.canaryIntact, TOTAL_CANARY_BYTES);
    assert.equal(got.legacyCanaryIntact, LEGACY_CANARY_BYTES);
  } else {
    assert.equal(got.canaryIntact, LEGACY_CANARY_BYTES);
  }
  assert.equal(got.ok, want.ok);
  assert.equal(got.errorCode, want.error_code);
  assert.deepEqual(got.drifts, want.drifts);
  assert.deepEqual(got.sortedDrifts, want.sorted_drifts);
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

assert(page.includes(invoice.bytes.length + " bytes of Wasm"));
const study = JSON.parse(read("benchmarks/results/rustc_wasm_superopt_results.json"));
const changes = study.kernels.filter(k => k.orig_instrs !== k.opt_instrs);
assert.equal(study.kernels.length, 10);
assert.equal(changes.length, 1);
const [clip] = changes;
assert(clip.export === "dsp_soft_clip_f32" && clip.formal_equivalent && clip.wasmtime_verified);
assert(page.includes(clip.orig_instrs + " to " + clip.opt_instrs + " instructions"));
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
const python = run.executable_bench_136_paired_1shot_greedy.raw_python;
assert(page.includes(Math.round(head.p50_ms) + " ms vs " + Math.round(python.p50_ms) + " ms"));
assert(page.includes((4 * runtime.count).toLocaleString("en-US") + " values checked"));
assert(page.includes(head.mean_ir_tokens + " internal instruction tokens"));
for (const copy of [page, readme]) {
  assert(copy.includes(source));
  assert(copy.includes("On " + head.total + " small tasks"));
  assert(copy.includes(head.valid + " programs that passed structural checks"));
  assert(copy.includes(head.solved + " passed every supplied test"));
}
console.log("Recordings, payroll, pipeline, Python parity, links, metadata and benchmarks checked.");
