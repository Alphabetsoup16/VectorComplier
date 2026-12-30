// Offline. Run from the checkout with Node 20 or newer.
import assert from "node:assert/strict";
import { readFileSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";
import {parseRule, compileInvoice, invoicePython} from "../docs/invoice.js";
import {mortgage,compareLoans} from "../docs/mortgage.js";
import signals from "../docs/signal-programs.js";
import {runSignal, checkSignal, sampleDay, clockTime} from "../docs/signal.js";
import site from "../docs/programs.js";

const { demos, programs, results } = site;
const root = new URL("../", import.meta.url);
const read = path => readFileSync(new URL(path, root), "utf8");
const page = read("docs/index.html");
const readme = read("README.md");
const js = read("docs/demo.js") + read("docs/signal.js") + read("docs/mortgage.js");
execFileSync(process.execPath, ["--check", fileURLToPath(new URL("docs/demo.js",root))]);
const ids = [...page.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
assert.equal(ids.length, new Set(ids).size, "duplicate IDs");
for (const [,id] of js.matchAll(/\$\("([^"]+)"\)/g)) assert(ids.includes(id), id);
for (const [,path] of readme.matchAll(/\]\((?!https?:|#)([^)#]+)(?:#[^)]+)?\)/g)) statSync(new URL(path,root));
for (const [,path] of page.matchAll(/(?:src|href)="(?!https?:|#|\.\/)([^"]+)"/g)) readFileSync(new URL("docs/"+path,root));
JSON.parse(page.match(/application\/ld\+json">([^<]+)/)[1]);
const hero = page.match(/<h1>(.*?)<\/h1>/)[1].replace(/<[^>]*>/g,"");
for (const name of ["execution-models","social-preview"]) assert(read("docs/assets/"+name+".svg").includes(hero));
const preview = readFileSync(new URL("docs/assets/social-preview.png",root));
assert.deepEqual([preview.readUInt32BE(16),preview.readUInt32BE(20)],[1280,640]);
assert.deepEqual(Object.keys(signals), [...page.matchAll(/data-mode="(.*?)"/g)].map(m=>m[1]));
for (const [key, example] of Object.entries(signals)) {
  const wasm = new WebAssembly.Module(Buffer.from(example.hex,"hex"));
  assert.deepEqual(WebAssembly.Module.imports(wasm), []);
  const mod = new WebAssembly.Instance(wasm).exports;
  assert.equal(checkSignal(key,mod),7);
  if (key==="jumps") {
    assert.equal(example.hex.length/2,197);
    assert.deepEqual(runSignal(mod,sampleDay(0),25),[22,23,49,50,68,69]);
    const day = sampleDay(0,true);
    assert.equal(day.length,96);
    assert.deepEqual(runSignal(mod,day,25),[]);
    day[39]=100;
    assert.deepEqual(runSignal(mod,day,25).map(clockTime),["09:45","10:00"]);
    assert.equal(clockTime(95),"23:45");
  }
  assert.throws(()=>runSignal(mod,Array(257).fill(0),0),RangeError);
  const a = [0,25,25,51,100,0];
  for (const t of [0,25,100]) {
    const expected = {
      jumps: t===0 ? [1,3,4,5] : t===25 ? [3,4,5] : [],
      stats: [6,201,0,100],
      filter: t===0 ? a : t===25 ? [25,25,51,100] : [100]
    };
    assert.deepEqual(runSignal(mod,a,t),expected[key]);
  }
}
const loanBytes = Buffer.from(mortgage.loan.hex,"hex");
assert.equal(loanBytes.length,137);
const loanModule = new WebAssembly.Module(loanBytes);
assert.deepEqual(WebAssembly.Module.imports(loanModule),[]);
const loan = new WebAssembly.Instance(loanModule).exports;
const example = compareLoans(loan,35000000,625,360,25000);
assert.deepEqual([example.payment,example.shortfall,example.base.interest,example.faster.interest,
  example.faster.months],[215502,12,42579698,30679331,274]);
for (const amount of [1000000,35000000,200000000]) {
  for (const rate of [0,5,625,1500]) {
    for (const months of [60,180,360]) {
      const {payment,shortfall,base,faster} = compareLoans(loan,amount,rate,months,500000);
      assert(faster.months<=base.months && faster.interest<=base.interest);
      let due=amount;
      for(let i=0;i<months;i++) due+=Math.round(due*rate/120000)-(payment-1);
      assert.equal(shortfall,due);
      if (!rate) assert.equal(payment,Math.ceil(amount/months));
    }
  }
}
assert.throws(()=>compareLoans(loan,35000000,625,361,0),RangeError);
assert.equal(programs.combine.hex.length/2,71);

const ticketCode = page.match(/<pre id="ticketCode">([^<]+)<\/pre>/)[1].replace("&gt;",">");
assert(readme.includes(ticketCode));
assert(page.includes("manifold decompile --wasm "+demos.tickets.file+".wasm --export run --lang python"));
execFileSync("python3", ["-c",ticketCode+"\nassert [run(n,6,2) for n in (0,8,12)] == [2,50,74]"]);

const goal = read("docs/ROADMAP.md").split(/\r?\n/).find(line => line.startsWith("Our goal "));
assert(goal?.includes("one model") && goal.includes("zero source-code tokens"));
for (const copy of [readme,page]) {
  assert(copy.includes(goal), "Keep the project goal in sync with the roadmap");
  assert(/prepared (WebAssembly )?examples/i.test(copy));
  assert(/zero source-code tokens/i.test(copy));
  assert(!/zero (output )?tokens/i.test(copy));
}

const cases = {
  tickets:[50,74,[[0,1,3],3],[[10000,10000,10000],100010000]],
  fee:[875,1000,[[1,0.35,10],0],[[20000,10,10000],200000]],
  flags:[6,4,[[1,1,0],0]],
  search:[5,3,[[""],0],[["Aáa"],1]],
  sum:[98,30,[["0"],0],[["9999, 1"],10000]],
  combine:[1800,-1800,[[0,1,120],-120]]
};
assert.deepEqual(Object.keys(demos),Object.keys(programs));
assert.deepEqual(Object.keys(demos),Object.keys(cases));
for (const [key,d] of Object.entries(demos)) {
  assert(readme.includes("VectorComplier/#"+key),key);
  const {hex,wat} = programs[key];
  assert(/^([a-f0-9]{2})+$/.test(hex));
  const mod = new WebAssembly.Module(Buffer.from(hex,"hex"));
  assert.deepEqual(WebAssembly.Module.imports(mod),[]);
  const { run,memory } = new WebAssembly.Instance(mod).exports;
  assert(wat.includes('(export "run"'));
  const [first,second,...extra] = cases[key];
  for (const [fields,expected] of [[d.fields.map(f=>f[1]),first],[d.preset[1],second],...extra]) {
    const args = d.args ? d.args(fields,memory) : fields;
    assert.equal(run(...args),expected,key);
    assert(d.steps(fields,args).length>=2);
  }
  if (key==="sum") for (const bad of ["","1,","-1","1,2,3,4,5,6,7,8"]) assert.equal(d.args([bad],memory),null);
}
const sentence = page.match(/<textarea id="rule"[^>]*>([^<]+)</)[1];
const rule = parseRule(sentence);
const invoice = compileInvoice(rule);
assert.deepEqual(WebAssembly.Module.imports(invoice.module),[]);
assert.deepEqual(invoice.run(15000,5000,30000),[50000,9000,4100,45100]);
const offer = compileInvoice({...rule, percent:30});
assert.deepEqual(offer.run(15000,5000,30000),[50000,13500,3650,40150]);
for (const bad of ["", sentence+" plus shipping", sentence.replace("20%","101%"),
  sentence.replace("$100","$0"), sentence.replace("10%","-1%")]) assert.equal(parseRule(bad),null);
for (const inclusive of [true,false]) {
  for (const percent of [1,20,63,64,100]) {
    for (const threshold of [1,100,9999]) {
      const policy = parseRule(`Take ${percent}% off items ${inclusive?"at least":"over"} $${threshold}, then add ${100-percent}% tax.`);
      const {run} = compileInvoice(policy);
      const t = threshold*100;
      for (const items of [[0,0,0],[t-1,t,t+1],[150,250,350],[1000000,1000000,1000000]]) {
        const sum = items.reduce((a,b)=>a+b);
        const discount = items.filter(x=>inclusive ? x>=t : x>t)
          .reduce((a,x)=>a+Math.round(x*percent/100),0);
        const tax = Math.round((sum-discount)*(100-percent)/100);
        assert.deepEqual(run(...items),[sum,discount,tax,sum-discount+tax]);
      }
    }
  }
}
// Check the displayed Python on both sides of the inclusive boundary.
for (const inclusive of [true,false]) {
  const policy = {...rule,inclusive};
  const inputs = [rule.threshold-1,rule.threshold,rule.threshold+1];
  const program = invoicePython(policy)+`print(*run(${inputs.join(",")}))`;
  const actual = execFileSync("python3",["-I","-c",program],{encoding:"utf8"});
  assert.deepEqual(actual.trim().split(" ").map(Number),compileInvoice(policy).run(...inputs));
}

const runtime = JSON.parse(read("benchmarks/results/invoice_runtime.json"));
assert.deepEqual(runtime.rule,rule);
assert.equal(runtime.count,1_000_000);
for (const row of [runtime.cpython,runtime.wasm]) {
  assert.equal(row.timings.length,9);
  assert.equal([...row.timings].sort((a,b)=>a-b)[4],row.median);
  assert(page.includes(row.median+" ms"));
}
assert(page.includes((runtime.cpython.median/runtime.wasm.median).toFixed(1)+"×"));
assert(read("docs/site.css").includes("100% * "+runtime.wasm.median+" / "+runtime.cpython.median));
for (const label of [runtime.cpu,runtime.python,runtime.node.slice(1)]) assert(page.includes(label));

const source = "benchmarks/results/m3_sealed_and_paired_qwen3_4b_results.json";
const run = JSON.parse(read(source));
assert.equal(run.backbone,"Qwen/Qwen3-4B");
const figure = read("docs/assets/decoder-comparison.svg");
for (const [,arm,n,ms,tokens] of results) {
  const r = run.executable_bench_136_paired_1shot_greedy[arm];
  assert.deepEqual([r.total,r.solved,Math.round(r.p50_ms),r.mean_text_tokens],[136,n,ms,tokens],arm);
  assert(figure.includes(">"+n+"</text>"));
  assert(figure.includes(r.p50_ms.toLocaleString("en-US",{maximumFractionDigits:2,minimumFractionDigits:2})+" ms"));
}
const head = run.executable_bench_136_paired_1shot_greedy.native_wasm_head_rloo;
assert(page.includes(head.mean_ir_tokens+" internal instruction tokens"));
for (const copy of [page,readme]) {
  assert(copy.includes(source));
  assert(copy.includes("On "+head.total+" small tasks"));
  assert(copy.includes(head.valid+" programs that passed structural checks"));
  assert(copy.includes(head.solved+" passed every supplied test"));
}
console.log("Public examples, links, metadata and paired benchmark checked.");
