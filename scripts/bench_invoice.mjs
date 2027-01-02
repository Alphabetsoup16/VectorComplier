// Run from the repository root. Time the two benchmark artifacts, including
// their host loops. Exclude data preparation, process startup and compilation.
import {execFileSync} from "node:child_process";
import {cpus} from "node:os";
import {readFileSync} from "node:fs";
import assert from "node:assert/strict";

// Encode positive i32 constants with signed LEB128 and lengths with unsigned LEB128.
function compileInvoice({percent, inclusive, threshold, tax}) {
  function leb(n, limit=128) {
    const bytes = [];
    while (n >= limit) {
      bytes.push(128 | (n & 127));
      n >>>= 7;
    }
    return [...bytes,n];
  }
  const constant = n => [0x41,...leb(n,64)];
  const get = i => [0x20,i], set = i => [0x21,i];
  const add = 0x6a, sub = 0x6b, mul = 0x6c, div = 0x6e;
  const rate = p => [...constant(p),mul,...constant(50),add,...constant(100),div];
  // Three prices in cents. Round discounts per item and tax once on the net.
  const body = [
    1,3,0x7f, // i32 locals for subtotal, discount, tax
    ...get(0),...get(1),add,...get(2),add,...set(3),
    ...[0,1,2].flatMap(i => [
      ...get(4),...get(i),...rate(percent),...constant(0),
      ...get(i),...constant(threshold),inclusive ? 0x4f : 0x4b,0x1b,add,...set(4)
    ]),
    ...get(3),...get(4),sub,...rate(tax),...set(5),
    ...get(3),...get(4),...get(5),...get(3),...get(4),sub,...get(5),add,0x0b
  ];
  const code = [1,...leb(body.length),...body];
  const bytes = Uint8Array.of(
    0,97,115,109,1,0,0,0,
    1,11,1,0x60,3,127,127,127,4,127,127,127,127,
    3,2,1,0,
    7,7,1,3,114,117,110,0,0,
    10,...leb(code.length),...code
  );
  const module = new WebAssembly.Module(bytes);
  return {bytes, module, run:new WebAssembly.Instance(module).exports.run};
}

// Equivalent source for the example. Inputs and outputs are integer cents.
function invoicePython({percent,inclusive,threshold,tax}) {
  const terms = ["a","b","c"].map(x =>
    `        ((${x} * ${percent} + 50) // 100 if ${x} ${inclusive ? ">=" : ">"} ${threshold} else 0)`);
  return `def run(a, b, c):
    subtotal = a + b + c
    discount = (
${terms.join(" +\n")}
    )
    net = subtotal - discount
    tax = (net * ${tax} + 50) // 100
    return subtotal, discount, tax, net + tax
`;
}

const {rule} = JSON.parse(readFileSync(new URL("../benchmarks/results/invoice_runtime.json",import.meta.url)));
const {run} = compileInvoice(rule);
const count = 1_000_000;
const items = Array.from({length:3},(_,j)=>Int32Array.from(
  {length:count},(_,i)=> i*[1,17,37][j] % count));
const [a,b,c] = items;
function wasm() {
  let total=0;
  const start = performance.now();
  for (let i=0;i<count;i++) total+=run(a[i],b[i],c[i])[3];
  return [performance.now()-start,total];
}
const source = invoicePython(rule);
const program = `${source}
import json, platform, time
def batch(rows):
    total = 0
    start = time.perf_counter_ns()
    for a, b, c in rows:
        total += run(a, b, c)[3]
    return [(time.perf_counter_ns()-start)/1e6, total]

n = ${count}
rows = [(i, (17*i)%n, (37*i)%n) for i in range(n)]
batch(rows)
runs = [batch(rows) for _ in range(9)]
print(json.dumps([platform.python_version(), runs]))
`;
const [python,pyRuns] = JSON.parse(execFileSync("python3",["-I","-c",program],{encoding:"utf8"}));
wasm();
const wasmRuns = Array.from({length:9},wasm);
const cents = pyRuns[0][1];
for (const [,sum] of [...pyRuns,...wasmRuns]) assert.equal(sum,cents);
function summary(rows) {
  const timings=rows.map(([ms])=>+ms.toFixed(2));
  return {timings,median:[...timings].sort((x,y)=>x-y)[4]};
}
// Outside the timed runs, compare every field, including per-item rounding.
const expected = execFileSync("python3",["-I","-c",`${source}
import struct, sys
write = sys.stdout.buffer.write
for i in range(${count}):
    write(struct.pack("<4i", *run(i, (17*i)%${count}, (37*i)%${count})))
`],{maxBuffer:16*count+1});
assert.equal(expected.length,16*count);
for (let i=0;i<count;i++) {
  const actual=run(a[i],b[i],c[i]);
  for (let j=0;j<4;j++) assert.equal(actual[j],expected.readInt32LE(16*i+4*j));
}
console.error("All four outputs matched on every order.");
console.log(JSON.stringify({rule,count,cents,cpu:cpus()[0].model,python,node:process.version,
  cpython:summary(pyRuns),wasm:summary(wasmRuns)}, null,2));
