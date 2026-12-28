// Run from the repository root. Time the two downloadable artifacts, including
// their host loops. Exclude data preparation, process startup and compilation.
import {execFileSync} from "node:child_process";
import {cpus} from "node:os";
import {readFileSync} from "node:fs";
import assert from "node:assert/strict";
import {compileInvoice,invoicePython,parseRule} from "../docs/invoice.js";

const rule = parseRule(readFileSync("docs/index.html","utf8").match(/<textarea id="rule"[^>]*>([^<]+)</)[1]);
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
