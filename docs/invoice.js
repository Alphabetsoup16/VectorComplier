"use strict";

// A tiny teaching compiler for one sentence pattern. No inference or remote calls.
function parseRule(text) {
  const m = /^(?:take|apply|give) (\d{1,3})% (?:off|discount on) (?:items|prices) (over|above|at least) \$(\d{1,4}),? (?:then |and )?add (\d{1,3})% tax\.?$/i.exec(text.trim().replace(/\s+/g," "));
  if (!m || +m[1]<1 || +m[1]>100 || +m[4]>100 || +m[3]<1) return null;
  return {percent:+m[1], inclusive:m[2].toLowerCase()==="at least", threshold:+m[3]*100, tax:+m[4]};
}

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
if (typeof module !== "undefined") module.exports = {parseRule,compileInvoice,invoicePython};
