// Prepared modules and their disassembly. See SITE.md.
const programs = {
  "tickets": {
    "hex": "0061736d0100000001080160037f7f7f017f030201000707010372756e00000a0d010b00200020016c20026a0f0b",
    "wat": "(module\n  (type (;0;) (func (param i32 i32 i32) (result i32)))\n  (export \"run\" (func 0))\n  (func (;0;) (type 0) (param i32 i32 i32) (result i32)\n    local.get 0\n    local.get 1\n    i32.mul\n    local.get 2\n    i32.add\n    return\n  )\n)"
  },
  "fee": {
    "hex": "0061736d0100000001080160037f7f7f017f030201000707010372756e00000a1d011b01017f200020016c4190ce006d21032003200220032002481b0f0b",
    "wat": "(module\n  (type (;0;) (func (param i32 i32 i32) (result i32)))\n  (export \"run\" (func 0))\n  (func (;0;) (type 0) (param i32 i32 i32) (result i32)\n    (local i32)\n    local.get 0\n    local.get 1\n    i32.mul\n    i32.const 10000\n    i32.div_s\n    local.set 3\n    local.get 3\n    local.get 2\n    local.get 3\n    local.get 2\n    i32.lt_s\n    select\n    return\n  )\n)"
  },
  "flags": {
    "hex": "0061736d0100000001070160027f7f017f030201000707010372756e00000a0a01080020002001730f0b",
    "wat": "(module\n  (type (;0;) (func (param i32 i32) (result i32)))\n  (export \"run\" (func 0))\n  (func (;0;) (type 0) (param i32 i32) (result i32)\n    local.get 0\n    local.get 1\n    i32.xor\n    return\n  )\n)"
  },
  "search": {
    "hex": "0061736d0100000001080160037f7f7f017f03020100050401010101071002066d656d6f727902000372756e00000a2b012901017f02400340200120004f0d01200320012d00002002466a2103200141016a21010c000b0b20030b",
    "wat": "(module\n  (type (;0;) (func (param i32 i32 i32) (result i32)))\n  (memory (;0;) 1 1)\n  (export \"memory\" (memory 0))\n  (export \"run\" (func 0))\n  (func (;0;) (type 0) (param i32 i32 i32) (result i32)\n    (local i32)\n    block ;; label = @1\n      loop ;; label = @2\n        local.get 1\n        local.get 0\n        i32.ge_u\n        br_if 1 (;@1;)\n        local.get 3\n        local.get 1\n        i32.load8_u\n        local.get 2\n        i32.eq\n        i32.add\n        local.set 3\n        local.get 1\n        i32.const 1\n        i32.add\n        local.set 1\n        br 0 (;@2;)\n      end\n    end\n    local.get 3\n  )\n)"
  },
  "sum": {
    "hex": "0061736d0100000001080160037f7f7f017f03020100050401010101071002066d656d6f727902000372756e00000a2b012901017f02400340200120004f0d012003200141046c2802006a2103200141016a21010c000b0b20030b",
    "wat": "(module\n  (type (;0;) (func (param i32 i32 i32) (result i32)))\n  (memory (;0;) 1 1)\n  (export \"memory\" (memory 0))\n  (export \"run\" (func 0))\n  (func (;0;) (type 0) (param i32 i32 i32) (result i32)\n    (local i32)\n    block ;; label = @1\n      loop ;; label = @2\n        local.get 1\n        local.get 0\n        i32.ge_u\n        br_if 1 (;@1;)\n        local.get 3\n        local.get 1\n        i32.const 4\n        i32.mul\n        i32.load\n        i32.add\n        local.set 3\n        local.get 1\n        i32.const 1\n        i32.add\n        local.set 1\n        br 0 (;@2;)\n      end\n    end\n    local.get 3\n  )\n)"
  },
  "combine": {
    "hex": "0061736d01000000010e0260027f7f017f60037f7f7f017f0304030000010707010372756e00020a1e030700200020016b0b0700200020016c0b0c00200020011000200210010b",
    "wat": "(module\n  (type (;0;) (func (param i32 i32) (result i32)))\n  (type (;1;) (func (param i32 i32 i32) (result i32)))\n  (export \"run\" (func 2))\n  (func (;0;) (type 0) (param i32 i32) (result i32)\n    local.get 0\n    local.get 1\n    i32.sub\n  )\n  (func (;1;) (type 0) (param i32 i32) (result i32)\n    local.get 0\n    local.get 1\n    i32.mul\n  )\n  (func (;2;) (type 1) (param i32 i32 i32) (result i32)\n    local.get 0\n    local.get 1\n    call 0\n    local.get 2\n    call 1\n  )\n)"
  }
};

const dollars = n => (n < 0 ? "−$" : "$") + Math.abs(n).toLocaleString("en-US");
const demos = {
  tickets: {
    tab: "Tickets", file: "mul-add", title: "What does the order cost?", unit: "Total",
    fields: [["Tickets", 8, 10000], ["Price ($)", 6, 10000], ["Flat fee ($)", 2, 10000]],
    preset: ["Try 12 tickets", [12, 6, 2]],
    hint: "The booking fee applies once to the whole order.",
    presetHint: "Same file. Four more tickets add $24 to the original $50 total.",
    units: "Run the downloaded file with Wasmtime. Prices are whole dollars.",
    steps: ([a,b,c]) => [a+" × "+dollars(b), dollars(a*b)+" + "+dollars(c)],
    format: dollars
  },
  fee: {
    tab: "Fees", file: "capped-fee", title: "When does the fee hit its limit?", unit: "Fee",
    fields: [["Amount ($)", 2500, 20000], ["Rate (%)", 0.35, 10, 0.01], ["Limit ($)", 10, 10000]],
    preset: ["Try $5,000", [5000, 0.35, 10]],
    hint: "The program drops fractions of a cent, then applies the limit.",
    units: "Wasmtime takes cents, hundredths of a percent and a limit in cents. It returns cents.",
    args: ([a,b,c]) => [100*a, Math.round(100*b), 100*c],
    steps: ([a,b,c], [amount,rate]) => [b+"% of "+dollars(a), "$"+(Math.floor(amount*rate/10000)/100).toFixed(2), "Limit "+dollars(c)],
    format: n => "$"+(n/100).toFixed(2)
  },
  flags: {
    tab: "Access", file: "changed-flags", title: "Which permissions changed?", unit: "Changed",
    fields: [["Read", 1], ["Write", 0], ["Share", 1]],
    preset: ["Toggle Share only", [1, 1, 1]],
    hint: "Originally, Read and Write were on. Set the new permissions above.",
    units: "Read, Write and Share have values 1, 2 and 4. XOR returns the bits that changed.",
    args: ([a,b,c]) => [3, a+2*b+4*c],
    steps: (_, [a,b]) => ["Old "+bits(a), "New "+bits(b), "XOR "+bits(a^b)],
    format: n => ["Read","Write","Share"].filter((_,i) => n & (1<<i)).join(", ") || "None"
  },
  search: {
    tab: "Text", file: "count-letter", title: "How many times does “a” appear?", unit: "Matches",
    fields: [["Text", "abracadabra"]],
    preset: ["Try another word", ["banana"]],
    hint: "Counts lowercase a, one byte at a time. Try up to 64 characters.",
    units: "The example writes UTF-8 bytes at offset 0 in exported memory. run takes the byte count, starting index and byte to match.",
    args: ([text], memory) => {
      const bytes = new TextEncoder().encode(text);
      new Uint8Array(memory.buffer).set(bytes);
      return [bytes.length, 0, 97];
    },
    steps: (_, [length]) => [length+" bytes", "Scan for a", "Count"]
  },
  sum: {
    tab: "Lists", file: "sum-list", title: "How many items sold this week?", unit: "Items",
    fields: [["Daily sales, separated by commas", "12, 8, 15, 22, 9, 18, 14"]],
    preset: ["Try three days", ["6, 20, 4"]],
    hint: "Enter up to seven whole numbers from 0 to 9,999.",
    units: "Write little-endian 32-bit integers at offset 0 in exported memory. run takes the list length, starting index and a reserved zero.",
    args: ([text], memory) => {
      const items = text.split(",").map(s => s.trim());
      if (items.length > 7 || items.some(s => !/^\d{1,4}$/.test(s))) return null;
      const view = new DataView(memory.buffer);
      items.forEach((n,i) => view.setInt32(i*4, Number(n), true));
      return [items.length, 0, 0];
    },
    steps: (_, [length]) => [length+" entries", "Read each", "Add"]
  },
  combine: {
    tab: "Functions", file: "monthly-profit", title: "What’s the profit over time?", unit: "Profit",
    fields: [["Sales ($/mo)", 900, 10000], ["Costs ($/mo)", 600, 10000], ["Months", 6, 120]],
    preset: ["Try a loss", [500, 800, 6]],
    hint: "One function subtracts monthly costs. A second multiplies by the number of months.",
    units: "Wasmtime takes monthly sales, monthly costs and a month count. It returns whole dollars.",
    steps: ([a,b,c]) => [dollars(a)+" − "+dollars(b), dollars(a-b)+" × "+c],
    format: dollars
  }
};
const bits = n => n.toString(2).padStart(3,"0");

// Checked against the public paired run by scripts/check_site.mjs.
const results = [
  ["Execution model","native_wasm_head_rloo",83,79,0],
  ["Python","raw_python",72,699,27.99],
  ["Constrained Wasm text","lora_wasm_text_constrained",34,1079,91.3]
];

if (typeof module !== "undefined") module.exports = { programs, demos, results };
