// Offline only. Supply wat2wasm (WABT) on PATH. See docs/SITE.md.
import { execFileSync } from "node:child_process";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { mkdtempSync, rmSync, readFileSync, writeFileSync } from "node:fs";
import recordings from "../docs/recordings.js";

// Keep the recorded instruction order. Only the batch loop and policy are authored here.
const functions = Object.entries(recordings.examples).map(([name, { args, body }]) => {
  const params = args.map(() => "i32").join(" ");
  const instructions = body.map(({ op, index }) =>
    op === "local_get" ? "local.get " + index : op.replace(/^i32_/, "i32.")
  );
  return `(func $${name} (param ${params}) (result i32) ${instructions.join(" ")})`;
});

// Rows are three i32 values. 184 pages hold one million rows. Only the sum needs i64.
const wat = `
(module
  ${functions.join("\n  ")}
  (memory (export "memory") 1 184)
  (func (export "sum") (param $end i32) (param $limit i32) (param $percent i32) (result i64)
    (local $i i32) (local $hours i32) (local $rate i32) (local $gross i32) (local $total i64)
    (if (i32.eqz (local.get $end)) (then (return (i64.const 0))))
    (loop $row
      (local.set $hours (i32.load (local.get $i)))
      (local.set $rate (i32.load offset=4 (local.get $i)))
      (local.set $gross
        (call $add
          (call $pay (call $cap (local.get $hours) (local.get $limit))
                     (local.get $rate) (i32.load offset=8 (local.get $i)))
          (call $pay (call $floor (i32.const 0) (call $subtract (local.get $hours) (local.get $limit)))
                     (i32.shr_u (i32.add (i32.mul (local.get $rate) (i32.const 3)) (i32.const 1)) (i32.const 1))
                     (i32.const 0))))
      (local.set $total (i64.add (local.get $total)
        (i64.extend_i32_u (call $subtract (local.get $gross)
          (i32.div_u (i32.add (i32.mul (local.get $gross) (local.get $percent)) (i32.const 50)) (i32.const 100))))))
      (local.set $i (i32.add (local.get $i) (i32.const 12)))
      (br_if $row (i32.lt_u (local.get $i) (local.get $end))))
    (local.get $total)))
`;
const dir = mkdtempSync(join(tmpdir(), "vc-payroll-"));
try {
  const output = join(dir, "batch.wasm");
  execFileSync("wat2wasm", ["-", "-o", output], { input: wat });
  const hex = readFileSync(output).toString("hex");
  if (process.argv.includes("--check")) {
    if (recordings.batch !== hex) throw Error("Rebuild the payroll module");
  } else {
    const file = new URL("../docs/recordings.js", import.meta.url);
    const source = readFileSync(file, "utf8");
    if (!source.includes("recordings.batch = ")) throw Error("Batch slot missing");
    writeFileSync(file, source.replace(/recordings.batch = "[a-f0-9]*";/, `recordings.batch = "${hex}";`));
  }
} finally {
  rmSync(dir, { recursive: true, force: true });
}
