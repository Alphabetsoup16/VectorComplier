# Maintaining the public demo

The [public demo](https://alphabetsoup16.github.io/VectorComplier/) runs recorded Wasm in the browser and offers Python downloads. No live inference runs on the page. Current release is `v6.17.0`; `main` additionally includes the hardened stateful/multi-input `ArenaMicroIR` parser from PR #117 (`pre_stmts`, guarded loops, swaps, and slice bounds).

- **Comparison** (`#results`). Compare the two Qwen3-4B paths in `programs.js` against the public paired results. Use a common zero baseline and show success counts next to timing. The opening animation uses the rounded medians. Only the payroll section times the visitor’s device.
- **Recorded programs** (`#studio`, `#proofLab`). Replay either output at an illustrative pace. Changing inputs calls the same Wasm again. The bug button negates the bonus in the host, leaving the download unchanged.
- **Payroll** (`#payroll`). The weekly calculator updates one paycheck. The batch uses separate synthetic rows with the same cutoff and deduction. Allocate them only on request. JavaScript connects the five functions, applies rounding, handles synthetic CSV data and totals departments. The benchmark warms both paths, alternates order and reports five-pass medians after checking totals. The timed version runs the five recorded IR bodies in one Wasm module with a handwritten batch loop. A direct JavaScript loop reads the same memory. Each path gets three warmups and five measured samples of up to 1,000 passes targeting a million rows. Report the median per pass. Exclude setup, validation and rendering. The Python download uses the selected policy and rows. The invoice timing below is a different workload.
- **Service credits** (`#pipeline`, `#trace`). Four prepared `ArenaMicroIRSpec` modules (`validate`, `baseline_drift`, `sort_spikes`, `sla_summary`; `1,387 B` total, `0` host imports) validate 96 CPU readings, filter against a baseline, sort jumps in scratch memory and calculate daily credits using the extended `ArenaMicroIRSpec` (dual inputs, scratch memory, nested loops, 5-band `320 B` `0xA5` canary guards on Stages 2 and 3, 3-band `192 B` on Stages 1 and 4). JavaScript links the modules, caches the first 29 days until the threshold changes and totals all 30. The final day is editable. A rejected batch holds the month. The Python download includes the current inputs and the aggregation loop. The on-page reference runs in JavaScript. CI checks parity with real Python. Local execution via `examples/verified_pipeline_demo.py` adds capability-scoped host import checks and honest Ed25519 `DSSEv1` provenance receipts.
- **Invoice** (`#demo`, `#verify`, `#scale`). A fixed pattern generates Python and Wasm. Price edits reuse the program. The expandable comparison changes one boundary and retests three prices. The recorded million-order timings cover only the default workload.

Use [DESIGN.md](DESIGN.md) for the visual language, interaction patterns and voice.

## Refreshing the recordings

`recordings.js` pins the model revisions, exact inputs, expression token IDs, instruction bodies, bytes and hashes. These are selected examples. They do not estimate model accuracy or generation speed.

1. Use the pinned MLX 4-bit Qwen3-4B and `AutoExecutableModel.from_pretrained("exec-4b", backend="mlx", require_neural_head=True)`. For each request pass its prompt, args as input and empty cases to `vectorcompiler.exec4b._execute`. Keep the returned IR, answer, code token count and module digest. Do not include local paths.
2. In a separate greedy run with the same backbone and upper tail enabled, prefix the prompt with `# Python\n# ` and append `\ndef run(x, y):\n    return` (include z for pay). Capture the first line of the completion and its token IDs, excluding line endings and the stub. Replay spacing is illustrative.
3. With vectorc, manifold and Z3 installed, run `node scripts/check_site.mjs --proof`. Recompile the IR and compare the exact bytes and digest. Prove each IR equivalent to its independent formula using 32-bit bit-vector arithmetic. This separate check does not prove compiler correctness, user intent, the Python implementation or the payroll policy. Python uses unbounded integers, so keep the editable examples within range.
4. Run `./scripts/dev.py check --site` for offline byte, boundary and Python parity checks. Test CSV errors, downloads, reduced motion and the comparison on mobile and desktop before publishing.

## Rebuilding the payroll batch

Run `node scripts/build_payroll.mjs` with WABT’s `wat2wasm` on PATH, then repeat with `--check` to compare bytes. The browser needs no build tools. The host writes interleaved hours, rate and bonus as 32-bit integers. The policy bounds keep each product within range. The 64-bit total stays below the exact integer limit in JavaScript. The individual formula proofs do not cover this batch loop. Check it against the scalar modules, JavaScript and Python before shipping.

## Rebuilding the 4-stage pipeline modules

Put `vectorc` on `PATH` and run:

```sh
PYTHONPATH=sdk/python python3 scripts/build_pipeline.py
```

This regenerates `docs/pipeline-programs.js` with lowercase hex bytes, byte counts, SHA-256 digests, canonical `dag_sha256`, and the exact Python equivalent verified against Wasm by `scripts/check_site.mjs`.

For local native Rust Ed25519 `DSSEv1` attestation and zero-ambient `.component.wasm` export of the same pipeline, run:

```sh
MANIFOLD_BIN="$PWD/target/release/manifold" python3 examples/verified_pipeline_demo.py
```

## Before publishing

- Say **zero source-code tokens**. The model still processes a prompt and selects instructions.
- Label **prepared examples**, **recorded inference**, and **live inference** separately. Neither browser demo runs a live AI model.
- Keep existing anchors (`#pipeline`, `#demo`, `#verify`, `#scale`, `#arena-v3`, `#results`, `#start`) stable.
- Ensure keyboard accessibility, ARIA tablist state, high contrast in both themes, and zero third-party requests.
- Keep private results, prompts, paths, and unreleased checkpoints out of this repository.

## Local checks

```sh
node scripts/check_site.mjs
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Check the $2,840 starting credit and the $2,890 credit after one spike. Run the edited download with Python and compare cents. Test at 320 px and a desktop width. Scroll over the chart without editing, then tap to edit.

Open [the local page](http://127.0.0.1:8000/) and test phone/desktop widths, dark/light themes, keyboard controls, all 3 pipeline tabs, scenario presets, the 1-bit tamper toggle, invoice edits, boundary counterexample, and benchmark chart modes.
