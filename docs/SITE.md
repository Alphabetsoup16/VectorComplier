# Maintaining the public demo

The [public demo](https://alphabetsoup16.github.io/VectorComplier/) pairs two browser programs with runnable Python. No live inference runs on the page.

- **Service credits** (`#pipeline`, `#trace`). Four prepared modules validate 96 CPU readings, filter against a baseline, sort jumps in scratch memory and calculate daily credits. JavaScript links the modules, caches the first 29 days until the threshold changes and totals all 30. The final day is editable. A rejected batch holds the month. The Python download includes the current inputs and the aggregation loop. The on-page reference runs in JavaScript. CI checks parity with real Python.
- **Invoice** (`#demo`, `#verify`, `#scale`). A fixed pattern generates Python and Wasm. Price edits reuse the program. The expandable comparison changes one boundary and retests three prices. The recorded million-order timings cover only the default workload.

Use [DESIGN.md](DESIGN.md) for the visual language, interaction patterns and voice.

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
