# Maintaining the public demo

The README gives the short explanation. [GitHub Pages](https://alphabetsoup16.github.io/VectorComplier/) lets visitors change inputs, inspect a program and download it. Both should make sense to someone who has never written code.

Use [DESIGN.md](DESIGN.md) for the visual language, interaction patterns and voice.

## Signal explorer

The server monitor uses 96 simulated CPU percentages sampled every 15 minutes from midnight. Wasm returns indices for changes, matching values for the filter, or count, sum, minimum and maximum. The page formats times and computes the average. Quiet day followed by Add spike should show two alerts at the default threshold, using the same module. The three programs use prepared instruction sequences, with no inference. A jump requires a difference strictly above the threshold. Filtering includes equality. Positions start at zero. The host writes at byte 64 and reads at 4096, with room for 256 input values. Only the warm call loop is timed. Edge checks cover selected examples.

To rebuild the checked-in modules and pseudocode, put the matching `vectorc` and WABT’s `wasm-decompile` (1.0.39) on PATH and run `PYTHONPATH=sdk/python python3 scripts/build_signal.py`. Review the generated diff and run the site checks. Keep the README waveform and byte count in sync. The ticket example shows Python from Manifold for small integers. Do not promise runnable Python for arbitrary modules.

## Mortgage and proof examples

Compile `vectorc compile -i docs/mortgage.vcir -o /tmp/mortgage.wasm`. The hex in `docs/mortgage.js` must match the output. The prepared loop takes principal in cents, annual basis points, payment in cents and months. It writes pairs of little-endian i64 values (remaining cents and interest cents) from offset zero and returns the final balance. The host bounds inputs, searches for the smallest payment and checks the rows. Increasing a payment cannot increase the next balance because rounded interest is monotone. This makes the one-cent comparison meaningful.

Keep optimization claims separate. Reproduce the command in the verification section on the Functions download. Require `proven_formal`, `formal_equivalent`, `proof_scope: lifted_ir` and the reported byte sizes. The mortgage loop has no such proof. Never infer model coverage from a prepared program.

## Before publishing

- Start with a concrete example. Use one idea per sentence. Explain an unfamiliar term the first time it appears.
- Say **zero source-code tokens**. The model still processes a prompt and selects instructions. Never imply free computation, universal correctness or arbitrary program generation.
- Label **prepared examples**, **recorded inference** and **live inference** separately. The browser builds invoice Wasm from a fixed English pattern and also runs prepared Wasm. Neither calls a model. The counterexample compares two compiled rules on three prices around the threshold.
- Keep the ticket walkthrough illustrative. The Python steps are a prepared example. The Wasm step runs the ticket module. Use the control to play or pause, and advance one step per click with reduced motion. Keep published build times separate from the animation.
- Both invoice downloads must implement the same rule. The runtime comparison always uses the default rule. Reproduce with `node scripts/bench_invoice.mjs` from the repo root with Node and CPython installed. It checks every field outside timing. Record the printed JSON in `benchmarks/results/invoice_runtime.json` after a successful run. Update the runtime panel, hardware, versions and bar widths together. Include both host loops and exclude preparation, compilation and model inference.
- Separate structural validity, passing tests and a proof of a stated property. Give the model, suite, denominator, timing boundary and public source for each benchmark. Keep private results, prompts, paths and checkpoints out.
- Keep existing anchors, including the example keys, stable. Use the same headline, mark and color roles across the site, README and previews. Blue is an input or action, mint is a result, violet is an intermediate step. Always include text.

## Update once, check both surfaces

| Change | Where to edit |
| --- | --- |
| Invoice builder | [invoice.js](invoice.js) parses one rule and emits the module. Keep the three input prices in cents within 0–1,000,000. Test the downloaded bytes in Wasmtime. Check that price edits retain the fingerprint and rule edits rebuild. |
| Example or benchmark chart | [programs.js](programs.js) holds module bytes, disassembly, labels, limits, presets and chart rows. Add independent cases to [the checks](../scripts/check_site.mjs) and a link to [the README](../README.md). |
| Layout or interactions | [index.html](index.html), [site.css](site.css), [demo.js](demo.js). Keep the site static, keyboard accessible and usable without third-party requests. Respect reduced motion. |
| Published measurements | Check the linked JSON, timer and cohort. Update the chart rows, caption, README, figure and checks together. Preserve prior benchmark files. |
| Branding | Edit the SVG sources in [assets](assets/). Export logo.png at 128 × 128 and social-preview.png at 1280 × 640. Check the Open Graph URL, dimensions, alt text and cache version. GitHub's repository social image is a separate upload in repository settings. |

Use self-contained, reviewed Wasm with no imports. The ticket, fee and access files came from the [original demo](../spaces/demo/app.py). The other three are teaching examples. Disassemble the actual download with wasm-tools print and store that text alongside its lowercase hexadecimal bytes. Document argument units, memory layout and result. Bound every input and loop. Check extremes for integer overflow and invalid input. Diagrams explain the rule and do not claim to trace internal model activity.

Run from the repository root with Node 20+ and Python 3.

```sh
node scripts/check_site.mjs
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [the local page](http://127.0.0.1:8000/). Check phone and desktop widths, both themes, keyboard controls, example links, invalid inputs, presets, downloads, the counterexample and all chart modes. Run downloaded files against independent expected answers. Check the published page again after deployment.
