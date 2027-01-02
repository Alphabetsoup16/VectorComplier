# Maintaining the public demo

[Pages](https://alphabetsoup16.github.io/VectorComplier/) and the README follow one program from an English request to a concert profit calculator. The seat map and controls are written by hand. The browser runs the recorded Wasm and never calls a model. Keep one example and one comparison. Old section links redirect to the current example, explanation or evidence.

## Recording

`recordings.js` holds the exact request, model revisions, instruction sequence, module bytes and hash. The first request produced the selected program. A single example says nothing about general accuracy.

- Load the pinned 4-bit Qwen3-4B backbone and head with `AutoExecutableModel.from_pretrained("exec-4b", backend="mlx", require_neural_head=True)`. Pass the prompt, `input=[80,25,1500]` and empty cases to `vectorcompiler.exec4b._execute`. The provided signature is three i32 inputs and one i32 result. Keep the returned IR and digest. Do the independent checks below before publishing.
- In a separate greedy run with the same backbone and upper tail, use the prefix `# Python\n# <prompt>\ndef run(x, y, z):\n    return`. Keep the first line of the completion and its token IDs, excluding the stub and newlines. The displayed instruction names summarize the IR.
- Do not compare the two recording times. The build-and-test chart comes from the separate [paired evaluation](../benchmarks/results/m3_sealed_and_paired_qwen3_4b_results.json). Keep the task count, assumptions, success counts and link visible.

## Checks

Run `./scripts/dev.py check --site` for the digest, all ticket counts against Python, signed boundaries, links and benchmark data. With vectorc, manifold and Z3 installed, also run `node scripts/check_site.mjs --proof`. This recompiles the instructions byte for byte and proves equivalence to x × y + (0 − z) under 32-bit wraparound. The proof covers arithmetic. It does not establish the intended formula, compiler correctness or equivalence to unbounded Python integers outside the example range.

Test narrow and wide layouts, keyboard operation, dark mode, and all presets. Confirm 59, 60 and 61 tickets yield −$25, $0 and $25. Verify the downloaded module stays identical when the input changes. Follow [DESIGN.md](DESIGN.md) for the shared artwork.
