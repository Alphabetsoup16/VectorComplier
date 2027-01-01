# Maintaining the public demo

The README gives the short explanation. [GitHub Pages](https://alphabetsoup16.github.io/VectorComplier/) showcases two consolidated interactive demos alongside their exact Python equivalents:

1. **4-stage stateful Telemetry & SLA pipeline (`#pipeline`):** Chains four real `ArenaMicroIRSpec` WebAssembly modules (`validate` `Result<i32, i32>` -> `baseline_drift` multi-input `(a, b, s0)` `list<i32>` -> `sort_spikes` mutable scratch `buf` insertion sort `list<i32>` -> `sla_summary` `record<4xi32>`, `1,387 bytes` total, `0` host imports) with live `0xA5` canary guard-band checks (`320/320` on extended 5-band Stages 2 and 3, `192/192` on legacy 3-band Stages 1 and 4), side-by-side Python code, WebCrypto SHA-256 verification, and an interactive 1-bit tamper test on Stage 3.
2. **Live invoice rule compiler (`#demo`) & boundary verifier (`#verify`):** Rebuilds both Wasm and Python from a fixed English rule and demonstrates a `>` vs `>=` boundary counterexample.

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

Open [the local page](http://127.0.0.1:8000/) and test phone/desktop widths, dark/light themes, keyboard controls, all 3 pipeline tabs, scenario presets, the 1-bit tamper toggle, invoice edits, boundary counterexample, and benchmark chart modes.
