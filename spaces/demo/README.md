---
title: VectorCompiler — Native Verified CPU for LLMs
emoji: ⚡
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.20.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Compare unmodified LLMs vs. 0-token verified WebAssembly execution.
---

# VectorCompiler Interactive Demo

3-column comparison showing:
1. **Unmodified `Qwen3-14B`** (mental-math / hex hallucinations)
2. **`Qwen3-14B` + VectorCompiler** (`0` code tokens emitted, exact `<1 ms` Wasmtime result, `0.0` diff on normal chat)
3. **Live WebAssembly Inspector** (exact verified bytes, `wasmtime --invoke run` command, SHA-256, and Z3 proof receipt)
