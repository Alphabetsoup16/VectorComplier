---
title: VectorCompiler — Execution examples
emoji: ⚡
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.20.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Inspect four prepared Wasm programs and replay them locally
---

# VectorCompiler execution examples

Pick a calculation, download its WebAssembly module and run it locally with [Wasmtime](https://wasmtime.dev/). The fifth example illustrates a chat request that skips computation.

For example, a fee of 35 basis points on 250,000 is 875. Try changing the amount to see the cap take effect.

```sh
wasmtime --invoke run kernel.wasm 250000 35 1000
wasmtime --invoke run kernel.wasm 500000 35 1000
```

The fee module returns 875 and 1000 respectively. The examples use signed 32-bit integers and illustrate specific inputs. They are unsuitable for real financial transactions.

The page displays prepared answers and example Rust. It performs no inference, execution, benchmarking or formal verification. A SHA-256 digest identifies a file. It does not establish program correctness.

[Project and evaluation results](https://github.com/Alphabetsoup16/VectorComplier) · [Model files](https://huggingface.co/swolf616/vectorcompiler) · [Benchmark](https://huggingface.co/datasets/swolf616/executable-bench-296)
