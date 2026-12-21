# VectorCompiler Universal Executable Head Specification (`v1`)

A standardized, lightweight (**`0.30%–0.55%`** of backbone parameters: `30.7 MB` on `Qwen3-4B`, `50.05 MB` core on `Llama-3.1-8B`, `85.90 MiB` core on `Qwen3-8B` 50%-depth, `125.81 MiB` core / `140.91 MB` full bundle on `Qwen3-14B` 50%-depth) executable modality that any inference engine or frontier lab can attach alongside vision and audio heads to turn exact computation, data transformation, formal verification, and GPU/SIMD kernels into a low-latency neural reflex — emitting **`0` source-code tokens**.

Schema: [`schemas/executable_head_spec_v1.schema.json`](../schemas/executable_head_spec_v1.schema.json)
Reference manifests & checkpoints:
- `Qwen/Qwen3-4B` (`layer_split=28/36`, `d=2560`, `15.34M` params / `30.7 MB` head, `5.28 MB` `v37` gate, `2.52 MiB` full-vocab projector)
- `Qwen/Qwen3-8B` (`layer_split=18/36`, `50%` depth, `d=4096`, `45.02M` params / `85.90 MiB` `160`-tok head `qwen3_8b_exec_ir160.safetensors`)
- `google/gemma-4-12B-it` *(experimental)* (`layer_split=40/48`, `d=3840`, `22.86M` params / `45.7 MB` head — bit-exact `gemma4_unified` forward support verified; deeper adapter research ongoing for global `k_eq_v` MQA-1 layers)
- [`models/executable_head_llama31_8b_v30.json`](../models/executable_head_llama31_8b_v30.json) (`NousResearch/Meta-Llama-3.1-8B-Instruct`, `layer_split=24/32`, `d=4096`)
- [`models/executable_head_qwen3_14b_v30.json`](../models/executable_head_qwen3_14b_v30.json) (`Qwen/Qwen3-14B`, `layer_split=20/40`, `50%` depth, `d=5120`, `140.91 MB` total bundle)

---

## 1. Four-Component Drop-In Architecture

```mermaid
flowchart LR
  P["Prompt Tokens"] --> L["Frozen Backbone Layers 0..S-1"]
  L -->|"H_S [T, d_model] (latent_bin_v1)"| G["1. SinglePassLatentGate<br/>vc_single_pass_gate_v1 (~0.09 ms)"]
  G -->|"chat / tool_or_repo (0.0 logit diff)"| U["Frozen Upper Layers S..N-1 -> lm_head"]
  G -->|"latent_compute"| W["2. Native Wasm Head<br/>160-tok Macro-IR v4 Stack Mask (0 code tok)"]
  W -->|"Verified .wasm / .component.wasm / v128 / Metal"| R["Wasmtime Sandbox (<1 ms) + Z3/DSSEv1"]
  R -->|"ExecutionResultSpec (no text roundtrip)"| PR["4. AlignedResultProjector<br/>vc_aligned_result_projector_v2"]
  PR -->|"Soft Result Tokens [2+M, d_model]"| U
```

| Component | Arch ID | Required | Role | `Qwen3-14B` Size |
|---|---|---|---|---:|
| **1. Decision Gate** | `vc_single_pass_gate_v1` | Yes | Attention-pool + MLP binary (`noul`) execute gate + 3-class mode classifier (`chat_prose`, `tool_or_repo`, `latent_compute`) on `H_split` | `2.64M` params (`10.06 MB` F32) |
| **2. Native Wasm Head** | `qwen25_native_wasm_head_v1` | Yes | Upper-layer rank-32 all-7-proj LoRA + `wasm_emb` / `sig_emb` / `think_emb` / `wasm_head` over canonical `160`-tok `Macro-IR v4` WebAssembly MVP (`qwen3_14b_exec_ir160.safetensors`, `layer_split=20/40`; backward-compatible with `120`/`127`-tok) | `65.95M` params (`125.81 MiB` F16/F32) |
| **3. Speculative Drafter** | `direct_latent_decoder_v1` | Optional *(legacy `120`-tok)* | Cross-attention Rust drafter (`8L, d=384`) for legacy `120`-tok `split=32` checkpoints only (`40/40` parity, `56.6%` accept, `50.5 ms` PLB; retired from active public bundle) | `19.52M` params (`39.3 MB` F16/F32) |
| **4. Result Projector** | `vc_vocab_result_projector_v1` / `vc_aligned_result_projector_v2` | Optional | **Full-vocab prototype adapter (`2.52 MiB` on `Qwen3-4B` / `5.04 MB` on `Qwen3-14B` F32)** — `20/20` multi-type (`int`/`bool`/`hex`/`array`/`JSON`), `4/4` prose, `4/4` dual-step, `9–10/10` counterfactual, `6/6` `0.0`-diff bypass — or factored `16`-symbol scalar projector (`15.42 MB` F32) | `2.52–5.04 MB` (vocab) / `15.42 MB` (scalar) |

---

## 2. Attachment Contract Across Serving Engines

All engines connect over the same length-prefixed binary wire protocol **`latent_bin_v1`** (`f16`/`bf16`/`f32`, `T <= 256`, `0.76–1.08 ms` local transport at `[96, 5120]`):

- **Apple Silicon MLX (`MlxPrefillTap` / `MlxQwenResidualBackend`):** Pass `load_upper_tail=True` for interleaved `layers 0..S-1 -> gate -> Wasmtime -> AlignedResultProjector -> stream_interleaved_readout(...)` with dual KV caches.
- **vLLM (`VllmHiddenStateTap`):** Attach a read-only forward hook at `layer_split` skipping 1-token decode steps (prefill-only tap).
- **SGLang (`SglangHiddenStateTap`):** Filter strictly on `forward_batch.forward_mode.is_extend()` to capture prefill hidden states once per request.
- **Python SDK (`attach_executable_head`):**
  ```python
  from vectorcompiler import attach_executable_head

  bundle = attach_executable_head(
      "models/executable_head_qwen3_14b_v30.json",
      gate_weights="/path/to/qwen3_14b_v37_single_pass_gate.safetensors",
      projector_weights="/path/to/qwen3_14b_v33_vocab_result_projector.safetensors",
  )
  print(bundle.readiness_report())
  ```
- **CLI Inspection:**
  ```bash
  vectorcompiler inspect-head models/executable_head_qwen3_14b_v30.json
  vectorcompiler inspect-head /path/to/qwen3_14b_v37_single_pass_gate.safetensors --json
  vectorcompiler benchmark-card
  ```

---

## 3. Formal Safety, Verification & Zero-Degradation Guarantees

1. **Grammar-Guaranteed Validity:** Rust `TypedStackMaskState` masks invalid stack, type, control-frame, memory, and helper transitions to `-inf` (`100.0%` valid WebAssembly across all `v12–v26` evaluations).
2. **Fail-Closed Sandboxing & Certificates:** All emitted `.wasm` / `.component.wasm` execute in fuel- and memory-bounded Wasmtime (`#![forbid(unsafe_code)]` Rust), optionally certified via full-domain **Z3 SMT** (`SafetyContractSpec`) and signed **DSSEv1 Ed25519** receipts (`vc-verify`).
3. **Zero-Degradation Bypass:** When `SinglePassLatentGate` classifies a request as `chat_prose` or `tool_or_repo`, `0` tokens are injected and Wasmtime is skipped (`max_logit_diff == 0.0` vs unmodified backbone).
4. **Hardware-Native Targets:** Beyond scalar Wasm, the exact same IR lowers to aliasing-guarded **Wasm SIMD `v128`** (`4.01x` mean fuel speedup), **Apple Metal** (`0.149–0.407 ms` at `64K`), and **WebGPU `WGSL`**.
5. **Continuous Off-Policy Hardening (`REINFORCE-K`):** Production 4-bit serving rollouts feed back into `bf16` cloud policy learners via `AsyncReplayBuffer` + unbiased `RLOO` + asymmetric Dual-Clip + `TIS` without training-inference collapse.
