# Apple Silicon MLX Training & Latent Program Search

VectorCompiler uses **Apple Silicon MLX** (`mlx/`) for dataset generation, joint VAE + `SpecEncoder` training, and Cross-Entropy Method (CEM) search in $z \in \mathbb{R}^{256}$, exporting plain `.safetensors` weights with zero ONNX dependencies.

---

## Why MLX + `.safetensors` (and Not ONNX)

- **Unified Memory:** MLX runs batched Transformer inference on the Apple GPU (`Device(gpu, 0)`) while `vectorc serve-oracle` compiles and executes Wasm on CPU in parallel without graph-export or opset friction.
- **Zero-FFI Deployment:** MLX saves raw `F32` tensors and string `__metadata__` via `mx.save_safetensors`. Rust (`vc-bridge`) loads that exact file with zero C++ runtimes.
- **Token-Level Masking:** Autoregressive decoding applies `StackMaskState` directly to logits at every step—impossible to express cleanly in static single-shot JSON byte exports.

---

## 1. Semantically Deduplicated Dataset (`mlx/gen_dataset.py`)

`mlx/gen_dataset.py` enumerates canonical benchmarks, systematic depth-1/2 expressions, `select` templates, and short stack-masked rollouts across `num_params ∈ {0, 1, 2}`, evaluates every candidate through `vectorc serve-oracle` on 16 fixed probe inputs, and deduplicates by `(num_params, tuple(outputs))` keeping the shortest program per behavior:

- **60,553** unique syntactic candidates evaluated in **11.86s** via `serve-oracle`
- **12,732** semantically distinct behavioral programs (`train: 10,851`, `val: 642`, `test: 1,239`)

```bash
cargo build --release -p vc-cli --locked
mlx/.venv/bin/python mlx/gen_dataset.py
```

---

## 2. Joint VAE + `SpecEncoder` Training (`mlx/model.py`, `mlx/train_mlx.py`)

Training solely `SpecEncoder → z → Decoder` on 1-to-16 I/O pairs risks collapsing `z`-space. Instead, `train_mlx.py` optimizes a **three-term joint objective**:

1. **Program Autoencoder (VAE-style):** `IREncoder(tokens) → z_prog`, inject Gaussian noise ($\sigma = 0.10$), reconstruct `tokens` via `LatentProgramTransformer` ($\mathcal{L}_{\text{AE}}$). This ensures neighborhoods around latent points smoothly decode into valid programs.
2. **Spec-to-Program Alignment:** `SpecEncoder` embeds $K \in [1, 16]$ `(args, expect_i32)` pairs (41 sign-log, linear, low-bit, and relational features per pair) via DeepSets mean+max pooling → $z_{\text{spec}}$, trained with $\|z_{\text{spec}} - \text{sg}(z_{\text{prog}})\|_2^2$.
3. **End-to-End Spec Decoding:** `LatentProgramTransformer(z_spec + 0.04 ε)` cross-entropy loss ($\mathcal{L}_{\text{spec}}$).

```bash
mlx/.venv/bin/python mlx/train_mlx.py --epochs 90 --batch-size 128
```

This produces:
- [`models/decoder_v1.safetensors`](../models/decoder_v1.safetensors) (~2.2 MiB, checked in)
- [`models/spec_encoder_v1.safetensors`](../models/spec_encoder_v1.safetensors) (~1.6 MiB, checked in)

### `.safetensors` Contract (`latent_program_transformer_v1`)

Required `__metadata__` keys validated at load time by `vc-bridge`:
`arch="latent_program_transformer_v1"`, `z_dim="256"`, `vocab_size="31"`, `max_seq_len="16"`, `d_model="128"`, `n_heads="4"`, `n_layers="4"`, `d_ff="256"`, `max_params="4"`.

---

## 3. CEM Latent Program Search (`mlx/latent_search.py`)

Given an I/O spec `cases` at inference time:

1. Compute initial latent mean $\mu_0 = \text{SpecEncoder}(\text{cases}) \in \mathbb{R}^{256}$, $\sigma_0 = 0.85$.
2. Sample $N = 96$ latent vectors $z_i \sim \mathcal{N}(\mu_t, \sigma_t^2)$, decode all 96 in one batched MLX GPU pass under `StackMaskState`, and evaluate unique candidate programs in one `serve-oracle` batch.
3. Rank by `(execute_rate, -mean_log1p_error)`, keep top `elite_k = 12`, update $(\mu, \sigma)$, and stop immediately when `execute_rate == 1.0`.

---

## 4. Verifying MLX ↔ Rust Parity (`mlx/eval_mlx.py`)

`eval_mlx.py` decodes every fixture under `benchmarks/fixtures/z_*.json` in both MLX and `vectorc decode-z --decoder safetensors` and asserts **100% exact token-by-token parity**, then benchmarks VectorBench v1 and 150 held-out unseen test functions:

```bash
mlx/.venv/bin/python mlx/eval_mlx.py
```
