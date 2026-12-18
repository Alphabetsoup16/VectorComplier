# Research Bibliography & Acknowledgements

VectorCompiler / Manifold uses a unified compiler vocabulary in its public CLI, MCP, and Python SDK surfaces (`Encode -> Synthesize -> Certify -> Link`). The algorithms inside those four stages draw on the following open-source projects and research papers:

| Area | Technique / System | Reference & How Manifold Uses It |
|---|---|---|
| **1. Latent Program Synthesis** | **LEAPS** (*Latent Execution Assisted Program Synthesis*) | Smooth behaviorally structured continuous program spaces ($z \in \mathbb{R}^{256}$) combined with Cross-Entropy Method (`CEM`) search. |
| **1. Constrained Decoding** | **Stack-State Automata** (`StackMaskState`, `TypedStackMaskState`) | Single-pass finite-horizon stack/type/control-frame reachability masks guaranteeing `100.0%` valid WebAssembly syntax and typing by construction. |
| **2. Encoder-Decoder Conditioning** | **CAFT** (*Cross-Attention Prefix Tuning* / Multi-Part Prompt Conditioning) | Per-example / per-clause KV prefix conditioning (`parts ∈ ℝ^{K×256}`) paired with a global latent `z ∈ ℝ^256`. |
| **2. Multi-Hypothesis Sampling** | **Weight-Space Sampling** (*WSS*, `arXiv:2612.27227`) | RMS-scaled LayerNorm weight perturbations (`wss_scale`) for diverse deterministic multi-candidate decoding without temperature noise. |
| **2. Guided Tree Search** | **Rerooting Levin Tree Search** (*√LTS*, `arXiv:2612.27053`) | Learned context-aware rerooter (`models/root_lts_rerooter_v1.json`) guiding finite-horizon search trees (`root_lts_budget`). |
| **2. Direct Latent Jumps** | **INTACT** (*Iterative Predictive Latent Jumps*, `arXiv:2607.26056`) | One-step predictive residual jump model (`models/intact_jump_v1.safetensors`) predicting the correction from a failing candidate's behavior toward the target latent (`intact_jump`). |
| **2. Symbolic Enumeration & Repair** | **OE-BU**, **STUN**, & **SMT Constant Fitting** | Budgeted MDL Observational-Equivalence Bottom-Up enumeration (`vc-refine::typed_enum`), bitmask-unified conditional synthesis, Z3/LM arbitrary-constant fitting (`const_opt`), and smooth 1-edit/2-edit repair (`typed_repair`). |
| **3. Prompt & Residual Bridges** | **REMORY** (`arXiv:2610.11287`) & **Code2Skill** (`arXiv:2609.05571`) | I/O-conditioned byte cross-attention + outlier/collision pruning in `nl_latent_bridge_v1`, and frozen/co-trained LLM residual-stream projections (`qwen4_latent_adapter_v1`, `latent_resampler_v1`, `latent_feedback_proj_v1`). |
| **3. Training & RL** | **STaR / ReST-EM / GRPO / RECAP** | Balanced SFT with I/O subset dropout followed by KL-regularized Wasmtime/Z3-verified self-improvement and replay mixing (`mlx/train_typed_v2.py`). |
| **4. Superoptimization & Verification** | **`egg` E-Graphs**, **Z3**, **Bitwuzla**, **Nanolize** (`arXiv:2612.10354`), & **Freehand/TokenEconomizer** | Equality-saturation rewriting (`vc-refine`), `QF_BV`/`QF_UFBV`/`QF_FPBV`/`QF_ABV` equivalence & counterexample-guided synthesis (`vc-smt`), 16-probe behavioral + fuel firewall (`verify_probes`), wall-clock metering (`budget_ms`), and `DSSEv1` Ed25519 receipts (`vc-verify`). |
| **5. Latent Dynamic Linking** | **LILO / Stitch** & **ExeDec** | Subroutine library extraction (`vc-link::mine`), semantic + behavioral $\mathbb{R}^{256}$ retrieval across `.wasm`/`.wit`/`std.*`, and verified multi-stage DAG composition. |
