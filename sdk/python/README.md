# `vectorcompiler` Python SDK

Thin zero-dependency Python client over the `manifold` Rust MCP server, binary tensor channel (`manifold latent-server`), and constrained logit-masking oracle:

```python
from vectorcompiler import (
    LatentSession,
    ManifoldClient,
    MaskOracle,
    apply_mask_to_logits,
    encode_f16_b64,
)

with ManifoldClient() as mc:
    synth = mc.synth("1,2->3; 40,2->42", decompile="rust", effort="balanced", budget_ms=5000)
    opt = mc.superopt(ir=synth["module"], verify_probes=True)
    assert opt["firewall"]["passed"]
    proof = mc.verify(synth["module"], opt["module"])
    assert proof["equivalent"]

    # Hybrid natural-language + I/O disambiguation
    hyb = mc.synth(prompt="Compute x + x for 32-bit integer x.", io="0->0; 2->4")
    assert hyb["ok"]

# Zero-JSON binary tensor session returning `z_prior` / `z_spec` / `z_obs` feedback tensors
with LatentSession() as ls:
    out = ls.synth(
        hidden_states, dtype="f16", param_types=["i32"], result_type="i32", effort="fast"
    )
    assert out["ok"] and len(out["z_prior"]) == 256

with MaskOracle(mode="typed_wasm", num_params=2, allow_memory=True) as oracle:
    res = oracle.query(prefix_tokens=[])
    assert res["mask"][3]  # local_get_0 allowed
```
