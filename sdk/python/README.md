# `vectorcompiler` Python SDK

Thin zero-dependency Python client over the `manifold` Rust MCP server and constrained logit-masking oracle:

```python
from vectorcompiler import ManifoldClient, MaskOracle, apply_mask_to_logits

with ManifoldClient() as mc:
    synth = mc.synth("1,2->3; 40,2->42", decompile="rust", effort="balanced", budget_ms=5000)
    opt = mc.superopt(ir=synth["module"], verify_probes=True)
    assert opt["firewall"]["passed"]
    proof = mc.verify(synth["module"], opt["module"])
    assert proof["equivalent"]

    # Hybrid natural-language + I/O disambiguation
    hyb = mc.synth(prompt="Compute x + x for 32-bit integer x.", io="0->0; 2->4")
    assert hyb["ok"]

with MaskOracle(mode="typed_wasm", num_params=2, allow_memory=True) as oracle:
    res = oracle.query(prefix_tokens=[])
    assert res["mask"][3]  # local_get_0 allowed
```
