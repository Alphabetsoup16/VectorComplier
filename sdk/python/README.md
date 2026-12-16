# `vectorcompiler` Python SDK

Thin zero-dependency Python client over the `manifold` Rust MCP server and constrained logit-masking oracle:

```python
from vectorcompiler import ManifoldClient, MaskOracle, apply_mask_to_logits

with ManifoldClient() as mc:
    synth = mc.synth("1,2->3; 40,2->42", decompile="rust")
    opt = mc.optimize(synth["module"])
    proof = mc.prove_equiv(synth["module"], opt["module"])
    assert proof["equivalent"]

with MaskOracle(mode="typed_wasm", num_params=2, allow_memory=True) as oracle:
    res = oracle.query(prefix_tokens=[])
    assert res["mask"][3]  # local_get_0 allowed
```
