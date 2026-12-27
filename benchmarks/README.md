# Benchmarks and fixtures

Find source programs, behavioral cases, dataset manifests and published results here. [VectorBench](../docs/VECTORBENCH.md) explains the benchmark format and historical results. The [research protocol](../docs/RESEARCH_PROTOCOL.md) covers split handling, isolation and reporting.

| Need | Path |
| --- | --- |
| Small reference programs and test cases | [`programs/`](programs/) and [`manifests/`](manifests/) |
| Suite index for the CLI | [`vectorbench_v0`](vectorbench_v0/suite.json), [`vectorbench_v1`](vectorbench_v1/suite.json) or [`vectorbench_v2`](vectorbench_v2/suite.json) |
| Fixture for a compiler, decoder or validator test | [`fixtures/`](fixtures/), [`conformance/`](conformance/) or [`dsp/`](dsp/) |
| Dataset or manifest format example | [`datasets/`](datasets/), [`examples/`](examples/) and [schemas](../schemas/README.md) |
| Published evaluation evidence and replay code | [`results/`](results/), [`research_v1/`](research_v1/) and [MLX evaluation tooling](../mlx/README.md) |

Run a checked-in case set from the repository root.

```bash
cargo run --locked -p vc-cli -- bench -m benchmarks/manifests/add.json
bash scripts/validate-schemas.sh
```

Use a synthetic fixture for a new regression and keep the assertion in the closest crate or SDK test. For dataset changes, also verify artifact digests with [the manifest checker](../scripts/verify-dataset-manifest.sh). Follow the [contribution guide](../CONTRIBUTING.md#benchmark-reports-and-examples) when publishing results.
