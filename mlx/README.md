# Model tooling

This directory contains optional model, evaluation and benchmark tooling. The packaged Python runtime and public client APIs live in the [SDK](../sdk/python/README.md).

| Task | Start here |
| --- | --- |
| Work with research-side datasets, models and checkpoints | [`vc_mlx/`](vc_mlx/) |
| Run model inference in an experiment | [`typed_inference.py`](typed_inference.py) for MLX and [`torch_inference.py`](torch_inference.py) for Torch |
| Score candidates with the compiler | [`oracle_client.py`](oracle_client.py), [`benchmark_oracle.py`](benchmark_oracle.py) and [`vectorc serve-oracle`](../crates/vc-cli/README.md) |
| Prepare or reproduce an evaluation | [`tools/`](tools/), [`export_eval_bundle.py`](export_eval_bundle.py), [public suites](../benchmarks/README.md) and the [research protocol](../docs/RESEARCH_PROTOCOL.md) |

The [MLX project](pyproject.toml) uses MLX and NumPy. For CPU-side evaluator and tooling tests, install `pytest` and the dependencies needed by the tests, then run from the repository root.

```bash
PYTHONPATH="$PWD/sdk/python:$PWD/mlx:$PWD" python -m pytest -q mlx/tests
```

For model-side execution, see the [MLX runtime guide](../docs/MLX_AND_LATENT_SEARCH.md) and [model assets](../models/README.md). Check the evaluator's `--help` for its input suite, checkpoint and output requirements.

Both M3 evaluators use [paired_metrics.py](paired_metrics.py). When staging a cloud run, keep that file beside the evaluator. Include `report_upload.py` for opt-in uploads. The metrics module uses only the Python standard library.
