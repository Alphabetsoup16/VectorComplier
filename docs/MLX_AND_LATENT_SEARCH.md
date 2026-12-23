# Inference and benchmark evaluation

VectorCompiler reads model activations and decodes a program. The compiler checks the program before execution. A valid program can still compute the wrong answer, so evaluation compares its outputs with expected results.

## Export the public benchmark

From the repository root, run the following command with Python 3.10 or newer. The exporter uses only the standard library and the checked-in suites.

```bash
python3 mlx/export_eval_bundle.py --out /tmp/vectorcompiler-eval-296.json
```

The exporter checks task counts and rejects tasks without test cases. A successful export prepares the evaluation inputs. It produces no model score.

| Suite | Tasks | What it exercises |
| --- | ---: | --- |
| [PromptLatentBench](../benchmarks/prompt_latent_bench_v1/suite.json) | 40 | Zero-shot requests |
| [Order sensitivity](../mlx/benchmark_prompts.py) | 20 | Changes in operand order |
| [Slices](../benchmarks/slice_bench_v1/suite.json) | 16 | Memory access |
| [Composition](../benchmarks/compositional_bench_v1/suite.json) | 20 | Helper calls and imports |
| [AlgoBench](../benchmarks/algo_bench_v1/suite.json) | 160 | Algorithms, including 23 longer reference programs |
| [External transfer](../benchmarks/external_transfer_v1/suite.json) | 40 | Transfer beyond the original task set |

These tasks are public. For a new generalization claim, use an independent evaluation and disclose prior exposure to the tasks.

## Run a released model

Start with the [SDK guide](../sdk/python/README.md) for model selection and the [local runtime guide](LOCAL_LLM_RUNTIME.md) for setup. Match the backbone, vocabulary version and layer split to the checkpoint. The [head specification](EXECUTABLE_HEAD_SPEC.md) describes the artifact contract.

- On Apple Silicon, the [Qwen extractor](../mlx/qwen_extractor.py) reads hidden states. The [native MLX head](../mlx/native_head_mlx.py) loads weights and decodes instructions. The [typed evaluator](../mlx/eval_typed_v1.py) uses [typed encoders and decoders](../mlx/typed_inference.py).
- For the PyTorch path in a source checkout, the [SDK runner](../sdk/python/vectorcompiler/neural.py) loads the [PyTorch inference module](../mlx/torch_inference.py). Install the optional PyTorch, Transformers and safetensors dependencies for this path.

## Compare results

Record the revision, model, hardware and number of candidates. Report first-try accuracy separately from search. Include compilation failures, traps and incorrect answers. For timing comparisons, use the same measurement boundary and account for failed attempts.

See the [evaluation protocol](RESEARCH_PROTOCOL.md), [published results](../benchmarks/results) and [roadmap](ROADMAP.md) for the scope and limitations of the existing evidence. The public checkout supports inference and benchmark evaluation. Recreating the released weights from scratch is outside its scope.

## Saving evaluation reports

Cloud evaluators save reports locally by default. The checkpoint source is a read setting. Supply `--hf-model-repo` for experiments that need a specific checkpoint. Some historical checkpoints are unavailable from the public model collection.

To send a report to an existing private repository, include `mlx/report_upload.py` beside the evaluator and supply `--upload-results` with both destination arguments. The confirmation, frozen pilot, trace repair and structure evaluators use `--hf-results-repo` and `--hf-results-path`. The M3 evaluators and `eval_cloud_torch.py` use `--hf-push-repo` and `--hf-push-path`. The latter targets a model repository. The others target datasets.

The uploader checks the repository ID and visibility before writing. Missing authorization, offline mode or an unverifiable destination prevents upload. Earlier commands that supplied a destination alone now save locally. The paired evaluator saves intermediate results locally and uploads only the final report.

Historical reports use `redacted-model-source` where a checkpoint's storage location was removed. This placeholder cannot be used to download weights.
