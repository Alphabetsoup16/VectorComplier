# Versioned JSON schemas

Use these schemas for persisted formats and checked-in fixtures. Program IR also requires the [Rust validator](../crates/vc-ir/README.md), which checks stack types, control flow and other semantic constraints.

| Format | Schema and owner |
| --- | --- |
| Program IR | [v2 schema](program_ir_v2.schema.json), [legacy v1 schema](program_ir_v1.schema.json) and [IR guide](../docs/PROGRAM_IR.md) |
| I/O cases | [Benchmark spec](bench_spec_v1.schema.json) and [fixture manifests](../benchmarks/manifests/) |
| Datasets and training | [Dataset manifest](dataset_manifest_v1.schema.json), [manifest index](training_manifest_index_v1.schema.json), [training shard](training_shard_v1.schema.json) and [training row](training_row_v1.schema.json) |
| Artifact evidence | [Receipt schema](receipt_v1.schema.json) and [receipt implementation](../crates/vc-verify/src/receipt.rs) |
| Model packaging | [Executable head schema](executable_head_spec_v1.schema.json) and [head format](../docs/EXECUTABLE_HEAD_SPEC.md) |

Run `bash scripts/validate-schemas.sh` with `jq` and `check-jsonschema` on `PATH`. See the [actual validation set](../scripts/validate-schemas.sh) and [sample artifacts](../benchmarks/examples/). Update the matching producer, consumer and fixture when changing a schema.
