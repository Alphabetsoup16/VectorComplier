# vc-refine

Owns candidate generation, repair and optimization over Program IR. Search can start from manifest-style I/O cases (`Spec` and `SpecCase`) or typed cases. Optimizers take an existing module and produce a candidate for verification.

| Task | Entry point |
| --- | --- |
| Change integer search or its baseline | [`ProgramRefiner`](src/refiner.rs) and [`RandomIrRefiner`](src/random.rs) |
| Change typed synthesis and repair | [`synthesize_typed_bottom_up`](src/typed_enum.rs) and [typed repair](src/typed_repair.rs) |
| Change rewrite rules or whole-module optimization | [`canonicalize_module`](src/egraph.rs), [`superoptimize_module`](src/souper.rs), [peephole rules](src/peephole.rs) and [constant optimization](src/const_opt.rs) |

Use `manifold synth` and `manifold superopt` for the user-facing workflows. I/O cases guide search and give sampled evidence. Use the [formal checker](../vc-smt/README.md) for equivalence to a reference across the supported domain.

Run `cargo test --locked -p vc-refine` with Z3 on `PATH`. Start with [search on the add fixture](tests/refine_add_fixture.rs), [rewrite properties](tests/egraph_soundness_proptest.rs) or the [Wasm corpus](tests/wasm_corpus_superopt.rs).
