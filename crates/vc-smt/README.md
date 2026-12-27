# vc-smt

Compares validated Program IR modules and checks scalar safety contracts. It lowers the supported IR subset to SMT-LIB2 and invokes Z3 or Bitwuzla as subprocesses. The concrete evaluator also supports deterministic differential probes and IR traces.

| Task | Entry point |
| --- | --- |
| Check two modules with matching signatures | [`check_equivalence` and `check_equivalence_with_host`](src/solver.rs) choose the solver, report proof evidence and confirm supported counterexamples. |
| Inspect the generated formula | [`equivalence_query_smtlib`](src/smtlib.rs) emits a query seeking a distinguishing input. |
| Check a scalar contract | [`check_safety_contract`](src/contracts.rs) handles functional equivalence and supported range or algebraic properties. |
| Evaluate or trace a candidate | [`eval.rs`](src/eval.rs) owns the concrete evaluators and `CompiledI32Ir::eval_trace`. |

Check `EquivReport::formal_equivalence()` and the decision method. A sampled match leaves formal equivalence undecided. A concrete mismatch can refute equivalence without SMT. Host assumptions are part of any proof over imports.

For floating-point changes, test signed zero and NaN payloads through both return values and memory. Some arithmetic queries model multiple possible NaN encodings. A satisfying assignment in that model can be spurious. Require a concrete witness before claiming a mismatch in those cases.

Run `cargo test --locked -p vc-smt` with Z3 on `PATH`. Start with the [crate tests](src/lib.rs), [Wasmtime differential tests](tests/differential_proptest.rs) or [arena contract tests](tests/arena_safety.rs).
