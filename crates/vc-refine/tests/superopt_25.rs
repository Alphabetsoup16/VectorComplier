use serde::Deserialize;
use std::path::PathBuf;
use vc_ir::Module;
use vc_refine::{canonicalize_module, EGraphConfig};
use vc_smt::{check_equivalence_with_host, SolverBackend};
use vc_verify::{CompileLimits, CompiledModule, HostRegistry, Limits, WasmPolicy};

#[derive(Debug, Deserialize)]
struct SuperoptSuite {
    problems: Vec<SuperoptProblem>,
}

#[derive(Debug, Deserialize)]
struct SuperoptProblem {
    id: String,
    module: Module,
}

#[test]
fn superopt_25_benchmark_shrinks_all_and_proves_z3_equivalence() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suite_path = manifest_dir.join("../../benchmarks/superopt_25.json");
    let raw = std::fs::read_to_string(&suite_path).expect("read superopt_25.json");
    let suite: SuperoptSuite = serde_json::from_str(&raw).expect("parse superopt_25.json");
    assert_eq!(suite.problems.len(), 25);

    let reg = HostRegistry::builtin_std();
    let host_eval = |m: &str, n: &str, args: &[i32]| reg.invoke_i32(m, n, args);
    let lim = Limits {
        fuel: 50_000,
        max_wall_ms: None,
    };

    for prob in &suite.problems {
        vc_ir::validate_module(&prob.module).unwrap_or_else(|e| panic!("{}: {e}", prob.id));
        let rep = canonicalize_module(&prob.module, EGraphConfig::default())
            .unwrap_or_else(|e| panic!("{}: canonicalize failed: {e}", prob.id));
        assert!(
            rep.opt_instrs < rep.orig_instrs,
            "{}: expected shrink, orig={} opt={}",
            prob.id,
            rep.orig_instrs,
            rep.opt_instrs
        );
        let orig_wasm = vc_lower_wasm::lower_module(&prob.module).expect("lower orig");
        let opt_wasm = vc_lower_wasm::lower_module(&rep.module).expect("lower opt");
        let policy = WasmPolicy {
            allow_imports: !prob.module.imports.is_empty(),
            allow_memory: prob.module.memory_pages.is_some(),
            allow_tables: false,
        };
        let orig_comp = if policy.allow_imports {
            CompiledModule::new_with_host(&orig_wasm, policy, CompileLimits::default(), &reg)
                .expect("compile orig with host")
        } else {
            CompiledModule::new_with_policy(&orig_wasm, policy, CompileLimits::default())
                .expect("compile orig")
        };
        let opt_comp = if policy.allow_imports {
            CompiledModule::new_with_host(&opt_wasm, policy, CompileLimits::default(), &reg)
                .expect("compile opt with host")
        } else {
            CompiledModule::new_with_policy(&opt_wasm, policy, CompileLimits::default())
                .expect("compile opt")
        };
        let host_opt = if policy.allow_imports {
            Some(&reg)
        } else {
            None
        };
        let args = vec![7; prob.module.func.sig.params.len()];
        let orig_res = orig_comp
            .invoke_i32_return_with_fuel_used(&prob.module.export_name, &args, lim, host_opt)
            .expect("run orig");
        let opt_res = opt_comp
            .invoke_i32_return_with_fuel_used(&rep.module.export_name, &args, lim, host_opt)
            .expect("run opt");
        assert_eq!(orig_res.0, opt_res.0, "{}: runtime value mismatch", prob.id);
        assert!(
            opt_res.1 <= orig_res.1,
            "{}: expected fuel_used <= orig ({} > {})",
            prob.id,
            opt_res.1,
            orig_res.1
        );

        let equiv = check_equivalence_with_host(
            &prob.module,
            &rep.module,
            SolverBackend::Auto,
            Some(&host_eval),
        )
        .unwrap_or_else(|e| panic!("{}: smt check failed: {e}", prob.id));
        assert!(
            equiv.equivalent,
            "{}: counterexample {:?}",
            prob.id, equiv.counterexample
        );
    }
}
