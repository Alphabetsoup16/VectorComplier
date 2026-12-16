#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = vc_verify::check_wasm_policy(data, vc_verify::WasmPolicy::default());
    let _ = vc_verify::check_wasm_policy(
        data,
        vc_verify::WasmPolicy {
            allow_imports: true,
            allow_memory: true,
            allow_tables: false,
        },
    );
    let _ = vc_lower_wasm::lift_wasm_function(data, None);
});
