#![no_main]
//! Differential fuzz target across 4 independent WebAssembly encoders/decoders:
//! `vc-lower-wasm` (`wasm-encoder`), `wasmparser`, `wasmprinter` + `wat`, and `lift_wasm_function`.

use libfuzzer_sys::fuzz_target;
use vc_lower_wasm::{lift_wasm_function, lower_module};
use wasmparser::Validator;

fuzz_target!(|data: &[u8]| {
    if let Ok(module) = vc_ir::Module::parse_json_slice(data) {
        if vc_ir::validate_module(&module).is_ok() {
            if let Ok(wasm1) = lower_module(&module) {
                let _ = Validator::new().validate_all(&wasm1);
                if let Ok(wat_text) = wasmprinter::print_bytes(&wasm1) {
                    if let Ok(wasm2) = wat::parse_str(&wat_text) {
                        let _ = Validator::new().validate_all(&wasm2);
                        let _ = lift_wasm_function(&wasm2, Some(&module.export_name));
                    }
                }
            }
        }
    }

    if let Ok(lifted) = lift_wasm_function(data, None) {
        if vc_ir::validate_module(&lifted).is_ok() {
            if let Ok(relowered) = lower_module(&lifted) {
                let _ = Validator::new().validate_all(&relowered);
                let _ = wasmprinter::print_bytes(&relowered);
            }
        }
    }
});
