//! Opt-in standalone PyO3 `abi3-py310` bindings for VectorCompiler hot paths.
//!
//! Exposes direct in-process access to:
//! - `mask_step`: typed Wasm stack-automaton step & valid-token mask (`vc-ir`)
//! - `compile_wasm`: IR JSON validation + Wasm lowering (`vc-ir`, `vc-lower-wasm`)
//! - `execute_wasm`: sandboxed Wasmtime execution with fuel & wall-clock limits (`vc-verify`)
//! - `supported_protocols`: MCP protocol versions exported by `vc-manifold`

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use vc_ir::{validate_module, Module, TypedStackMaskState, TypedValConfig, ValType};
use vc_lower_wasm::lower_module;
use vc_manifold::SUPPORTED_PROTOCOLS;
use vc_verify::{CompiledModule, Limits};

fn parse_val_type(raw: &str) -> PyResult<ValType> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "i32" => Ok(ValType::I32),
        "i64" => Ok(ValType::I64),
        "f32" => Ok(ValType::F32),
        "f64" => Ok(ValType::F64),
        other => Err(PyValueError::new_err(format!(
            "unsupported Wasm value type `{other}`; expected i32, i64, f32, or f64"
        ))),
    }
}

/// Replay `token_ids` through `vc_ir::TypedStackMaskState` and return the next valid mask & state.
#[pyfunction]
#[pyo3(signature = (
    param_types,
    result_type,
    token_ids,
    locals = None,
    memory_pages = None,
    max_tokens = 48,
    max_control_depth = 3,
    allow_arena = false
))]
fn mask_step<'py>(
    py: Python<'py>,
    param_types: Vec<String>,
    result_type: String,
    token_ids: Vec<usize>,
    locals: Option<Vec<String>>,
    memory_pages: Option<u32>,
    max_tokens: usize,
    max_control_depth: usize,
    allow_arena: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let params = param_types
        .iter()
        .map(|s| parse_val_type(s))
        .collect::<PyResult<Vec<_>>>()?;
    let result = parse_val_type(&result_type)?;
    let parsed_locals = locals
        .unwrap_or_default()
        .iter()
        .map(|s| parse_val_type(s))
        .collect::<PyResult<Vec<_>>>()?;

    let cfg = TypedValConfig {
        params,
        result,
        locals: parsed_locals,
        memory_pages,
        imports: Vec::new(),
        helpers: Vec::new(),
        max_tokens,
        max_control_depth,
        allow_arena,
    };

    let mut state = TypedStackMaskState::new(cfg)
        .map_err(|err| PyValueError::new_err(format!("failed to initialize mask state: {err}")))?;

    for (idx, tok_id) in token_ids.into_iter().enumerate() {
        state.step(tok_id).map_err(|err| {
            PyValueError::new_err(format!(
                "invalid token id {tok_id} at step {idx}: {err}"
            ))
        })?;
    }

    let out = PyDict::new(py);
    out.set_item("valid_mask", state.valid_mask())?;
    out.set_item("vocab_size", state.vocab_size())?;
    out.set_item("is_finished", state.is_finished())?;
    out.set_item("steps_taken", state.steps_taken())?;
    out.set_item("control_depth", state.control_depth())?;
    Ok(out)
}

/// Validate a Program IR v2 JSON string and lower it into core WebAssembly bytes.
#[pyfunction]
fn compile_wasm<'py>(py: Python<'py>, ir_json: &str) -> PyResult<Bound<'py, PyBytes>> {
    let module: Module = serde_json::from_str(ir_json)
        .map_err(|err| PyValueError::new_err(format!("invalid Program IR JSON: {err}")))?;
    validate_module(&module)
        .map_err(|err| PyValueError::new_err(format!("IR validation failed: {err}")))?;
    let wasm_bytes = lower_module(&module)
        .map_err(|err| PyRuntimeError::new_err(format!("Wasm lowering failed: {err}")))?;
    Ok(PyBytes::new(py, &wasm_bytes))
}

/// Compile and execute a core Wasm module in Wasmtime with deterministic fuel & wall limits.
#[pyfunction]
#[pyo3(signature = (wasm_bytes, args, export = "run", fuel = 50_000, max_wall_ms = Some(5_000)))]
fn execute_wasm(
    py: Python<'_>,
    wasm_bytes: &[u8],
    args: Vec<i32>,
    export: &str,
    fuel: u64,
    max_wall_ms: Option<u64>,
) -> PyResult<i32> {
    let wasm_owned = wasm_bytes.to_vec();
    let export_owned = export.to_string();
    let limits = Limits { fuel, max_wall_ms };

    py.allow_threads(move || {
        let compiled = CompiledModule::new(&wasm_owned)?;
        compiled.invoke_i32_return(&export_owned, &args, limits)
    })
    .map_err(|err| PyRuntimeError::new_err(format!("Wasmtime execution failed: {err}")))
}

/// Return MCP protocol versions supported by the linked `vc-manifold` crate.
#[pyfunction]
fn supported_protocols() -> Vec<String> {
    SUPPORTED_PROTOCOLS.iter().map(|s| (*s).to_string()).collect()
}

/// Return the PyO3 extension ABI version marker.
#[pyfunction]
fn abi_version() -> &'static str {
    "abi3-py310-v1"
}

#[pymodule]
fn _vc_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(mask_step, m)?)?;
    m.add_function(wrap_pyfunction!(compile_wasm, m)?)?;
    m.add_function(wrap_pyfunction!(execute_wasm, m)?)?;
    m.add_function(wrap_pyfunction!(supported_protocols, m)?)?;
    m.add_function(wrap_pyfunction!(abi_version, m)?)?;
    Ok(())
}
