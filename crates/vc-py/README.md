# vc-py

Builds the optional `vectorcompiler._vc_py` PyO3 extension for Python 3.10 and later. It accepts SDK token-mask requests, Program IR JSON and Wasm bytes. The core Python SDK can use its subprocess backend without the extension.

[The extension](src/lib.rs) exposes `mask_step`, `mask_step_batch`, `compile_wasm`, `execute_wasm`, `eval_cases_batch`, and generic Ed25519 `DSSEv1` bindings (`generate_ed25519_keypair`, `sign_dsse_ed25519`, `verify_dsse_ed25519`). [The SDK adapter](../../sdk/python/vectorcompiler/native_accel.py) selects the backend and adapts the Python request and response shapes. Keep corresponding subprocess behavior in sync when changing the public contract.

This crate uses a [standalone Cargo workspace](Cargo.toml) and [Maturin packaging](pyproject.toml) building the non-shadowing `_vc_py` module (built in CI by [`.github/workflows/native-wheels.yml`](../../.github/workflows/native-wheels.yml) for `manylinux` x86_64 and macOS arm64). Follow the [development guide](../../docs/DEVELOPMENT.md) for platform-specific build steps and the [CI workflow](../../.github/workflows/ci.yml) for Linux native parity. With the extension available in the test environment and matching `manifold` and `vectorc` binaries, run the parity checks from the repository root.

```bash
python -c 'from vectorcompiler.native_accel import has_native_batch_accel; assert has_native_batch_accel()'
python -m pytest -q sdk/python/tests/test_native_accel.py
```

The [parity tests](../../sdk/python/tests/test_native_accel.py) cover native execution and SDK fallback.

Memory cases accept compact hex or ASCII whitespace between digits, with one optional lowercase `0x` prefix. Use plain hex for portability to older releases. Both backends use the same Rust decoder.
