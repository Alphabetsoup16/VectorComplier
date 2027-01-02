#!/usr/bin/env python3
"""End-to-end Contract-CEGAR demo for `bounded_insertion_sort` (zero LLM required).

Demonstrates the complete declarative contract verification and Wasm attestation loop:
  1. Checks a buggy descending insertion-sort candidate against an ``ArenaContract``
     (``non_decreasing`` + ``same_multiset_a``) and catches a concrete ``sat`` witness
     with ``violated_clause``, input array, and observed output.
  2. Repairs to ascending insertion sort and verifies it against the contract
     (``unsat_bounded`` with Z3 ``BitVec(32)`` or honest ``concrete_passed`` fallback).
  3. Compiles the repaired kernel to a zero-import Wasm module and ``.component.wasm``,
     executes live with Wasmtime ``0xA5`` canary isolation, and checks Python parity.
  4. When native Ed25519 bindings (``_vc_py``) are installed, signs and strict-verifies
     a ``DSSEv1`` receipt with upgraded proof scope and proves 1-bit tamper rejection.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import (  # noqa: E402
    PROOF_SCOPE_FORMAL_PROVEN,
    PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED,
    ArenaContract,
    ArenaMicroIRSpec,
    ArenaPass,
    ManifoldClient,
    execute_and_attest_arena,
    export_verified_component,
    inspect_wasm_imports,
    lower_arena_micro_ir_module,
    run_arena_micro_ir_wasm,
    validate_arena_micro_ir,
    validate_contract_for_output_mode,
    verify_arena_contract_z3,
    verify_arena_receipt,
    verify_component_receipt,
)
from vectorcompiler.native_accel import (  # noqa: E402
    AccelBackend,
    _try_import_native,
    has_native_ed25519,
)

_COMPONENT_MAGIC = b"\x00asm\x0d\x00\x01\x00"


def build_insertion_sort_spec(*, descending: bool = False) -> ArenaMicroIRSpec:
    """Build a bounded (<= 64 elements) insertion-sort ``ArenaMicroIRSpec``."""
    cmp_op = "lt" if descending else "gt"
    spec = ArenaMicroIRSpec(
        elem_type="i32",
        output_mode="slice",
        ret_type="i32",
        n_scalars=0,
        out_elem_type="i32",
        record_types=(),
        early_returns=(),
        vars=(("lim", "i32", ["min", "n", 64]), ("key", "i32", 0), ("j", "i32", 0)),
        passes=(
            ArenaPass(
                start=0,
                end_offset=0,
                bound_expr="lim",
                body=({"op": "buf_set", "index": "i", "expr": "a[i]"},),
            ),
            ArenaPass(
                start=1,
                end_offset=0,
                bound_expr="lim",
                body=(
                    {"op": "set", "var": "key", "expr": ["buf_get", "i"]},
                    {"op": "set", "var": "j", "expr": ["sub", "i", 1]},
                    {
                        "op": "while_inner",
                        "cond": ["land", ["ge", "j", 0], [cmp_op, ["buf_get", "j"], "key"]],
                        "max_steps": 64,
                        "body": [
                            {"op": "buf_set", "index": ["add", "j", 1], "expr": ["buf_get", "j"]},
                            {"op": "set", "var": "j", "expr": ["sub", "j", 1]},
                        ],
                    },
                    {"op": "buf_set", "index": ["add", "j", 1], "expr": "key"},
                ),
            ),
            ArenaPass(
                start=0,
                end_offset=0,
                bound_expr="lim",
                body=({"op": "emit", "expr": ["buf_get", "i"]},),
            ),
        ),
        return_expr="lim",
        scratch_len=64,
        scratch_elem_type="i32",
    )
    ok, err = validate_arena_micro_ir(spec)
    if not ok:
        raise RuntimeError(f"invalid insertion sort spec: {err}")
    return spec


def _decode_i32_slice(res: dict[str, Any]) -> list[int]:
    import struct

    count = int(res["ret"])
    raw = bytes(res.get("out_bytes") or b"")
    if count == 0:
        return []
    return list(struct.unpack("<" + "i" * count, raw[: 4 * count]))


def main() -> None:
    contract = ArenaContract(
        clauses=(
            {"kind": "non_decreasing"},
            {"kind": "same_multiset_a", "cap": 64},
        ),
        description="Sort the first min(n, 64) i32 elements in ascending order.",
    )

    buggy_spec = build_insertion_sort_spec(descending=True)
    ok_mode, mode_err = validate_contract_for_output_mode(
        contract,
        buggy_spec.output_mode,
        has_second_input=buggy_spec.has_second_input,
    )
    if not ok_mode:
        raise RuntimeError(f"contract incompatible with sort spec: {mode_err}")

    # 1. Catch the buggy descending candidate with a counterexample witness.
    buggy_verdict = verify_arena_contract_z3(buggy_spec, contract, max_len=3)
    assert buggy_verdict["status"] == "sat", buggy_verdict
    print(
        "[cegar] rejected buggy descending candidate: "
        f"status={buggy_verdict['status']} "
        f"violated_clause={buggy_verdict['violated_clause']} "
        f"witness_arr={buggy_verdict['witness_arr']} "
        f"got={buggy_verdict['got']} "
        f"method={buggy_verdict['method']}"
    )

    # 2. Repair to ascending sort and re-verify against the declarative contract.
    repaired_spec = build_insertion_sort_spec(descending=False)
    repaired_verdict = verify_arena_contract_z3(repaired_spec, contract, max_len=3)
    assert repaired_verdict["status"] in ("unsat_bounded", "concrete_passed"), repaired_verdict
    print(
        "[cegar] verified repaired ascending candidate: "
        f"status={repaired_verdict['status']} method={repaired_verdict['method']}"
    )

    # 3. Compile to zero-import Wasm, run with 0xA5 canary isolation, verify Python parity.
    ir_mod = lower_arena_micro_ir_module(repaired_spec)
    scenarios: list[list[int]] = [
        [],
        [7],
        [5, 2, 9, 1, 5, 6],
        [-10, 42, 0, -10, 3, 18, -1],
    ]
    with ManifoldClient() as mc:
        core_wasm = bytes(AccelBackend(client=mc).compile_wasm(ir_mod))
        imports = inspect_wasm_imports(core_wasm)
        assert imports == [], f"unexpected imports: {imports}"
        print(f"[wasm] compiled {len(core_wasm)} B core module with {len(imports)} imports")

        for arr in scenarios:
            res = run_arena_micro_ir_wasm(mc, ir_mod, repaired_spec, arr, 0)
            assert res["ok"] and res["isolation_ok"], res
            got = _decode_i32_slice(res)
            want = sorted(arr[:64])
            assert got == want, (arr, got, want)
        print(
            f"[parity] passed {len(scenarios)}/{len(scenarios)} scenarios "
            "with Python parity and 0xA5 canary isolation"
        )

        # Export zero-import WebAssembly Component.
        emitted = mc.emit_component(
            ir=ir_mod,
            package="vectorcompiler:cegar@0.5.0",
            interface="sort",
            verify_component=True,
        )
        assert emitted.get("ok"), emitted
        comp_bytes = base64.b64decode(emitted["component_b64"])
        assert comp_bytes[:8] == _COMPONENT_MAGIC
        print(
            f"[component] exported {len(comp_bytes)} B zero-import .component.wasm "
            f"(verified={bool(emitted.get('component_verified'))})"
        )

        # 4. Sign and strict-verify Ed25519 DSSEv1 receipt when `_vc_py` is available.
        if not has_native_ed25519():
            print(
                "[note] native _vc_py Ed25519 bindings not installed; "
                "install the prebuilt vectorcompiler-native wheel for DSSEv1 attestation."
            )
            return

        native = _try_import_native()
        assert native is not None
        sk_hex, pk_hex = native.generate_ed25519_keypair()

        cases = [
            {"arr": arr, "s0": 0, "want_kind": "slice", "want": sorted(arr[:64])}
            for arr in scenarios
        ]
        expected_scope = (
            PROOF_SCOPE_FORMAL_PROVEN
            if repaired_verdict["status"] == "unsat_bounded"
            else PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED
        )
        att = execute_and_attest_arena(
            mc,
            repaired_spec,
            cases,
            contract=contract,
            contract_mode="caller",
            signing_key_hex=sk_hex,
            verifying_key_hex=pk_hex,
            spec_label="bounded_insertion_sort_slice_i32",
        )
        assert att["ok"] and att["verification"]["ok"], att
        assert att["proof_scope"] == expected_scope, att
        print(
            f"[receipt] verified DSSEv1 receipt proof_scope={att['proof_scope']} "
            f"wasm_sha256={att['wasm_sha256'][:16]}..."
        )

        tampered = dict(att["envelope"])
        body = json.loads(base64.b64decode(tampered["payload"]))
        body["allIsolationOk"] = False
        tampered["payload"] = base64.b64encode(json.dumps(body).encode("utf-8")).decode("ascii")
        tamper_res = verify_arena_receipt(tampered, pk_hex, min_proof_scope=expected_scope)
        assert not tamper_res["ok"]
        print(f"[tamper] rejected modified receipt: {tamper_res['error']}")

        comp = export_verified_component(
            mc,
            spec=repaired_spec,
            package="vectorcompiler:cegar@0.5.0",
            interface="sort",
            signing_key_hex=sk_hex,
            verifying_key_hex=pk_hex,
            proof_scope=expected_scope,
            spec_label="bounded_insertion_sort_slice_i32",
        )
        assert comp["ok"] and comp["zero_ambient_imports"] and comp["verification"]["ok"], comp
        comp_bad = dict(comp["envelope"])
        cbody = json.loads(base64.b64decode(comp_bad["payload"]))
        cbody["zeroAmbientImports"] = False
        comp_bad["payload"] = base64.b64encode(json.dumps(cbody).encode("utf-8")).decode("ascii")
        assert not verify_component_receipt(comp_bad, pk_hex)["ok"]
        print(
            "[component-receipt] verified zero-ambient receipt "
            f"sha256={comp['component_sha256'][:16]}..."
        )


if __name__ == "__main__":
    main()
