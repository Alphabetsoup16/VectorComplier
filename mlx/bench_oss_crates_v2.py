#!/usr/bin/env python3
"""Offline `#![no_std]` OSS Rust Crate v2 Wasm Certifier (crypto/encoding/hashing/math).

Extends `OSS_Crates_v1` across 10 locally cached crates (`subtle`, `fnv`, `adler2`, `crc32fast`,
`libm`, `byteorder`, `leb128fmt`, `hex`, `base64`, `sha2`), compiles `--offline
--target wasm32-unknown-unknown --release`, runs `manifold superopt --all-exports` with Ed25519
DSSE receipt signing, verifies every emitted receipt via `manifold verify`, and writes sanitized
results to `benchmarks/results/oss_crates_v2_results.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import ManifoldClient  # noqa: E402

CRATE_TARGETS: dict[str, str] = {
    "subtle": "subtle-2.6.1",
    "fnv": "fnv-1.0.7",
    "adler2": "adler2-2.0.1",
    "crc32fast": "crc32fast-1.5.6",
    "libm": "libm-0.2.16",
    "byteorder": "byteorder-1.5.0",
    "leb128fmt": "leb128fmt-0.1.0",
    "hex": "hex-0.4.3",
    "base64": "base64-0.22.1",
    "sha2": "sha2-0.10.9",
}

PATCH_GLOBS: dict[str, str] = {
    "cfg-if": "cfg-if-1.0.*",
    "digest": "digest-0.10.*",
    "block-buffer": "block-buffer-0.10.*",
    "crypto-common": "crypto-common-0.1.*",
    "generic-array": "generic-array-0.14.*",
    "typenum": "typenum-1.*",
    "cpufeatures": "cpufeatures-0.2.*",
}

LIB_RS = r"""#![no_std]
use base64::Engine as _;
use byteorder::{BigEndian, ByteOrder, LittleEndian};
use core::hash::Hasher;
use subtle::{Choice, ConditionallySelectable, ConstantTimeEq};

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    loop {}
}

#[no_mangle]
pub extern "C" fn subtle_ct_eq_u8(a: i32, b: i32) -> i32 {
    i32::from((a as u8).ct_eq(&(b as u8)).unwrap_u8())
}

#[no_mangle]
pub extern "C" fn subtle_ct_select_i32(a: i32, b: i32, flag: i32) -> i32 {
    let ch = Choice::from((flag & 1) as u8);
    u32::conditional_select(&(a as u32), &(b as u32), ch) as i32
}

#[no_mangle]
pub extern "C" fn subtle_ct_eq_i64(a: i64, b: i64) -> i32 {
    i32::from((a as u64).ct_eq(&(b as u64)).unwrap_u8())
}

#[no_mangle]
pub extern "C" fn subtle_ct_select_i64(a: i64, b: i64, flag: i32) -> i64 {
    let ch = Choice::from((flag & 1) as u8);
    u64::conditional_select(&(a as u64), &(b as u64), ch) as i64
}

#[no_mangle]
pub extern "C" fn fnv_hash_u32(x: i32) -> i64 {
    let mut h = fnv::FnvHasher::default();
    h.write(&(x as u32).to_le_bytes());
    h.finish() as i64
}

#[no_mangle]
pub extern "C" fn fnv_hash_two_i32(a: i32, b: i32) -> i64 {
    let mut h = fnv::FnvHasher::with_key(0xcbf2_9ce4_8422_2325);
    h.write(&(a as u32).to_le_bytes());
    h.write(&(b as u32).to_le_bytes());
    h.finish() as i64
}

#[no_mangle]
pub extern "C" fn fnv_hash_i64(x: i64) -> i64 {
    let mut h = fnv::FnvHasher::default();
    h.write(&(x as u64).to_le_bytes());
    h.finish() as i64
}

#[no_mangle]
pub extern "C" fn adler2_word_i32(x: i32) -> i32 {
    let mut st = adler2::Adler32::new();
    st.write_slice(&(x as u32).to_le_bytes());
    st.checksum() as i32
}

#[no_mangle]
pub extern "C" fn adler2_pair_i32(a: i32, b: i32) -> i32 {
    let mut st = adler2::Adler32::new();
    st.write_slice(&(a as u32).to_le_bytes());
    st.write_slice(&(b as u32).to_le_bytes());
    st.checksum() as i32
}

#[no_mangle]
pub extern "C" fn crc32fast_word_i32(x: i32) -> i32 {
    let mut h = crc32fast::Hasher::new();
    h.update(&(x as u32).to_le_bytes());
    h.finalize() as i32
}

#[no_mangle]
pub extern "C" fn libm_fabsf(x: f32) -> f32 {
    libm::fabsf(x)
}

#[no_mangle]
pub extern "C" fn libm_fabs(x: f64) -> f64 {
    libm::fabs(x)
}

#[no_mangle]
pub extern "C" fn libm_copysignf(x: f32, y: f32) -> f32 {
    libm::copysignf(x, y)
}

#[no_mangle]
pub extern "C" fn libm_fminf(x: f32, y: f32) -> f32 {
    libm::fminf(x, y)
}

#[no_mangle]
pub extern "C" fn libm_fmaxf(x: f32, y: f32) -> f32 {
    libm::fmaxf(x, y)
}

#[no_mangle]
pub extern "C" fn libm_floorf(x: f32) -> f32 {
    libm::floorf(x)
}

#[no_mangle]
pub extern "C" fn libm_ceilf(x: f32) -> f32 {
    libm::ceilf(x)
}

#[no_mangle]
pub extern "C" fn libm_truncf(x: f32) -> f32 {
    libm::truncf(x)
}

#[no_mangle]
pub extern "C" fn byteorder_be_to_le_u32(x: u32) -> u32 {
    let mut buf = [0u8; 4];
    BigEndian::write_u32(&mut buf, x);
    LittleEndian::read_u32(&buf)
}

#[no_mangle]
pub extern "C" fn byteorder_u16_pack_be(a: u16, b: u16) -> u32 {
    let mut buf = [0u8; 4];
    BigEndian::write_u16(&mut buf[0..2], a);
    BigEndian::write_u16(&mut buf[2..4], b);
    LittleEndian::read_u32(&buf)
}

#[no_mangle]
pub extern "C" fn byteorder_be_to_le_u64(x: u64) -> u64 {
    let mut buf = [0u8; 8];
    BigEndian::write_u64(&mut buf, x);
    LittleEndian::read_u64(&buf)
}

#[no_mangle]
pub extern "C" fn leb128fmt_encode_len_u32(x: u32) -> i32 {
    match leb128fmt::encode_u32(x) {
        Some((buf, len)) => ((len as i32) << 8) | (buf[0] as i32),
        None => -1,
    }
}

#[no_mangle]
pub extern "C" fn leb128fmt_encode_decode_u32(x: u32) -> u32 {
    match leb128fmt::encode_u32(x) {
        Some((buf, _len)) => match leb128fmt::decode_u32(buf) {
            Some((v, _)) => v,
            None => 0,
        },
        None => 0,
    }
}

#[no_mangle]
pub extern "C" fn leb128fmt_encode_s32_first(x: i32) -> i32 {
    match leb128fmt::encode_s32(x) {
        Some((buf, len)) => ((len as i32) << 8) | (buf[0] as i32),
        None => -1,
    }
}

#[no_mangle]
pub extern "C" fn hex_encode_u32_pack(x: u32) -> i32 {
    let bytes = x.to_be_bytes();
    let mut out = [0u8; 8];
    if hex::encode_to_slice(bytes, &mut out).is_ok() {
        i32::from_le_bytes([out[0], out[1], out[6], out[7]])
    } else {
        -1
    }
}

#[no_mangle]
pub extern "C" fn hex_roundtrip_u16(x: u16) -> i32 {
    let bytes = x.to_le_bytes();
    let mut encoded = [0u8; 4];
    if hex::encode_to_slice(bytes, &mut encoded).is_err() {
        return -1;
    }
    let mut decoded = [0u8; 2];
    if hex::decode_to_slice(encoded, &mut decoded).is_err() {
        return -2;
    }
    u16::from_le_bytes(decoded) as i32
}

#[no_mangle]
pub extern "C" fn base64_encode_3bytes(a: i32, b: i32, c: i32) -> i32 {
    let src = [a as u8, b as u8, c as u8];
    let mut out = [0u8; 4];
    match base64::engine::general_purpose::STANDARD.encode_slice(src, &mut out) {
        Ok(4) => i32::from_le_bytes(out),
        _ => -1,
    }
}

#[no_mangle]
pub extern "C" fn base64_encode_2bytes_pad(a: i32, b: i32) -> i32 {
    let src = [a as u8, b as u8];
    let mut out = [0u8; 4];
    match base64::engine::general_purpose::STANDARD.encode_slice(src, &mut out) {
        Ok(4) => i32::from_le_bytes(out),
        _ => -1,
    }
}

#[no_mangle]
pub extern "C" fn sha2_compress_first_word(e: u32, f: u32, g: u32) -> u32 {
    let mut state = [
        0x6a09_e667u32,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        e,
        f,
        g,
        0x5be0_cd19,
    ];
    let block = [0u8; 64];
    sha2::compress256(&mut state, &[block.into()]);
    state[0]
}
"""


def _find_registry_root() -> Path:
    src_base = Path.home() / ".cargo" / "registry" / "src"
    if not src_base.is_dir():
        raise FileNotFoundError("Cargo registry src cache directory not found")
    for candidate in sorted(src_base.iterdir()):
        if all((candidate / d).is_dir() for d in CRATE_TARGETS.values()):
            return candidate
    raise FileNotFoundError(f"Could not find all cached crates {list(CRATE_TARGETS.values())}")


def _find_patch_crates(reg_root: Path) -> dict[str, Path]:
    resolved: dict[str, Path] = {}
    for crate_name, pattern in PATCH_GLOBS.items():
        matches = sorted(p for p in reg_root.glob(pattern) if p.is_dir())
        if not matches:
            raise FileNotFoundError(
                f"Cached transitive crate matching {pattern!r} not found under {reg_root}"
            )
        resolved[crate_name] = matches[0]
    return resolved


def _crate_of_export(export_name: str) -> str:
    for prefix in CRATE_TARGETS:
        if export_name.startswith(f"{prefix}_"):
            return prefix
    return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Certify OSS_Crates_v2 offline #![no_std] OSS Rust crates."
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "oss_crates_v2_results.json",
    )
    args = parser.parse_args()

    reg_root = _find_registry_root()
    patch_crates = _find_patch_crates(reg_root)

    work = Path(tempfile.mkdtemp(prefix="vc-oss-crates-v2-"))
    try:
        (work / "src").mkdir(parents=True, exist_ok=True)
        (work / "src" / "lib.rs").write_text(LIB_RS, encoding="utf-8")

        dep_lines = "\n".join(
            f'{name} = {{ path = "{reg_root / dirname}", default-features = false'
            + (', features = ["compress"]' if name == "sha2" else "")
            + " }"
            for name, dirname in CRATE_TARGETS.items()
        )
        patch_lines = "\n".join(
            f'{name} = {{ path = "{path}" }}' for name, path in patch_crates.items()
        )
        cargo_toml = f"""[package]
name = "vc_oss_crates_v2_bench"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[profile.release]
opt-level = 2
lto = true
panic = "abort"

[dependencies]
{dep_lines}

[patch.crates-io]
{patch_lines}
"""
        (work / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")

        build_env = {**os.environ, "RUSTFLAGS": "-C link-arg=-zstack-size=32768"}
        build = subprocess.run(
            ["cargo", "build", "--release", "--offline", "--target", "wasm32-unknown-unknown"],
            cwd=work,
            env=build_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if build.returncode != 0:
            raise RuntimeError(f"wasm32 build failed:\n{build.stderr}")

        wasm_path = (
            work / "target" / "wasm32-unknown-unknown" / "release" / "vc_oss_crates_v2_bench.wasm"
        )
        if not wasm_path.is_file():
            raise FileNotFoundError(f"Missing built Wasm binary: {wasm_path}")

        key_path = work / "ed25519.key"
        # Fixed 32-byte test Ed25519 signing seed matching `bench_oss_crates.py`.
        sk_hex = "22" * 32
        key_path.write_text(sk_hex + "\n", encoding="utf-8")

        cert_dir = work / "certified"
        cert_cmd = subprocess.run(
            [
                str(args.binary),
                "--json",
                "superopt",
                "--wasm",
                str(wasm_path),
                "--all-exports",
                "--out-dir",
                str(cert_dir),
                "--receipts",
                "--signing-key-file",
                str(key_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if cert_cmd.returncode != 0:
            raise RuntimeError(f"manifold superopt failed:\n{cert_cmd.stderr}\n{cert_cmd.stdout}")

        raw_report = json.loads(cert_cmd.stdout)
        summary_obj = raw_report.get("certify_summary", raw_report)
        exports = list(summary_obj.get("exports") or [])

        pk_hex = "a09aa5f47a6759802ff955f8dc2d2a14a5c99d23be97f864127ff9383455a4f0"
        verified_receipts = 0
        firewall_passed = 0
        clean_exports: list[dict[str, Any]] = []
        with ManifoldClient(binary=args.binary) as mc:
            for exp in exports:
                cname = _crate_of_export(str(exp["export"]))
                rec_rel = None
                dsse_ok = False
                rp = exp.get("receipt_path")
                if rp and Path(rp).is_file():
                    rec_rel = f"certified/{Path(rp).name}"
                    opt_wasm = Path(rp).with_suffix("").with_suffix(".wasm")
                    if opt_wasm.is_file():
                        ver = mc.verify(
                            receipt_path=rp,
                            wasm_path=opt_wasm,
                            public_key=pk_hex,
                        )
                        if ver.get("ok") and ver.get("signature_scheme") == "dsse-ed25519":
                            dsse_ok = True
                            verified_receipts += 1
                fw = exp.get("firewall") or {}
                fw_ok = fw.get("passed") is True if exp.get("status") == "certified" else None
                if fw_ok is True:
                    firewall_passed += 1
                clean_exports.append(
                    {
                        "export": exp["export"],
                        "crate": CRATE_TARGETS.get(cname, cname),
                        "status": exp["status"],
                        "orig_instrs": exp.get("orig_instrs"),
                        "opt_instrs": exp.get("opt_instrs"),
                        "opt_wasm_bytes": exp.get("opt_wasm_bytes"),
                        "equivalent": exp.get("equivalent"),
                        "proven_formal": exp.get("proven_formal"),
                        "firewall_passed": fw_ok,
                        "solver": exp.get("solver"),
                        "wasm_sha256": exp.get("wasm_sha256"),
                        "ir_sha256": exp.get("ir_sha256"),
                        "receipt_file": rec_rel,
                        "dsse_envelope_valid": dsse_ok,
                        "reason": exp.get("reason"),
                    }
                )

        per_crate: dict[str, dict[str, int]] = {}
        for item in clean_exports:
            cr = item["crate"]
            st = per_crate.setdefault(
                cr, {"total": 0, "certified": 0, "formal_proven": 0, "skipped": 0}
            )
            st["total"] += 1
            if item["status"] == "certified":
                st["certified"] += 1
            elif item["status"] == "skipped":
                st["skipped"] += 1
            if item["proven_formal"] is True:
                st["formal_proven"] += 1

        out_doc = {
            "schema_version": 1,
            "name": "OSS_Crates_v2_Offline_NoStd_CryptoEncoding_Certifier",
            "crates": list(CRATE_TARGETS.values()),
            "target": "wasm32-unknown-unknown",
            "input_sha256": summary_obj.get("input_sha256"),
            "input_bytes": summary_obj.get("input_bytes"),
            "total_targets": summary_obj.get("total_targets"),
            "certified": summary_obj.get("certified"),
            "formal_proven": summary_obj.get("formal_proven"),
            "firewall_verified": firewall_passed,
            "skipped": summary_obj.get("skipped"),
            "failed": summary_obj.get("failed"),
            "dsse_receipts_verified": verified_receipts,
            "per_crate": per_crate,
            "exports": clean_exports,
        }
        serialized = json.dumps(out_doc, indent=2) + "\n"
        if ("/" + "Users/") in serialized or ("/" + "home/") in serialized:
            raise AssertionError("Detected absolute user path in sanitized output")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(serialized, encoding="utf-8")
        print(
            f"OSS Crates v2: certified={out_doc['certified']}/{out_doc['total_targets']}, "
            f"formal_proven={out_doc['formal_proven']}, firewall_verified={firewall_passed}, "
            f"skipped={out_doc['skipped']}, failed={out_doc['failed']}, "
            f"dsse_receipts={verified_receipts}"
        )
        print(f"  per_crate={per_crate}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        _ = os.EX_OK


if __name__ == "__main__":
    main()
