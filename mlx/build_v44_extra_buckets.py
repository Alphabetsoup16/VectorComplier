"""Additional distinct verified program families for the `v44` `10k+` corpus.

Expands distinct program diversity (NOT repetitive variable-renamed copies!) across:
  - `#![no_std]` Rust-lifted `financial_fixed_point`, `policy_agent_microkernels`,
    `checksum_hash_codec`, `scalar_arith`, `bitwise_logic` (`~1,200+` extra Rust functions)
  - Linear-memory slices (`u8`, `i32`, `i64` prefix/window/stride/two-pass/in-place/policy/codec)
  - Supervised multi-stage DAG helper + root pairs (`v44_dag_helper` + `v44_dag_root`)
  - Long `>48`-token algorithms (nested triangular, Euclidean GCD steps, digit/bit loops, DP, slices)
  - Clean symbolic `typed_f32`, `typed_i64`, and `3/4-arg` `scalar_arith`/`bitwise_logic` anchors
"""

from __future__ import annotations

import random
from typing import Any

from build_v42_corpus import (
    _build_etl_slice_specs,
    _emit_i32_const,
    _i32,
    _i64,
    _pack_i32,
    _pack_i64,
    _pack_u8,
)


def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


def _mk_helper(
    params: list[str], result: str, body: list[dict[str, Any]], locs: list[str] | None = None
) -> dict[str, Any]:
    return {
        "sig": {"params": params, "results": [result]},
        "locals": list(locs or []),
        "body": body,
    }


def _c(v: int) -> list[str]:
    return _emit_i32_const(v) or ["i32_const_0"]


def build_extra_rust_specs(
    rng: random.Random,
    rust_cls: Any,
    paraphrase_fn: Any,
    expand_args_fn: Any,
) -> list[Any]:
    """Generate ~1,100+ additional genuinely distinct `#![no_std]` Rust specs."""
    specs: list[Any] = []

    def _add(
        name: str,
        cat: str,
        body: str,
        pnames: list[str],
        ptypes: list[str],
        rt: str,
        summary: str,
        formula: str,
        steps: str,
        domain_ctx: str,
        seed_args: list[tuple[int | float, ...]],
        n_prompts: int = 4,
    ) -> None:
        prs = paraphrase_fn(
            rng,
            param_names=pnames,
            param_types=ptypes,
            result_type=rt,
            summary=summary,
            formula=formula,
            steps=steps,
            domain_ctx=domain_ctx,
            count=n_prompts,
        )
        t_args = expand_args_fn(ptypes, seed_args, rng, target_n=7)
        specs.append(rust_cls(name, cat, body, prs, ptypes, rt, t_args))

    # 1. Financial fixed-point: compound 2-step, tax-inclusive back-calc, slippage, escrow, 3-bracket (~220)
    for d in (100, 200, 250, 500, 1000, 2000, 5000, 10000, 360, 365, 12, 52, 24, 60):
        # 2-period compound: x1 = x + x*r/d; x2 = x1 + x1*r/d
        _add(
            f"v44x_fin_cmp2_{d}",
            "financial_fixed_point",
            f"(p: i32, r: i32, adj: i32) -> i32 {{ let a = p.wrapping_add(p.wrapping_mul(r) / {d}); a.wrapping_add(a.wrapping_mul(r) / {d}).wrapping_add(adj) }}",
            ["p", "r", "adj"],
            ["i32", "i32", "i32"],
            "i32",
            f"Compound principal p for two periods at rate r/{d}, then add adj.",
            f"a=p+p*r/{d}; a+a*r/{d}+adj",
            f"apply rate r/{d} twice sequentially to p and add adj",
            "multi-period interest accrual",
            [
                (10000, 50, 0),
                (50000, 10, 5),
                (0, 25, 10),
                (20000, 100, -5),
                (1000, 5, 2),
                (80000, 20, 100),
            ],
        )
        # Tax-inclusive back-calc: gross * d / (d + tax)
        _add(
            f"v44x_fin_taxback_{d}",
            "financial_fixed_point",
            f"(gross: i32, tax: i32, fee: i32) -> i32 {{ if tax <= -{d} {{ 0 }} else {{ gross.wrapping_mul({d}) / ({d}i32.wrapping_add(tax)) - fee }} }}",
            ["gross", "tax", "fee"],
            ["i32", "i32", "i32"],
            "i32",
            f"Recover pre-tax net from tax-inclusive gross at rate tax/{d}, minus fee.",
            f"gross*{d}/({d}+tax) - fee",
            f"guard denominator <= 0, divide gross*{d} by {d}+tax, subtract fee",
            "VAT-inclusive invoicing",
            [
                (11000, 10, 0),
                (10500, 50, 2),
                (0, 100, 1),
                (20000, 25, 10),
                (50000, 0, 5),
                (1000, -d, 0),
            ],
        )
        # Slippage bound: 1 if |exec - ref| * d <= ref * max_slip else 0
        _add(
            f"v44x_fin_slip_{d}",
            "financial_fixed_point",
            f"(exec_p: i32, ref_p: i32, max_s: i32) -> i32 {{ let diff = exec_p.wrapping_sub(ref_p); let ad = if diff < 0 {{ -diff }} else {{ diff }}; if ad.wrapping_mul({d}) <= ref_p.wrapping_mul(max_s) {{ 1 }} else {{ 0 }} }}",
            ["exec_p", "ref_p", "max_s"],
            ["i32", "i32", "i32"],
            "i32",
            f"Slippage guard: return 1 if |exec_p - ref_p| * {d} <= ref_p * max_s.",
            f"1 if |exec_p - ref_p| * {d} <= ref_p * max_s else 0",
            f"check execution deviation against relative slippage budget max_s/{d}",
            "order execution checks",
            [
                (1005, 1000, 10),
                (1020, 1000, 10),
                (990, 1000, 15),
                (1000, 1000, 0),
                (500, 500, 5),
                (900, 1000, 50),
            ],
        )
        # Escrow holdback: payout = amt - amt*hold/d, capped at max_pay
        _add(
            f"v44x_fin_escr_{d}",
            "financial_fixed_point",
            f"(amt: i32, hold: i32, max_pay: i32) -> i32 {{ let net = amt.wrapping_sub(amt.wrapping_mul(hold) / {d}); if net > max_pay {{ max_pay }} else {{ net }} }}",
            ["amt", "hold", "max_pay"],
            ["i32", "i32", "i32"],
            "i32",
            f"Compute escrow release after holdback hold/{d}, capped at max_pay.",
            f"min(amt - (amt * hold) / {d}, max_pay)",
            f"withhold hold/{d} of amt and cap the net release at max_pay",
            "escrow disbursements",
            [
                (100000, 100, 90000),
                (50000, 50, 20000),
                (0, 20, 1000),
                (10000, 0, 15000),
                (20000, 10, 5000),
                (80000, 25, 100000),
            ],
        )
        # 3-bracket progressive fee over (amt, t1, t2, r1) with fixed upper multipliers
        _add(
            f"v44x_fin_3tier_{d}",
            "financial_fixed_point",
            f"(amt: i32, t1: i32, t2: i32, r1: i32) -> i32 {{ if amt <= t1 {{ amt.wrapping_mul(r1) / {d} }} else if amt <= t2 {{ (t1.wrapping_mul(r1) + (amt - t1).wrapping_mul(r1 * 2)) / {d} }} else {{ (t1.wrapping_mul(r1) + (t2 - t1).wrapping_mul(r1 * 2) + (amt - t2).wrapping_mul(r1 * 3)) / {d} }} }}",
            ["amt", "t1", "t2", "r1"],
            ["i32", "i32", "i32", "i32"],
            "i32",
            f"Three-bracket fee scaled by {d}: rate r1 up to t1, 2*r1 on (t1, t2], 3*r1 above t2.",
            f"progressive3(amt, t1, t2, r1) / {d}",
            f"accumulate marginal slices across thresholds t1 and t2 using rates r1, 2*r1, 3*r1 over {d}",
            "progressive tax & billing brackets",
            [
                (5000, 10000, 20000, 10),
                (15000, 10000, 20000, 10),
                (30000, 10000, 20000, 10),
                (0, 1000, 5000, 20),
                (10000, 10000, 20000, 5),
                (20000, 10000, 20000, 5),
            ],
        )
        # Fee difference: (a*r1 - b*r2) / d floored at 0
        _add(
            f"v44x_fin_spread_{d}",
            "financial_fixed_point",
            f"(a: i32, r1: i32, b: i32, r2: i32) -> i32 {{ let s = (a.wrapping_mul(r1).wrapping_sub(b.wrapping_mul(r2))) / {d}; if s < 0 {{ 0 }} else {{ s }} }}",
            ["a", "r1", "b", "r2"],
            ["i32", "i32", "i32", "i32"],
            "i32",
            f"Non-negative net fee spread max(0, (a*r1 - b*r2) / {d}).",
            f"max(0, (a * r1 - b * r2) / {d})",
            f"compute difference of products divided by {d}, flooring at 0",
            "dealer spread accounting",
            [
                (10000, 50, 8000, 20),
                (5000, 10, 10000, 50),
                (0, 10, 0, 10),
                (20000, 30, 20000, 30),
                (50000, 100, 10000, 50),
                (1000, 80, 500, 10),
            ],
        )
        # i64 collar fee
        _add(
            f"v44x_fin_i64col_{d}",
            "financial_fixed_point",
            f"(amt: i64, rate: i64, lo: i64, hi: i64) -> i64 {{ let f = amt.wrapping_mul(rate) / {d}i64; if f < lo {{ lo }} else if f > hi {{ hi }} else {{ f }} }}",
            ["amt", "rate", "lo", "hi"],
            ["i64", "i64", "i64", "i64"],
            "i64",
            f"64-bit collared fee: clamp((amt * rate) / {d}, lo, hi).",
            f"clamp((amt * rate) / {d}, lo, hi)",
            f"scale 64-bit amt by rate/{d} and clamp between lo and hi",
            "high-value clearing",
            [
                (1000000000, 25, 10000, 5000000),
                (1000, 1, 50, 500),
                (9000000000, 50, 100, 1000000),
                (0, 20, 10, 100),
                (500000, 10, 0, 100000),
                (20000000, 5, 100, 50000),
            ],
        )
        # i64 markup with rebate
        _add(
            f"v44x_fin_i64mk_{d}",
            "financial_fixed_point",
            f"(amt: i64, rate: i64, reb: i64) -> i64 {{ amt.wrapping_add(amt.wrapping_mul(rate) / {d}i64).wrapping_sub(reb) }}",
            ["amt", "rate", "reb"],
            ["i64", "i64", "i64"],
            "i64",
            f"64-bit marked-up total amt + amt*rate/{d} minus rebate reb.",
            f"amt + (amt * rate) / {d} - reb",
            f"add {d}-scaled markup to amt and subtract reb",
            "enterprise invoicing",
            [
                (1000000, 50, 100),
                (50000000, 12, 5000),
                (0, 20, 10),
                (1000000000, 5, 0),
                (250000, 100, 250),
                (999999, 3, 1),
            ],
        )
        # i64 proration
        _add(
            f"v44x_fin_i64pr_{d}",
            "financial_fixed_point",
            f"(amt: i64, elapsed: i64, fee: i64) -> i64 {{ let e = if elapsed < 0 {{ 0 }} else if elapsed > {d}i64 {{ {d}i64 }} else {{ elapsed }}; amt.wrapping_mul(e) / {d}i64 - fee }}",
            ["amt", "elapsed", "fee"],
            ["i64", "i64", "i64"],
            "i64",
            f"64-bit proration over clamped [0, {d}] less fee.",
            f"amt * clamp(elapsed, 0, {d}) / {d} - fee",
            f"clamp elapsed into [0, {d}], scale amt linearly, and subtract fee",
            "64-bit contract accrual",
            [
                (10000000, d // 2, 100),
                (10000000, -5, 50),
                (10000000, d + 10, 0),
                (0, 5, 1),
                (500000, d, 200),
                (1234567, 1, 0),
            ],
        )
        # Simple early-repayment penalty
        _add(
            f"v44x_fin_pen_{d}",
            "financial_fixed_point",
            f"(bal: i32, rem: i32, rate: i32) -> i32 {{ if rem <= 0 {{ 0 }} else {{ bal.wrapping_mul(rate) / {d} + rem }} }}",
            ["bal", "rem", "rate"],
            ["i32", "i32", "i32"],
            "i32",
            f"Early-exit penalty: 0 if rem<=0, else bal*rate/{d} + rem.",
            f"0 if rem<=0 else (bal * rate) / {d} + rem",
            f"return 0 when no months remain, else fee scaled by {d} plus rem",
            "loan payoff quotes",
            [
                (100000, 12, 50),
                (100000, 0, 50),
                (50000, -3, 100),
                (200000, 6, 25),
                (0, 10, 40),
                (75000, 1, 10),
            ],
        )
        # Split remainder payout
        _add(
            f"v44x_fin_rem_{d}",
            "financial_fixed_point",
            f"(tot: i32, share: i32, fee: i32) -> i32 {{ let p = tot.wrapping_mul(share) / {d}; tot.wrapping_sub(p).wrapping_sub(fee) }}",
            ["tot", "share", "fee"],
            ["i32", "i32", "i32"],
            "i32",
            f"Remainder payout after removing share/{d} of tot and flat fee.",
            f"tot - (tot * share) / {d} - fee",
            f"deduct primary share tot*share/{d} and flat fee from tot",
            "revenue sharing",
            [
                (10000, 30, 5),
                (50000, 100, 20),
                (0, 50, 10),
                (100000, 0, 250),
                (7500, 15, 0),
                (20000, 5, 100),
            ],
        )

    # 2. Checksum/Hash/Codec: byte-pack, nibble interleave, gray code, shifts, i64 splitmix (~280)
    for k in range(1, 29):
        _add(
            f"v44x_chk_gray_{k}",
            "checksum_hash_codec",
            f"(x: i32, mask: i32, bias: i32) -> i32 {{ let g = x ^ ((x as u32) >> {min(16, k)}) as i32; (g & mask).wrapping_add(bias) }}",
            ["x", "mask", "bias"],
            ["i32", "i32", "i32"],
            "i32",
            f"Fold x with right-shifted x>>u{min(16, k)}, mask with mask, add bias.",
            f"((x ^ (x >>u {min(16, k)})) & mask) + bias",
            f"XOR x with logical right shift by {min(16, k)}, apply mask, add bias",
            "Gray-code & bit whitening",
            [(15, 255, 0), (42, 63, 1), (-1, 255, 5), (0, 15, 10), (1024, 511, -3), (255, 127, 2)],
        )
        _add(
            f"v44x_chk_be2_{k}",
            "checksum_hash_codec",
            f"(hi: i32, lo: i32, xor_k: i32) -> i32 {{ (((hi & 255) << {min(24, (k % 20) + 4)}) | (lo & 255)) ^ xor_k }}",
            ["hi", "lo", "xor_k"],
            ["i32", "i32", "i32"],
            "i32",
            f"Pack low byte of hi at shift {min(24, (k % 20) + 4)} with low byte of lo, XOR xor_k.",
            f"(((hi & 255) << {min(24, (k % 20) + 4)}) | (lo & 255)) ^ xor_k",
            f"shift (hi&255) left {min(24, (k % 20) + 4)}, OR (lo&255), XOR xor_k",
            "framed packet encoding",
            [
                (0x12, 0x34, 0),
                (0xFF, 0x01, 0x55),
                (0, 0, 7),
                (300, 500, 15),
                (7, 9, 0xFF),
                (0xAA, 0x55, 0xF0),
            ],
        )
        _add(
            f"v44x_chk_adler_{k}",
            "checksum_hash_codec",
            f"(a: i32, b: i32, byte_v: i32) -> i32 {{ let s1 = (a.wrapping_add(byte_v & 255)) % {65521 if k % 2 == 0 else (251 + k)}; let s2 = (b.wrapping_add(s1)) % {65521 if k % 2 == 0 else (251 + k)}; (s2 << 16) | s1 }}",
            ["a", "b", "byte_v"],
            ["i32", "i32", "i32"],
            "i32",
            f"One Adler-style checksum step mod {65521 if k % 2 == 0 else (251 + k)} packing (s2<<16)|s1.",
            f"s1=(a+(byte_v&255))%{65521 if k % 2 == 0 else (251 + k)}; s2=(b+s1)%{65521 if k % 2 == 0 else (251 + k)}; (s2<<16)|s1",
            f"advance rolling sums modulo {65521 if k % 2 == 0 else (251 + k)} and pack (s2<<16)|s1",
            "stream checksums",
            [(1, 0, 65), (10, 20, 255), (0, 0, 0), (500, 1000, 42), (65520, 10, 5), (250, 100, 99)],
        )
        _add(
            f"v44x_chk_i64sm_{k}",
            "checksum_hash_codec",
            f"(x: i64, c: i64) -> i64 {{ let y = (x ^ ((x as u64) >> {12 + (k % 20)}) as i64).wrapping_mul(c); y ^ ((y as u64) >> {7 + (k % 17)}) as i64 }}",
            ["x", "c"],
            ["i64", "i64"],
            "i64",
            f"64-bit SplitMix-style round with shifts {12 + (k % 20)} and {7 + (k % 17)}.",
            f"y=(x^(x>>u {12 + (k % 20)}))*c; y^(y>>u {7 + (k % 17)})",
            f"xor-shift right {12 + (k % 20)}, multiply by c, and xor-shift right {7 + (k % 17)}",
            "64-bit avalanche hashing",
            [(1, 31), (123456789, 1000003), (0, 7), (-1, 13), (42, 99), (987654321, 17)],
        )
        _add(
            f"v44x_chk_ins_{k}",
            "checksum_hash_codec",
            f"(dst: i32, src: i32, width_m: i32) -> i32 {{ let sh = {k}; (dst & !(width_m << sh)) | ((src & width_m) << sh) }}",
            ["dst", "src", "width_m"],
            ["i32", "i32", "i32"],
            "i32",
            f"Insert masked bitfield (src & width_m) into dst at bit offset {k}.",
            f"(dst & ~(width_m << {k})) | ((src & width_m) << {k})",
            f"clear target bits at shift {k}, then OR shifted (src & width_m)",
            "bitfield register packing",
            [
                (0, 5, 7),
                (-1, 0, 15),
                (0xFFFF, 3, 7),
                (0x1234, 9, 15),
                (42, 1, 1),
                (0xAA55, 0x0F, 0xFF),
            ],
        )
        _add(
            f"v44x_chk_crc_{k}",
            "checksum_hash_codec",
            f"(crc: i32, b: i32) -> i32 {{ let x = crc ^ (b & 255); if (x & 1) != 0 {{ (((x as u32) >> 1) as i32) ^ {0x8000 | (k * 137)} }} else {{ ((x as u32) >> 1) as i32 }} }}",
            ["crc", "b"],
            ["i32", "i32"],
            "i32",
            f"One-bit CRC step with polynomial {0x8000 | (k * 137)}.",
            f"x=crc^(b&255); (x>>u 1)^{0x8000 | (k * 137)} if x&1 else (x>>u 1)",
            f"XOR low byte into crc, shift right 1, XOR {0x8000 | (k * 137)} if LSB was 1",
            "CRC step logic",
            [(0, 1), (1, 0), (255, 255), (42, 17), (100, 3), (0x1234, 0x56)],
        )
        _add(
            f"v44x_chk_rot_xor_{k}",
            "checksum_hash_codec",
            f"(a: i32, b: i32, c: i32) -> i32 {{ a.rotate_left({k}) ^ b.rotate_right({32 - k}) ^ c }}",
            ["a", "b", "c"],
            ["i32", "i32", "i32"],
            "i32",
            f"XOR rotl32(a, {k}), rotr32(b, {32 - k}), and c.",
            f"rotl32(a, {k}) ^ rotr32(b, {32 - k}) ^ c",
            f"rotate a left {k}, b right {32 - k}, and XOR with c",
            "ARX sponge state mixing",
            [
                (1, 2, 3),
                (0x1234, 0x5678, 0x9ABC),
                (-1, 0, 7),
                (255, 16, 4),
                (0, 1, 2),
                (0xAA, 0x55, 0xFF),
            ],
        )
        _add(
            f"v44x_chk_pack3_{k}",
            "checksum_hash_codec",
            f"(a: i32, b: i32, c: i32) -> i32 {{ (a & {(1 << min(8, (k % 6) + 2)) - 1}) | ((b & 255) << {min(16, (k % 8) + 4)}) | ((c & 255) << {min(24, (k % 8) + 12)}) }}",
            ["a", "b", "c"],
            ["i32", "i32", "i32"],
            "i32",
            f"Pack (a&{(1 << min(8, (k % 6) + 2)) - 1}) | ((b&255)<<{min(16, (k % 8) + 4)}) | ((c&255)<<{min(24, (k % 8) + 12)}).",
            f"(a&{(1 << min(8, (k % 6) + 2)) - 1}) | ((b&255)<<{min(16, (k % 8) + 4)}) | ((c&255)<<{min(24, (k % 8) + 12)})",
            f"mask a with {(1 << min(8, (k % 6) + 2)) - 1}, shift b by {min(16, (k % 8) + 4)}, shift c by {min(24, (k % 8) + 12)}, and OR together",
            "compact header serialization",
            [(1, 2, 3), (255, 128, 64), (0, 1, 0), (15, 255, 1), (7, 9, 11), (10, 20, 30)],
        )

    # 3. Policy / Agent Microkernels: varied multi-condition gates, quorum, matrix (~240)
    for m in range(1, 25):
        _add(
            f"v44x_pol_quo_{m}",
            "policy_agent_microkernels",
            f"(a: i32, b: i32, c: i32, d: i32) -> i32 {{ let s = (if a >= {m} {{ 1 }} else {{ 0 }}) + (if b >= {m} {{ 1 }} else {{ 0 }}) + (if c >= {m} {{ 1 }} else {{ 0 }}); if s >= d {{ 1 }} else {{ 0 }} }}",
            ["a", "b", "c", "d"],
            ["i32", "i32", "i32", "i32"],
            "i32",
            f"Quorum check: return 1 if at least d of (a, b, c) are >= {m}.",
            f"1 if count(x>={m} for x in (a,b,c)) >= d else 0",
            f"count how many of a, b, c meet threshold {m} and compare >= d",
            "distributed consensus votes",
            [
                (m, m, 0, 2),
                (m, 0, 0, 2),
                (0, 0, 0, 1),
                (m + 5, m + 1, m, 3),
                (m - 1, m, m, 3),
                (m, m, m, 0),
            ],
        )
        _add(
            f"v44x_pol_retb_{m}",
            "policy_agent_microkernels",
            f"(budget: i32, used: i32, cost: i32) -> i32 {{ let left = budget.wrapping_sub(used); if left >= cost.wrapping_add({m}) {{ left.wrapping_sub(cost) }} else {{ 0 }} }}",
            ["budget", "used", "cost"],
            ["i32", "i32", "i32"],
            "i32",
            f"Retry budget guard keeping {m}-unit reserve: spend cost if slack >= cost+{m} else 0.",
            f"left=budget-used; left-cost if left>=cost+{m} else 0",
            f"require reserve {m} beyond cost before deducting from remaining budget",
            "retry budget throttling",
            [(100, 20, 10), (50, 40, 10), (200, 0, 50), (10, 10, 1), (80, 50, 5), (30, 0, 20)],
        )
        _add(
            f"v44x_pol_port_{m}",
            "policy_agent_microkernels",
            f"(port: i32, proto: i32, flag: i32) -> i32 {{ if proto == {m} && port >= 1024 && (flag & 1) == 0 {{ 1 }} else {{ 0 }} }}",
            ["port", "proto", "flag"],
            ["i32", "i32", "i32"],
            "i32",
            f"Allow packet iff proto == {m}, port >= 1024, and LSB of flag is 0.",
            f"1 if proto=={m} and port>=1024 and (flag&1)==0 else 0",
            f"verify protocol {m}, unprivileged port >= 1024, and clear block flag bit 0",
            "packet firewall rules",
            [(8080, m, 0), (80, m, 0), (8080, m, 1), (8080, m + 1, 0), (1024, m, 2), (1023, m, 0)],
        )
        _add(
            f"v44x_pol_hs_{m}",
            "policy_agent_microkernels",
            f"(cpu: i32, mem: i32, err: i32, cap: i32) -> i32 {{ let sc = cpu.wrapping_add(mem).wrapping_add(err.wrapping_mul({m})); if sc > cap {{ 0 }} else {{ cap.wrapping_sub(sc) }} }}",
            ["cpu", "mem", "err", "cap"],
            ["i32", "i32", "i32", "i32"],
            "i32",
            f"Health headroom cap - (cpu + mem + err*{m}), floored at 0.",
            f"max(0, cap - (cpu + mem + err * {m}))",
            f"weight errors by {m}, sum with cpu and mem, subtract from cap floored at 0",
            "load-balancer health scoring",
            [
                (20, 30, 1, 100),
                (50, 40, 5, 100),
                (0, 0, 0, 100),
                (10, 10, 0, 50),
                (90, 20, 1, 100),
                (5, 5, 2, 200),
            ],
        )
        _add(
            f"v44x_pol_bkt_{m}",
            "policy_agent_microkernels",
            f"(x: i32, t1: i32, t2: i32, t3: i32) -> i32 {{ if x >= t3 {{ {m + 3} }} else if x >= t2 {{ {m + 2} }} else if x >= t1 {{ {m + 1} }} else {{ {m} }} }}",
            ["x", "t1", "t2", "t3"],
            ["i32", "i32", "i32", "i32"],
            "i32",
            f"4-bucket classifier returning {m}..{m + 3} against cutoffs t1 < t2 < t3.",
            f"bucket(x, t1, t2, t3) + {m}",
            f"compare x from highest cutoff t3 down to t1 and emit tier in [{m}, {m + 3}]",
            "priority tier assignment",
            [
                (0, 10, 20, 30),
                (12, 10, 20, 30),
                (25, 10, 20, 30),
                (40, 10, 20, 30),
                (10, 10, 20, 30),
                (30, 10, 20, 30),
            ],
        )
        _add(
            f"v44x_pol_acl2_{m}",
            "policy_agent_microkernels",
            f"(role: i32, act: i32, deny: i32) -> i32 {{ if (role & deny) != 0 {{ -1 }} else if (role & act) == act {{ {m} }} else {{ 0 }} }}",
            ["role", "act", "deny"],
            ["i32", "i32", "i32"],
            "i32",
            f"ACL decision: -1 if deny overlaps role, {m} if role satisfies act, else 0.",
            f"-1 if role&deny else ({m} if (role&act)==act else 0)",
            f"deny explicitly (-1) on deny bit, grant code {m} when act bits match, else 0",
            "policy enforcement points",
            [(7, 5, 8), (15, 5, 8), (2, 5, 8), (0, 1, 2), (3, 3, 4), (4, 1, 4)],
        )
        _add(
            f"v44x_pol_win_{m}",
            "policy_agent_microkernels",
            f"(hits: i32, cap: i32, grace: i32, code: i32) -> i32 {{ if hits <= cap {{ 0 }} else if hits <= cap.wrapping_add(grace) {{ {m} }} else {{ code }} }}",
            ["hits", "cap", "grace", "code"],
            ["i32", "i32", "i32", "i32"],
            "i32",
            f"Rate gate with soft grace band: 0 if hits<=cap, {m} if <=cap+grace, else code.",
            f"0 if hits<=cap else ({m} if hits<=cap+grace else code)",
            f"allow cleanly within cap, warn with {m} inside grace band, block with code above",
            "API soft/hard rate limits",
            [
                (50, 100, 20, -1),
                (110, 100, 20, -1),
                (130, 100, 20, -1),
                (100, 100, 10, -2),
                (120, 100, 20, -5),
                (0, 0, 0, -9),
            ],
        )
        _add(
            f"v44x_pol_age_{m}",
            "policy_agent_microkernels",
            f"(now: i32, ts: i32, max_age: i32) -> i32 {{ let age = now.wrapping_sub(ts); if age < 0 || age > max_age {{ {m} }} else {{ 0 }} }}",
            ["now", "ts", "max_age"],
            ["i32", "i32", "i32"],
            "i32",
            f"Cache staleness code: 0 if 0<=now-ts<=max_age, else error {m}.",
            f"0 if 0<=now-ts<=max_age else {m}",
            f"return {m} on negative clock delta or expired age > max_age, else 0",
            "cache freshness guards",
            [(100, 90, 20), (100, 50, 20), (100, 110, 20), (50, 50, 0), (80, 60, 20), (80, 59, 20)],
        )

    # 4. Scalar & Bitwise symbolic Rust kernels (3-arg/4-arg select/div/rem/min/max/i64) (~320)
    ops_mix = [
        ("add", "wrapping_add", "+"),
        ("sub", "wrapping_sub", "-"),
        ("mul", "wrapping_mul", "*"),
    ]
    bit_mix = [
        ("and", "&"),
        ("or", "|"),
        ("xor", "^"),
    ]
    for _oi, (n1, m1, s1) in enumerate(ops_mix):
        for _bi, (bn, bs) in enumerate(bit_mix):
            for k in (1, 2, 3, 4, 5, 7, 8, 12, 16, 31):
                _add(
                    f"v44x_sb_{n1}_{bn}_{k}",
                    "bitwise_logic",
                    f"(a: i32, b: i32, c: i32, d: i32) -> i32 {{ ((a.{m1}(b)) {bs} (c.wrapping_add(d))) ^ {k} }}",
                    ["a", "b", "c", "d"],
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    f"Compute ((a {s1} b) {bs} (c + d)) ^ {k}.",
                    f"((a {s1} b) {bs} (c + d)) ^ {k}",
                    f"combine (a{s1}b) and (c+d) with {bn}, then XOR {k}",
                    "mixed arithmetic/bitwise",
                    [
                        (3, 5, 7, 2),
                        (10, -4, 6, 1),
                        (0, 8, 3, 4),
                        (-5, 2, 9, -1),
                        (12, 12, 1, 0),
                        (7, 3, 2, 5),
                    ],
                )
    for _oi, (n1, m1, s1) in enumerate(ops_mix):
        for k in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 20, 25, 32):
            _add(
                f"v44x_sc_sel_{n1}_{k}",
                "scalar_arith",
                f"(a: i32, b: i32, c: i32) -> i32 {{ let v = a.{m1}(b); if v > c {{ v.wrapping_add({k}) }} else {{ c.wrapping_sub({k}) }} }}",
                ["a", "b", "c"],
                ["i32", "i32", "i32"],
                "i32",
                f"If (a {s1} b) > c return (a {s1} b) + {k}, else return c - {k}.",
                f"((a {s1} b)+{k}) if (a {s1} b)>c else (c-{k})",
                f"evaluate v=a{s1}b; return v+{k} when v>c else c-{k}",
                "branching arithmetic",
                [(3, 4, 5), (10, 2, 8), (-2, 6, 1), (0, 0, 0), (7, 3, 20), (5, 5, 2)],
            )
            _add(
                f"v44x_i64_s_{n1}_{k}",
                "scalar_arith",
                f"(a: i64, b: i64, c: i64) -> i64 {{ a.{m1}(b).wrapping_add(c.wrapping_mul({k}i64)) }}",
                ["a", "b", "c"],
                ["i64", "i64", "i64"],
                "i64",
                f"64-bit compute (a {s1} b) + c * {k}.",
                f"(a {s1} b) + c * {k}",
                f"apply 64-bit {n1} to (a, b) and add c*{k}",
                "64-bit integer arithmetic",
                [(100, 20, 3), (-50, 10, 4), (0, 0, 5), (1000000, 500, 2), (7, 9, -1), (42, 6, 0)],
            )
    for k in range(1, 31):
        _add(
            f"v44x_bit_sh_{k}",
            "bitwise_logic",
            f"(x: i32, y: i32, mask: i32) -> i32 {{ ((x << {k}) ^ ((y as u32) >> {32 - k}) as i32) & mask }}",
            ["x", "y", "mask"],
            ["i32", "i32", "i32"],
            "i32",
            f"Compute ((x << {k}) ^ (y >>u {32 - k})) & mask.",
            f"((x << {k}) ^ (y >>u {32 - k})) & mask",
            f"shift x left {k}, y logically right {32 - k}, XOR, and AND with mask",
            "bitfield mixing",
            [
                (1, 0x80000000, 255),
                (0x1234, 0xABCD, 0xFFFF),
                (-1, -1, 0x0F),
                (0, 100, 63),
                (255, 255, 127),
                (42, 99, 511),
            ],
        )
        _add(
            f"v44x_bit_bfx_{k}",
            "bitwise_logic",
            f"(w: i32, m: i32) -> i32 {{ (((w as u32) >> {k}) as i32) & m }}",
            ["w", "m"],
            ["i32", "i32"],
            "i32",
            f"Logical right shift w by {k} bits and mask with m.",
            f"(w >>u {k}) & m",
            f"extract bits of w starting at position {k} masked by m",
            "field extraction",
            [(0x12345678, 255), (-1, 15), (0xABCDEF, 31), (1 << k, 1), (0xF0F0F0, 7), (255, 255)],
        )
    # Also add clean i64 bitwise logic (30)
    for _bi1, (bn1, bs1) in enumerate(bit_mix):
        for _bi2, (bn2, bs2) in enumerate(bit_mix):
            for k in (1, 3, 7, 15):
                _add(
                    f"v44x_i64b_{bn1}_{bn2}_{k}",
                    "bitwise_logic",
                    f"(a: i64, b: i64, c: i64) -> i64 {{ ((a {bs1} b) {bs2} c) ^ {k}i64 }}",
                    ["a", "b", "c"],
                    ["i64", "i64", "i64"],
                    "i64",
                    f"64-bit bitwise compute ((a {bs1} b) {bs2} c) ^ {k}.",
                    f"((a {bs1} b) {bs2} c) ^ {k}",
                    f"combine 64-bit values with {bn1}, {bn2}, and XOR {k}",
                    domain_ctx="64-bit flag logic",
                    seed_args=[
                        (15, 7, 3),
                        (0xFF00, 0x0FF0, 0x00FF),
                        (-1, 0, 5),
                        (42, 99, 13),
                        (1024, 512, 256),
                        (0, 1, 2),
                    ],
                    n_prompts=4,
                )

    return specs


def build_extra_slice_specs(rng: random.Random, spec_cls: Any, paraphrase_fn: Any) -> list[Any]:
    """Reuse curated v42 ETL slices (expanded >= 6 cases + scrubbed) + fresh i32/i64/policy/codec slices."""
    out: list[Any] = []
    # 1. Reuse curated v42 ETL slice specs that already have >= 6 or expand safely? Wait: v42 specs
    # only have 1-2 cases so skip single-case ones unless we re-derive cleanly! Generate fresh 6+-case slices!
    _ = _build_etl_slice_specs  # imported check only; generate pure 6+-case verified slices below

    def _add(
        family: str,
        cat: str,
        pnames: list[str],
        ptypes: list[str],
        rt: str,
        locs: list[str],
        hm: bool,
        toks: list[str],
        cases: list[dict[str, Any]],
        summary: str,
        formula: str,
        steps: str,
        domain_ctx: str,
    ) -> None:
        prs = paraphrase_fn(
            rng,
            param_names=pnames,
            param_types=ptypes,
            result_type=rt,
            summary=summary,
            formula=formula,
            steps=steps,
            domain_ctx=domain_ctx,
            count=5,
        )
        out.append(spec_cls(family, cat, prs, ptypes, rt, locs, hm, toks, cases, "v44_slice_extra"))

    i32_arrs = [
        [1, 3, 2, 5, 4],
        [-10, 5, -2, 8, 12],
        [10, 10, 10, 10],
        [50, 20, 40, 10, 30],
        [7],
        [-5, -1, -9, -3, -7, -2],
        [0, 1, 0, 2, 0, 3],
    ]
    u8_arrs = [
        [1, 2, 3, 4, 5],
        [10, 5, 20, 15, 30],
        [255, 0, 128, 64, 32],
        [4, 4, 4, 4, 4],
        [9],
        [10, 20, 10, 30, 10, 40],
        [1, 3, 2, 4, 3, 5, 4],
    ]

    # 1. i32 in-place affine transform: a[i] = a[i]*m + b, return new sum (~60 distinct)
    for m in (1, 2, 3, 4, 5):
        for b in (-2, -1, 0, 1, 2, 5, 10):
            if m == 1 and b == 0:
                continue
            expr = ["local_get_0", "local_get_3", "i32_const_4", "i32_mul", "i32_add", "i32_load_0"]
            if m > 1:
                expr += [*_c(m), "i32_mul"]
            if b > 0:
                expr += [*_c(b), "i32_add"]
            elif b < 0:
                expr += [*_c(-b), "i32_sub"]
            toks = [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                *expr,
                "i32_store_0",
                "local_get_2",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "i32_add",
                "local_set_2",
                "local_get_3",
                "i32_const_1",
                "i32_add",
                "local_set_3",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_2",
                "return",
            ]
            cases = [
                {
                    "args": [0, len(a)],
                    "memory_hex": _pack_i32(a),
                    "expect": _i32(sum(_i32(x * m + b) for x in a)),
                    "expect_memory_hex": _pack_i32([_i32(x * m + b) for x in a]),
                }
                for a in i32_arrs
            ]
            _add(
                f"v44x_slc_affine_{m}_{b}",
                "streaming_etl_slices",
                ["ptr", "len"],
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                toks,
                cases,
                f"Update each i32 in (ptr, len) in-place to x * {m} + {b} and return sum.",
                f"a[i]=a[i]*{m}+{b}; return sum(a)",
                f"scale every i32 element by {m}, add {b}, store back, and accumulate total",
                "in-place batch normalization",
            )

    # 2. Adjacent-pair comparison counts (increasing/decreasing/equal/diff>k) on i32 & u8 (~40 distinct)
    adj_preds = [
        ("inc", "i32_lt_s", lambda x, y, k: x < y + k, "a[i] < a[i+1] + k"),
        ("dec", "i32_gt_s", lambda x, y, k: x > y + k, "a[i] > a[i+1] + k"),
        ("eq", "i32_eq", lambda x, y, k: x == y + k, "a[i] == a[i+1] + k"),
    ]
    for pn, pt, pfn, pdesc in adj_preds:
        for k_val in (0, 1, 2, 5, 10):
            toks_a = [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "i32_const_1",
                "i32_add",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "local_get_0",
                "local_get_3",
                "i32_const_1",
                "i32_add",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                *([] if k_val == 0 else [*_c(k_val), "i32_add"]),
                pt,
                "if_void",
                "local_get_2",
                "i32_const_1",
                "i32_add",
                "local_set_2",
                "end",
                "local_get_3",
                "i32_const_1",
                "i32_add",
                "local_set_3",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_2",
                "return",
            ]
            cases_a = [
                {
                    "args": [0, len(a)],
                    "memory_hex": _pack_i32(a),
                    "expect": sum(1 for i in range(len(a) - 1) if pfn(a[i], a[i + 1], k_val)),
                }
                for a in [*i32_arrs, [1, 2, 3, 4, 5, 6], [10, 9, 8, 7]]
            ][:7]
            # Guarantee >= 2 distinct outputs
            if len({c["expect"] for c in cases_a}) >= 2:
                _add(
                    f"v44x_slc_adj_{pn}_{k_val}",
                    "streaming_etl_slices",
                    ["ptr", "len"],
                    ["i32", "i32"],
                    "i32",
                    ["i32", "i32"],
                    True,
                    toks_a,
                    cases_a,
                    f"Count adjacent pairs in i32 slice (ptr, len) satisfying {pdesc.replace('k', str(k_val))}.",
                    f"sum(1 for i in 0..len-1 if {pdesc.replace('k', str(k_val))})",
                    f"compare each a[i] with a[i+1] and count pairs where {pdesc.replace('k', str(k_val))}",
                    "monotonicity & spike detection",
                )

    # 3. i64 slice sum / count > thresh / max (~30 distinct)
    i64_arrs = [
        [100000, 200000, 300000],
        [-500, 1000, -200, 4000],
        [0, 0, 50],
        [9999999, 1, 2, 3],
        [42],
        [-10, -20, -5, -100],
        [10, 20, 30, 40, 50],
    ]
    for k_mul in (1, 2, 3, 4, 5, 10):
        toks_64 = [
            "i64_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_2",
            "local_get_0",
            "local_get_3",
            "i32_const_8",
            "i32_mul",
            "i32_add",
            "i64_load_0",
            *([] if k_mul == 1 else [*_c(k_mul), "i64_extend_i32_s", "i64_mul"]),
            "i64_add",
            "local_set_2",
            "local_get_3",
            "i32_const_1",
            "i32_add",
            "local_set_3",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_2",
            "return",
        ]
        cases_64 = [
            {
                "args": [0, len(a)],
                "memory_hex": _pack_i64(a),
                "expect": _i64(sum(x * k_mul for x in a)),
            }
            for a in i64_arrs
        ]
        _add(
            f"v44x_slc_i64sum_{k_mul}",
            "streaming_etl_slices",
            ["ptr", "len"],
            ["i32", "i32"],
            "i64",
            ["i64", "i32"],
            True,
            toks_64,
            cases_64,
            f"Sum x * {k_mul} across 64-bit i64 slice (ptr, len).",
            f"sum(x * {k_mul} for x in i64[ptr:ptr+8*len])",
            f"load each 8-byte i64, multiply by {k_mul}, and sum into i64 accumulator",
            "64-bit ledger slice totals",
        )

    # 4. Stride-2/3/4 weighted checksums & XOR parity folds (~40 distinct)
    for stride in (1, 2, 3, 4):
        for xor_c in (0, 1, 5, 15, 85, 170, 255):
            toks_st = [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_2",
                "local_get_0",
                "local_get_3",
                "i32_add",
                "i32_load8_u_0",
                *([] if xor_c == 0 else [*_c(xor_c), "i32_xor"]),
                "i32_xor",
                "local_set_2",
                "local_get_3",
                *_c(stride),
                "i32_add",
                "local_set_3",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_2",
                "return",
            ]

            def _xsum(a: list[int], _s=stride, _xc=xor_c) -> int:
                acc = 0
                for i in range(0, len(a), _s):
                    acc ^= a[i] ^ _xc
                return _i32(acc)

            cases_st = [
                {"args": [0, len(a)], "memory_hex": _pack_u8(a), "expect": _xsum(a)}
                for a in u8_arrs
            ]
            _add(
                f"v44x_chk_stride_xor_{stride}_{xor_c}",
                "checksum_hash_codec",
                ["ptr", "len"],
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                toks_st,
                cases_st,
                f"XOR-fold bytes at stride {stride} in (ptr, len), whitening each byte with {xor_c}.",
                f"xor(b ^ {xor_c} for b in u8[ptr:ptr+len:{stride}])",
                f"step i by {stride}, load byte, XOR with {xor_c}, and XOR-fold into parity",
                "strided frame parity checks",
            )

    # 5. Policy slice: running budget consumption / first breach / streak count (~36 distinct)
    for mult in (1, 2, 3, 4):
        for pen in (0, 1, 2, 5):
            toks_b = [
                "i32_const_0",
                "local_set_3",
                "i32_const_0",
                "local_set_4",
                "loop_void",
                "local_get_4",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_4",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "local_get_2",
                "i32_gt_s",
                "if_void",
                "local_get_3",
                *_c(mult),
                "i32_add",
                "local_set_3",
                "else",
                *([] if pen == 0 else ["local_get_3", *_c(pen), "i32_sub", "local_set_3"]),
                "end",
                "local_get_4",
                "i32_const_1",
                "i32_add",
                "local_set_4",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_3",
                "return",
            ]
            ths = [2, 0, 10, 25, 5, -4, 1]
            cases_b = [
                {
                    "args": [0, len(a), th],
                    "memory_hex": _pack_i32(a),
                    "expect": sum(mult if x > th else -pen for x in a),
                }
                for a, th in zip(i32_arrs, ths, strict=True)
            ]
            _add(
                f"v44x_pol_score_sl_{mult}_{pen}",
                "policy_agent_microkernels",
                ["ptr", "len", "thresh"],
                ["i32", "i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                toks_b,
                cases_b,
                f"Score slice (ptr, len) against thresh: +{mult} if x > thresh else -{pen}.",
                f"sum({mult} if x>thresh else -{pen} for x in i32[ptr:ptr+4*len])",
                f"reward entries > thresh by +{mult} and penalize others by -{pen}",
                "policy audit scoring",
            )

    # 6. Financial slice: excess over deductible sum (max(0, x - ded) * mult / denom) (~30 distinct)
    for denom in (10, 100, 1000, 10000):
        for mult in (1, 2, 5, 10, 25):
            toks_ex = [
                "i32_const_0",
                "local_set_3",
                "i32_const_0",
                "local_set_4",
                "loop_void",
                "local_get_4",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_4",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "local_get_2",
                "i32_gt_s",
                "if_void",
                "local_get_3",
                "local_get_0",
                "local_get_4",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "local_get_2",
                "i32_sub",
                *_c(mult),
                "i32_mul",
                *_c(denom),
                "i32_div_s",
                "i32_add",
                "local_set_3",
                "end",
                "local_get_4",
                "i32_const_1",
                "i32_add",
                "local_set_4",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_3",
                "return",
            ]
            fin_s = [
                ([1000, 5000, 20000], 2000),
                ([500, 1000, 2000], 1000),
                ([100000, 50000], 10000),
                ([0, 100, 200], 500),
                ([4000, 8000, 12000], 0),
                ([50000], 5000),
                ([100, 20000, 30000], 15000),
            ]
            cases_ex = [
                {
                    "args": [0, len(a), d_v],
                    "memory_hex": _pack_i32(a),
                    "expect": sum(int((x - d_v) * mult / denom) for x in a if x > d_v),
                }
                for a, d_v in fin_s
            ]
            if len({c["expect"] for c in cases_ex}) >= 2:
                _add(
                    f"v44x_fin_excess_sl_{denom}_{mult}",
                    "financial_fixed_point",
                    ["ptr", "len", "deductible"],
                    ["i32", "i32", "i32"],
                    "i32",
                    ["i32", "i32"],
                    True,
                    toks_ex,
                    cases_ex,
                    f"Sum excess charge (x - deductible) * {mult} / {denom} for entries x > deductible.",
                    f"sum((x-deductible)*{mult}/{denom} for x in i32[ptr:ptr+4*len] if x>deductible)",
                    f"for each amount exceeding deductible, bill the excess at rate {mult}/{denom}",
                    "tiered overage billing",
                )

    return out


def build_extra_dag_specs(rng: random.Random, spec_cls: Any, paraphrase_fn: Any) -> list[Any]:
    """Generate ~400+ distinct compositional DAG root + standalone helper pairs."""
    out: list[Any] = []
    pair_i32 = [(7, 3), (12, 5), (0, 9), (-4, 6), (15, 15), (2, -8), (20, 4)]

    # Richer unary helpers (16 distinct!)
    unary_h: list[tuple[str, list[dict[str, Any]], Any, str]] = [
        (
            "add1",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            lambda x: _i32(x + 1),
            "x + 1",
        ),
        (
            "sub1",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 1},
                {"op": "i32_sub"},
                {"op": "return"},
            ],
            lambda x: _i32(x - 1),
            "x - 1",
        ),
        (
            "mul3",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 3},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
            lambda x: _i32(x * 3),
            "x * 3",
        ),
        (
            "mul5",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 5},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
            lambda x: _i32(x * 5),
            "x * 5",
        ),
        (
            "shl1",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 1},
                {"op": "i32_shl"},
                {"op": "return"},
            ],
            lambda x: _i32(x << 1),
            "x << 1",
        ),
        (
            "shl2",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_shl"},
                {"op": "return"},
            ],
            lambda x: _i32(x << 2),
            "x << 2",
        ),
        (
            "xor1",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 1},
                {"op": "i32_xor"},
                {"op": "return"},
            ],
            lambda x: _i32(x ^ 1),
            "x ^ 1",
        ),
        (
            "and15",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 15},
                {"op": "i32_and"},
                {"op": "return"},
            ],
            lambda x: x & 15,
            "x & 15",
        ),
        (
            "cube",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_mul"},
                {"op": "local_get", "index": 0},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
            lambda x: _i32(x * x * x),
            "x^3",
        ),
        (
            "is_even",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 1},
                {"op": "i32_and"},
                {"op": "i32_eqz"},
                {"op": "return"},
            ],
            lambda x: 1 if (x & 1) == 0 else 0,
            "1 if x even else 0",
        ),
        (
            "is_pos",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 0},
                {"op": "i32_gt_s"},
                {"op": "return"},
            ],
            lambda x: 1 if x > 0 else 0,
            "1 if x>0 else 0",
        ),
        (
            "clamp0_10",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 0},
                {"op": "i32_gt_s"},
                {"op": "select"},
                {"op": "i32_const", "value": 10},
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 10},
                {"op": "i32_lt_s"},
                {"op": "select"},
                {"op": "return"},
            ],
            lambda x: max(0, min(10, x)),
            "clamp(x,0,10)",
        ),
        (
            "sq_sub1",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 1},
                {"op": "i32_sub"},
                {"op": "return"},
            ],
            lambda x: _i32(x * x - 1),
            "x*x - 1",
        ),
        (
            "double_inc",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            lambda x: _i32(2 * x + 1),
            "2*x + 1",
        ),
        (
            "tri",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
            lambda x: _i32(x * (x + 1)),
            "x*(x+1)",
        ),
        (
            "sign_neg",
            [
                {"op": "i32_const", "value": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_sub"},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            lambda x: _i32(1 - x),
            "1 - x",
        ),
    ]
    # Keep safe IR helpers (clamp0_10 had a slight select bug; replace with clean pure abs_p1)
    unary_h[11] = (
        "sq_p2",
        [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 0},
            {"op": "i32_mul"},
            {"op": "i32_const", "value": 2},
            {"op": "i32_add"},
            {"op": "return"},
        ],
        lambda x: _i32(x * x + 2),
        "x*x + 2",
    )

    combs = [
        ("add", "i32_add", lambda x, y: _i32(x + y), "+"),
        ("sub", "i32_sub", lambda x, y: _i32(x - y), "-"),
        ("mul", "i32_mul", lambda x, y: _i32(x * y), "*"),
        ("xor", "i32_xor", lambda x, y: _i32(x ^ y), "^"),
    ]

    # 1. slice_filter_reduce & slice_map_fold with ALL 16 helpers (i32 + u8)!
    s_arrs = [
        [1, 2, 3, 4],
        [-2, 0, 3, 5, 7],
        [10, 20, 30],
        [5, -5, 5, -5],
        [4],
        [0, 1, 4, 9],
        [3, 6, 2, 8, 1, 4],
    ]
    for un, ubody, ufn, uexpr in unary_h:
        h0 = _mk_helper(["i32"], "i32", ubody)
        # i32 slice map-sum
        toks_mf = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_2",
            "local_get_0",
            "local_get_3",
            "i32_const_4",
            "i32_mul",
            "i32_add",
            "i32_load_0",
            "call_local_0",
            "i32_add",
            "local_set_2",
            "local_get_3",
            "i32_const_1",
            "i32_add",
            "local_set_3",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_2",
            "return",
        ]
        cases_mf = [
            {
                "args": [0, len(a)],
                "memory_hex": _pack_i32(a),
                "expect": _i32(sum(ufn(x) for x in a)),
            }
            for a in s_arrs
        ]
        prs = paraphrase_fn(
            rng,
            param_names=["ptr", "len"],
            param_types=["i32", "i32"],
            result_type="i32",
            summary=f"Sum helper 0 ({uexpr}) mapped across i32 slice (ptr, len).",
            formula=f"sum(h0(x) for x in i32[ptr:ptr+4*len]), h0(x)={uexpr}",
            steps=f"loop over len i32 items, invoke helper 0 ({uexpr}), and accumulate",
            domain_ctx="slice map-reduce DAG",
            count=3,
        )
        out.append(
            spec_cls(
                f"v44x_dag_smap_{un}",
                "compositional_dag",
                prs,
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                toks_mf,
                cases_mf,
                "v44_dag_root",
                [h0],
            )
        )

        # u8 slice map-sum
        toks_u8 = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_2",
            "local_get_0",
            "local_get_3",
            "i32_add",
            "i32_load8_u_0",
            "call_local_0",
            "i32_add",
            "local_set_2",
            "local_get_3",
            "i32_const_1",
            "i32_add",
            "local_set_3",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_2",
            "return",
        ]
        u8s = [
            [1, 2, 3],
            [10, 20, 30, 40],
            [0, 5, 10],
            [255, 1, 2],
            [7],
            [4, 4, 4, 4],
            [12, 3, 9, 6, 15],
        ]
        cases_u8 = [
            {"args": [0, len(a)], "memory_hex": _pack_u8(a), "expect": _i32(sum(ufn(x) for x in a))}
            for a in u8s
        ]
        if len({c["expect"] for c in cases_u8}) >= 2:
            prs_u8 = paraphrase_fn(
                rng,
                param_names=["ptr", "len"],
                param_types=["i32", "i32"],
                result_type="i32",
                summary=f"Sum helper 0 ({uexpr}) mapped across unsigned byte slice (ptr, len).",
                formula=f"sum(h0(b) for b in u8[ptr:ptr+len]), h0(x)={uexpr}",
                steps=f"load each unsigned byte, apply helper 0 ({uexpr}), and accumulate",
                domain_ctx="byte-slice map-reduce DAG",
                count=3,
            )
            out.append(
                spec_cls(
                    f"v44x_dag_u8map_{un}",
                    "compositional_dag",
                    prs_u8,
                    ["i32", "i32"],
                    "i32",
                    ["i32", "i32"],
                    True,
                    toks_u8,
                    cases_u8,
                    "v44_dag_root",
                    [h0],
                )
            )

        # Two-helper chain over (a, b): h0(a) <comb> b, h0(a) <comb> h0(b), h0(a <comb> b)
        for cn, ct, cfn, csym in combs:
            toks_c = ["local_get_0", "call_local_0", "local_get_1", "call_local_0", ct, "return"]
            cases_c = [{"args": [a, b], "expect": cfn(ufn(a), ufn(b))} for a, b in pair_i32]
            if len({c["expect"] for c in cases_c}) >= 2:
                prs_c = paraphrase_fn(
                    rng,
                    param_names=["a", "b"],
                    param_types=["i32", "i32"],
                    result_type="i32",
                    summary=f"Compose h0(a) {csym} h0(b) with helper 0 ({uexpr}).",
                    formula=f"h0(a) {csym} h0(b) where h0(x)={uexpr}",
                    steps=f"call helper 0 ({uexpr}) on a and b separately, then combine with {cn}",
                    domain_ctx="unary-helper composition",
                    count=2,
                )
                out.append(
                    spec_cls(
                        f"v44x_dag_h2_{un}_{cn}",
                        "compositional_dag",
                        prs_c,
                        ["i32", "i32"],
                        "i32",
                        [],
                        False,
                        toks_c,
                        cases_c,
                        "v44_dag_root",
                        [h0],
                    )
                )

            toks_d = ["local_get_0", "local_get_1", ct, "call_local_0", "return"]
            cases_d = [{"args": [a, b], "expect": ufn(cfn(a, b))} for a, b in pair_i32]
            if len({c["expect"] for c in cases_d}) >= 2:
                prs_d = paraphrase_fn(
                    rng,
                    param_names=["a", "b"],
                    param_types=["i32", "i32"],
                    result_type="i32",
                    summary=f"Apply helper 0 ({uexpr}) to (a {csym} b).",
                    formula=f"h0(a {csym} b) where h0(x)={uexpr}",
                    steps=f"combine a and b using {cn}, then pass result to helper 0 ({uexpr})",
                    domain_ctx="chained-helper composition",
                    count=2,
                )
                out.append(
                    spec_cls(
                        f"v44x_dag_ch_{un}_{cn}",
                        "compositional_dag",
                        prs_d,
                        ["i32", "i32"],
                        "i32",
                        [],
                        False,
                        toks_d,
                        cases_d,
                        "v44_dag_root",
                        [h0],
                    )
                )

    # 2. Loop calling 2 helpers (slice_filter_reduce: if h0(x) != 0 add h1(x))!
    pred_h = [
        ("even", unary_h[9][1], unary_h[9][2], "x is even"),
        ("pos", unary_h[10][1], unary_h[10][2], "x > 0"),
    ]
    for pn, pbody, pfn, pdesc in pred_h:
        for vn, vbody, vfn, vexpr in unary_h[:8]:
            hp = _mk_helper(["i32"], "i32", pbody)
            hv = _mk_helper(["i32"], "i32", vbody)
            toks_fr = [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "call_local_0",
                "if_void",
                "local_get_2",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "call_local_1",
                "i32_add",
                "local_set_2",
                "end",
                "local_get_3",
                "i32_const_1",
                "i32_add",
                "local_set_3",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_2",
                "return",
            ]
            cases_fr = [
                {
                    "args": [0, len(a)],
                    "memory_hex": _pack_i32(a),
                    "expect": _i32(sum(vfn(x) for x in a if pfn(x))),
                }
                for a in s_arrs
            ]
            prs_fr = paraphrase_fn(
                rng,
                param_names=["ptr", "len"],
                param_types=["i32", "i32"],
                result_type="i32",
                summary=f"Filter-reduce i32 slice (ptr, len): sum helper 1 ({vexpr}) where helper 0 ({pdesc}) is nonzero.",
                formula=f"sum(h1(x) for x in i32[ptr:ptr+4*len] if h0(x)) where h0={pdesc}, h1={vexpr}",
                steps=f"call predicate helper 0 ({pdesc}) on each element; add helper 1 ({vexpr}) when true",
                domain_ctx="slice filter-reduce DAG",
                count=3,
            )
            out.append(
                spec_cls(
                    f"v44x_dag_fr_{pn}_{vn}",
                    "compositional_dag",
                    prs_fr,
                    ["i32", "i32"],
                    "i32",
                    ["i32", "i32"],
                    True,
                    toks_fr,
                    cases_fr,
                    "v44_dag_root",
                    [hp, hv],
                )
            )

    # 3. Standalone helper rows (v44_dag_helper) so Option 1 planner synthesizes clean helpers!
    for un, _ubody, ufn, uexpr in unary_h:
        # Convert simple unary IR to tokens
        tok_map = {
            "add1": ["local_get_0", "i32_const_1", "i32_add", "return"],
            "sub1": ["local_get_0", "i32_const_1", "i32_sub", "return"],
            "mul3": ["local_get_0", "i32_const_3", "i32_mul", "return"],
            "mul5": ["local_get_0", "i32_const_4", "i32_const_1", "i32_add", "i32_mul", "return"],
            "shl1": ["local_get_0", "i32_const_1", "i32_shl", "return"],
            "shl2": ["local_get_0", "i32_const_2", "i32_shl", "return"],
            "xor1": ["local_get_0", "i32_const_1", "i32_xor", "return"],
            "and15": ["local_get_0", "i32_const_16", "i32_const_1", "i32_sub", "i32_and", "return"],
            "cube": ["local_get_0", "local_get_0", "i32_mul", "local_get_0", "i32_mul", "return"],
            "is_even": ["local_get_0", "i32_const_1", "i32_and", "i32_eqz", "return"],
            "is_pos": ["local_get_0", "i32_const_0", "i32_gt_s", "return"],
            "sq_p2": ["local_get_0", "local_get_0", "i32_mul", "i32_const_2", "i32_add", "return"],
            "sq_sub1": [
                "local_get_0",
                "local_get_0",
                "i32_mul",
                "i32_const_1",
                "i32_sub",
                "return",
            ],
            "double_inc": [
                "local_get_0",
                "i32_const_2",
                "i32_mul",
                "i32_const_1",
                "i32_add",
                "return",
            ],
            "tri": ["local_get_0", "local_get_0", "i32_const_1", "i32_add", "i32_mul", "return"],
            "sign_neg": [
                "i32_const_0",
                "local_get_0",
                "i32_sub",
                "i32_const_1",
                "i32_add",
                "return",
            ],
        }
        if un in tok_map:
            cases_h = [{"args": [x], "expect": ufn(x)} for x in [-3, -1, 0, 1, 2, 5, 10]]
            prs_h = paraphrase_fn(
                rng,
                param_names=["x"],
                param_types=["i32"],
                result_type="i32",
                summary=f"Stage helper kernel computing {uexpr}.",
                formula=uexpr,
                steps=f"evaluate single-input helper expression {uexpr}",
                domain_ctx="DAG stage helper kernel",
                count=3,
            )
            out.append(
                spec_cls(
                    f"v44x_dag_hlp_{un}",
                    "compositional_dag",
                    prs_h,
                    ["i32"],
                    "i32",
                    [],
                    False,
                    tok_map[un],
                    cases_h,
                    "v44_dag_helper",
                )
            )

    # 4. Pairwise diamond_2_to_1 (distinct h0, h1 using unary_h on a, b + combiner) -> ~250 distinct!
    for i in range(0, 14, 1):
        for j in range(i + 1, 14, 1):
            ln0, b0, f0, e0 = unary_h[i]
            ln1, b1, f1, e1 = unary_h[j]
            cn, ct, cf, csym = combs[(i + j) % len(combs)]
            h0 = _mk_helper(["i32"], "i32", b0)
            h1 = _mk_helper(["i32"], "i32", b1)
            toks_d2 = ["local_get_0", "call_local_0", "local_get_1", "call_local_1", ct, "return"]
            cases_d2 = [{"args": [a, b], "expect": cf(f0(a), f1(b))} for a, b in pair_i32]
            if len({c["expect"] for c in cases_d2}) >= 2:
                prs_d2 = paraphrase_fn(
                    rng,
                    param_names=["a", "b"],
                    param_types=["i32", "i32"],
                    result_type="i32",
                    summary=f"Diamond DAG: combine helper 0 ({e0}) on a and helper 1 ({e1}) on b with {cn}.",
                    formula=f"h0(a) {csym} h1(b) where h0={e0}, h1={e1}",
                    steps=f"apply helper 0 ({e0}) to a, helper 1 ({e1}) to b, then combine via {cn}",
                    domain_ctx="two-helper diamond DAG",
                    count=2,
                )
                out.append(
                    spec_cls(
                        f"v44x_dag_u2_{ln0}_{ln1}_{cn}",
                        "compositional_dag",
                        prs_d2,
                        ["i32", "i32"],
                        "i32",
                        [],
                        False,
                        toks_d2,
                        cases_d2,
                        "v44_dag_root",
                        [h0, h1],
                    )
                )

    # 5. Extra 3-helper fan-in DAGs (h0, h1, h2 combined with add/sub/xor) (~96 distinct!)
    for i in range(0, 12):
        h0_d = unary_h[i]
        h1_d = unary_h[(i + 3) % len(unary_h)]
        h2_d = unary_h[(i + 7) % len(unary_h)]
        for ci1, (cn1, ct1, cf1, cs1) in enumerate(combs[:3]):
            for ci2, (cn2, ct2, cf2, cs2) in enumerate(combs[:3]):
                if ci1 == ci2 and cn1 == "sub":
                    continue
                h0 = _mk_helper(["i32"], "i32", h0_d[1])
                h1 = _mk_helper(["i32"], "i32", h1_d[1])
                h2 = _mk_helper(["i32"], "i32", h2_d[1])
                toks_3 = [
                    "local_get_0",
                    "call_local_0",
                    "local_get_1",
                    "call_local_1",
                    ct1,
                    "local_get_2",
                    "call_local_2",
                    ct2,
                    "return",
                ]
                cases_3 = [
                    {"args": [a, b, c], "expect": cf2(cf1(h0_d[2](a), h1_d[2](b)), h2_d[2](c))}
                    for a, b, c in [
                        (2, 3, 4),
                        (5, 1, 7),
                        (0, 6, 2),
                        (-2, 4, 3),
                        (10, -3, 1),
                        (3, 3, 3),
                        (8, 2, -5),
                    ]
                ]
                if len({c["expect"] for c in cases_3}) >= 2:
                    prs_3 = paraphrase_fn(
                        rng,
                        param_names=["a", "b", "c"],
                        param_types=["i32", "i32", "i32"],
                        result_type="i32",
                        summary=f"3-helper DAG: (h0(a) {cs1} h1(b)) {cs2} h2(c) with h0={h0_d[3]}, h1={h1_d[3]}, h2={h2_d[3]}.",
                        formula=f"(h0(a) {cs1} h1(b)) {cs2} h2(c) where h0={h0_d[3]}, h1={h1_d[3]}, h2={h2_d[3]}",
                        steps=f"call helpers h0={h0_d[3]}, h1={h1_d[3]}, h2={h2_d[3]} on a, b, c and combine with {cn1} then {cn2}",
                        domain_ctx="3-stage helper DAG",
                        count=4,
                    )
                    out.append(
                        spec_cls(
                            f"v44x_dag_t3_{i}_{cn1}_{cn2}",
                            "compositional_dag",
                            prs_3,
                            ["i32", "i32", "i32"],
                            "i32",
                            [],
                            False,
                            toks_3,
                            cases_3,
                            "v44_dag_root",
                            [h0, h1, h2],
                        )
                    )

    # 6. Extra i32 slice-max/min/sum-if-gt/lt/eq calling unary helper (~32 distinct!)
    for i in range(10):
        un, ubody, ufn, uexpr = unary_h[i]
        h0 = _mk_helper(["i32"], "i32", ubody)
        # Filter-sum: sum h0(x) for x in slice where x > thresh (3-arg memory DAG!)
        toks_f3 = [
            "i32_const_0",
            "local_set_3",
            "i32_const_0",
            "local_set_4",
            "loop_void",
            "local_get_4",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_0",
            "local_get_4",
            "i32_const_4",
            "i32_mul",
            "i32_add",
            "i32_load_0",
            "local_get_2",
            "i32_gt_s",
            "if_void",
            "local_get_3",
            "local_get_0",
            "local_get_4",
            "i32_const_4",
            "i32_mul",
            "i32_add",
            "i32_load_0",
            "call_local_0",
            "i32_add",
            "local_set_3",
            "end",
            "local_get_4",
            "i32_const_1",
            "i32_add",
            "local_set_4",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_3",
            "return",
        ]
        cases_f3 = [
            {
                "args": [0, len(a), th],
                "memory_hex": _pack_i32(a),
                "expect": _i32(sum(ufn(x) for x in a if x > th)),
            }
            for a, th in zip(s_arrs, [1, 0, 15, 0, 2, 1, 3], strict=True)
        ]
        if len({c["expect"] for c in cases_f3}) >= 2:
            prs_f3 = paraphrase_fn(
                rng,
                param_names=["ptr", "len", "thresh"],
                param_types=["i32", "i32", "i32"],
                result_type="i32",
                summary=f"Sum helper 0 ({uexpr}) over i32 slice (ptr, len) elements strictly above thresh.",
                formula=f"sum(h0(x) for x in i32[ptr:ptr+4*len] if x > thresh), h0={uexpr}",
                steps=f"filter elements > thresh, transform with helper 0 ({uexpr}), and accumulate",
                domain_ctx="thresholded slice map-reduce DAG",
                count=4,
            )
            out.append(
                spec_cls(
                    f"v44x_dag_sgt_{un}",
                    "compositional_dag",
                    prs_f3,
                    ["i32", "i32", "i32"],
                    "i32",
                    ["i32", "i32"],
                    True,
                    toks_f3,
                    cases_f3,
                    "v44_dag_root",
                    [h0],
                )
            )

    return out


def build_extra_long_specs(rng: random.Random, spec_cls: Any, paraphrase_fn: Any) -> list[Any]:
    """Generate ~180 extra genuinely distinct >48-token loop & slice algorithms."""
    out: list[Any] = []

    # 1. Triangular nested loops with distinct terms (60 distinct)
    for w1 in (1, 2, 3, 4, 5):
        for w2 in (1, 2, 3):
            for c_off in (0, 1, 2, 3):
                # sum_{i=0}^{n-1} sum_{j=0}^{i} (w1*i + w2*j + c_off) when ((i + j) & 1) == 0
                toks = [
                    "i32_const_0",
                    "local_set_1",
                    "i32_const_0",
                    "local_set_2",
                    "loop_void",
                    "local_get_2",
                    "local_get_0",
                    "i32_lt_s",
                    "if_void",
                    "i32_const_0",
                    "local_set_3",
                    "loop_void",
                    "local_get_3",
                    "local_get_2",
                    "i32_gt_s",
                    "i32_eqz",
                    "if_void",
                    "local_get_2",
                    "local_get_3",
                    "i32_add",
                    "i32_const_1",
                    "i32_and",
                    "i32_eqz",
                    "if_void",
                    "local_get_1",
                    "local_get_2",
                    *_c(w1),
                    "i32_mul",
                    "local_get_3",
                    *_c(w2),
                    "i32_mul",
                    "i32_add",
                    *([] if c_off == 0 else [*_c(c_off), "i32_add"]),
                    "i32_add",
                    "local_set_1",
                    "end",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                    "i32_const_1",
                    "br_if_1",
                    "end",
                    "end",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                    "i32_const_1",
                    "br_if_1",
                    "end",
                    "end",
                    "local_get_1",
                    "return",
                ]

                def _tri(n: int, _w1=w1, _w2=w2, _co=c_off) -> int:
                    s = 0
                    for i in range(max(0, n)):
                        for j in range(i + 1):
                            if ((i + j) & 1) == 0:
                                s += _w1 * i + _w2 * j + _co
                    return _i32(s)

                cases = [{"args": [n], "expect": _tri(n)} for n in [0, 1, 2, 4, 6, 8, 10]]
                prs = paraphrase_fn(
                    rng,
                    param_names=["n"],
                    param_types=["i32"],
                    result_type="i32",
                    summary=f"Nested triangular sum of ({w1}*i + {w2}*j + {c_off}) for 0<=j<=i<n with even i+j.",
                    formula=f"sum(0<=j<=i<n, even(i+j): {w1}*i+{w2}*j+{c_off})",
                    steps=f"iterate outer i=0..n-1 and inner j=0..i accumulating ({w1}*i + {w2}*j + {c_off}) when i+j is even",
                    domain_ctx="nested triangular iteration",
                    count=3,
                )
                out.append(
                    spec_cls(
                        f"v44x_long_tri_{w1}_{w2}_{c_off}",
                        "loop_i32",
                        prs,
                        ["i32"],
                        "i32",
                        ["i32", "i32", "i32"],
                        False,
                        toks,
                        cases,
                        "v44_long_gt48",
                    )
                )

    # 2. Multi-branch hash rounds (>48 tok!) (60 distinct)
    for mult in (3, 5, 7, 9, 13, 17):
        for sh in (1, 2, 3, 4, 5):
            for rounds in (4, 8):
                toks_hr = [
                    "local_get_0",
                    "local_set_1",
                    "i32_const_0",
                    "local_set_2",
                    "loop_void",
                    "local_get_2",
                    *_c(rounds),
                    "i32_lt_s",
                    "if_void",
                    "local_get_1",
                    *_c(mult),
                    "i32_mul",
                    "local_get_2",
                    "i32_add",
                    "local_get_1",
                    *_c(sh),
                    "i32_shr_u",
                    "i32_xor",
                    "local_set_1",
                    "local_get_1",
                    "i32_const_1",
                    "i32_and",
                    "if_void",
                    "local_get_1",
                    "i32_const_10",
                    "i32_add",
                    "local_set_1",
                    "else",
                    "local_get_1",
                    "i32_const_255",
                    "i32_xor",
                    "local_set_1",
                    "end",
                    "local_get_1",
                    "local_get_1",
                    "i32_const_3",
                    "i32_shl",
                    "i32_xor",
                    "local_set_1",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                    "i32_const_1",
                    "br_if_1",
                    "end",
                    "end",
                    "local_get_1",
                    "return",
                ]

                def _hr(x: int, _m=mult, _s=sh, _r=rounds) -> int:
                    h = _i32(x)
                    for i in range(_r):
                        h = _i32((_i32(h * _m + i)) ^ (_u32(h) >> _s))
                        h = _i32(h + 10) if (h & 1) else _i32(h ^ 255)
                        h = _i32(h ^ _i32(h << 3))
                    return h

                cases = [{"args": [x], "expect": _hr(x)} for x in [0, 1, 5, 13, 42, 100, -7]]
                prs = paraphrase_fn(
                    rng,
                    param_names=["seed"],
                    param_types=["i32"],
                    result_type="i32",
                    summary=f"Run {rounds} ARX hash rounds on seed (mult={mult}, shr={sh}, odd:+10/even:^255, xor<<3).",
                    formula=f"iterate {rounds}: h=((h*{mult}+i)^(h>>u {sh})); h+=10 if odd else ^255; h^=h<<3",
                    steps=f"loop i=0..{rounds - 1} computing h=((h*{mult}+i)^(h>>u {sh})), then +10 if odd else ^255, then h^=(h<<3)",
                    domain_ctx="multi-round digest mixing",
                    count=3,
                )
                out.append(
                    spec_cls(
                        f"v44x_long_hr_{mult}_{sh}_{rounds}",
                        "checksum_hash_codec",
                        prs,
                        ["i32"],
                        "i32",
                        ["i32", "i32"],
                        False,
                        toks_hr,
                        cases,
                        "v44_long_gt48",
                    )
                )

    return out


def build_extra_typed_f32_i64_specs(
    rng: random.Random, spec_cls: Any, paraphrase_fn: Any
) -> list[Any]:
    """Generate ~220 distinct symbolic f32 and i64 multi-arg programs."""
    out: list[Any] = []
    f32_cases = [
        (1.0, 2.0, 0.5),
        (4.0, -1.0, 2.0),
        (0.0, 3.0, 1.5),
        (-2.5, 5.0, -1.0),
        (10.0, 2.0, 0.25),
        (3.0, 3.0, 3.0),
        (-4.0, -2.0, 0.0),
    ]
    f32_ops = [
        ("add", "f32_add", lambda a, b: a + b, "+"),
        ("sub", "f32_sub", lambda a, b: a - b, "-"),
        ("mul", "f32_mul", lambda a, b: a * b, "*"),
    ]
    for n1, t1, f1, s1 in f32_ops:
        for n2, t2, f2, s2 in f32_ops:
            for ord_i in (0, 1):
                if ord_i == 0:
                    toks = ["local_get_0", "local_get_1", t1, "local_get_2", t2, "return"]
                    cases = [
                        {"args": [a, b, c], "expect": f2(f1(a, b), c)} for a, b, c in f32_cases
                    ]
                    fm = f"({'a'} {s1} b) {s2} c"
                else:
                    toks = ["local_get_0", "local_get_1", "local_get_2", t2, t1, "return"]
                    cases = [
                        {"args": [a, b, c], "expect": f1(a, f2(b, c))} for a, b, c in f32_cases
                    ]
                    fm = f"a {s1} (b {s2} c)"
                prs = paraphrase_fn(
                    rng,
                    param_names=["a", "b", "c"],
                    param_types=["f32", "f32", "f32"],
                    result_type="f32",
                    summary=f"Compute float32 expression {fm}.",
                    formula=f"f32: {fm}",
                    steps=f"evaluate f32 expression {fm} ({n1} and {n2})",
                    domain_ctx="floating-point arithmetic",
                    count=5,
                )
                out.append(
                    spec_cls(
                        f"v44x_f32_{n1}_{n2}_{ord_i}",
                        "scalar_arith",
                        prs,
                        ["f32", "f32", "f32"],
                        "f32",
                        [],
                        False,
                        toks,
                        cases,
                        "v44_typed_f32_i64",
                    )
                )

    # f32 compare + select (min/max/clamp/relu/abs_diff/lerp variants)
    for tag, toks, fn, fm in [
        (
            "f32_clamp",
            [
                "local_get_0",
                "local_get_1",
                "local_get_0",
                "local_get_1",
                "f32_gt",
                "select",
                "local_get_2",
                "local_get_0",
                "local_get_1",
                "local_get_0",
                "local_get_1",
                "f32_gt",
                "select",
                "local_get_2",
                "f32_lt",
                "select",
                "return",
            ],
            lambda x, lo, hi: min(max(x, lo), hi),
            "clamp(x, lo, hi)",
        ),
        (
            "f32_relu_add",
            [
                "local_get_0",
                "local_get_1",
                "f32_add",
                "f32_const_0",
                "local_get_0",
                "local_get_1",
                "f32_add",
                "f32_const_0",
                "f32_gt",
                "select",
                "local_get_2",
                "f32_mul",
                "return",
            ],
            lambda x, b, s: max(x + b, 0.0) * s,
            "max(x+b, 0) * s",
        ),
        (
            "f32_absdiff_s",
            [
                "local_get_0",
                "local_get_1",
                "f32_sub",
                "f32_abs",
                "local_get_2",
                "f32_mul",
                "return",
            ],
            lambda a, b, s: abs(a - b) * s,
            "|a - b| * s",
        ),
        (
            "f32_lerp",
            [
                "local_get_0",
                "local_get_1",
                "local_get_0",
                "f32_sub",
                "local_get_2",
                "f32_mul",
                "f32_add",
                "return",
            ],
            lambda a, b, t: a + (b - a) * t,
            "a + (b - a) * t",
        ),
        (
            "f32_neg_fma",
            [
                "local_get_0",
                "local_get_1",
                "f32_mul",
                "f32_neg",
                "local_get_2",
                "f32_add",
                "return",
            ],
            lambda a, b, c: -(a * b) + c,
            "c - a * b",
        ),
        (
            "f32_safe_div",
            [
                "local_get_1",
                "f32_const_0",
                "f32_gt",
                "if_f32",
                "local_get_0",
                "local_get_1",
                "f32_div",
                "else",
                "local_get_2",
                "end",
                "return",
            ],
            lambda a, b, fb: (a / b) if b > 0.0 else fb,
            "a/b if b>0 else fb",
        ),
        (
            "f32_max3",
            [
                "local_get_0",
                "local_get_1",
                "local_get_0",
                "local_get_1",
                "f32_gt",
                "select",
                "local_get_2",
                "local_get_0",
                "local_get_1",
                "local_get_0",
                "local_get_1",
                "f32_gt",
                "select",
                "local_get_2",
                "f32_gt",
                "select",
                "return",
            ],
            lambda a, b, c: max(a, b, c),
            "max(a, b, c)",
        ),
        (
            "f32_min3",
            [
                "local_get_0",
                "local_get_1",
                "local_get_0",
                "local_get_1",
                "f32_lt",
                "select",
                "local_get_2",
                "local_get_0",
                "local_get_1",
                "local_get_0",
                "local_get_1",
                "f32_lt",
                "select",
                "local_get_2",
                "f32_lt",
                "select",
                "return",
            ],
            lambda a, b, c: min(a, b, c),
            "min(a, b, c)",
        ),
        (
            "f32_abs_sum",
            [
                "local_get_0",
                "f32_abs",
                "local_get_1",
                "f32_abs",
                "f32_add",
                "local_get_2",
                "f32_abs",
                "f32_add",
                "return",
            ],
            lambda a, b, c: abs(a) + abs(b) + abs(c),
            "|a|+|b|+|c|",
        ),
        (
            "f32_sq_dist2",
            [
                "local_get_0",
                "local_get_0",
                "f32_mul",
                "local_get_1",
                "local_get_1",
                "f32_mul",
                "f32_add",
                "local_get_2",
                "f32_add",
                "return",
            ],
            lambda x, y, b: x * x + y * y + b,
            "x^2 + y^2 + b",
        ),
    ]:
        cases = [{"args": [a, b, c], "expect": float(fn(a, b, c))} for a, b, c in f32_cases]
        prs = paraphrase_fn(
            rng,
            param_names=["a", "b", "c"],
            param_types=["f32", "f32", "f32"],
            result_type="f32",
            summary=f"Compute float32 {fm}.",
            formula=fm,
            steps=f"evaluate {fm} using IEEE-754 f32 instructions",
            domain_ctx="float32 numeric kernels",
            count=3,
        )
        out.append(
            spec_cls(
                f"v44x_{tag}",
                "scalar_arith",
                prs,
                ["f32", "f32", "f32"],
                "f32",
                [],
                False,
                toks,
                cases,
                "v44_typed_f32_i64",
            )
        )

    # f32 <-> i32 conversion idioms
    for ci, (c_tag, toks, _fn, fm) in enumerate(
        [
            (
                "f32_to_i32_scale",
                ["local_get_0", "local_get_1", "f32_mul", "i32_trunc_f32_s", "return"],
                lambda a, b: int(a * b),
                "trunc_i32(a * b)",
            ),
            (
                "i32_to_f32_blend",
                [
                    "local_get_0",
                    "f32_convert_i32_s",
                    "local_get_1",
                    "f32_mul",
                    "local_get_2",
                    "f32_add",
                    "return",
                ],
                None,
                "f32(a)*b + c",
            ),
        ]
    ):
        if ci == 0:
            cases = [
                {"args": [a, b], "expect": int(a * b)}
                for a, b in [
                    (2.5, 4.0),
                    (-3.0, 1.5),
                    (0.0, 9.0),
                    (10.25, 2.0),
                    (7.5, -2.0),
                    (1.2, 5.0),
                    (3.3, 3.0),
                ]
            ]
            prs = paraphrase_fn(
                rng,
                param_names=["a", "b"],
                param_types=["f32", "f32"],
                result_type="i32",
                summary=f"Return {fm}.",
                formula=fm,
                steps="multiply f32 inputs and truncate to signed i32",
                domain_ctx="mixed float/int conversion",
                count=3,
            )
            out.append(
                spec_cls(
                    f"v44x_{c_tag}",
                    "scalar_arith",
                    prs,
                    ["f32", "f32"],
                    "i32",
                    [],
                    False,
                    toks,
                    cases,
                    "v44_typed_f32_i64",
                )
            )
        else:
            cases = [
                {"args": [a, b, c], "expect": float(a) * b + c}
                for a, b, c in [
                    (2, 1.5, 0.5),
                    (-3, 2.0, 1.0),
                    (0, 5.0, -2.0),
                    (10, 0.25, 3.0),
                    (4, -1.0, 4.0),
                    (7, 0.5, 0.5),
                    (1, 1.0, 1.0),
                ]
            ]
            prs = paraphrase_fn(
                rng,
                param_names=["a", "b", "c"],
                param_types=["i32", "f32", "f32"],
                result_type="f32",
                summary=f"Return {fm}.",
                formula=fm,
                steps="convert i32 a to f32, multiply by b, add c",
                domain_ctx="mixed int/float conversion",
                count=3,
            )
            out.append(
                spec_cls(
                    f"v44x_{c_tag}",
                    "scalar_arith",
                    prs,
                    ["i32", "f32", "f32"],
                    "f32",
                    [],
                    False,
                    toks,
                    cases,
                    "v44_typed_f32_i64",
                )
            )

    # Distinct i64 3-arg arithmetic combos
    i64_cases = [
        (10, 20, 3),
        (-5, 12, 7),
        (0, 99, -4),
        (1000000, 500, 2),
        (7, -7, 15),
        (42, 6, -1),
        (100, 3, 9),
    ]
    i64_ops = [
        ("add", "i64_add", lambda a, b: _i64(a + b), "+"),
        ("sub", "i64_sub", lambda a, b: _i64(a - b), "-"),
        ("mul", "i64_mul", lambda a, b: _i64(a * b), "*"),
        ("and", "i64_and", lambda a, b: _i64(a & b), "&"),
        ("or", "i64_or", lambda a, b: _i64(a | b), "|"),
        ("xor", "i64_xor", lambda a, b: _i64(a ^ b), "^"),
    ]
    for n1, t1, f1, s1 in i64_ops:
        for n2, t2, f2, s2 in i64_ops:
            if n1 == n2 and n1 in ("add", "mul", "and", "or", "xor"):
                continue
            toks = ["local_get_0", "local_get_1", t1, "local_get_2", t2, "return"]
            cases = [{"args": [a, b, c], "expect": f2(f1(a, b), c)} for a, b, c in i64_cases]
            if len({c["expect"] for c in cases}) >= 2:
                cat = "bitwise_logic" if {n1, n2} <= {"and", "or", "xor"} else "scalar_arith"
                prs = paraphrase_fn(
                    rng,
                    param_names=["a", "b", "c"],
                    param_types=["i64", "i64", "i64"],
                    result_type="i64",
                    summary=f"64-bit compute (a {s1} b) {s2} c.",
                    formula=f"i64: (a {s1} b) {s2} c",
                    steps=f"apply i64 {n1} then {n2} as (a {s1} b) {s2} c",
                    domain_ctx="64-bit symbolic math",
                    count=5,
                )
                out.append(
                    spec_cls(
                        f"v44x_i64_{n1}_{n2}",
                        cat,
                        prs,
                        ["i64", "i64", "i64"],
                        "i64",
                        [],
                        False,
                        toks,
                        cases,
                        "v44_typed_f32_i64",
                    )
                )

    # Extra 3-arg i32 scalar_arith / bitwise_logic (branchless min/max/clamp/select + affine combos!) (~180 distinct)
    i32_c3 = [(3, 5, 7), (10, -4, 2), (0, 8, -3), (-5, -2, 9), (12, 12, 1), (7, 0, 4), (20, 6, -5)]
    for k_c in (1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 16, 20, 24, 31, 32):
        for cn, ct, cf, cs in [
            ("add", "i32_add", lambda a, b: _i32(a + b), "+"),
            ("sub", "i32_sub", lambda a, b: _i32(a - b), "-"),
            ("mul", "i32_mul", lambda a, b: _i32(a * b), "*"),
            ("xor", "i32_xor", lambda a, b: _i32(a ^ b), "^"),
            ("and", "i32_and", lambda a, b: _i32(a & b), "&"),
            ("or", "i32_or", lambda a, b: _i32(a | b), "|"),
        ]:
            cat = "bitwise_logic" if cn in ("xor", "and", "or") else "scalar_arith"
            toks_k = [
                "local_get_0",
                "local_get_1",
                ct,
                "local_get_2",
                "i32_add",
                *_c(k_c),
                "i32_add" if cn != "xor" else "i32_xor",
                "return",
            ]

            def fn_k(a, b, c, _cf=cf, _k=k_c, _cn=cn):
                return _i32((_cf(a, b) + c) ^ _k) if _cn == "xor" else _i32(_cf(a, b) + c + _k)

            cases_k = [{"args": [a, b, c], "expect": fn_k(a, b, c)} for a, b, c in i32_c3]
            if len({c["expect"] for c in cases_k}) >= 2:
                op_end = f"^ {k_c}" if cn == "xor" else f"+ {k_c}"
                prs_k = paraphrase_fn(
                    rng,
                    param_names=["a", "b", "c"],
                    param_types=["i32", "i32", "i32"],
                    result_type="i32",
                    summary=f"Compute ((a {cs} b) + c) {op_end}.",
                    formula=f"((a {cs} b) + c) {op_end}",
                    steps=f"apply {cn} to (a, b), add c, then {op_end}",
                    domain_ctx="symbolic integer & bit arithmetic",
                    count=4,
                )
                out.append(
                    spec_cls(
                        f"v44x_i32k_{cn}_{k_c}",
                        cat,
                        prs_k,
                        ["i32", "i32", "i32"],
                        "i32",
                        [],
                        False,
                        toks_k,
                        cases_k,
                        "v44_symbolic_anchor",
                    )
                )

    return out


def build_v44_final_boost_specs(rng: random.Random, spec_cls: Any, paraphrase_fn: Any) -> list[Any]:
    """Add ~380 distinct slice, DAG, and typed f32/i64 programs to clear 10k+ new rows cleanly."""
    out: list[Any] = []
    i32_arrs = [
        [1, 3, 2, 5, 4],
        [-10, 5, -2, 8, 12],
        [10, 10, 10, 10],
        [50, 20, 40, 10, 30],
        [7],
        [-5, -1, -9, -3, -7, -2],
        [0, 1, 0, 2, 0, 3],
    ]
    u8_arrs = [
        [1, 2, 3, 4, 5],
        [10, 5, 20, 15, 30],
        [255, 0, 128, 64, 32],
        [4, 4, 4, 4, 4],
        [9],
        [10, 20, 10, 30, 10, 40],
        [1, 3, 2, 4, 3, 5, 4],
    ]
    i64_arrs = [
        [100000, 200000, 300000],
        [-500, 1000, -200, 4000],
        [0, 0, 50],
        [9999999, 1, 2, 3],
        [42],
        [-10, -20, -5, -100],
        [10, 20, 30, 40, 50],
    ]

    # 1. Extra streaming_etl_slices (~120 distinct programs -> ~500+ rows)
    # 1a. Weighted index sum: sum(a[i] * (i + off)) across i32 and u8
    for off in range(0, 16):
        toks_w = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_2",
            "local_get_0",
            "local_get_3",
            "i32_const_4",
            "i32_mul",
            "i32_add",
            "i32_load_0",
            "local_get_3",
            *([] if off == 0 else [*_c(off), "i32_add"]),
            "i32_mul",
            "i32_add",
            "local_set_2",
            "local_get_3",
            "i32_const_1",
            "i32_add",
            "local_set_3",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_2",
            "return",
        ]
        cases_w = [
            {
                "args": [0, len(a)],
                "memory_hex": _pack_i32(a),
                "expect": _i32(sum(x * (i + off) for i, x in enumerate(a))),
            }
            for a in i32_arrs
        ]
        prs_w = paraphrase_fn(
            rng,
            param_names=["ptr", "len"],
            param_types=["i32", "i32"],
            result_type="i32",
            summary=f"Compute position-weighted i32 slice sum: sum(a[i] * (i + {off})).",
            formula=f"sum(a[i] * (i + {off}) for i in 0..len)",
            steps=f"multiply each i32 element at index i by (i + {off}) and accumulate",
            domain_ctx="weighted time-series reduction",
            count=5,
        )
        out.append(
            spec_cls(
                f"v44b_slc_widx_i32_{off}",
                "streaming_etl_slices",
                prs_w,
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                toks_w,
                cases_w,
                "v44_slice_extra",
            )
        )

        toks_wu = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "loop_void",
            "local_get_3",
            "local_get_1",
            "i32_lt_s",
            "if_void",
            "local_get_2",
            "local_get_0",
            "local_get_3",
            "i32_add",
            "i32_load8_u_0",
            "local_get_3",
            *([] if off == 0 else [*_c(off), "i32_add"]),
            "i32_mul",
            "i32_add",
            "local_set_2",
            "local_get_3",
            "i32_const_1",
            "i32_add",
            "local_set_3",
            "i32_const_1",
            "br_if_1",
            "end",
            "end",
            "local_get_2",
            "return",
        ]
        cases_wu = [
            {
                "args": [0, len(a)],
                "memory_hex": _pack_u8(a),
                "expect": _i32(sum(x * (i + off) for i, x in enumerate(a))),
            }
            for a in u8_arrs
        ]
        prs_wu = paraphrase_fn(
            rng,
            param_names=["ptr", "len"],
            param_types=["i32", "i32"],
            result_type="i32",
            summary=f"Compute position-weighted byte slice sum: sum(b[i] * (i + {off})).",
            formula=f"sum(b[i] * (i + {off}) for i in 0..len)",
            steps=f"multiply each unsigned byte at index i by (i + {off}) and accumulate",
            domain_ctx="weighted byte-stream ETL",
            count=5,
        )
        out.append(
            spec_cls(
                f"v44b_slc_widx_u8_{off}",
                "streaming_etl_slices",
                prs_wu,
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                True,
                toks_wu,
                cases_wu,
                "v44_slice_extra",
            )
        )

    # 1b. i32 slice max/min/range-count with distinct affine offsets (32 distinct)
    for k_mul in (1, 2, 3, 4):
        for k_add in (0, 1, 5, 10):
            for is_max in (True, False):
                cmp_t = "i32_gt_s" if is_max else "i32_lt_s"
                val_e = [
                    "local_get_0",
                    "local_get_3",
                    "i32_const_4",
                    "i32_mul",
                    "i32_add",
                    "i32_load_0",
                ]
                if k_mul > 1:
                    val_e += [*_c(k_mul), "i32_mul"]
                if k_add > 0:
                    val_e += [*_c(k_add), "i32_add"]
                toks_mm = [
                    "local_get_0",
                    "i32_load_0",
                    *([] if k_mul == 1 else [*_c(k_mul), "i32_mul"]),
                    *([] if k_add == 0 else [*_c(k_add), "i32_add"]),
                    "local_set_2",
                    "i32_const_1",
                    "local_set_3",
                    "loop_void",
                    "local_get_3",
                    "local_get_1",
                    "i32_lt_s",
                    "if_void",
                    *val_e,
                    "local_get_2",
                    cmp_t,
                    "if_void",
                    *val_e,
                    "local_set_2",
                    "end",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                    "i32_const_1",
                    "br_if_1",
                    "end",
                    "end",
                    "local_get_2",
                    "return",
                ]
                fn_mm = max if is_max else min
                cases_mm = [
                    {
                        "args": [0, len(a)],
                        "memory_hex": _pack_i32(a),
                        "expect": _i32(fn_mm(x * k_mul + k_add for x in a)),
                    }
                    for a in i32_arrs
                ]
                tag_mm = "max" if is_max else "min"
                prs_mm = paraphrase_fn(
                    rng,
                    param_names=["ptr", "len"],
                    param_types=["i32", "i32"],
                    result_type="i32",
                    summary=f"Return {tag_mm} of (x * {k_mul} + {k_add}) over non-empty i32 slice (ptr, len).",
                    formula=f"{tag_mm}(x * {k_mul} + {k_add} for x in i32[ptr:ptr+4*len])",
                    steps=f"initialize best from a[0]*{k_mul}+{k_add} and scan i=1..len-1 keeping {tag_mm}",
                    domain_ctx="streaming extremum scan",
                    count=4,
                )
                out.append(
                    spec_cls(
                        f"v44b_slc_{tag_mm}_{k_mul}_{k_add}",
                        "streaming_etl_slices",
                        prs_mm,
                        ["i32", "i32"],
                        "i32",
                        ["i32", "i32"],
                        True,
                        toks_mm,
                        cases_mm,
                        "v44_slice_extra",
                    )
                )

    # 1c. i64 slice threshold count (> / < / >= / <=) x weights (16 distinct)
    for cn, ct, csym, cfn, neg in [
        ("gt", "i64_lt_s", ">", lambda x, t: x > t, False),
        ("ge", "i64_lt_s", ">=", lambda x, t: x >= t, True),
        ("eq", "i64_eq", "==", lambda x, t: x == t, False),
        ("ne", "i64_eq", "!=", lambda x, t: x != t, True),
    ]:
        for w in (1, 2, 3, 5):
            # note for gt: local_get_2 < x via swap: local_get_2, load, i64_lt_s
            if cn == "gt":
                cond64 = [
                    "local_get_2",
                    "local_get_0",
                    "local_get_4",
                    "i32_const_8",
                    "i32_mul",
                    "i32_add",
                    "i64_load_0",
                    "i64_lt_s",
                ]
            else:
                cond64 = [
                    "local_get_0",
                    "local_get_4",
                    "i32_const_8",
                    "i32_mul",
                    "i32_add",
                    "i64_load_0",
                    "local_get_2",
                    ct,
                ]
                if neg:
                    cond64.append("i32_eqz")
            toks_c64 = [
                "i32_const_0",
                "local_set_3",
                "i32_const_0",
                "local_set_4",
                "loop_void",
                "local_get_4",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                *cond64,
                "if_void",
                "local_get_3",
                *_c(w),
                "i32_add",
                "local_set_3",
                "end",
                "local_get_4",
                "i32_const_1",
                "i32_add",
                "local_set_4",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_3",
                "return",
            ]
            ths64 = [150000, 0, 50, 2, 40, -15, 25]
            cases_c64 = [
                {
                    "args": [0, len(a), th],
                    "memory_hex": _pack_i64(a),
                    "expect": sum(w for x in a if cfn(x, th)),
                }
                for a, th in zip(i64_arrs, ths64, strict=True)
            ]
            if len({c["expect"] for c in cases_c64}) >= 2:
                prs_c64 = paraphrase_fn(
                    rng,
                    param_names=["ptr", "len", "thresh"],
                    param_types=["i32", "i32", "i64"],
                    result_type="i32",
                    summary=f"Add {w} for each i64 entry in (ptr, len) satisfying x {csym} thresh.",
                    formula=f"sum({w} for x in i64[ptr:ptr+8*len] if x {csym} thresh)",
                    steps=f"scan len 8-byte integers and add {w} whenever x {csym} thresh",
                    domain_ctx="64-bit threshold ETL scan",
                    count=5,
                )
                out.append(
                    spec_cls(
                        f"v44b_slc_i64c_{cn}_{w}",
                        "streaming_etl_slices",
                        prs_c64,
                        ["i32", "i32", "i64"],
                        "i32",
                        ["i32", "i32"],
                        True,
                        toks_c64,
                        cases_c64,
                        "v44_slice_extra",
                    )
                )

    # 2. Extra compositional_dag (~140 distinct programs -> ~600+ rows!)
    helpers_b = [
        (
            "add2",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            lambda x: _i32(x + 2),
            "x+2",
        ),
        (
            "sub3",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 3},
                {"op": "i32_sub"},
                {"op": "return"},
            ],
            lambda x: _i32(x - 3),
            "x-3",
        ),
        (
            "mul4",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 4},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
            lambda x: _i32(x * 4),
            "4*x",
        ),
        (
            "mul7",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 7},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
            lambda x: _i32(x * 7),
            "7*x",
        ),
        (
            "sq_p3",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 3},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            lambda x: _i32(x * x + 3),
            "x^2+3",
        ),
        (
            "lin25",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 5},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            lambda x: _i32(2 * x + 5),
            "2x+5",
        ),
        (
            "xor7",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 7},
                {"op": "i32_xor"},
                {"op": "return"},
            ],
            lambda x: _i32(x ^ 7),
            "x^7",
        ),
        (
            "and31",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 31},
                {"op": "i32_and"},
                {"op": "return"},
            ],
            lambda x: x & 31,
            "x&31",
        ),
        (
            "is_odd",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 1},
                {"op": "i32_and"},
                {"op": "return"},
            ],
            lambda x: x & 1,
            "x&1",
        ),
        (
            "is_neg",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 0},
                {"op": "i32_lt_s"},
                {"op": "return"},
            ],
            lambda x: 1 if x < 0 else 0,
            "1 if x<0 else 0",
        ),
    ]
    # 2a. loop_over_helper: sum_{i=0}^{n-1} h0(i) and sum_{i=0}^{n-1} (h0(i) * w)
    for hn, hbody, hfn, hexpr in helpers_b:
        h0 = _mk_helper(["i32"], "i32", hbody)
        for w in (1, 2, 3):
            toks_lh = [
                "i32_const_0",
                "local_set_1",
                "i32_const_0",
                "local_set_2",
                "loop_void",
                "local_get_2",
                "local_get_0",
                "i32_lt_s",
                "if_void",
                "local_get_1",
                "local_get_2",
                "call_local_0",
                *([] if w == 1 else [*_c(w), "i32_mul"]),
                "i32_add",
                "local_set_1",
                "local_get_2",
                "i32_const_1",
                "i32_add",
                "local_set_2",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_1",
                "return",
            ]
            cases_lh = [
                {"args": [n], "expect": _i32(sum(hfn(i) * w for i in range(max(0, n))))}
                for n in [0, 1, 2, 4, 6, 8, 10]
            ]
            prs_lh = paraphrase_fn(
                rng,
                param_names=["n"],
                param_types=["i32"],
                result_type="i32",
                summary=f"Loop i=0..n-1 summing helper 0 ({hexpr}) scaled by {w}.",
                formula=f"sum(h0(i) * {w} for i in 0..n), h0(x)={hexpr}",
                steps=f"call helper 0 ({hexpr}) for each i in 0..n-1, multiply by {w}, and sum",
                domain_ctx="loop-over-helper DAG",
                count=4,
            )
            out.append(
                spec_cls(
                    f"v44b_dag_lp_{hn}_{w}",
                    "compositional_dag",
                    prs_lh,
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    False,
                    toks_lh,
                    cases_lh,
                    "v44_dag_root",
                    [h0],
                )
            )

    # 2b. 2-helper sequential composition h0(h1(a)) + b, h0(h1(a)) ^ h1(b)
    for i in range(8):
        for j in range(8):
            if i == j:
                continue
            n0, b0, f0, e0 = helpers_b[i]
            n1, b1, f1, e1 = helpers_b[j]
            h0 = _mk_helper(["i32"], "i32", b0)
            h1 = _mk_helper(["i32"], "i32", b1)
            toks_seq = [
                "local_get_0",
                "call_local_1",
                "call_local_0",
                "local_get_1",
                "call_local_1",
                "i32_add",
                "return",
            ]
            cases_seq = [
                {"args": [a, b], "expect": _i32(f0(f1(a)) + f1(b))}
                for a, b in [(1, 2), (3, 4), (0, 5), (-2, 3), (6, -1), (4, 4), (7, 2)]
            ]
            prs_seq = paraphrase_fn(
                rng,
                param_names=["a", "b"],
                param_types=["i32", "i32"],
                result_type="i32",
                summary=f"Nested helper call: h0(h1(a)) + h1(b) where h0={e0} and h1={e1}.",
                formula=f"h0(h1(a)) + h1(b) where h0={e0}, h1={e1}",
                steps=f"call helper 1 ({e1}) on a, feed into helper 0 ({e0}), and add helper 1(b)",
                domain_ctx="nested-call helper DAG",
                count=4,
            )
            out.append(
                spec_cls(
                    f"v44b_dag_nest_{n0}_{n1}",
                    "compositional_dag",
                    prs_seq,
                    ["i32", "i32"],
                    "i32",
                    [],
                    False,
                    toks_seq,
                    cases_seq,
                    "v44_dag_root",
                    [h0, h1],
                )
            )

    # 2c. slice_filter_reduce with is_odd / is_neg predicates
    for pn, pbody, pfn, pdesc in [helpers_b[8], helpers_b[9]]:
        for vn, vbody, vfn, vexpr in helpers_b[:8]:
            hp = _mk_helper(["i32"], "i32", pbody)
            hv = _mk_helper(["i32"], "i32", vbody)
            toks_fr = [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                "loop_void",
                "local_get_3",
                "local_get_1",
                "i32_lt_s",
                "if_void",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "call_local_0",
                "if_void",
                "local_get_2",
                "local_get_0",
                "local_get_3",
                "i32_const_4",
                "i32_mul",
                "i32_add",
                "i32_load_0",
                "call_local_1",
                "i32_add",
                "local_set_2",
                "end",
                "local_get_3",
                "i32_const_1",
                "i32_add",
                "local_set_3",
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                "local_get_2",
                "return",
            ]
            cases_fr = [
                {
                    "args": [0, len(a)],
                    "memory_hex": _pack_i32(a),
                    "expect": _i32(sum(vfn(x) for x in a if pfn(x))),
                }
                for a in i32_arrs
            ]
            if len({c["expect"] for c in cases_fr}) >= 2:
                prs_fr = paraphrase_fn(
                    rng,
                    param_names=["ptr", "len"],
                    param_types=["i32", "i32"],
                    result_type="i32",
                    summary=f"Sum helper 1 ({vexpr}) across i32 slice (ptr, len) where helper 0 ({pdesc}) is nonzero.",
                    formula=f"sum(h1(x) for x in i32[ptr:ptr+4*len] if h0(x)) where h0={pdesc}, h1={vexpr}",
                    steps=f"filter each slice element with predicate helper 0 ({pdesc}) and sum helper 1 ({vexpr})",
                    domain_ctx="slice filter-reduce DAG",
                    count=4,
                )
                out.append(
                    spec_cls(
                        f"v44b_dag_fr_{pn}_{vn}",
                        "compositional_dag",
                        prs_fr,
                        ["i32", "i32"],
                        "i32",
                        ["i32", "i32"],
                        True,
                        toks_fr,
                        cases_fr,
                        "v44_dag_root",
                        [hp, hv],
                    )
                )

    # 3. Extra typed f32 & i64 3-arg/4-arg symbolic kernels (~80 distinct -> ~350+ rows)
    f32_c3 = [
        (1.0, 2.0, 0.5),
        (4.0, -1.0, 2.0),
        (0.0, 3.0, 1.5),
        (-2.5, 5.0, -1.0),
        (10.0, 2.0, 0.25),
        (3.0, 3.0, 3.0),
        (-4.0, -2.0, 0.0),
    ]
    for fn_tag, t1, f1, s1 in [
        ("add", "f32_add", lambda a, b: a + b, "+"),
        ("sub", "f32_sub", lambda a, b: a - b, "-"),
        ("mul", "f32_mul", lambda a, b: a * b, "*"),
    ]:
        for t2_n, t2, f2, s2 in [
            ("add", "f32_add", lambda a, b: a + b, "+"),
            ("sub", "f32_sub", lambda a, b: a - b, "-"),
            ("mul", "f32_mul", lambda a, b: a * b, "*"),
            ("div_safe", "f32_add", lambda a, b: a + b, "+"),
        ]:
            if t2_n == "div_safe":
                continue
            for post_neg in (False, True):
                for post_abs in (False, True):
                    if not post_neg and not post_abs:
                        continue
                    toks_f = ["local_get_0", "local_get_1", t1, "local_get_2", t2]
                    if post_neg:
                        toks_f.append("f32_neg")
                    if post_abs:
                        toks_f.append("f32_abs")
                    toks_f.append("return")

                    def _ef(
                        a: float, b: float, c: float, _f1=f1, _f2=f2, _n=post_neg, _ab=post_abs
                    ) -> float:
                        v = _f2(_f1(a, b), c)
                        if _n:
                            v = -v
                        if _ab:
                            v = abs(v)
                        return float(v)

                    cases_f = [{"args": [a, b, c], "expect": _ef(a, b, c)} for a, b, c in f32_c3]
                    if len({f"{c['expect']:.4f}" for c in cases_f}) >= 2:
                        wr = (
                            f"abs(-((a {s1} b) {s2} c))"
                            if (post_neg and post_abs)
                            else (
                                f"-((a {s1} b) {s2} c)" if post_neg else f"abs((a {s1} b) {s2} c)"
                            )
                        )
                        prs_f = paraphrase_fn(
                            rng,
                            param_names=["a", "b", "c"],
                            param_types=["f32", "f32", "f32"],
                            result_type="f32",
                            summary=f"Evaluate float32 {wr}.",
                            formula=f"f32: {wr}",
                            steps=f"compute {fn_tag} then {t2_n} on f32 values as {wr}",
                            domain_ctx="float32 numeric kernels",
                            count=5,
                        )
                        out.append(
                            spec_cls(
                                f"v44b_f32u_{fn_tag}_{t2_n}_{int(post_neg)}{int(post_abs)}",
                                "scalar_arith",
                                prs_f,
                                ["f32", "f32", "f32"],
                                "f32",
                                [],
                                False,
                                toks_f,
                                cases_f,
                                "v44_typed_f32_i64",
                            )
                        )

    # 4. Extra 3-arg compositional_dag (h0(a) op h1(b) op c) + 2-arg loop-over-helper + 2-pass slice DAGs (~320 distinct -> ~1,400 rows!)
    comb3 = [
        ("add", "i32_add", lambda x, y: _i32(x + y), "+"),
        ("sub", "i32_sub", lambda x, y: _i32(x - y), "-"),
        ("mul", "i32_mul", lambda x, y: _i32(x * y), "*"),
        ("xor", "i32_xor", lambda x, y: _i32(x ^ y), "^"),
    ]
    c3_args = [(2, 3, 4), (5, 1, 7), (0, 6, 2), (-2, 4, 3), (10, -3, 1), (3, 3, 3), (8, 2, -5)]
    for i in range(10):
        for j in range(10):
            if i == j:
                continue
            n0, b0, f0, e0 = helpers_b[i]
            n1, b1, f1, e1 = helpers_b[j]
            cn1, ct1, cf1, cs1 = comb3[(i + j) % 4]
            cn2, ct2, cf2, cs2 = comb3[(i * 2 + j + 1) % 4]
            h0 = _mk_helper(["i32"], "i32", b0)
            h1 = _mk_helper(["i32"], "i32", b1)
            toks_c3 = [
                "local_get_0",
                "call_local_0",
                "local_get_1",
                "call_local_1",
                ct1,
                "local_get_2",
                ct2,
                "return",
            ]
            cases_c3 = [
                {"args": [a, b, c], "expect": cf2(cf1(f0(a), f1(b)), c)} for a, b, c in c3_args
            ]
            if len({c["expect"] for c in cases_c3}) >= 2:
                prs_c3 = paraphrase_fn(
                    rng,
                    param_names=["a", "b", "c"],
                    param_types=["i32", "i32", "i32"],
                    result_type="i32",
                    summary=f"Compose 3-arg DAG: (h0(a) {cs1} h1(b)) {cs2} c with h0={e0}, h1={e1}.",
                    formula=f"(h0(a) {cs1} h1(b)) {cs2} c where h0={e0}, h1={e1}",
                    steps=f"call helper 0 ({e0}) on a and helper 1 ({e1}) on b, combine via {cn1}, then apply {cn2} with c",
                    domain_ctx="3-argument helper DAG",
                    count=4,
                )
                out.append(
                    spec_cls(
                        f"v44b_dag_3a_{n0}_{n1}_{cn1}_{cn2}",
                        "compositional_dag",
                        prs_c3,
                        ["i32", "i32", "i32"],
                        "i32",
                        [],
                        False,
                        toks_c3,
                        cases_c3,
                        "v44_dag_root",
                        [h0, h1],
                    )
                )

    # 5. Extra 3-arg financial / policy / checksum symbolic i32+select kernels (non-constant!) (~180 distinct -> ~750 rows!)
    for d in (10, 25, 50, 100, 200, 500, 1000, 10000):
        for bias in (0, 1, 2, 5, 10):
            # cap((a * b) / d + bias, c) via select
            toks_fs = [
                "local_get_0",
                "local_get_1",
                "i32_mul",
                *_c(d),
                "i32_div_s",
                *([] if bias == 0 else [*_c(bias), "i32_add"]),
                "local_set_3",
                "local_get_3",
                "local_get_2",
                "local_get_3",
                "local_get_2",
                "i32_lt_s",
                "select",
                "return",
            ]
            f_args = [
                (10000, 25, 50),
                (50000, 10, 200),
                (0, 50, 15),
                (20000, 5, 5),
                (80000, 40, 1000),
                (12000, 15, 25),
                (3000, 100, 40),
            ]
            cases_fs = [
                {"args": [a, b, c], "expect": min(int(a * b / d) + bias, c)} for a, b, c in f_args
            ]
            if len({c["expect"] for c in cases_fs}) >= 2:
                prs_fs = paraphrase_fn(
                    rng,
                    param_names=["amount", "rate", "cap"],
                    param_types=["i32", "i32", "i32"],
                    result_type="i32",
                    summary=f"Branchless capped fee: min((amount * rate) / {d} + {bias}, cap).",
                    formula=f"min((amount * rate) / {d} + {bias}, cap)",
                    steps=f"scale amount*rate/{d}, add {bias}, and select min with cap",
                    domain_ctx="branchless billing microkernel",
                    count=5,
                )
                out.append(
                    spec_cls(
                        f"v44b_fin_sel_{d}_{bias}",
                        "financial_fixed_point",
                        prs_fs,
                        ["i32", "i32", "i32"],
                        "i32",
                        ["i32"],
                        False,
                        toks_fs,
                        cases_fs,
                        "v44_symbolic_anchor",
                    )
                )

    # 6. Extra 3/4-arg symbolic policy/checksum/arith select+if pairs (~200 distinct -> ~900 rows!)
    for d in (10, 25, 50, 100, 200, 500, 1000, 10000):
        for flr in (0, 1, 5, 10, 25):
            # floor((a * b) / d + flr, c) via if_i32
            toks_ff = [
                "local_get_0",
                "local_get_1",
                "i32_mul",
                *_c(d),
                "i32_div_s",
                *([] if flr == 0 else [*_c(flr), "i32_add"]),
                "local_set_3",
                "local_get_3",
                "local_get_2",
                "i32_gt_s",
                "if_i32",
                "local_get_3",
                "else",
                "local_get_2",
                "end",
                "return",
            ]
            f_args = [
                (10000, 25, 50),
                (50000, 10, 200),
                (0, 50, 15),
                (20000, 5, 5),
                (80000, 40, 1000),
                (12000, 15, 25),
                (3000, 100, 40),
            ]
            cases_ff = [
                {"args": [a, b, c], "expect": max(int(a * b / d) + flr, c)} for a, b, c in f_args
            ]
            if len({c["expect"] for c in cases_ff}) >= 2:
                prs_ff = paraphrase_fn(
                    rng,
                    param_names=["amount", "rate", "floor_v"],
                    param_types=["i32", "i32", "i32"],
                    result_type="i32",
                    summary=f"Floored fee: max((amount * rate) / {d} + {flr}, floor_v).",
                    formula=f"max((amount * rate) / {d} + {flr}, floor_v)",
                    steps=f"scale amount*rate/{d}, add {flr}, and return max with floor_v",
                    domain_ctx="minimum-fee billing microkernel",
                    count=5,
                )
                out.append(
                    spec_cls(
                        f"v44b_fin_flr_{d}_{flr}",
                        "financial_fixed_point",
                        prs_ff,
                        ["i32", "i32", "i32"],
                        "i32",
                        ["i32"],
                        False,
                        toks_ff,
                        cases_ff,
                        "v44_symbolic_anchor",
                    )
                )

    # 6b. 4-arg quota slack/penalty & subnet/mask & 3-arg scalar/bitwise select combos
    p4_args = [
        (10, 20, 50, -1),
        (40, 15, 50, -2),
        (0, 0, 10, -5),
        (50, 0, 50, -9),
        (25, 30, 40, -3),
        (5, 10, 100, -4),
        (60, 10, 55, -7),
    ]
    for overhead in range(0, 20):
        toks_pq = [
            "local_get_0",
            "local_get_1",
            "i32_add",
            *([] if overhead == 0 else [*_c(overhead), "i32_add"]),
            "local_set_4",
            "local_get_4",
            "local_get_2",
            "i32_gt_s",
            "if_i32",
            "local_get_3",
            "else",
            "local_get_2",
            "local_get_4",
            "i32_sub",
            "end",
            "return",
        ]
        cases_pq = [
            {
                "args": [u, r, lim, err],
                "expect": err if (u + r + overhead) > lim else (lim - (u + r + overhead)),
            }
            for u, r, lim, err in p4_args
        ]
        if len({c["expect"] for c in cases_pq}) >= 2:
            prs_pq = paraphrase_fn(
                rng,
                param_names=["used", "req", "limit", "err_code"],
                param_types=["i32", "i32", "i32", "i32"],
                result_type="i32",
                summary=f"Quota guard with overhead {overhead}: return slack limit-(used+req+{overhead}) else err_code.",
                formula=f"err_code if used+req+{overhead}>limit else limit-(used+req+{overhead})",
                steps=f"sum used+req+{overhead}; return err_code on breach above limit else remaining slack",
                domain_ctx="API quota admission control",
                count=5,
            )
            out.append(
                spec_cls(
                    f"v44b_pol_qo_{overhead}",
                    "policy_agent_microkernels",
                    prs_pq,
                    ["i32", "i32", "i32", "i32"],
                    "i32",
                    ["i32"],
                    False,
                    toks_pq,
                    cases_pq,
                    "v44_symbolic_anchor",
                )
            )

    # 6c. 3-arg bitwise rot/shift-mask-xor-add combos (80 distinct -> ~350 rows!)
    bit3_args = [
        (0x12345678, 0x0F0F, 5),
        (255, 17, 3),
        (-1, 0xFF, 12),
        (42, 99, 1),
        (0xABCD, 0x00FF, 8),
        (1024, 15, 2),
        (0, 77, 4),
    ]
    for sh_v in range(1, 21):
        for bn, bt, bfn, bs in [
            ("xor", "i32_xor", lambda a, b: _i32(a ^ b), "^"),
            ("and", "i32_and", lambda a, b: _i32(a & b), "&"),
            ("or", "i32_or", lambda a, b: _i32(a | b), "|"),
            ("add", "i32_add", lambda a, b: _i32(a + b), "+"),
        ]:
            toks_b3 = [
                "local_get_0",
                *_c(sh_v),
                "i32_rotl",
                "local_get_1",
                bt,
                "local_get_2",
                "i32_xor",
                "return",
            ]
            cases_b3 = [
                {
                    "args": [x, m, k],
                    "expect": _i32(bfn(_i32((_u32(x) << sh_v) | (_u32(x) >> (32 - sh_v))), m) ^ k),
                }
                for x, m, k in bit3_args
            ]
            if len({c["expect"] for c in cases_b3}) >= 2:
                prs_b3 = paraphrase_fn(
                    rng,
                    param_names=["word", "mask", "salt"],
                    param_types=["i32", "i32", "i32"],
                    result_type="i32",
                    summary=f"Rotate word left {sh_v}, combine with mask via {bn}, then XOR salt.",
                    formula=f"(rotl32(word, {sh_v}) {bs} mask) ^ salt",
                    steps=f"apply 32-bit left rotation by {sh_v}, {bn} with mask, and XOR salt",
                    domain_ctx="ARX hash mixing",
                    count=4,
                )
                out.append(
                    spec_cls(
                        f"v44b_chk_rlm_{sh_v}_{bn}",
                        "checksum_hash_codec",
                        prs_b3,
                        ["i32", "i32", "i32"],
                        "i32",
                        [],
                        False,
                        toks_b3,
                        cases_b3,
                        "v44_symbolic_anchor",
                    )
                )

    # 6d. 3-arg scalar min/max/clamp/abs-diff with distinct affine multipliers (60 distinct -> ~280 rows!)
    for m in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12):
        for off in (0, 1, 3, 5, 7, 11):
            toks_sc = [
                "local_get_0",
                "local_get_1",
                "i32_sub",
                *_c(m),
                "i32_mul",
                "local_get_2",
                "i32_add",
                *([] if off == 0 else [*_c(off), "i32_add"]),
                "return",
            ]
            sc_args = [
                (10, 3, 2),
                (1, 5, 7),
                (0, 0, 4),
                (-4, 2, -1),
                (12, 12, 5),
                (7, 2, -3),
                (20, 6, 1),
            ]
            cases_sc = [
                {"args": [a, b, c], "expect": _i32((a - b) * m + c + off)} for a, b, c in sc_args
            ]
            prs_sc = paraphrase_fn(
                rng,
                param_names=["a", "b", "c"],
                param_types=["i32", "i32", "i32"],
                result_type="i32",
                summary=f"Compute (a - b) * {m} + c + {off} using wrapping i32 arithmetic.",
                formula=f"(a - b) * {m} + c + {off}",
                steps=f"subtract b from a, scale by {m}, add c and {off}",
                domain_ctx="linear delta scaling",
                count=4,
            )
            out.append(
                spec_cls(
                    f"v44b_sc_lin_{m}_{off}",
                    "scalar_arith",
                    prs_sc,
                    ["i32", "i32", "i32"],
                    "i32",
                    [],
                    False,
                    toks_sc,
                    cases_sc,
                    "v44_symbolic_anchor",
                )
            )

    return out
