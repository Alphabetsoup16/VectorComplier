"""Unit tests for canonical prompt-only interface extraction & NeuralInterfaceExtractor."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler.interface_extractor import (  # noqa: E402
    NeuralInterfaceExtractor,
    canonical_sig_id,
    infer_interface_from_prompt,
)


class InterfaceExtractorTest(unittest.TestCase):
    def test_canonical_sig_ids(self) -> None:
        self.assertEqual(canonical_sig_id(["i32", "i32"], "i32", [], False), 0)
        self.assertEqual(canonical_sig_id(["i64", "i64"], "i64", [], False), 1)
        self.assertEqual(canonical_sig_id(["f32", "f32"], "f32", [], False), 2)
        self.assertEqual(canonical_sig_id(["i32", "i32"], "i32", ["i32", "i32"], True), 3)
        self.assertEqual(canonical_sig_id(["i32"], "i32", ["i32", "i32", "i32", "i32"], False), 4)
        self.assertEqual(canonical_sig_id(["i64"], "i64", ["i32"], True), 3)

    def test_hex_and_binary_literals(self) -> None:
        h = infer_interface_from_prompt("Compute (0xFF0A & 0xFF) | 0b1010.")
        self.assertEqual(h.sig_id, 0)
        self.assertEqual([a["value"] for a in h.typed_args], [0xFF0A, 0b1010])
        self.assertIn("& 0xFF", h.spec_prompt)

    def test_repeated_variable_reuse(self) -> None:
        sq = infer_interface_from_prompt("Compute i32 37 * 37 + 128.")
        self.assertEqual(sq.param_types, ["i32", "i32"])
        self.assertEqual([a["value"] for a in sq.typed_args], [37, 128])
        self.assertIn("a * a + b", sq.spec_prompt)

        diff_sq = infer_interface_from_prompt("Compute i32 (93 - 47) * (93 - 47).")
        self.assertEqual(diff_sq.param_types, ["i32", "i32"])
        self.assertEqual([a["value"] for a in diff_sq.typed_args], [93, 47])
        self.assertIn("(a - b) * (a - b)", diff_sq.spec_prompt)

        cross = infer_interface_from_prompt("Compute i32 27 * 19 + 27 + 19.")
        self.assertEqual(cross.param_types, ["i32", "i32"])
        self.assertEqual([a["value"] for a in cross.typed_args], [27, 19])
        self.assertIn("a * b + a + b", cross.spec_prompt)

        eq_same = infer_interface_from_prompt("Return 1 if i32 409 == 409 else 0.")
        self.assertEqual(eq_same.param_types, ["i32", "i32"])
        self.assertEqual([a["value"] for a in eq_same.typed_args], [409, 409])
        eq_word = infer_interface_from_prompt("Is 777 equal to 777? Answer true or false.")
        self.assertEqual(eq_word.param_types, ["i32", "i32"])
        self.assertEqual([a["value"] for a in eq_word.typed_args], [777, 777])

    def test_slice_variants(self) -> None:
        # Single i32 slice -> 4 locals, sig_id=3
        s1 = infer_interface_from_prompt("Sum the elements of [4, -2, 7, 1].")
        self.assertTrue(s1.has_memory)
        self.assertEqual(s1.sig_id, 3)
        self.assertEqual(s1.locs, ["i32", "i32", "i32", "i32"])
        self.assertEqual([a["value"] for a in s1.typed_args], [0, 4])
        self.assertEqual(s1.memory_hex, struct.pack("<4i", 4, -2, 7, 1).hex())

        # Slice + scalar operand
        s_sc = infer_interface_from_prompt("Count elements > 5 in [1, 7, 3, 9, 5].")
        self.assertTrue(s_sc.has_memory)
        self.assertEqual(s_sc.sig_id, 3)
        self.assertEqual(s_sc.param_types, ["i32", "i32", "i32"])
        self.assertEqual([a["value"] for a in s_sc.typed_args], [0, 5, 5])

        # Byte (u8) slice
        sb = infer_interface_from_prompt("Compute the XOR of bytes [65, 66, 67, 10].")
        self.assertTrue(sb.has_memory)
        self.assertEqual(sb.sig_id, 3)
        self.assertEqual(sb.memory_hex, bytes([65, 66, 67, 10]).hex())

        # Two equal-length slices (dot product)
        s2 = infer_interface_from_prompt("Compute the dot product of [1, 2, 3] and [4, 5, 6].")
        self.assertTrue(s2.has_memory)
        self.assertEqual(s2.sig_id, 3)
        self.assertEqual(s2.param_types, ["i32", "i32", "i32"])
        self.assertEqual([a["value"] for a in s2.typed_args], [0, 12, 3])

        # Two unequal-length slices
        s2u = infer_interface_from_prompt("Count matching prefix of [1, 2] and [1, 2, 3].")
        self.assertEqual(s2u.param_types, ["i32", "i32", "i32", "i32"])
        self.assertEqual([a["value"] for a in s2u.typed_args], [0, 2, 8, 3])

    def test_i64_and_f32_detection(self) -> None:
        i64_if = infer_interface_from_prompt("Compute 64-bit integer product of 100000 and 200000.")
        self.assertEqual(i64_if.result_type, "i64")
        self.assertEqual(i64_if.sig_id, 1)

        f32_if = infer_interface_from_prompt("Compute float 3.5 + 1.25.")
        self.assertEqual(f32_if.result_type, "f32")
        self.assertEqual(f32_if.sig_id, 2)

        isqrt_if = infer_interface_from_prompt("Compute integer square root of 144.")
        self.assertEqual(isqrt_if.result_type, "i32")
        self.assertEqual(isqrt_if.sig_id, 4)

    def test_declared_inputs_and_result_are_independent(self) -> None:
        for names, arity in [("a, b", 2), ("a, b, c", 3), ("a, b, c, and d", 4)]:
            with self.subTest(names=names):
                iface = infer_interface_from_prompt(f"Given i32 {names}, return a+b.")
                self.assertEqual(iface.param_types, ["i32"] * arity)
                self.assertEqual([arg["value"] for arg in iface.typed_args], [None] * arity)

        for result in ("i32", "i64"):
            with self.subTest(result=result):
                iface = infer_interface_from_prompt(f"Convert 32-bit integer x to {result}.")
                self.assertEqual(iface.param_types, ["i32"])
                self.assertEqual(iface.result_type, result)

        iface = infer_interface_from_prompt("Given i32 a = 3 and f32 b = 2.5, return i64.")
        self.assertEqual(iface.param_types, ["i32", "f32"])
        self.assertEqual(iface.result_type, "i64")
        self.assertEqual([arg["value"] for arg in iface.typed_args], [3, 2.5])

    def test_symbolic_float_bindings_distinguish_missing_and_zero_values(self) -> None:
        for clause, expected in [("", [None, None]), (", where b = 0.0 and a = 1.5", [1.5, 0.0])]:
            with self.subTest(clause=clause):
                iface = infer_interface_from_prompt(
                    f"Find the larger of two f32 values a and b{clause}."
                )
                self.assertEqual(iface.param_types, ["f32", "f32"])
                self.assertEqual([arg["value"] for arg in iface.typed_args], expected)

    def test_result_descriptions_cannot_extend_input_declarations(self) -> None:
        for clause, result in [
            ("return 32-bit integer result", "i32"),
            ("return an i64 result", "i64"),
            ("convert to a 64-bit integer result", "i64"),
        ]:
            with self.subTest(clause=clause):
                iface = infer_interface_from_prompt(f"Given i32 x, {clause}.")
                self.assertEqual(iface.param_types, ["i32"])
                self.assertEqual(iface.result_type, result)
                self.assertEqual(iface.typed_args, [{"type": "i32", "value": None}])

    def test_return_expressions_do_not_supply_input_values(self) -> None:
        for prompt, expected in [
            ("Given i32 x=1, return 1 if x=2 else 0.", 1),
            ("Given i32 x=0, return 1 if x = 2 else 0.", 0),
            ("Given i32 x, return 1 if x=2 else 0.", None),
            ("Given i32 x, compute 1 if x=2 else 0.", None),
            ("Given i32 x, return 1 if x=2 else 0, where x=3.", 3),
        ]:
            with self.subTest(prompt=prompt):
                iface = infer_interface_from_prompt(prompt)
                self.assertEqual(iface.typed_args, [{"type": "i32", "value": expected}])

    def test_neural_extractor_round_trip_and_hook(self) -> None:
        ext = NeuralInterfaceExtractor.random_init(d_model=32, hidden_dim=16, layer_split=20)
        # Force high confidence for 4 locals on head
        ext.w_locs.fill(0.0)
        ext.b_locs = np.array([-5.0, -5.0, 5.0], dtype=np.float32)
        h = np.random.default_rng(7).normal(size=(5, 32)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ie.safetensors"
            ext.save(p, dtype="float16")
            loaded = NeuralInterfaceExtractor.load(p)
        pred = loaded.predict(h)
        self.assertEqual(pred.n_locals, 4)
        self.assertGreater(pred.needs_locals_prob, 0.99)
        upgraded = infer_interface_from_prompt(
            "Evaluate something unusual for 12.",
            iter_locals=4,
            neural_extractor=loaded,
            hidden_states=h,
        )
        self.assertEqual(upgraded.locs, ["i32", "i32", "i32", "i32"])
        self.assertEqual(upgraded.sig_id, 4)
