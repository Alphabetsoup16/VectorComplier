"""Integration test for the runnable multi-tenant vLLM/SGLang demo."""

from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


class MultiTenantDemoTest(unittest.TestCase):
    def test_vllm_sglang_multi_tenant_demo_invariants(self) -> None:
        manifold_bin = REPO_ROOT / "target" / "release" / "manifold"
        if (
            not manifold_bin.is_file()
            and not (Path.home() / ".local" / "bin" / "manifold").is_file()
            and not os.environ.get("MANIFOLD_BIN")
        ):
            self.skipTest("manifold binary not available locally")

        demo_path = REPO_ROOT / "examples" / "vllm_sglang_multi_tenant_demo.py"
        spec = importlib.util.spec_from_file_location("vc_multi_tenant_demo", demo_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        report = mod.run_demo(print_output=False)
        self.assertGreaterEqual(report["vllm_tap"]["prefill_captures"], 1)
        self.assertGreaterEqual(report["vllm_tap"]["decode_skips"], 1)
        self.assertGreaterEqual(report["sglang_tap"]["prefill_captures"], 1)
        self.assertGreaterEqual(report["sglang_tap"]["decode_skips"], 1)
        self.assertEqual(report["tenant_a_fintech"]["cold_result"], 875)
        self.assertEqual(report["tenant_a_fintech"]["warm_result_capped"], 1000)
        self.assertTrue(report["tenant_a_fintech"]["warm_restarted_hit"])
        self.assertTrue(report["tenant_a_fintech"]["warm_requires_execution"])
        self.assertTrue(report["tenant_a_fintech"]["split_meta_exists"])
        self.assertTrue(report["tenant_b_rbac"]["cross_tenant_hit_blocked"])
        self.assertEqual(report["tenant_b_rbac"]["conformal_high_action"], "execute")
        self.assertNotEqual(report["tenant_b_rbac"]["conformal_low_action"], "execute")
        self.assertEqual(report["tenant_b_rbac"]["warm_allow_result"], 0)
        self.assertEqual(report["tenant_c_chat"]["logit_diff"], 0.0)
        self.assertEqual(report["tenant_c_chat"]["wasmtime_calls"], 0)


if __name__ == "__main__":
    unittest.main()
