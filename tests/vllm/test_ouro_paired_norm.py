"""Ouro's decode norm fusion must reproduce vLLM's BF16 operations and taps."""

import unittest

import torch
from vllm.model_executor.models.ouro_paired_norm import apply_norm_pair, norm_pair


class Fallback(unittest.TestCase):
    def test_custom_norm_observes_calls_and_preserves_feature_before_next_norm(self):
        calls = []

        def first(x):
            calls.append("first")
            return x * 2

        def second(x, residual):
            calls.append("second")
            return x - residual, residual + 100

        x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        skip = torch.ones_like(x)
        tap = torch.empty(3, 8)[:, ::2]
        hidden, next_skip = apply_norm_pair(x, skip, first, second, tap, False)
        self.assertEqual(calls, ["first", "second"])
        torch.testing.assert_close(tap, 2 * x + skip)
        torch.testing.assert_close(hidden, 2 * x - skip)
        torch.testing.assert_close(next_skip, skip + 100)


@unittest.skipUnless(torch.version.cuda and torch.cuda.is_available(), "requires CUDA")
class OriginalCudaKernels(unittest.TestCase):
    def test_output_and_rounded_residual_match_each_vector_kernel(self):
        from vllm import _custom_ops as ops

        if torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("requires native BF16")
        generator = torch.Generator(device="cuda").manual_seed(789)
        for rows, width in [(1, 256), (5, 768), (17, 2048), (129, 3072), (256, 2048)]:
            with self.subTest(rows=rows, width=width):

                def values(*shape):
                    return torch.randn(
                        *shape, device="cuda", generator=generator
                    ).bfloat16()

                x, weight1, weight2 = values(rows, width), values(width), values(width)
                reference = torch.empty_like(x)
                ops.rms_norm(reference, x, weight1, 1e-6)
                residual = values(rows, width)
                residual[:, ::3] = -reference[:, ::3]  # cancellation in the BF16 add
                skip = residual.clone()
                ops.fused_add_rms_norm(reference, skip, weight2, 2e-5)
                untouched = x.clone()
                out, actual_skip = norm_pair(x, residual, weight1, weight2, 1e-6, 2e-5)
                self.assertTrue(torch.equal(untouched, x))
                self.assertTrue(torch.equal(actual_skip, skip))
                self.assertTrue(torch.equal(out, reference))
