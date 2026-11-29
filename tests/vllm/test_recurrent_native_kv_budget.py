"""Admission and compatibility for the stock single-sequence native cache."""

from unittest.mock import patch

import pytest


@pytest.mark.parametrize(
    ("fit", "sequences", "prefix_cache", "watermark", "override", "expected_blocks"),
    [
        (True, 1, False, 0, None, 5),  # Four prompt blocks plus the null block.
        (False, 1, False, 0, None, 64),
        (True, 2, False, 0, None, 64),
        (True, 1, True, 0, None, 64),
        (True, 1, False, 0.1, None, 64),
        (True, 1, False, 0, 17, 17),
    ],
)
def test_single_sequence_stock_cache_preserves_configured_capacities(
    fit, sequences, prefix_cache, watermark, override, expected_blocks
):
    from types import SimpleNamespace

    import torch
    from vllm.config import CacheConfig
    from vllm.v1.core.kv_cache_utils import get_kv_cache_configs
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    cache = CacheConfig(
        fit_kv_cache_to_single_request=fit,
        enable_prefix_caching=prefix_cache,
        num_gpu_blocks_override=override,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=64, original_max_model_len=64),
        scheduler_config=SimpleNamespace(
            max_num_seqs=sequences,
            disable_hybrid_kv_cache_manager=False,
            watermark=watermark,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=cache,
        max_in_flight_tokens=64,
        kv_transfer_config=None,
        speculative_config=None,
    )
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16
    )
    [layout] = get_kv_cache_configs(config, [{"layer": spec}], [64 * spec.page_size_bytes])
    assert layout.num_blocks == expected_blocks
    assert CacheConfig(fit_kv_cache_to_single_request=True).compute_hash() == CacheConfig().compute_hash()


@pytest.mark.parametrize("memory", [None, 256 << 20])
def test_recurrent_weight_holder_budget_is_sized_only_for_the_default(tmp_path, memory):
    from vllm.v1.spec_decode.twodsd import TwoDSD

    class ReachedNativeLLM(Exception):
        pass

    (tmp_path / "config.json").write_text('{"model_type": "ouro"}')
    options = {} if memory is None else {"kv_cache_memory_bytes": memory}
    with (
        patch("vllm.LLM", side_effect=ReachedNativeLLM) as native,
        pytest.raises(ReachedNativeLLM),
    ):
        TwoDSD(str(tmp_path), block_size=1, max_model_len=2048, **options)
    configured = native.call_args.kwargs
    assert configured["max_model_len"] == 512
    assert configured["max_num_seqs"] == 1
    assert configured["fit_kv_cache_to_single_request"] is (memory is None)
    assert configured["kv_cache_memory_bytes"] == (memory or 1 << 30)
