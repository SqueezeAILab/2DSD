# SPDX-License-Identifier: Apache-2.0
"""Read 2DSD exports and upstream DSpark configurations without altering the checkpoint."""
import json
from pathlib import Path


def read_drafter_config(path):
    config = json.loads((Path(path) / "config.json").read_text())
    if "loopedtf_drafter" in config:
        return config
    if config.get("architectures") == ["Qwen3DSparkModel"]:
        settings = config["dflash_config"]
        if (config.get("attention_bias") or config.get("sliding_window") is not None
                or any(kind != "full_attention" for kind in config.get("layer_types", ()))
                or settings.get("attention_mode") != "gqa" or settings.get("projector_type") != "dspark"
                or not settings.get("enable_confidence_head") or not settings.get("confidence_head_with_markov")
                or settings.get("confidence_head_alpha", 1.) != 1.):
            raise ValueError("Unsupported native DSpark attention, projector or confidence head")
        return {**config, "loopedtf_drafter": {
            "input_format": "loop-context",
            "unrolled_target_layers": tuple(settings["target_layer_ids"]),
            "num_target_layers": config["num_target_layers"],
            "dspark": {"markov_head_type": settings["markov_head_type"], "markov_rank": settings["markov_rank"],
                       "sample_from_anchor": config.get("sample_from_anchor", True)},
        }}
    return config
