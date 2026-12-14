# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The 2DSD Authors
"""training.drafter.train on CPU: the block and epochs that --drafter-type dflash2 takes from each model's config,
and the allocator setting the trainer starts with."""
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from training.common.cli import flags_given, parse_with_config
from training.drafter import train

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "drafter"
PAPER = ("ouro-1.4b-thinking-w64", "ouro-1.4b-thinking-original", "ouro-2.6b-thinking-w64",
         "ouro-2.6b-thinking-original", "nanbeige4.2-3b-w64", "nanbeige4.2-3b-original", "dory1.0-4b-w64")


def resolve(*argv):
    """The run's drafters, block length and epochs, as train.main resolves them."""
    parser = train.build_parser()
    args, given = parse_with_config(parser, list(argv)), flags_given(parser, list(argv))
    if args.drafter_type:
        train.apply_drafter_type(args, given)
    recipes = [train.parse_drafter(spec)[3] for spec in args.drafter]
    return args.drafter, train.run_block_length(recipes, args, given), train.run_epochs(recipes, args, given)


class DFlash2Block(unittest.TestCase):
    def test_the_papers_models_train_dflash2_on_blocks_of_16_for_20_epochs(self):
        """The released DFlash-2 drafters of the paper's models: blocks of 16, 20 epochs, without --k-max."""
        for name in PAPER:
            with self.subTest(config=name):
                config = str(CONFIGS / f"{name}.json")
                drafters, block, epochs = resolve("--config", config, "--drafter-type", "dflash2")
                self.assertEqual((len(drafters), drafters[0].split(":")[0], block, epochs), (1, "dflash2", 16, 20))
                # The other types keep their own; the command line still sets the block and the epochs.
                self.assertEqual(resolve("--config", config, "--drafter-type", "dflash")[1:], (16, 6))
                self.assertEqual(resolve("--config", config, "--drafter-type", "dspark")[1:], (8, 10))
                self.assertEqual(resolve("--config", config, "--drafter-type", "dflash2", "--k-max", "8",
                                         "--epochs", "3")[1:], (8, 3))
                # The config's DFlash drafter is unchanged.
                self.assertEqual(resolve("--config", config)[1:], (16, 6))

    def test_inkling_and_a_run_without_a_config_keep_dflash2s_block_of_8(self):
        self.assertEqual(resolve("--config", str(CONFIGS / "inkling-2-mini-varloop.json"),
                                 "--drafter-type", "dflash2")[1:], (8, 20))
        self.assertEqual(resolve("--drafter", "d:5:1=1:dflash2")[1:], (8, 20))
        self.assertEqual(resolve("--drafter", "d:5:1=1:dflash2", "--dflash2-k-max", "16")[1:], (16, 20))
        with self.assertRaisesRegex(ValueError, "dflash2 trains blocks of 16"):
            resolve("--config", str(CONFIGS / "ouro-1.4b-thinking-w64.json"),
                    "--drafter", "a:5:1=1:dflash2", "b:5:1=1:dspark")


class AllocatorSetting(unittest.TestCase):
    def test_expandable_segments_by_default_and_a_given_setting_is_kept(self):
        """Set before CUDA starts (train.main stops here at its first argument check, without --model)."""
        for environ, expected in (({}, {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}),
                                  ({"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512"},
                                   {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512"}),
                                  ({"PYTORCH_ALLOC_CONF": "expandable_segments:False"},
                                   {"PYTORCH_ALLOC_CONF": "expandable_segments:False"})):
            with self.subTest(environ=environ):
                with patch.dict(os.environ, environ, clear=True), patch("sys.stderr"):
                    with self.assertRaises(SystemExit):
                        train.main([])
                    seen = {key: os.environ[key] for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
                            if key in os.environ}
                self.assertEqual(seen, expected)


if __name__ == "__main__":
    unittest.main()
