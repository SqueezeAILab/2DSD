"""argparse with a JSON file of defaults (``--config``); explicit flags override the file."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def check_sampling_args(parser, args):
    """Validate the active sampling flags before a generation CLI loads its model."""
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    if args.temperature > 0:
        for key in ("top_p", "proposal_top_p"):
            value = getattr(args, key, None)
            if value is not None and not 0 < value <= 1:
                parser.error(f"--{key.replace('_', '-')} must be in (0, 1] when sampling")


def parse_with_config(parser, argv=None):
    """Parse argv after loading the optional ``--config`` JSON as parser defaults.

    Keys are argparse destinations (``replay_batch_tokens``, not ``--replay-batch-tokens``); keys
    starting with ``_`` are comments. Unknown keys are an error, so a config cannot silently miss.
    """
    known, _ = parser.parse_known_args(argv)
    if getattr(known, "config", None):
        values = json.loads(Path(known.config).read_text())
        values = {k: v for k, v in values.items() if not k.startswith("_")}
        unknown = set(values) - {action.dest for action in parser._actions}
        if unknown:
            parser.error(f"{known.config}: unknown keys {sorted(unknown)}")
        parser.set_defaults(**values)
    return parser.parse_args(argv)


def flags_given(parser, argv=None):
    """Destinations of the flags on the command line itself: neither the parser's defaults nor ``--config``."""
    unset = object()
    probe, _ = parser.parse_known_args(argv, argparse.Namespace(**{a.dest: unset for a in parser._actions}))
    return {dest for dest, value in vars(probe).items() if value is not unset}
