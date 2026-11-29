# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The 2DSD Authors
"""Journal and throughput conventions of scripts/benchmark.py (standard library only).

  decode throughput    (output tokens - 1) / decode seconds, pooled over responses as the sum of tokens over
                       the sum of seconds; the first token belongs to prefill.
  repetition filter    a response that hit its output budget and whose final 2048 tokens have fewer than half
                       distinct 16-grams is left out of the repetition-filtered rate.
  journal              one JSON record per line, appended with fsync; only an interrupted final line may be
                       malformed, and it is dropped before appending.
  run identity         every record carries the settings of its run; a file holds one run only.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

LOOP_TAIL, LOOP_NGRAM, LOOP_DISTINCT = 2048, 16, 0.5
TABLE_BENCHMARK = {"aime24": "aime24/25", "aime25": "aime24/25"}  # one column in the paper's tables


def request_seed(seed: int, row_id: str, repeat: int = 0) -> int:
    """Per-request sampling seed, the same for every method."""
    digest = hashlib.sha256(f"{seed}:{row_id}:{repeat}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def repetitive(output_ids: list[int], capped: bool) -> bool:
    if not capped:
        return False
    tail = output_ids[-LOOP_TAIL:]
    grams = [tuple(tail[i : i + LOOP_NGRAM]) for i in range(len(tail) - LOOP_NGRAM + 1)]
    return len(set(grams)) / max(len(grams), 1) < LOOP_DISTINCT


def capped(row: dict) -> bool:
    """Stopped by the output budget rather than by EOS."""
    return not row["stopped_by_eos"] and len(row["output_ids"]) >= row["max_new"]


def scan_jsonl(path: Path, consume) -> int | None:
    """Visit completed records in order and return the byte offset of an interrupted final line."""
    if not path.exists():
        return None
    with path.open("rb") as handle:
        start = 0
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except ValueError:
                    if any(rest.strip() for rest in handle):
                        raise ValueError(f"{path}: line {number} is not a valid JSON record "
                                         "(only an interrupted final line is skipped)") from None
                    return start
                consume(row)
            start += len(line)
    return None


def parse_jsonl(path: Path) -> tuple[list[dict], int | None]:
    """Records of a JSONL file and the byte offset of a torn final line (None without one)."""
    rows = []
    torn = scan_jsonl(path, rows.append)
    return rows, torn


def read_jsonl(path: Path) -> list[dict]:
    return parse_jsonl(path)[0]


def prepare_append(path: Path) -> None:
    """Drop a torn final line and end the last record with a newline, so appended records stay readable."""
    if not path.exists():
        return
    torn = scan_jsonl(path, lambda row: None)
    with path.open("r+b") as handle:
        end = handle.truncate(torn) if torn is not None else handle.seek(0, os.SEEK_END)
        if end:
            handle.seek(end - 1)
            if handle.read(1) != b"\n":
                handle.write(b"\n")


def identity_mismatch(rows: list[dict], identity: dict) -> str | None:
    """Why result rows are not of the run with this identity, or None if they all are."""
    for row in rows:
        recorded = row.get("run_identity")
        if not isinstance(recorded, dict):
            return "rows without a run identity"
        changed = sorted(k for k in identity.keys() | recorded.keys() if recorded.get(k) != identity.get(k))
        if changed:
            return "different " + ", ".join(changed)
    return None


def completed_requests(path: Path, identity: dict) -> tuple[set, str | None]:
    """Check the journal identity and retain only the IDs needed to resume generation."""
    done = set()
    mismatch = None

    def remember(row):
        nonlocal mismatch
        if mismatch is None:
            mismatch = identity_mismatch([row], identity)
            if mismatch is None:
                done.add(row["id"])

    scan_jsonl(path, remember)
    return done, mismatch
