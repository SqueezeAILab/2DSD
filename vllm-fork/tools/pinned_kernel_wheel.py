# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The 2DSD Authors
"""Resolve the checksummed upstream kernel wheel used by the 2DSD build."""

import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path


def _matches(path: Path, expected: str) -> bool:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def resolve(spec: dict) -> Path:
    expected = spec["sha256"]
    explicit = os.environ.get("TWODSD_KERNEL_WHEEL")
    if explicit:
        wheel = Path(explicit)
        if not wheel.is_file():
            raise RuntimeError(f"Kernel wheel not found: {wheel}")
        if not _matches(wheel, expected):
            raise RuntimeError(f"Pinned vLLM kernel wheel SHA256 mismatch: {wheel}")
        return wheel

    cache = Path(os.environ.get("TWODSD_CACHE_DIR", Path.home() / ".cache" / "2dsd"))
    wheel = cache / spec["filename"]
    if wheel.is_file() and _matches(wheel, expected):
        return wheel
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        part = Path(directory) / wheel.name
        with urllib.request.urlopen(spec["url"]) as source, part.open("wb") as output:
            shutil.copyfileobj(source, output)
        if not _matches(part, expected):
            raise RuntimeError(
                f"Pinned vLLM kernel wheel SHA256 mismatch: {spec['url']}"
            )
        os.replace(part, wheel)
    return wheel
