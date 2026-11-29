# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The 2DSD Authors
"""Exercise the build resolver using a local URL and an isolated cache."""

import hashlib
import importlib.util
from pathlib import Path

import pytest


path = Path(__file__).resolve().parents[1] / "vllm-fork/tools/pinned_kernel_wheel.py"
module_spec = importlib.util.spec_from_file_location("pinned_kernel_wheel", path)
resolver = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(resolver)


@pytest.fixture
def files(tmp_path, monkeypatch):
    source = tmp_path / "source.whl"
    source.write_bytes(b"complete pinned wheel")
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("TWODSD_CACHE_DIR", str(cache))
    monkeypatch.delenv("TWODSD_KERNEL_WHEEL", raising=False)
    wheel = cache / "upstream.whl"
    spec = dict(filename=wheel.name, url=source.as_uri(),
                sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    return source, wheel, spec


def test_repairs_a_corrupt_cached_wheel_then_works_offline(files):
    source, wheel, spec = files
    wheel.write_bytes(b"incomplete")
    assert resolver.resolve(spec).read_bytes() == source.read_bytes()
    source.unlink()
    assert resolver.resolve(spec) == wheel


def test_bad_download_never_replaces_the_cache_and_can_retry(files):
    source, wheel, spec = files
    good = source.read_bytes()
    source.write_bytes(b"truncated")
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        resolver.resolve(spec)
    assert list(wheel.parent.iterdir()) == []
    source.write_bytes(good)
    assert resolver.resolve(spec).read_bytes() == good


def test_rejects_an_invalid_explicit_override_without_replacing_it(files, monkeypatch):
    source, wheel, spec = files
    monkeypatch.setenv("TWODSD_KERNEL_WHEEL", str(wheel))
    with pytest.raises(RuntimeError, match="not found"):
        resolver.resolve(spec)
    wheel.write_bytes(b"invalid explicit override")
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        resolver.resolve(spec)
    assert wheel.read_bytes() == b"invalid explicit override"
    monkeypatch.setenv("TWODSD_KERNEL_WHEEL", str(source))
    assert resolver.resolve(spec) == source
