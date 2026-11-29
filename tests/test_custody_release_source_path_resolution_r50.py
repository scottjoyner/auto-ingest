"""Direct unit contract of ``release_source._resolve_under_root`` (round 50).

The end-to-end refusal contract (traversal, absolute key, symlink escape) is
already pinned in ``tests/test_custody_release_source.py``. This pins the
resolver's OWN contract, which had no direct test: it refuses untrustworthy key
*spellings* before touching disk, refuses non-string keys, refuses a symlink in
any component, and returns a path still inside the root for a clean key.

Hermetic: ``tmp_path`` only - no DB, no network, no compose, no live mount.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from auto_ingest.custody.release_source import _resolve_under_root


@pytest.fixture
def root(tmp_path):
    base = tmp_path / "card"
    (base / "sub").mkdir(parents=True)
    (base / "sub" / "f.mp4").write_bytes(b"x" * 16)
    (base / "real").mkdir()
    (base / "real" / "g.mp4").write_bytes(b"y" * 16)
    # one link in an intermediate component, one at the object itself
    (base / "linkdir").symlink_to(base / "real", target_is_directory=True)
    (base / "lf.mp4").symlink_to(base / "real" / "g.mp4")
    return base


@pytest.mark.parametrize("key", [
    "",                 # empty
    "   ",              # whitespace-only
    "\t\n",             # whitespace-only control characters
    None,               # not a string
    123,                # not a string
    ".",                # no path parts
    "sub/../f.mp4",     # '..' refused lexically, not normalised away
    "/etc/passwd",      # absolute
    "linkdir/g.mp4",    # symlink in an intermediate component
    "lf.mp4",           # symlink at the object itself
])
def test_untrustworthy_key_is_refused(root, key):
    assert _resolve_under_root(root, key) is None


def test_clean_nested_key_resolves_inside_root(root):
    got = _resolve_under_root(root, "sub/f.mp4")

    assert got == root.resolve() / "sub" / "f.mp4"
    assert got.is_file()
    assert got.relative_to(root.resolve()) == Path("sub/f.mp4")
