"""Hermetic tests for the pure fleet-batch item fan-out helper.

``auto_ingest.fleet_batch.build_items`` is the one part of the batch CLI that
never talks to AssistX: it merges an explicit ``--items`` list with a
``--input``/``--glob`` folder scan and de-duplicates while preserving order.
That ordering is the contract the fleet nodes rely on (the first occurrence of
an item wins), so it is worth pinning down without a live server, credentials
or large media. The fixtures here are empty files under ``tmp_path``.

Run with system python3:  python3 -m pytest tests/test_fleet_batch_items.py
"""
from __future__ import annotations

import argparse

from auto_ingest.fleet_batch import build_items


def _args(*, items=None, input=None, glob=None) -> argparse.Namespace:
    return argparse.Namespace(items=items, input=input, glob=glob)


def test_explicit_items_dedupe_preserves_first_seen_order():
    got = build_items(_args(items=["a.txt", "b.txt", "a.txt", "c.txt", "b.txt"]))
    assert got == ["a.txt", "b.txt", "c.txt"]


def test_glob_expansion_is_sorted_and_scoped_to_input_dir(tmp_path):
    d = tmp_path / "dashcam"
    d.mkdir()
    for name in ("z.mp4", "a.mp4", "m.mp4", "ignore.txt"):
        (d / name).write_bytes(b"")  # tiny, empty fixtures
    got = build_items(_args(input=str(d), glob="*.mp4"))
    assert got == [str(d / "a.mp4"), str(d / "m.mp4"), str(d / "z.mp4")]


def test_explicit_items_precede_glob_matches_and_dedupe_across_both(tmp_path):
    d = tmp_path / "frames"
    d.mkdir()
    (d / "b.jpg").write_bytes(b"")
    (d / "a.jpg").write_bytes(b"")
    explicit = str(d / "a.jpg")
    got = build_items(_args(items=[explicit, "loose.jpg"], input=str(d), glob="*.jpg"))
    assert got == [explicit, "loose.jpg", str(d / "b.jpg")]


def test_glob_without_input_is_ignored():
    # A --glob with no --input must not scan the current working directory.
    assert build_items(_args(items=["x"], glob="*.mp4")) == ["x"]


def test_no_matches_and_no_items_is_empty(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    assert build_items(_args(input=str(d), glob="*.none")) == []
    assert build_items(_args()) == []
