"""A crashed re-embed checkpoint must not strand every later --resume run.

The cursor is a bare integer file written with ``open(path, 'w')``: a kill
between truncate and write left garbage, and the bare ``int()`` on the next
start raised forever. The write now goes through the shared atomic helper, and
a damaged cursor is reported but treated as a fresh start - which is safe
because the paging query only selects nodes still missing the vector.
"""
from __future__ import annotations

import os

import pytest

import reembed


def test_a_healthy_cursor_round_trips(tmp_path):
    cursor = tmp_path / ".reembed_Segment_emb_x.cursor"
    reembed._save_cursor(str(cursor), 12345)
    assert cursor.read_text(encoding="utf-8") == "12345"
    assert reembed._load_cursor(str(cursor)) == 12345


def test_an_absent_cursor_is_a_silent_fresh_start(tmp_path, capsys):
    assert reembed._load_cursor(str(tmp_path / "missing.cursor")) == 0
    assert capsys.readouterr().err == ""


def test_a_crashed_or_corrupt_cursor_does_not_strand_resume(tmp_path, capsys):
    """The hardware-failure case: a truncated checkpoint used to raise forever."""
    cursor = tmp_path / ".reembed_Segment_emb_x.cursor"
    cursor.write_text("1234", encoding="utf-8")
    cursor.write_text("123x", encoding="utf-8")  # torn write, trailing garbage

    assert reembed._load_cursor(str(cursor)) == 0
    err = capsys.readouterr().err
    assert "WARNING" in err and str(cursor) in err, err


def test_a_failed_cursor_write_keeps_the_previous_checkpoint(tmp_path, monkeypatch):
    cursor = tmp_path / ".reembed_Segment_emb_x.cursor"
    reembed._save_cursor(str(cursor), 40)

    def boom(*args, **kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        reembed._save_cursor(str(cursor), 80)

    assert cursor.read_text(encoding="utf-8") == "40"
    assert [p.name for p in tmp_path.iterdir()] == [cursor.name], "temp file stranded"
