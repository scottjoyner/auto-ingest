"""Hermetic tests for the pure ASR transcript de-duplication helpers.

No ML stack, database, network or filesystem is involved: every subject is a
pure function over in-memory strings/mappings. Import the module directly (not
via ``auto_ingest.ingest.__init__``, which lazily imports the torch-heavy
``transcripts`` submodule).

Run with system python3:  python3 -m pytest tests/test_transcript_dedupe.py
"""
from __future__ import annotations

import pytest

from auto_ingest.ingest.transcript_dedupe import (
    dedupe_lines,
    dedupe_segments,
    is_repetitive_loop,
    normalize_transcript_text,
)


# ---------------------------------------------------------------------------
# normalize_transcript_text
# ---------------------------------------------------------------------------
def test_normalize_case_punctuation_and_whitespace():
    assert normalize_transcript_text("Hello,  WORLD!") == "hello world"
    assert normalize_transcript_text("  hello\tworld\n") == "hello world"
    assert normalize_transcript_text("It's fine.") == "it s fine"
    assert normalize_transcript_text("a--b") == "a b"


def test_normalize_unicode_nfkc_and_casefold():
    # NFKC folds fullwidth forms and compatibility characters; casefold is
    # stronger than lower() for non-ASCII (e.g. German sharp s).
    assert normalize_transcript_text("ＡＢＣ") == "abc"
    assert normalize_transcript_text("Straße") == normalize_transcript_text("STRASSE")
    assert normalize_transcript_text("ﬁle") == "file"  # ligature -> "fi" + "le"


def test_normalize_empty_and_none():
    assert normalize_transcript_text(None) == ""
    assert normalize_transcript_text("") == ""
    assert normalize_transcript_text("   !!! ") == ""


@pytest.mark.parametrize(
    "a,b",
    [
        ("Hello, world!", "hello world"),
        ("I'm here.", "i m here"),
        ("café", "CAFÉ"),
        ("what??", "what"),
    ],
)
def test_normalize_equivalence_classes(a, b):
    assert normalize_transcript_text(a) == normalize_transcript_text(b)


# ---------------------------------------------------------------------------
# dedupe_lines
# ---------------------------------------------------------------------------
def test_dedupe_lines_collapses_consecutive_stutter_keeping_original():
    lines = ["Hello there.", "Hello,  THERE!", "How are you?"]
    assert dedupe_lines(lines) == ["Hello there.", "How are you?"]
    # first occurrence is preserved verbatim, not rewritten to its key
    assert dedupe_lines(["  Hi  ", "hi", "HI!"]) == ["  Hi  "]


def test_dedupe_lines_keeps_non_consecutive_repeats():
    # A refrain recurring later in a conversation is not an ASR stutter.
    lines = ["we go", "we go", "okay then", "we go"]
    assert dedupe_lines(lines) == ["we go", "okay then", "we go"]


def test_dedupe_lines_drop_empty_and_none():
    lines = ["", None, "   ", "hi", None, "hi", "!!!", "bye"]
    assert dedupe_lines(lines) == ["hi", "bye"]
    # opt out: blanks are kept (but consecutive blanks still collapse)
    assert dedupe_lines(["", "hi", " ", "hi"], drop_empty=False) == ["", "hi", " ", "hi"]


def test_dedupe_lines_exact_mode():
    lines = ["Hi", "HI", "hi"]
    assert dedupe_lines(lines, normalize=False) == ["Hi", "HI", "hi"]
    assert dedupe_lines(["Hi", "Hi", "hi"], normalize=False) == ["Hi", "hi"]


def test_dedupe_lines_empty_input_and_generator():
    assert dedupe_lines([]) == []
    assert dedupe_lines(iter(["a", "a", "b"])) == ["a", "b"]


# ---------------------------------------------------------------------------
# dedupe_segments
# ---------------------------------------------------------------------------
def _seg(text, start, end):
    return {"id": f"s-{start}", "text": text, "start": start, "end": end}


def test_dedupe_segments_collapses_run_and_extends_end():
    segs = [
        _seg("Hello there.", 0.0, 1.0),
        _seg("hello, THERE!", 1.0, 2.5),
        _seg("hello there", 2.5, 3.0),
        _seg("Moving on.", 3.0, 4.0),
    ]
    out = dedupe_segments(segs)
    assert len(out) == 2
    assert out[0]["text"] == "Hello there."
    assert out[0]["end"] == 3.0  # furthest end of the collapsed run
    assert out[1]["text"] == "Moving on."


def test_dedupe_segments_does_not_mutate_input():
    original = [_seg("a", 0, 1), _seg("A!", 1, 2)]
    snapshot = [dict(s) for s in original]
    out = dedupe_segments(original)
    assert original == snapshot
    assert out[0] is not original[0]
    out[0]["end"] = 99
    assert original[0]["end"] == 1


def test_dedupe_segments_drops_empty_and_handles_none_text():
    segs = [
        {"text": "", "start": 0, "end": 1},
        {"text": None, "start": 1, "end": 2},
        {"text": "!!!", "start": 2, "end": 3},
        _seg("real line", 3, 4),
    ]
    assert dedupe_segments(segs) == [{"text": "real line", "start": 3, "end": 4, "id": "s-3"}]


def test_dedupe_segments_keeps_non_consecutive_duplicates():
    segs = [
        _seg("same", 0, 1),
        _seg("other", 1, 2),
        _seg("SAME!", 2, 3),
    ]
    assert [s["text"] for s in dedupe_segments(segs)] == ["same", "other", "SAME!"]


def test_dedupe_segments_extend_end_is_opt_in_and_handles_bad_values():
    segs = [_seg("dup", 0, 5.0), _seg("DUP", 5.0, 2.0)]
    assert dedupe_segments(segs)[0]["end"] == 5.0  # monotonic: never shrink
    assert dedupe_segments(segs, extend_end=False)[0]["end"] == 5.0
    # non-numeric end: keep the first, no exception
    bad = [{"text": "dup", "end": 1}, {"text": "DUP", "end": "n/a"}]
    assert dedupe_segments(bad)[0]["end"] == 1


def test_dedupe_segments_missing_keys_and_empty():
    assert dedupe_segments([]) == []
    # a mapping with no text is an empty segment: dropped by default, kept if
    # the caller asks to retain blanks
    assert dedupe_segments([{"start": 0, "end": 1}]) == []
    assert dedupe_segments([{"start": 0, "end": 1}], drop_empty=False) == [
        {"start": 0, "end": 1}
    ]
    assert dedupe_segments([{"text": "x"}], drop_empty=False) == [{"text": "x"}]


def test_dedupe_segments_exact_mode():
    segs = [_seg("Hi", 0, 1), _seg("HI", 1, 2)]
    assert len(dedupe_segments(segs, normalize=False)) == 2


# ---------------------------------------------------------------------------
# is_repetitive_loop
# ---------------------------------------------------------------------------
def test_loop_detection_threshold():
    assert is_repetitive_loop(["please", "please", "please"])
    assert not is_repetitive_loop(["please", "please"])
    assert is_repetitive_loop(["a", "please!", "PLEASE", "please?", "done"],
                              min_repeats=3)


def test_loop_detection_ignores_short_and_empty_lines():
    # short interjections are speech, not a hallucination loop
    assert not is_repetitive_loop(["yeah", "yeah", "yeah", "yeah"])
    assert not is_repetitive_loop(["", "", "", "okay", "okay", "okay"])
    assert not is_repetitive_loop([])


def test_loop_detection_custom_min_chars_and_generator():
    assert is_repetitive_loop(iter(["uh", "uh", "uh"]), min_chars=2)
    assert not is_repetitive_loop(["uh", "uh", "uh"], min_chars=3)
    assert is_repetitive_loop(["Hi", "HI", "Hi"], min_repeats=2, min_chars=1)


def test_loop_detection_resets_on_different_line():
    assert not is_repetitive_loop(["again", "again", "break", "again", "again"])
    assert is_repetitive_loop(["again", "again", "break", "again", "again", "AGAIN"])
