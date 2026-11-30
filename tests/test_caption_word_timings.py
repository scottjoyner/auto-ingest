"""Hermetic tests for ``_cue_word_timings`` in ``auto_ingest.shorts.captions``.

This is the pure helper that turns a caption cue into per-word (word, start,
end) tuples for karaoke highlighting. It sits underneath the render/compose
paths and is deliberately free of PIL fonts, LLMs, Neo4j, the network and the
GPU: its only inputs are a string, two floats and an optional list of timing
dicts. The caption/profile helpers in ``test_caption_helpers.py`` cover
coloring, wrapping and cache keys, but word-timing selection (explicit timings
vs. even split vs. the minimum-visibility guard) was previously untested.

Importing ``auto_ingest.shorts.captions`` only pulls in numpy + Pillow, both
already installed in CI, so these tests stay fully hermetic and deterministic.
"""
from __future__ import annotations

import pytest

from auto_ingest.shorts.captions import _cue_word_timings


# --------------------------------------------------------------------------- #
# Empty / whitespace cues
# --------------------------------------------------------------------------- #
def test_empty_and_whitespace_text_returns_no_timings():
    assert _cue_word_timings("", 0.0, 2.0, None) == []
    assert _cue_word_timings("   \t\n  ", 0.0, 2.0, None) == []
    # even when explicit timings are supplied, there is no text to attach them to
    explicit = [{"word": "x", "start": 0, "end": 1}]
    assert _cue_word_timings("  ", 0.0, 2.0, explicit) == []


# --------------------------------------------------------------------------- #
# Explicit timings win when usable
# --------------------------------------------------------------------------- #
def test_explicit_timings_are_used_and_normalized():
    explicit = [
        {"word": "  Hello ", "start": "0.25", "end": 1.25},
        {"word": 42, "start": 1.5, "end": 2.0},
    ]
    out = _cue_word_timings("ignored words", 0.0, 9.0, explicit)
    assert out == [("Hello", pytest.approx(0.25), pytest.approx(1.25)),
                   ("42", pytest.approx(1.5), pytest.approx(2.0))]
    # the source list is not mutated
    assert explicit[0]["word"] == "  Hello "
    assert explicit[0]["start"] == "0.25"


def test_explicit_entries_missing_a_boundary_are_skipped():
    explicit = [
        {"word": "no-start", "end": 1.0},
        {"word": "no-end", "start": 0.0},
        {"word": "ok", "start": 0.5, "end": 1.0},
        {"word": "both-missing"},
    ]
    assert _cue_word_timings("x y", 0.0, 3.0, explicit) == [
        ("ok", pytest.approx(0.5), pytest.approx(1.0))
    ]


def test_all_invalid_explicit_timings_fall_back_to_even_split():
    explicit = [{"word": "x", "start": None, "end": 1.0}]
    out = _cue_word_timings("one two", 0.0, 2.0, explicit)
    assert [w for w, _, _ in out] == ["one", "two"]
    assert out[0][1] == pytest.approx(0.0)
    assert out[1][2] == pytest.approx(2.0)


# --------------------------------------------------------------------------- #
# Even split fallback
# --------------------------------------------------------------------------- #
def test_even_split_covers_the_full_span_without_overlap():
    out = _cue_word_timings("one two three four", 1.0, 5.0, None)
    assert [w for w, _, _ in out] == ["one", "two", "three", "four"]
    # four words over a 4s span -> 1s each
    for i, (word, ws, we) in enumerate(out):
        assert ws == pytest.approx(1.0 + i)
        assert we == pytest.approx(2.0 + i)
    assert out == sorted(out, key=lambda t: t[1])


def test_even_split_uses_split_words_and_ignores_empty_tokens():
    out = _cue_word_timings("  alpha   beta\tgamma  ", 0.0, 3.0, None)
    assert [w for w, _, _ in out] == ["alpha", "beta", "gamma"]
    assert out[0][1] == pytest.approx(0.0)
    assert out[-1][2] == pytest.approx(3.0)


def test_even_split_gives_each_word_a_minimum_visibility_window():
    # 10 words squeezed into 0.1s: natural step is 0.01s (< MIN_VIS 0.18),
    # so every word must still be visible for at least 0.18s.
    out = _cue_word_timings("a b c d e f g h i j", 0.0, 0.1, None)
    assert len(out) == 10
    assert all(we - ws >= 0.18 - 1e-9 for _, ws, we in out)
    # no word is lost and starts stay strictly increasing
    assert [w for w, _, _ in out] == list("abcdefghij")
    assert [ws for _, ws, _ in out] == sorted(ws for _, ws, _ in out)


def test_degenerate_span_uses_the_0_1_second_floor():
    # end <= start: span = max(end - start, 0.1). A single word over that
    # 0.1s floor is still shorter than MIN_VIS, so it is bumped to 0.18s.
    out = _cue_word_timings("solo", 2.0, 2.0, None)
    assert len(out) == 1
    word, ws, we = out[0]
    assert word == "solo"
    assert ws == pytest.approx(2.0)
    assert we - ws == pytest.approx(0.18)
    assert _cue_word_timings("reversed", 3.0, 1.0, None)[0][2] == pytest.approx(3.18)
