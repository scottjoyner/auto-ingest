"""Hermetic tests for the pure caption/profile helpers in ``captions.py``.

``auto_ingest.shorts.captions`` is the single source of truth for the shorts
caption stack. Most of its body does real PIL rendering, but a cluster of
small, deterministic helpers sits underneath it and is shared by the render,
compose and legacy CLI paths:

  * ``_hash_color`` / ``_speaker_color`` -- stable RGBA colors for speaker ids;
  * ``_speaker_display_name`` -- local label -> display name resolution;
  * ``_normalize_colors_dict`` / ``_normalize_profile_from_json`` -- recast
    JSON color lists back to PIL tuples without mutating the caller's dict;
  * ``_apply_speaker_override`` -- merge per-speaker profile overrides;
  * ``_cue_kind_style`` -- accent/tag lookup with a documented fallback;
  * ``_wrap_text`` -- word wrapping with a hard guard for overlong words;
  * ``_cap_key`` -- canonical, order-independent render-cache key.

None of these need a font file, a live LLM, Neo4j, a GPU, or a network. The
module only imports numpy + Pillow at module scope (both lightweight and both
installed in CI), so these tests exercise the helpers directly.
``_wrap_text`` is driven by a tiny fake draw whose ``textbbox`` is a pure
function of string length, so no real font metrics are involved.
"""
from __future__ import annotations

from auto_ingest.shorts.captions import (
    SpeakerMapEntry,
    _apply_speaker_override,
    _cap_key,
    _cue_kind_style,
    _hash_color,
    _normalize_colors_dict,
    _normalize_profile_from_json,
    _speaker_color,
    _speaker_display_name,
    _wrap_text,
)


# --------------------------------------------------------------------------- #
# _hash_color
# --------------------------------------------------------------------------- #
def test_hash_color_is_stable_and_bounded():
    # sha256 (not the builtin hash) is the source: a color pinned here must be
    # identical in every process, otherwise cached caption bitmaps change color
    # between renders on a different machine.
    assert _hash_color("spk-1") == (242, 84, 223, 230)
    assert _hash_color("spk-2") == (90, 242, 84, 230)
    assert _hash_color("global-7f3a") == (84, 202, 242, 230)


def test_hash_color_is_deterministic_and_distinct():
    assert _hash_color("spk-1") == _hash_color("spk-1")
    assert _hash_color("spk-1") != _hash_color("spk-2")
    for key in ("", "a", "spk-1", "global-7f3a", "scott", "unicode-é"):
        r, g, b, a = _hash_color(key)
        assert a == 230
        assert all(0 <= c <= 255 for c in (r, g, b))


# --------------------------------------------------------------------------- #
# _speaker_color / _speaker_display_name
# --------------------------------------------------------------------------- #
def test_speaker_color_falls_back_to_label_and_global_id():
    amber = (255, 235, 59, 230)
    assert _speaker_color(None, {}) == amber
    assert _speaker_color("", {}) == amber
    # unmapped label hashes the label itself
    assert _speaker_color("S1", {}) == _hash_color("S1")
    # a mapped speaker hashes the *global* id, so renditions sharing an id get
    # the same color
    entry = SpeakerMapEntry("S1", global_id="gid", name="Alice")
    assert _speaker_color("S1", {"S1": entry}) == _hash_color("gid")
    # empty global_id falls back to the local label (the `or` in the helper)
    no_gid = SpeakerMapEntry("S1", global_id="")
    assert _speaker_color("S1", {"S1": no_gid}) == _hash_color("S1")


def test_speaker_display_name_uses_name_then_label():
    assert _speaker_display_name(None, {}) is None
    assert _speaker_display_name("", {}) is None
    # unknown local label is returned verbatim
    assert _speaker_display_name("S1", {}) == "S1"
    named = SpeakerMapEntry("S1", global_id="gid", name="Alice")
    assert _speaker_display_name("S1", {"S1": named}) == "Alice"
    # an entry without a name degrades to the local label
    unnamed = SpeakerMapEntry("S1", global_id="gid")
    assert _speaker_display_name("S1", {"S1": unnamed}) == "S1"


# --------------------------------------------------------------------------- #
# color/profile normalization
# --------------------------------------------------------------------------- #
def test_normalize_colors_dict_recasts_lists_without_mutating():
    colors = {"text": [1, 2, 3, 4], "stroke": (0, 0, 0, 255), "x": 5, "y": "z"}
    out = _normalize_colors_dict(colors)
    assert out == {"text": (1, 2, 3, 4), "stroke": (0, 0, 0, 255), "x": 5, "y": "z"}
    assert isinstance(out["text"], tuple)
    # input left untouched
    assert colors["text"] == [1, 2, 3, 4]
    # non-dict passthrough
    assert _normalize_colors_dict([1, 2]) == [1, 2]
    assert _normalize_colors_dict(None) is None


def test_normalize_profile_recasts_top_level_and_per_speaker_colors():
    prof = {
        "font_size": 64,
        "colors": {"text": [255, 255, 255, 255]},
        "speaker_overrides": {
            "gid": {"colors": {"text": [1, 2, 3, 4]}, "font_size": 70},
            "plain": {"font_size": 72},
        },
    }
    out = _normalize_profile_from_json(prof)
    assert out["colors"]["text"] == (255, 255, 255, 255)
    assert out["speaker_overrides"]["gid"]["colors"]["text"] == (1, 2, 3, 4)
    assert out["speaker_overrides"]["plain"] == {"font_size": 72}
    assert out["font_size"] == 64
    # nested dicts were copied, not edited in place
    assert prof["colors"]["text"] == [255, 255, 255, 255]
    assert prof["speaker_overrides"]["gid"]["colors"]["text"] == [1, 2, 3, 4]
    assert _normalize_profile_from_json("not a dict") == "not a dict"


# --------------------------------------------------------------------------- #
# _apply_speaker_override
# --------------------------------------------------------------------------- #
def test_apply_speaker_override_noops_without_a_match():
    profile = {"colors": {"text": (1, 1, 1, 255)}, "font_size": 64}
    assert _apply_speaker_override(profile, None, {}) is profile
    assert _apply_speaker_override(profile, "S1", {}) is profile
    no_gid = SpeakerMapEntry("S1")
    assert _apply_speaker_override(profile, "S1", {"S1": no_gid}) is profile
    mapped = SpeakerMapEntry("S1", global_id="gid")
    assert _apply_speaker_override(profile, "S1", {"S1": mapped}) is profile


def test_apply_speaker_override_merges_colors_and_font_keys():
    profile = {
        "colors": {"text": (1, 1, 1, 255), "stroke": (0, 0, 0, 255)},
        "font_size": 64,
        "line_height_px": 90,
    }
    profile["speaker_overrides"] = {
        "gid": {
            "colors": {"text": [9, 9, 9, 255]},
            "font_size": 80,
            "line_height_px": 120,
        }
    }
    entry = SpeakerMapEntry("S1", global_id="gid")
    out = _apply_speaker_override(profile, "S1", {"S1": entry})

    assert out is not profile
    # overridden key replaced, unspecified color preserved
    assert out["colors"] == {"text": (9, 9, 9, 255), "stroke": (0, 0, 0, 255)}
    assert out["font_size"] == 80
    assert out["line_height_px"] == 120
    # the source profile is unchanged
    assert profile["colors"]["text"] == (1, 1, 1, 255)
    assert profile["font_size"] == 64


# --------------------------------------------------------------------------- #
# _cue_kind_style
# --------------------------------------------------------------------------- #
def test_cue_kind_style_known_kinds_and_fallback():
    hook = _cue_kind_style("hook")
    assert hook["accent"] == (255, 196, 0, 235)
    assert hook["tag"] == "Topic"
    # an unknown kind degrades to the neutral line style, it never raises
    fallback = _cue_kind_style("__not_a_kind__")
    assert fallback == _cue_kind_style("line")
    assert fallback["accent"] == (255, 235, 59, 230)
    assert fallback["font_scale"] == 1.0
    assert fallback["tag"] is None


# --------------------------------------------------------------------------- #
# _wrap_text (pure: textbbox modelled as len(text) * fixed glyph width)
# --------------------------------------------------------------------------- #
class _CharWidthDraw:
    """Minimal ImageDraw stand-in: every char, spaces included, is `w` px wide."""

    def __init__(self, w=10, h=12):
        self.w = w
        self.h = h

    def textbbox(self, xy, text, font=None):
        return (0, 0, len(text) * self.w, self.h)


def test_wrap_text_empty_and_whitespace():
    d = _CharWidthDraw()
    assert _wrap_text(d, "", None, 100) == []
    assert _wrap_text(d, "   \t  ", None, 100) == []


def test_wrap_text_joins_words_with_single_spaces():
    d = _CharWidthDraw()
    # split() collapses the runs of whitespace; the emitted lines use one space
    assert _wrap_text(d, "a  b   c", None, 100) == ["a b c"]
    assert _wrap_text(d, "a b c", None, 50) == ["a b c"]


def test_wrap_text_breaks_at_word_boundaries():
    d = _CharWidthDraw()
    # "one two" is 7 * 10 = 70px, above a 55px band -> two lines. A word that
    # fits does not get broken even if the following word has to move down.
    assert _wrap_text(d, "one two", None, 70) == ["one two"]
    assert _wrap_text(d, "one two", None, 55) == ["one", "two"]


def test_wrap_text_hard_breaks_an_overlong_word_without_empty_lines():
    d = _CharWidthDraw()
    lines = _wrap_text(d, "abcdefghij", None, 35)
    # no character is lost and every emitted piece fits the band
    assert "".join(lines) == "abcdefghij"
    assert lines and all(line for line in lines)
    assert all(len(line) * 10 <= 35 for line in lines)


# --------------------------------------------------------------------------- #
# _cap_key
# --------------------------------------------------------------------------- #
def test_cap_key_is_canonical_and_order_independent():
    a = _cap_key("line", text="hi", width=100)
    b = _cap_key("line", width=100, text="hi")
    assert a == b
    assert a == '{"kind": "line", "text": "hi", "width": 100}'
    assert _cap_key("wordgrid", text="hi") != a


def test_cap_key_serializes_dataclass_kwargs():
    entry = SpeakerMapEntry("S1", global_id="gid", name="Alice")
    key = _cap_key("karaoke", speaker=entry)
    # dataclasses have no JSON encoder; the default hook uses __dict__
    assert key == (
        '{"kind": "karaoke", "speaker": {"global_id": "gid", '
        '"local_label": "S1", "name": "Alice"}}'
    )
