"""Hermetic tests for the pure marker-path / hook-selection helpers in
``auto_ingest.shorts.uploader``.

The upload adapters themselves are credential-gated and must never run in a
unit test, but two of the module's helpers are pure string/path decisions:

  * ``_published_marker`` -- derives the ``*.published.json`` sidecar path from
    a rendered clip's output path (marker-path hygiene);
  * ``_hook_for`` -- picks the best available cold-open hook by a strict
    priority chain (cue -> brief hook -> title -> key -> topic).

Neither is exercised by ``test_publish.py`` (which covers the per-platform
title/hashtag/description assembly and the offline report), and neither was a
subject of any earlier pure-helper burst. Both are lexical: no file is opened,
no env/credential is read, no network call is made. Every path below is a
nonexistent string, so the suite runs on any machine.
"""
from __future__ import annotations

from pathlib import Path

from auto_ingest.shorts.uploader import QueueItem, _hook_for, _published_marker


def _item(**overrides) -> QueueItem:
    base = dict(
        key="fallback_key", topic="my_topic", title="My_Title",
        out_path="/tmp/does_not_exist.mp4", platform="youtube_shorts",
    )
    base.update(overrides)
    return QueueItem(**base)


# --------------------------------------------------------------------------- #
# _published_marker -- marker sidecar path hygiene
# --------------------------------------------------------------------------- #
def test_marker_appends_suffix_after_the_existing_extension():
    out = Path("/tmp/renders/llm/s1.v2.mp4")
    assert _published_marker(out) == Path("/tmp/renders/llm/s1.v2.mp4.published.json")


def test_marker_uses_only_the_final_suffix_not_the_whole_stem():
    # Only ``.mp4`` is the extension; ``.v2`` is part of the name and survives.
    assert _published_marker(Path("/tmp/a/clip.v2.mp4")) == \
        Path("/tmp/a/clip.v2.mp4.published.json")


def test_marker_without_an_extension_still_gets_one():
    assert _published_marker(Path("/tmp/a/clip")) == Path("/tmp/a/clip.published.json")


def test_marker_never_rewrites_a_dotted_parent_directory():
    assert _published_marker(Path("/tmp/dir.with.dot/clip.mov")) == \
        Path("/tmp/dir.with.dot/clip.mov.published.json")


def test_marker_on_a_hidden_file_or_nonexistent_path_is_pure():
    # ``Path('.mp4').suffix`` is empty (a hidden file, not an extension).
    assert _published_marker(Path("/tmp/.mp4")) == Path("/tmp/.mp4.published.json")
    # The path does not exist and is never stat'ed or created.
    assert _published_marker(Path("/no/such/dir/x.mp4")) == \
        Path("/no/such/dir/x.mp4.published.json")


def test_marker_is_deterministic():
    out = Path("/tmp/render.mp4")
    assert _published_marker(out) == _published_marker(out)


# --------------------------------------------------------------------------- #
# _hook_for -- hook selection priority
# --------------------------------------------------------------------------- #
def test_hook_cue_wins_over_brief_hook_and_title():
    item = _item(hook_cue="  Cue line  ", brief_hook="Brief line")
    assert _hook_for(item) == "Cue line"


def test_brief_hook_is_used_when_there_is_no_cue():
    assert _hook_for(_item(brief_hook="  Brief line  ")) == "Brief line"


def test_title_is_the_fallback_and_underscores_become_spaces():
    assert _hook_for(_item()) == "My Title"


def test_whitespace_only_cue_is_not_a_hook_and_falls_through():
    item = _item(hook_cue="   ", brief_hook="Brief line")
    assert _hook_for(item) == "My Title"


def test_key_is_used_before_topic_when_title_is_blank():
    # ``title or key`` means the key is preferred over the topic here.
    assert _hook_for(_item(title="", key="clip_key")) == "clip key"


def test_topic_is_the_last_resort_when_title_and_key_are_blank():
    assert _hook_for(_item(title="", key="")) == "my topic"


def test_everything_blank_yields_an_empty_string():
    assert _hook_for(_item(title="", key="", topic="")) == ""


def test_hook_for_does_not_mutate_the_item():
    item = _item(hook_cue="  Cue  ")
    before = (item.hook_cue, item.brief_hook, item.title, item.topic, item.key)
    _hook_for(item)
    assert (item.hook_cue, item.brief_hook, item.title, item.topic, item.key) == before
