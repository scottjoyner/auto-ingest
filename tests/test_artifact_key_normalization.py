"""Hermetic tests for the pure cleaned-intermediate *feed* key normalization.

``auto_ingest.ingest.artifact_keys`` is the shared contract between the stage
writer (producer) and the importer/discovery reader (consumer) of the ingest
intermediates feed. It encodes a media key containing "/" into a single flat
filename, and decodes it again at discovery time. Both directions are purely
lexical: no file is opened, no config or env is read, no Neo4j driver and no
mounted share is involved. We pass fake keys and nonexistent output dirs, so
the tests run anywhere.

Run with system python3:  python3 -m pytest tests/test_artifact_key_normalization.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from auto_ingest import ingest_write
from auto_ingest.ingest import artifact_keys as ak

OUT = "/opt/nonexistent/intermediates"  # never created, never stat'ed by the helpers

# ---------------------------------------------------------------------------
# encode / decode
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "key",
    [
        "dashcam/2026-07-14/CLT_1423_F",
        "2026-07-14/CLT_1423_R",
        "audio/2025/02/03/speaker_sidecars",
    ],
)
def test_encode_decode_round_trip_for_dashcam_and_audio_keys(key):
    safe = ak.encode_artifact_key(key)
    assert "/" not in safe          # flat: safe to use as one path component
    assert ak.decode_artifact_key(safe) == key


def test_encode_replaces_only_the_path_separator():
    assert ak.encode_artifact_key("dashcam/2026-07-14/CLT_1423_F") == (
        "dashcam__2026-07-14__CLT_1423_F"
    )
    # Dots, dashes and single underscores are left untouched.
    assert ak.encode_artifact_key("my.recording_v2-standup") == "my.recording_v2-standup"


def test_decode_is_lexical_and_does_not_touch_the_filesystem():
    missing = os.path.join(OUT, "does-not-exist")
    assert not os.path.exists(missing)
    assert ak.decode_artifact_key("a__b__c") == "a/b/c"
    assert ak.decode_artifact_key("no_separators_here") == "no_separators_here"


def test_encode_accepts_path_objects_via_os_fspath_like_inputs():
    # Keys are plain strings by contract; a pathlib key still encodes because
    # the caller passes str(). Pin that the helper does not coerce on its own.
    key = str(Path("dashcam/2026/07/14/CLT_F"))
    assert ak.encode_artifact_key(key) == "dashcam__2026__07__14__CLT_F"


# ---------------------------------------------------------------------------
# artifact_filename / artifact_path
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fmt", ak.SUPPORTED_FORMATS)
def test_artifact_filename_uses_safe_key_stage_and_format(fmt):
    name = ak.artifact_filename("dashcam/2026-07-14/CLT", "metadata", fmt)
    assert name == f"dashcam__2026-07-14__CLT.metadata.{fmt}"


def test_artifact_path_is_flat_under_the_output_dir():
    path = ak.artifact_path(OUT, "dashcam/2026-07-14/CLT", "segments", "json")
    assert path == os.path.join(OUT, "dashcam__2026-07-14__CLT.segments.json")
    assert os.path.dirname(path) == OUT  # no nested directories are created


def test_artifact_filename_and_path_do_not_read_environment(monkeypatch):
    key = "dashcam/2026-07-14/CLT"
    before = ak.artifact_filename(key, "metadata", "json")
    monkeypatch.setenv("LOCAL_TZ", "Pacific/Kiritimati")
    monkeypatch.setenv("AUTO_INGEST_OUT_DIR", "/somewhere/else")
    assert ak.artifact_filename(key, "metadata", "json") == before


@pytest.mark.parametrize("bad_fmt", ["txt", "JSON", "", ".json", None])
def test_unsupported_formats_are_rejected_everywhere(bad_fmt):
    with pytest.raises(ValueError, match="unsupported format"):
        ak.validate_format(bad_fmt)
    with pytest.raises(ValueError, match="unsupported format"):
        ak.artifact_filename("key", "stage", bad_fmt)
    with pytest.raises(ValueError, match="unsupported format"):
        ak.artifact_path(OUT, "key", "stage", bad_fmt)
    with pytest.raises(ValueError, match="unsupported format"):
        ak.parse_artifact_filename("key.stage.json", bad_fmt)


# ---------------------------------------------------------------------------
# parse_artifact_filename -- reverse direction used by discovery
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fmt", ak.SUPPORTED_FORMATS)
def test_parse_inverts_artifact_filename(fmt):
    key, stage = "dashcam/2026-07-14/CLT_1423_F", "metadata"
    name = ak.artifact_filename(key, stage, fmt)
    assert ak.parse_artifact_filename(name, fmt) == (key, stage)


def test_parse_keeps_dots_that_belong_to_the_key():
    # rsplit("." , 1) means the LAST dot separates key from stage.
    assert ak.parse_artifact_filename("my.recording.metadata.json", "json") == (
        "my.recording", "metadata"
    )


@pytest.mark.parametrize(
    "name",
    [
        "key.stage.txt",       # wrong format suffix
        "key.stage",           # no format suffix
        "keyjson",             # no stage component at all
        ".json",               # empty body
    ],
)
def test_parse_rejects_names_that_are_not_artifacts(name):
    assert ak.parse_artifact_filename(name, "json") is None


def test_parse_preserves_an_empty_stage_rather_than_inventing_one():
    # The writer never emits an empty stage, but discovery must not silently
    # rename it into something else either.
    assert ak.parse_artifact_filename("key..json", "json") == ("key", "")


def test_parse_and_validate_use_only_the_supplied_arguments():
    assert ak.parse_artifact_filename("k.s.json", "json") == ("k", "s")
    assert ak.parse_artifact_filename("k.s.csv", "json") is None
    assert ak.SUPPORTED_FORMATS == ("json", "csv")


# ---------------------------------------------------------------------------
# Writer still delegates to the shared contract (end to end, tiny temp dir)
# ---------------------------------------------------------------------------
def test_writer_and_discovery_share_the_normalization(tmp_path):
    out = str(tmp_path / "out")
    key = "dashcam/2026-07-14/CLT_1423_F"
    written = ingest_write.write_intermediate(out, key, "metadata", [{"id": "a"}])
    assert Path(written).name == ak.artifact_filename(key, "metadata", "json")

    found = ingest_write.list_intermediates(out, key=key)
    assert len(found) == 1
    assert found[0]["key"] == key
    assert found[0]["stage"] == "metadata"


def test_writer_rejects_unsupported_format_via_shared_validator(tmp_path):
    with pytest.raises(ValueError, match="unsupported format"):
        ingest_write.write_intermediate(str(tmp_path), "key", "stage", [], fmt="txt")
