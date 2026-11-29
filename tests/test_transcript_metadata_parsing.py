"""Hermetic tests for the transcript sidecar *metadata* parsing helpers.

``auto_ingest.ingest.transcripts`` collects JSON/CSV sidecars into a normalized
record: transcript text, segments and the absolute start/end timestamps carried
under several alternative field names ("tags"). These loaders are pure file-in /
dict-out code -- no inference, no Neo4j, no network -- but the module imports the
ML stack at module scope, so it is imported under a ``sys.modules`` patch that
stubs torch/transformers/neo4j/etc. (the technique used by test_ml_pure.py and
test_transcript_keys.py). Fixtures are a handful of tiny temp files.

Run with system python3:  python3 -m pytest tests/test_transcript_metadata_parsing.py
"""
import importlib
import sys
import unittest.mock as mock
from datetime import datetime, timezone

import pytest

_STUBS = {
    "torch": mock.MagicMock(),
    "torchaudio": mock.MagicMock(),
    "torch.nn": mock.MagicMock(),
    "torch.nn.functional": mock.MagicMock(),
    "transformers": mock.MagicMock(),
    "soundfile": mock.MagicMock(),
    "faiss": mock.MagicMock(),
    "speechbrain": mock.MagicMock(),
    "speechbrain.pretrained": mock.MagicMock(),
    "pyannote": mock.MagicMock(),
    "pyannote.audio": mock.MagicMock(),
    "ultralytics": mock.MagicMock(),
    "ultralytics.utils": mock.MagicMock(),
    "ultralytics.utils.plotting": mock.MagicMock(),
    "cv2": mock.MagicMock(),
    "moviepy": mock.MagicMock(),
    "moviepy.editor": mock.MagicMock(),
    "PIL": mock.MagicMock(),
    "matplotlib": mock.MagicMock(),
    "neo4j": mock.MagicMock(),
    "neo4j.exceptions": mock.MagicMock(),
}


@pytest.fixture(scope="module")
def T():
    with mock.patch.dict(sys.modules, _STUBS):
        return importlib.import_module("auto_ingest.ingest.transcripts")


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


# ---------------------------------------------------------------------------
# load_transcription_json_txt
# ---------------------------------------------------------------------------
def test_json_txt_reads_text_fallback_and_prefers_top_level_timestamps(T, tmp_path):
    path = _write(tmp_path, "clip_transcription.txt", ('{\n'
        '  "transcript": "  Hello world.  ",\n'
        '  "segments": [{"start": 0.0, "end": 1.0, "text": "Hello world."}],\n'
        '  "language": "en",\n'
        '  "started_at": "2024-01-02T03:04:05+00:00",\n'
        '  "start_time": "2020-01-01T00:00:00+00:00",\n'
        '  "ended_at": 1700000000000,\n'
        '  "metadata": {"started_at": "2019-01-01T00:00:00Z",\n'
        '               "ended_at": "2019-01-01T00:00:10Z"}\n'
        '}\n'))

    d = T.load_transcription_json_txt(path)
    assert d["text"] == "Hello world."          # "transcript" is the fallback key
    assert d["segments"] == [{"start": 0.0, "end": 1.0, "text": "Hello world."}]
    assert d["language"] == "en"
    # The candidate list is ordered: top-level started_at/ended_at win over the
    # alias start_time/end_time and over the nested metadata copy.
    assert d["file_started_at"] == datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    assert d["file_ended_at"] == datetime.fromtimestamp(1700000000, tz=timezone.utc)


def test_json_txt_nested_metadata_timestamps_and_empty_payload(T, tmp_path):
    path = _write(tmp_path, "nested.txt", ('{"text": "hi",'
        '"metadata": {"started_at": "2025-01-01T00:00:00Z",'
        '"ended_at": "2025-01-01T00:00:10Z"}}'))
    d = T.load_transcription_json_txt(path)
    assert d["text"] == "hi"
    assert d["file_started_at"] == datetime(2025, 1, 1, tzinfo=timezone.utc)
    assert d["file_ended_at"] == datetime(2025, 1, 1, 0, 0, 10, tzinfo=timezone.utc)

    empty = T.load_transcription_json_txt(_write(tmp_path, "empty.txt", "{}"))
    assert empty == {"text": "", "segments": [], "language": None,
                     "file_started_at": None, "file_ended_at": None}

    # Malformed JSON and a missing file are reported and swallowed, not raised.
    assert T.load_transcription_json_txt(_write(tmp_path, "bad.txt", "{")) is None
    assert T.load_transcription_json_txt(str(tmp_path / "absent.txt")) is None


# ---------------------------------------------------------------------------
# load_transcription_csv
# ---------------------------------------------------------------------------
def test_csv_transcript_joins_text_and_aggregates_absolute_timestamps(T, tmp_path):
    path = _write(tmp_path, "clip.csv", (
        "SegmentId,Text,StartTime,EndTime,AbsoluteStart,AbsoluteEnd\n"
        "s1, First line ,0.0,1.5,2025-01-01T00:00:00Z,2025-01-01T00:00:01Z\n"
        "s2,Second line,1.5,3.0,2025-01-01T00:00:02Z,2025-01-01T00:00:03Z\n"))

    d = T.load_transcription_csv(path)
    assert d["text"] == "First line Second line"
    assert d["language"] == "en"
    assert len(d["segments"]) == 2
    first = d["segments"][0]
    assert (first["id"], first["start"], first["end"], first["text"]) == (
        "s1", 0.0, 1.5, "First line")
    assert first["abs_start"] == "2025-01-01T00:00:00+00:00"
    assert first["abs_end"] == "2025-01-01T00:00:01+00:00"
    # file-wide bounds are min(start) / max(end), not first / last row.
    assert d["file_started_at"] == datetime(2025, 1, 1, tzinfo=timezone.utc)
    assert d["file_ended_at"] == datetime(2025, 1, 1, 0, 0, 3, tzinfo=timezone.utc)


def test_csv_transcript_alternative_time_tags_and_bad_numbers(T, tmp_path):
    path = _write(tmp_path, "alt.csv", (
        "text,start,end,StartEpochMillis,EndEpochMillis,start_iso,end_iso\n"
        "lowercase,bad,9.5,1700000000000,1700000005000,,\n"
        "iso row,2.0,3.0,,,2025-01-01T00:00:00Z,2025-01-01T00:00:04Z\n"))

    d = T.load_transcription_csv(path)
    assert d["text"] == "lowercase iso row"
    a, b = d["segments"]
    # "start" is a bad float -> 0.0; "end" falls back to 9.5.
    assert (a["start"], a["end"]) == (0.0, 9.5)
    assert a["abs_start"] == datetime.fromtimestamp(1700000000, tz=timezone.utc).isoformat()
    assert a["abs_end"] == datetime.fromtimestamp(1700000005, tz=timezone.utc).isoformat()
    assert a["id"] == T.stable_id(path, "seg", "0", "lowercase")
    # lowercase start_iso/end_iso tags are accepted too, and take precedence over
    # the (empty here) epoch columns.
    assert b["abs_start"] == "2025-01-01T00:00:00+00:00"
    assert b["abs_end"] == "2025-01-01T00:00:04+00:00"


def test_csv_transcript_header_only_and_missing_file(T, tmp_path):
    header_only = T.load_transcription_csv(_write(tmp_path, "hdr.csv", "Text,StartTime,EndTime\n"))
    assert header_only == {"text": "", "segments": [], "language": "en",
                           "file_started_at": None, "file_ended_at": None}
    assert T.load_transcription_csv(str(tmp_path / "absent.csv")) is None


# ---------------------------------------------------------------------------
# load_entities_csv
# ---------------------------------------------------------------------------
def test_entities_csv_normalizes_both_column_spellings(T, tmp_path):
    upper = T.load_entities_csv(_write(tmp_path, "upper.csv", (
        "Text,Label,Score,StartTime,EndTime\n"
        " Alice ,Person,0.75,2.0,3.0\n")))
    assert upper == [{"text": "Alice", "label": "Person", "score": 0.75,
                      "start": 2.0, "end": 3.0}]

    lower = T.load_entities_csv(_write(tmp_path, "lower.csv", (
        "text,label,score,start,end\n"
        "Bob,Place,bad,1.0,bad\n")))
    assert lower == [{"text": "Bob", "label": "Place", "score": 0.0,
                      "start": 1.0, "end": 0.0}]

    assert T.load_entities_csv(str(tmp_path / "absent.csv")) == []
