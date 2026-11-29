"""BOM hardening for the transcripts.py decode sites (round 20261128).

NAS/Excel-authored transcripts can start with a UTF-8 BOM. When decoded as
plain utf-8 the marker sticks to the first CSV header (silently dropping rows)
or makes json.loads reject an otherwise valid JSON payload. These tests pin
both behaviors, plus BOM-less compatibility and raw-byte digest preservation.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

BOM = b"\xef\xbb\xbf"

_REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def transcripts_mod():
    """Import transcripts with config path resolution kept local.

    That module calls get_fileserver_path() at import time; on a workstation
    with an unavailable NAS mount the path probe can block indefinitely.
    """
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FILESERVER_ROOT", str(_REPO_ROOT))
        for name in list(sys.modules):
            if name == "auto_ingest.ingest.transcripts":
                del sys.modules[name]
        from auto_ingest.ingest import transcripts as tx
        yield tx


def _write(path, body: bytes, bom: bool) -> bytes:
    raw = (BOM if bom else b"") + body
    path.write_bytes(raw)
    return raw


def test_transcription_csv_accepts_bom_header(tmp_path, transcripts_mod):
    p = tmp_path / "transcript.csv"
    _write(p, b"Text,StartTime,EndTime\r\nhello,0.0,1.0\r\n", bom=True)
    got = transcripts_mod.load_transcription_csv(str(p))
    assert got is not None
    assert got["segments"][0]["text"] == "hello"
    assert got["segments"][0]["start"] == 0.0
    assert "\ufeff" not in got["text"]


def test_transcription_csv_bomless_unchanged(tmp_path, transcripts_mod):
    p = tmp_path / "transcript.csv"
    _write(p, b"Text,StartTime,EndTime\r\nhello,0.0,1.0\r\n", bom=False)
    got = transcripts_mod.load_transcription_csv(str(p))
    assert got is not None
    assert got["segments"][0]["text"] == "hello"


def test_entities_csv_accepts_bom_header(tmp_path, transcripts_mod):
    p = tmp_path / "entities.csv"
    _write(p, b"text,label\r\nfoo,PERSON\r\n", bom=True)
    got = transcripts_mod.load_entities_csv(str(p))
    assert len(got) == 1
    assert got[0]["text"] == "foo" and got[0]["label"] == "PERSON"


def test_json_txt_accepts_bom(tmp_path, transcripts_mod):
    p = tmp_path / "transcript.json.txt"
    _write(p, b'{"text": "hello", "segments": []}', bom=True)
    got = transcripts_mod.load_transcription_json_txt(str(p))
    assert got is not None
    assert got["text"] == "hello"


def test_dashcam_metadata_csv_accepts_bom_header(tmp_path, transcripts_mod):
    p = tmp_path / "metadata.csv"
    raw = _write(p, b"Frame,Lat,Long,MPH\r\n0,40.0,-73.0,55\r\n", bom=True)
    kept, stats = transcripts_mod.parse_dashcam_metadata_csv(
        str(p), fps=1.0, downsample_sec=1, lon_auto_west=False,
        allow_swap=False, bbox_str="", max_speed_mph=100,
    )
    assert stats["seen"] == 1, "BOM must not hide the Frame header"
    assert len(kept) == 1, "the parsed row must survive BOM normalization"
    # The pinned byte digest is over raw bytes; BOM remains part of the file.
    assert hashlib.sha256(raw).digest() == hashlib.sha256(p.read_bytes()).digest()
