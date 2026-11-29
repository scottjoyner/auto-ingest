"""Round-52: hermetic contract tests for ``list_audio_files``.

``whisper_audio_chunked.list_audio_files`` discovers audio under a root and
applies four documented filters (supported extension, exclude_dirs, our own
``*_chunk####`` output pattern, regular files only) before returning a sorted
list. It had no direct test: the only references to the module in the suite are
incidental comments in other test files. These tests pin that pure contract
with ``tmp_path`` fixtures only -- no media, no decoder, no ML inference and no
filesystem outside pytest's temporary directory.

The transcriber imports torch/whisper/faster_whisper/tqdm at module scope, so
the module is loaded by exact file path under a ``sys.modules`` stub (the
established technique in ``test_rttm_sidecar_selection_r42.py``). None of those
names are touched by file discovery.
"""

import importlib.util
import sys
import unittest.mock as mock
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "whisper_audio_chunked.py"

_STUBS = {
    "torch": mock.MagicMock(),
    "whisper": mock.MagicMock(),
    "faster_whisper": mock.MagicMock(),
    "tqdm": mock.MagicMock(),
    "auto_ingest_config": mock.MagicMock(),
}


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("whisper_audio_chunked_r52", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, _STUBS):
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


def _touch(root: Path, rel: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def test_extension_filter_is_case_insensitive_and_drops_other_files(mod, tmp_path):
    """All six documented extensions pass; unknown suffixes and dirs do not."""
    kept = [
        _touch(tmp_path, "a.wav"),
        _touch(tmp_path, "b.MP3"),           # uppercase suffix
        _touch(tmp_path, "nested/c.M4a"),    # mixed case, nested
        _touch(tmp_path, "nested/d.flac"),
        _touch(tmp_path, "e.OGG"),
        _touch(tmp_path, "f.aac"),
    ]
    _touch(tmp_path, "notes.txt")
    _touch(tmp_path, "cover.JPG")
    (tmp_path / "looks_like_audio.wav").mkdir()  # a directory, not a file

    assert mod.list_audio_files(tmp_path) == sorted(kept)


def test_result_is_sorted_regardless_of_creation_order(mod, tmp_path):
    """The return value is a deterministic, lexicographically sorted list."""
    for name in ("z.wav", "m.mp3", "a.flac", "b.m4a"):
        _touch(tmp_path, name)

    got = mod.list_audio_files(tmp_path)
    assert got == sorted(got)
    assert [p.name for p in got] == ["a.flac", "b.m4a", "m.mp3", "z.wav"]


def test_missing_root_returns_empty_list(mod, tmp_path):
    """A root that does not exist is an empty discovery, not an error."""
    assert mod.list_audio_files(tmp_path / "does-not-exist") == []


def test_exclude_dirs_filters_subtrees_and_ignores_bad_entries(mod, tmp_path):
    """Files under existing exclude_dirs are dropped; None/missing dirs are ignored."""
    kept = _touch(tmp_path, "keep.wav")
    _touch(tmp_path, "chunks/drop.wav")
    _touch(tmp_path, "chunks/deeper/drop2.mp3")

    got = mod.list_audio_files(
        tmp_path,
        exclude_dirs=[None, tmp_path / "absent", tmp_path / "chunks"],
    )
    assert got == [kept]


def test_own_chunk_outputs_are_excluded_case_insensitively(mod, tmp_path):
    """Only ``*_chunk####`` outputs are skipped; near-miss names are kept."""
    kept = [
        _touch(tmp_path, "clip.mp3"),
        _touch(tmp_path, "clip_chunk12.wav"),   # too few digits
        _touch(tmp_path, "clip_chunk12345.wav"),  # too many digits
    ]
    _touch(tmp_path, "clip_chunk0001.wav")
    _touch(tmp_path, "other_CHUNK0002.MP3")  # case-insensitive match

    assert mod.list_audio_files(tmp_path) == sorted(kept)
