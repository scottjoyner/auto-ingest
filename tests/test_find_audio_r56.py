"""Round-56: hermetic contract tests for ``batch_diarize_with_db.find_audio``.

``find_audio`` is the discovery entry point behind ``main``/``--dry_run``. It
normalises requested extensions (lowercase, leading dot removed, falsy entries
dropped), keeps only regular files whose suffix is in that set, and returns a
sorted list. A missing root is an empty discovery, not an error: on Python 3.12
``Path.rglob('*')`` over a nonexistent directory yields nothing.

This helper had no direct test. R50/R52/R55 pin ``_resolve_under_root``,
``list_audio_files`` and ``find_paired_audio`` respectively -- different
functions in different modules.

The module imports numpy/torch/pyannote/faster_whisper at import time, so it is
loaded by exact file path under a ``sys.modules`` stub tree (the established
technique in ``test_list_audio_files_r52.py`` and ``test_find_paired_audio_r55.py``).
None of those names are touched by discovery: no decoder, model, DB or network
is used, and every fixture lives under pytest's ``tmp_path``.
"""

import importlib.util
import sys
import unittest.mock as mock
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "batch_diarize_with_db.py"

# Every third-party module the script imports at module scope. Discovery uses
# none of them, so MagicMock is enough to get past import.
_STUBS = {
    name: mock.MagicMock(name=name)
    for name in (
        "numpy",
        "torch",
        "torchaudio",
        "soundfile",
        "pandas",
        "tqdm",
        "pyannote",
        "pyannote.audio",
        "pyannote.core",
        "pyannote.audio.pipelines",
        "pyannote.audio.pipelines.utils",
        "pyannote.audio.pipelines.utils.hook",
        "faster_whisper",
    )
}


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("batch_diarize_with_db_r56", _SCRIPT)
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


def test_extensions_are_normalised_and_case_insensitive(mod, tmp_path):
    """Dot prefixes, case and empty entries are handled; dirs/different suffixes are not."""
    kept = [
        _touch(tmp_path, "a.wav"),
        _touch(tmp_path, "b.MP3"),
        _touch(tmp_path, "nested/c.FLAC"),
        _touch(tmp_path, "d.m4a"),
    ]
    _touch(tmp_path, "notes.txt")
    _touch(tmp_path, "cover.JPG")
    (tmp_path / "looks_like_audio.wav").mkdir()  # a directory, not a file

    assert mod.find_audio(tmp_path, [".WAV", "mp3", "flac", "M4A", ""]) == sorted(kept)


def test_files_without_a_suffix_are_skipped(mod, tmp_path):
    kept = _touch(tmp_path, "ok.wav")
    _touch(tmp_path, "noext")
    _touch(tmp_path, "archive.tar.gz")

    assert mod.find_audio(tmp_path, ["wav"]) == [kept]


def test_no_requested_extensions_returns_empty(mod, tmp_path):
    _touch(tmp_path, "a.wav")
    assert mod.find_audio(tmp_path, []) == []
    assert mod.find_audio(tmp_path, [""]) == []


def test_result_is_sorted_regardless_of_creation_order(mod, tmp_path):
    for name in ("z.wav", "m.mp3", "a.flac", "b.wav"):
        _touch(tmp_path, name)

    got = mod.find_audio(tmp_path, ["wav", "mp3", "flac"])
    assert got == sorted(got)
    assert [p.name for p in got] == ["a.flac", "b.wav", "m.mp3", "z.wav"]


def test_missing_root_is_empty_not_an_error(mod, tmp_path):
    assert mod.find_audio(tmp_path / "absent", ["wav"]) == []
