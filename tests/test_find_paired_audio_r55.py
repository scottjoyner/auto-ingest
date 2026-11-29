"""Round-55: hermetic contract tests for ``tiktok_shorts.find_paired_audio``.

The dashcam pairing rules had no direct test. The helper probes files with
``ffprobe`` via ``_has_audio`` and imports a config helper at module scope, so
both are replaced here: the probe becomes set membership and the config lookup
returns a constant. Nothing outside pytest's ``tmp_path`` is read or written;
no decoder, model, Neo4j or network is involved.

``find_paired_audio`` does not sort or de-duplicate its candidates, so there is
no sorting contract to pin. What it does define is candidate *order* (clip's own
audio, then same-dir sibling, then compressed source tree, then explicit root)
and a case-insensitive trailing ``_FR``/``_F``/``_R`` -> ``_R`` stem rewrite.
"""
from __future__ import annotations

import importlib.util
import sys
import types
import unittest.mock as mock
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "tiktok_shorts.py"


@pytest.fixture(scope="module")
def mod():
    cfg = types.ModuleType("auto_ingest_config")
    cfg.get_neo4j_password = lambda: "stub"
    spec = importlib.util.spec_from_file_location("tiktok_shorts_r55", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"auto_ingest_config": cfg}):
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def audio_ok(monkeypatch, mod):
    """Replace the ffprobe-backed check with controllable set membership."""
    bearing = set()
    monkeypatch.setattr(mod, "_has_audio", lambda p: Path(p) in bearing)
    return bearing


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def test_clip_own_audio_short_circuits_siblings(mod, audio_ok, tmp_path):
    clip = _touch(tmp_path / "vid_FR.mp4")
    _touch(tmp_path / "vid_R.mp4")
    audio_ok.update({clip, tmp_path / "vid_R.mp4"})
    assert mod.find_paired_audio(clip) == clip


@pytest.mark.parametrize("clip_name,mate_name", [
    ("vid_FR.mp4", "vid_R.MP4"),   # uppercase candidate extension
    ("vid_fr.mp4", "vid_R.MP4"),   # mixed-case suffix rewrite
    ("vid_F.mp4", "vid_R.MP4"),
    ("vid_r.mp4", "vid_R.MP4"),
    ("vid.MP4", "vid.mp4"),        # no trailing suffix: lowercase fallback
])
def test_suffix_rewrite_and_extension_fallback(mod, audio_ok, tmp_path,
                                               clip_name, mate_name):
    clip = _touch(tmp_path / clip_name)
    mate = _touch(tmp_path / mate_name)
    audio_ok.add(mate)
    assert mod.find_paired_audio(clip) == mate


def test_same_dir_sibling_precedes_compressed_source(mod, audio_ok, tmp_path):
    comp = tmp_path / "tree" / "compressed"
    clip = _touch(comp / "vid_FR.mp4")
    sibling = _touch(comp / "vid_R.mp4")
    source_mate = _touch(tmp_path / "tree" / "vid_R.MP4")
    audio_ok.update({sibling, source_mate})

    assert mod.find_paired_audio(clip) == sibling
    sibling.unlink()
    assert mod.find_paired_audio(clip) == source_mate


def test_extra_root_keeps_subdirectory_relative_to_compressed(mod, audio_ok,
                                                              tmp_path):
    clip = _touch(tmp_path / "tree" / "compressed" / "sub" / "vid_FR.mp4")
    extra = tmp_path / "external"
    mate = _touch(extra / "sub" / "vid_R.MP4")
    audio_ok.add(mate)

    assert mod.find_paired_audio(clip, extra_root=extra) == mate
    assert mod.find_paired_audio(clip) is None


def test_unmatched_and_non_audio_candidates_return_none(mod, audio_ok, tmp_path):
    clip = _touch(tmp_path / "vid_FR.mp4")
    assert mod.find_paired_audio(clip) is None

    mate = _touch(tmp_path / "vid_R.mp4")
    assert mod.find_paired_audio(clip) is None  # exists but has no audio
    audio_ok.add(mate)
    assert mod.find_paired_audio(clip) == mate


def test_only_trailing_dashcam_suffix_is_rewritten(mod, audio_ok, tmp_path):
    clip = _touch(tmp_path / "story_FR_part.mp4")
    _touch(tmp_path / "story_R.mp4")
    mate = _touch(tmp_path / "story_FR_part.MP4")
    audio_ok.update({tmp_path / "story_R.mp4", mate})
    assert mod.find_paired_audio(clip) == mate
