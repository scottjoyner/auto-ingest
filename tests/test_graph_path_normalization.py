"""Hermetic tests for the pure graph-path normalization helpers.

``auto_ingest.graph_paths`` is the shared contract for turning an absolute
fileserver path recorded in Neo4j into a path the current host can open. It is
purely lexical: no Neo4j driver, no mount table, no filesystem access, no env
reads. The tests pass roots that do not exist, use fake mount prefixes, and
never touch the real ``/mnt`` shares, so they run anywhere.

Run with system python3:  python3 -m pytest tests/test_graph_path_normalization.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from auto_ingest.graph_paths import (
    DEFAULT_LOCAL_ROOT,
    GRAPH_MOUNT_PREFIXES,
    graph_mount_prefix,
    is_graph_path,
    normalize_graph_path,
)

LOCAL = "/opt/local/fileserver"


# ---------------------------------------------------------------------------
# graph_mount_prefix
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("prefix", GRAPH_MOUNT_PREFIXES)
def test_graph_mount_prefix_recognizes_every_known_mount(prefix):
    assert graph_mount_prefix(prefix + "/dashcam/2025/01/clip.MP4") == prefix
    assert graph_mount_prefix(prefix) == prefix


def test_graph_mount_prefix_is_component_aware():
    # A sibling directory that merely starts with the same characters is a
    # different mount and must NOT be remapped onto the local fileserver.
    assert graph_mount_prefix("/mnt/8TB_2025/fileserver2/dashcam/x.MP4") is None
    assert graph_mount_prefix("/mnt/8TB_2025/fileserver_backup/x") is None
    assert graph_mount_prefix("/other/mnt/8TB_2025/fileserver/x") is None


def test_graph_mount_prefix_ignores_local_and_relative_paths():
    assert graph_mount_prefix("/media/scott/SSD_4TB/fileserver/dashcam/x.MP4") is None
    assert graph_mount_prefix("dashcam/2025/01/x.MP4") is None
    assert graph_mount_prefix("") is None


def test_graph_mount_prefix_uses_the_most_specific_mount_when_prefixes_overlap():
    prefixes = ("/mnt/clips", "/mnt/clips/archive")
    assert graph_mount_prefix("/mnt/clips/archive/2025/x.MP4", mount_prefixes=prefixes) == (
        "/mnt/clips/archive"
    )
    assert graph_mount_prefix("/mnt/clips/live/x.MP4", mount_prefixes=prefixes) == "/mnt/clips"


# ---------------------------------------------------------------------------
# normalize_graph_path
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "graph_path",
    [
        "/mnt/8TB_2025/fileserver/dashcam/2025/01/2025_0102_030405_F.MP4",
        "/mnt/8TB_2026/fileserver/dashcam/2026/07/14/2026_0714_190800_R.MP4",
    ],
)
def test_normalize_maps_both_known_mounts_to_the_local_root(graph_path):
    expected = LOCAL + graph_path.split("fileserver", 1)[1]
    assert normalize_graph_path(graph_path, local_root=LOCAL) == expected


def test_normalize_preserves_the_tail_and_nested_segments():
    path = "/mnt/8TB_2025/fileserver/audio/2025/02/03/speaker_sidecars.rttm"
    assert normalize_graph_path(path, local_root=LOCAL) == (
        LOCAL + "/audio/2025/02/03/speaker_sidecars.rttm"
    )


def test_normalize_the_mount_itself_yields_the_root():
    assert normalize_graph_path("/mnt/8TB_2026/fileserver", local_root=LOCAL) == LOCAL
    assert normalize_graph_path("/mnt/8TB_2026/fileserver/", local_root=LOCAL) == LOCAL


def test_normalize_leaves_local_and_relative_paths_alone_but_cleans_them():
    assert normalize_graph_path(LOCAL + "/dashcam//x.MP4", local_root=LOCAL) == (
        LOCAL + "/dashcam/x.MP4"
    )
    assert normalize_graph_path("dashcam/./2025/x.MP4", local_root=LOCAL) == (
        "dashcam/2025/x.MP4"
    )


def test_normalize_accepts_path_objects_and_normalizes_backslashes():
    assert normalize_graph_path(
        Path("/mnt/8TB_2025/fileserver/dashcam/2025/x.MP4"), local_root=Path(LOCAL)
    ) == LOCAL + "/dashcam/2025/x.MP4"
    # Some producers write Windows-style separators into graph properties.
    assert normalize_graph_path(
        r"\\mnt\8TB_2026\fileserver\dashcam\2026\y.MP4", local_root=LOCAL
    ) == LOCAL + "/dashcam/2026/y.MP4"


def test_normalize_collapses_dot_dot_lexically_before_remapping():
    path = "/mnt/8TB_2025/fileserver/dashcam/../audio/2025/x.wav"
    assert normalize_graph_path(path, local_root=LOCAL) == LOCAL + "/audio/2025/x.wav"


def test_normalize_with_custom_mount_prefixes():
    path = "/mnt/other/fileserver/papers/2026/paper.json"
    assert normalize_graph_path(path, local_root=LOCAL) == path  # not a default mount
    assert normalize_graph_path(
        path, local_root=LOCAL, mount_prefixes=("/mnt/other/fileserver",)
    ) == LOCAL + "/papers/2026/paper.json"


def test_normalize_uses_the_default_local_root():
    path = "/mnt/8TB_2025/fileserver/dashcam/2025/x.MP4"
    assert normalize_graph_path(path) == DEFAULT_LOCAL_ROOT + "/dashcam/2025/x.MP4"


def test_normalize_does_not_read_environment(monkeypatch):
    path = "/mnt/8TB_2025/fileserver/dashcam/2025/x.MP4"
    baseline = normalize_graph_path(path, local_root=LOCAL)
    monkeypatch.setenv("FILESERVER_LOCAL_ROOT", "/somewhere/else")
    monkeypatch.setenv("LOCAL_TZ", "Pacific/Kiritimati")
    assert normalize_graph_path(path, local_root=LOCAL) == baseline


def test_normalize_works_with_unmounted_nonexistent_roots(tmp_path):
    # The helper must never stat its arguments: a path on a share that is not
    # mounted here still has a deterministic local spelling.
    missing = str(tmp_path / "not-mounted" / "fileserver")
    assert not os.path.exists(missing)
    assert normalize_graph_path(
        "/mnt/8TB_2025/fileserver/dashcam/x.MP4", local_root=missing
    ) == missing + "/dashcam/x.MP4"


@pytest.mark.parametrize("bad_root", ["", ".", "/"])
def test_normalize_rejects_an_empty_or_filesystem_root(bad_root):
    with pytest.raises(ValueError, match="local_root"):
        normalize_graph_path("/mnt/8TB_2025/fileserver/x", local_root=bad_root)


# ---------------------------------------------------------------------------
# is_graph_path
# ---------------------------------------------------------------------------
def test_is_graph_path_matches_the_prefix_predicate():
    assert is_graph_path("/mnt/8TB_2025/fileserver/dashcam/x.MP4")
    assert not is_graph_path("/media/scott/SSD_4TB/fileserver/dashcam/x.MP4")
    assert not is_graph_path("relative/dashcam/x.MP4")
    assert is_graph_path(
        "/mnt/custom/fileserver/x", mount_prefixes=("/mnt/custom/fileserver",)
    )
