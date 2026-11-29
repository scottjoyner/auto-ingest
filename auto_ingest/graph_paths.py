"""Pure helpers for normalizing media paths stored in the knowledge graph.

The graph records absolute paths from the NAS mounts (for example
``/mnt/8TB_2025/fileserver/dashcam/2025/01/2025_0102_030405_F.MP4``). Those
prefixes only exist on the ingest host; a consumer on another machine has to
remap them to its own fileserver root before it can open the file. This used to
be done with a copy/pasted ``str.replace`` in a single smoke script, so the set
of recognized mounts drifted from the set the pipeline actually writes.

The helpers here are the shared contract:

  * :func:`graph_mount_prefix` -- which known mount a path came from, if any;
  * :func:`normalize_graph_path` -- remap that prefix onto a local root;
  * :func:`is_graph_path` -- predicate form of the first.

Everything is lexical (``posixpath`` only): no filesystem access, no Neo4j,
no config lookup, no environment reads at import time. A path that does not
exist on this host still normalizes the same way, which is what makes the
contract testable without a mounted share.
"""
from __future__ import annotations

import os
import posixpath
from typing import Optional, Sequence, Union

#: Prefixes the ingest pipeline stores in ``DashcamClip.path`` and friends.
#: Longest-first order is applied at lookup time so overlapping mounts are safe.
GRAPH_MOUNT_PREFIXES: tuple[str, ...] = (
    "/mnt/8TB_2025/fileserver",
    "/mnt/8TB_2026/fileserver",
)

#: Host-local fileserver root used when the caller does not supply one.
DEFAULT_LOCAL_ROOT = "/media/scott/SSD_4TB/fileserver"

PathLike = Union[str, os.PathLike[str]]

__all__ = [
    "GRAPH_MOUNT_PREFIXES",
    "DEFAULT_LOCAL_ROOT",
    "graph_mount_prefix",
    "is_graph_path",
    "normalize_graph_path",
]


def _to_posix(path: PathLike) -> str:
    s = os.fspath(path).replace("\\", "/")
    # A UNC-style "\\server\share" becomes "//server/share"; POSIX normpath
    # deliberately preserves exactly two leading slashes, which would stop the
    # mount-prefix match. Graph paths are always single-rooted.
    if s.startswith("//"):
        s = "/" + s.lstrip("/")
    return s


def _clean(path: PathLike) -> str:
    """Lexical POSIX cleanup: separators normalized, ``.``/``..`` collapsed.

    ``posixpath.normpath`` never touches the filesystem, so a path on an
    unmounted share is handled identically to one that is present. Backslashes
    are accepted because graph properties are occasionally written by a Windows
    producer; they are separators there too.
    """
    return posixpath.normpath(_to_posix(path))


def _ordered(prefixes: Sequence[PathLike]) -> list[str]:
    cleaned = [_clean(p) for p in prefixes]
    # A more specific mount must win over one that merely shares its prefix.
    return sorted((p for p in cleaned if p and p != "/"), key=len, reverse=True)


def graph_mount_prefix(path: PathLike, *,
                       mount_prefixes: Sequence[PathLike] = GRAPH_MOUNT_PREFIXES) -> Optional[str]:
    """Return the known mount prefix ``path`` lives under, or ``None``.

    Matching is component-aware: ``/mnt/8TB_2025/fileserver2/x`` is *not* under
    ``/mnt/8TB_2025/fileserver``. Local and relative paths return ``None``.
    """
    p = _clean(path)
    for prefix in _ordered(mount_prefixes):
        if p == prefix or p.startswith(prefix + "/"):
            return prefix
    return None


def is_graph_path(path: PathLike, *,
                  mount_prefixes: Sequence[PathLike] = GRAPH_MOUNT_PREFIXES) -> bool:
    """True when ``path`` is an absolute path under a known graph mount."""
    return graph_mount_prefix(path, mount_prefixes=mount_prefixes) is not None


def normalize_graph_path(path: PathLike, *, local_root: PathLike = DEFAULT_LOCAL_ROOT,
                         mount_prefixes: Sequence[PathLike] = GRAPH_MOUNT_PREFIXES) -> str:
    """Map a graph-stored path onto ``local_root``, preserving the relative tail.

    Only known graph mounts are remapped; a path that is already local (or
    relative) is cleaned but otherwise left alone, so callers can feed the
    function a path from either source without branching. The result is always a
    POSIX-separator ``str``; use ``pathlib.Path`` at the call site if needed.

    ``local_root`` must name a root, not a file. An empty root is rejected rather
    than silently turning an absolute graph path into a relative one.
    """
    root = _clean(local_root)
    if root in ("", ".", "/"):
        raise ValueError("local_root must be a non-empty directory path")
    root = root.rstrip("/")

    p = _clean(path)
    prefix = graph_mount_prefix(p, mount_prefixes=mount_prefixes)
    if prefix is None:
        return p
    tail = p[len(prefix):]
    return root + tail
