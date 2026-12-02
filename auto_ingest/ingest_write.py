"""Stage writer: emit cleaned, replayable intermediates (G5).

This module is the "cleaned intermediate" half of the DEEP_DIVE §3.2 / §3.3
design. An ingest *stage* (transcribe, metadata, summarize, ...) can write its
cleaned, normalized rows to a per-(key, stage) file instead of (or in addition
to) writing straight into the 21M-node Neo4j graph. A later, separate step
replays those files into the graph with *dynamic transactions* via
``auto_ingest.ingest_import`` — bounded, resumable, OOM-safe.

Why a plain file instead of a DB?
  * It is trivially resumable: a worker that dies mid-stage can just re-read
    the artifact it already produced; no partial-graph cleanup needed.
  * It is claim-friendly: the file lives next to the media key under ``out_dir``
    and is the unit a distributed worker produces/consumes (see
    ``ingest_claim``).
  * It is pure: no neo4j import at module level, so it is safe to import in any
    context (tests, workers, CI) without dragging in the driver.

Format
------
* ``json`` (default): ``<out_dir>/<key>.<stage>.json`` — a JSON list of dict
  rows. Human-readable, preserves types, easy to diff/claim.
* ``csv``: ``<out_dir>/<key>.<stage>.csv`` — flat rows; good for huge tables.

Idempotency
-----------
``write_intermediate`` *overwrites* the (key, stage) file, so re-running a stage
for the same key replaces its artifact rather than appending duplicates. This
matches the resumable model: the artifact represents "the cleaned output of
this stage for this key, as of the latest run".
"""

from __future__ import annotations

import csv
import json
import os
import stat
import uuid
from typing import Any, Dict, Iterable, List, Optional

# Allowed formats. Anything else raises ValueError at call time.
SUPPORTED_FORMATS = ("json", "csv")


def _validate_fmt(fmt: str) -> None:
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(
            f"unsupported format {fmt!r}; expected one of {SUPPORTED_FORMATS}"
        )


_KEY_ENC_PREFIX = "k2~"


def _encode_key(key: str) -> str:
    # Reversible, unambiguous filename segment. A versioned prefix distinguishes
    # new artifacts from legacy "__" -> "/" names so literal "__" in keys survives.
    body = key.replace("%", "%25").replace("/", "%2F").replace(".", "%2E")
    return _KEY_ENC_PREFIX + body


def _decode_key(encoded: str) -> str:
    if encoded.startswith(_KEY_ENC_PREFIX):
        body = encoded[len(_KEY_ENC_PREFIX):]
        return body.replace("%2E", ".").replace("%2F", "/").replace("%25", "%")
    # Legacy artifacts used a naive "__" -> "/" substitution.
    return encoded.replace("__", "/")


def _path(out_dir: str, key: str, stage: str, fmt: str) -> str:
    _validate_fmt(fmt)
    safe_key = _encode_key(key)
    return os.path.join(out_dir, f"{safe_key}.{stage}.{fmt}")


def write_intermediate(out_dir: str, key: str, stage: str,
                       records: Iterable[Dict[str, Any]], *, fmt: str = "json") -> str:
    """Write the cleaned ``records`` for ``(key, stage)`` to ``out_dir``.

    Idempotent: overwrites any existing artifact for this (key, stage). Records
    must be plain JSON-serializable dicts (no neo4j objects, no numpy arrays —
    the stage is responsible for producing graph-ready values).

    Returns the path written.
    """
    _validate_fmt(fmt)
    os.makedirs(out_dir, exist_ok=True)
    rows: List[Dict[str, Any]] = [dict(r) for r in records]
    path = _path(out_dir, key, stage, fmt)
    # Stage beside the target so readers only see complete artifacts.
    # Keep the existing mode on replacement; new files honor the umask.
    try:
        previous = os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        previous = None
    if previous is not None and not stat.S_ISREG(previous.st_mode):
        raise ValueError("intermediate target must be a regular file")
    mode = stat.S_IMODE(previous.st_mode) if previous is not None else 0o666
    temporary = f"{path}.{uuid.uuid4().hex}.tmp"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="" if fmt == "csv" else None) as f:
            if previous is not None:
                os.fchmod(f.fileno(), mode)
            if fmt == "json":
                json.dump(rows, f, ensure_ascii=False, indent=2, sort_keys=True)
            elif rows:
                fields: List[str] = []
                for r in rows:
                    for k in r.keys():
                        if k not in fields:
                            fields.append(k)
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for r in rows:
                    writer.writerow(r)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return path


def read_intermediate(out_dir: str, key: str, stage: str, *, fmt: str = "json") -> List[Dict[str, Any]]:
    """Load the cleaned rows previously written by ``write_intermediate``.

    Raises ``FileNotFoundError`` if no artifact exists for ``(key, stage)``.
    """
    _validate_fmt(fmt)
    path = _path(out_dir, key, stage, fmt)
    if not os.path.exists(path):
        raise FileNotFoundError(f"no intermediate for key={key!r} stage={stage!r} at {path}")
    if fmt == "json":
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    elif fmt == "csv":
        # Accept a UTF-8 BOM from NAS/Excel-authored intermediates: decoding
        # with utf-8-sig strips the marker so the first header/value is clean.
        # Files we wrote ourselves have no BOM and read exactly as before.
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            return [dict(r) for r in csv.DictReader(f)]
    raise ValueError(fmt)  # pragma: no cover - _validate_fmt already guards


def list_intermediates(out_dir: str, key: Optional[str] = None,
                       stage: Optional[str] = None) -> List[Dict[str, str]]:
    """Discover produced intermediates, for resume/claim logic.

    Returns a list of ``{"key", "stage", "fmt", "path"}`` dicts, newest-first by
    mtime. Filter by ``key`` (exact, pre-sanitization form) and/or ``stage``.
    If a ``(key, stage)`` exists in more than one format, both are returned.
    """
    if not os.path.isdir(out_dir):
        return []
    results: List[Dict[str, str]] = []
    for name in os.listdir(out_dir):
        # Match <safe_key>.<stage>.<fmt> with a known fmt suffix.
        for fmt in SUPPORTED_FORMATS:
            if not name.endswith(f".{fmt}"):
                continue
            body = name[: -(len(fmt) + 1)]  # drop ".<fmt>"
            if "." not in body:
                continue
            key_part, stage_part = body.rsplit(".", 1)
            real_key = _decode_key(key_part)
            if key is not None and real_key != key:
                continue
            if stage is not None and stage_part != stage:
                continue
            results.append({
                "key": real_key,
                "stage": stage_part,
                "fmt": fmt,
                "path": os.path.join(out_dir, name),
            })
    results.sort(key=lambda r: os.path.getmtime(r["path"]), reverse=True)
    return results
