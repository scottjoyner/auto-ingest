"""Pure helpers for the keys of the cleaned-intermediate *feed*.

An ingest stage writes one artifact per media key and stage into a shared
output directory::

    <out_dir>/<key>.<stage>.<fmt>        e.g. dashcam__2026-07-14__CLT.metadata.json

A media key contains path separators (``dashcam/2026-07-14/CLT_1423_F``), but
an artifact has to be a single flat file, so the key is encoded before it
becomes a filename and decoded again when the artifact is discovered for import.
That encode/decode pair used to be two inline ``str.replace`` calls -- one in
``ingest_write`` (producer) and one in ``list_intermediates`` (consumer). They
agreed by coincidence; if they ever drifted, a stage would write an artifact
the importer could no longer find, and the resume/claim logic would silently
miss work. These helpers are the shared contract.

Everything here is lexical: ``os.path`` is used only to join strings, no file
is opened, no config is read, no environment variable is consulted. A key that
has never been written still encodes and decodes identically, which is what
makes the contract testable without a mounted share or a real output directory.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

#: Formats the intermediate feed can persist. Shared by writer and reader so a
#: new format cannot land on one side only.
SUPPORTED_FORMATS: tuple[str, ...] = ("json", "csv")

#: A "/" in a media key is encoded as this separator in an artifact filename.
#: Kept short because many keys are long timestamped dashcam names.
KEY_SEPARATOR = "/"
KEY_ESCAPE = "__"

__all__ = [
    "SUPPORTED_FORMATS",
    "KEY_SEPARATOR",
    "KEY_ESCAPE",
    "validate_format",
    "encode_artifact_key",
    "decode_artifact_key",
    "artifact_filename",
    "artifact_path",
    "parse_artifact_filename",
]


def validate_format(fmt: str) -> None:
    """Raise ``ValueError`` unless ``fmt`` is a supported artifact format."""
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(
            f"unsupported format {fmt!r}; expected one of {SUPPORTED_FORMATS}"
        )


def encode_artifact_key(key: str) -> str:
    """Turn a media key into its flat, filename-safe spelling.

    Only the path separator is escaped; every other character is preserved so
    an existing artifact name (and the lexically reverse mapping in
    :func:`decode_artifact_key`) stays byte-for-byte compatible.
    """
    return key.replace(KEY_SEPARATOR, KEY_ESCAPE)


def decode_artifact_key(safe_key: str) -> str:
    """Undo :func:`encode_artifact_key`, recovering the original media key."""
    return safe_key.replace(KEY_ESCAPE, KEY_SEPARATOR)


def artifact_filename(key: str, stage: str, fmt: str) -> str:
    """Return ``<safe_key>.<stage>.<fmt>`` for one (key, stage) artifact."""
    validate_format(fmt)
    return f"{encode_artifact_key(key)}.{stage}.{fmt}"


def artifact_path(out_dir: str, key: str, stage: str, fmt: str) -> str:
    """Return the path a stage artifact for ``(key, stage)`` is written to.

    The encoded key is a single path component, so the artifact always lands
    directly in ``out_dir`` even when the key looks like a nested path.
    """
    return os.path.join(out_dir, artifact_filename(key, stage, fmt))


def parse_artifact_filename(name: str, fmt: str) -> Optional[Tuple[str, str]]:
    """Decode an artifact filename into ``(key, stage)``, or ``None``.

    A filename that does not end in ``.<fmt>``, or that has no stage component
    before the extension, is not an artifact of this feed and is ignored. This
    is the exact inverse of :func:`artifact_filename` for well-formed names.
    """
    validate_format(fmt)
    suffix = f".{fmt}"
    if not name.endswith(suffix):
        return None
    body = name[: -len(suffix)]
    if "." not in body:
        return None
    safe_key, stage = body.rsplit(".", 1)
    return decode_artifact_key(safe_key), stage
