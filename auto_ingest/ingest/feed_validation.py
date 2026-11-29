"""Pure validation of discovered *feed items*.

A feed item is the ``{"key", "stage", "fmt", "path"}`` dict produced by
``auto_ingest.ingest_write.list_intermediates`` and consumed by
``auto_ingest.ingest.feed_dedupe`` / ``auto_ingest.ingest_import``. Discovery
builds those dicts from filenames, but other producers (claim files, manual
replay lists, older artifacts) can hand the importer a malformed item. Until
now the only "validation" was an implicit ``item["key"]`` deep inside
``dedupe_feed_items`` and an ``item["path"]`` inside ``import_intermediate`` --
so one bad row aborted the whole import with a bare ``KeyError`` after some
stages had already been written.

These helpers make that boundary explicit. They are purely lexical: no file is
opened, no env/config is read, no Neo4j driver is created, no torch/transformers
is imported. Callers pass plain dicts, so the contract can be pinned on any
machine. The one wiring test monkeypatches discovery/import and touches no
filesystem.

Inputs are never mutated. :func:`valid_feed_items` / :func:`invalid_feed_items`
return the original item objects (filtered), not copies; the dedupe step that
follows already copies each item it keeps.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from auto_ingest.ingest.artifact_keys import SUPPORTED_FORMATS, artifact_filename

#: Fields every feed item must carry for dedupe + import to work.
FEED_ITEM_FIELDS: Tuple[str, ...] = ("key", "stage", "fmt", "path")

__all__ = [
    "FEED_ITEM_FIELDS",
    "feed_item_error",
    "is_valid_feed_item",
    "validate_feed_item",
    "valid_feed_items",
    "invalid_feed_items",
    "feed_item_path_matches",
]


def feed_item_error(item: Any) -> Optional[str]:
    """Return a human-readable reason ``item`` is unusable, or ``None``.

    The checks are intentionally shallow: they are the minimum the downstream
    dedupe/import code relies on. Existence of the file behind ``path`` is *not*
    checked here -- that stays an I/O concern at the import boundary.
    """
    if not isinstance(item, Mapping):
        return "feed item is not a mapping"
    for field in FEED_ITEM_FIELDS:
        if field not in item:
            return f"feed item missing required field {field!r}"
    key = item["key"]
    if not isinstance(key, str) or not key.strip():
        return "feed item 'key' must be a non-empty string"
    stage = item["stage"]
    if not isinstance(stage, str) or not stage.strip():
        return "feed item 'stage' must be a non-empty string"
    fmt = item["fmt"]
    if fmt not in SUPPORTED_FORMATS:
        return f"unsupported feed item format {fmt!r}; expected {SUPPORTED_FORMATS}"
    path = item["path"]
    if not isinstance(path, str) or not path.strip():
        return "feed item 'path' must be a non-empty string"
    return None


def is_valid_feed_item(item: Any) -> bool:
    """True when ``item`` passes every structural feed-item check."""
    return feed_item_error(item) is None


def validate_feed_item(item: Any) -> None:
    """Raise ``ValueError`` with the reason when ``item`` is malformed."""
    reason = feed_item_error(item)
    if reason is not None:
        raise ValueError(reason)


def valid_feed_items(items: Iterable[Any]) -> List[Any]:
    """Keep only structurally valid feed items, in input order."""
    return [item for item in items if is_valid_feed_item(item)]


def invalid_feed_items(items: Iterable[Any]) -> List[Tuple[Any, str]]:
    """Return ``(item, reason)`` pairs for the malformed items, in input order."""
    pairs: List[Tuple[Any, str]] = []
    for item in items:
        reason = feed_item_error(item)
        if reason is not None:
            pairs.append((item, reason))
    return pairs


def feed_item_path_matches(item: Any) -> bool:
    """True when ``path``'s basename is the canonical artifact name for the item.

    Nonexistent paths are fine -- this only compares strings. Used by callers
    that want a stricter consistency check than :func:`is_valid_feed_item`
    (e.g. an audit of a hand-written replay list). A malformed item never
    matches.
    """
    if not is_valid_feed_item(item):
        return False
    basename = os.path.basename(item["path"])
    expected = artifact_filename(item["key"], item["stage"], item["fmt"])
    return basename == expected
