"""Pure dedupe and ordering rules for the cleaned-intermediate *feed*.

A stage writes one artifact per ``(key, stage, fmt)`` into a shared output dir::

    <out_dir>/<key>.<stage>.<fmt>     e.g. dashcam__2026-07-14__CLT.metadata.json

Discovery (``auto_ingest.ingest_write.list_intermediates``) returns that flat
listing as-is, so the same ``(key, stage)`` can show up twice -- once as JSON and
once as CSV, left over from an older run. The importer has to collapse those to
one artifact (JSON wins) and import stages parents-first, or a child stage
links to a ``:Transcription`` that does not exist yet.

Both decisions are lexical, but they used to be inline in
``auto_ingest.ingest_import.import_all``: the format preference was an
``if item["fmt"] == "json"`` inside a dict loop, and the stage rank was a
``STAGE_ORDER.index(...) if ... else 999`` repeated in two sorts. That meant the
only way to exercise them was through a fake driver and a real temp directory.
This module lifts them into a shared contract alongside ``artifact_keys`` (the
filename contract), so a test can pin the rules with plain dicts and no I/O.

Everything here is pure: no filesystem, no env/config, no Neo4j driver, no
torch/transformers. Inputs are never mutated and each returned item is a copy.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Tuple

#: Canonical ingest pipeline order. A parent stage (e.g. ``transcription``)
#: must be imported before the stages that link to it (``segments``,
#: ``metadata``, ...). Unknown stages sort last rather than raising.
STAGE_ORDER: Tuple[str, ...] = (
    "transcription",   # Transcription header / :Transcription node
    "segments",        # :Segment + edges
    "utterances",      # :Utterance + edges
    "speakers",        # :Speaker nodes
    "entities",        # :Entity + MENTIONS
    "metadata",        # :LocationSample + HAS_LOCATION
    "summary",         # :Summary + Tasks
)

#: The artifact format that wins when a (key, stage) exists more than once.
#: JSON is authoritative (typed values, stable key order); CSV is a legacy
#: fallback. Anything else ranks below both.
PREFERRED_FORMAT = "json"

__all__ = [
    "STAGE_ORDER",
    "PREFERRED_FORMAT",
    "format_rank",
    "stage_rank",
    "stage_sort_key",
    "sort_stages",
    "feed_item_sort_key",
    "dedupe_feed_items",
]


def format_rank(fmt: str) -> int:
    """Lower is better: the preferred format wins, everything else ties."""
    return 0 if fmt == PREFERRED_FORMAT else 1


def stage_rank(stage: str) -> int:
    """Canonical position of ``stage``; unknown stages sort last."""
    try:
        return STAGE_ORDER.index(stage)
    except ValueError:
        return len(STAGE_ORDER)


def stage_sort_key(stage: str) -> Tuple[int, str]:
    """Sort key that keeps a stable, name-based order inside a rank."""
    return (stage_rank(stage), stage)


def sort_stages(stages: Iterable[str]) -> List[str]:
    """Return stages parents-first; ties and unknowns order by name."""
    return sorted(stages, key=stage_sort_key)


def feed_item_sort_key(item: Mapping[str, Any]) -> Tuple[str, int, str]:
    """Import order for a discovered feed item: key, then stage rank/name.

    Grouping by key first keeps one recording's artifacts together; the stage
    rank then guarantees parents are imported before children within it.
    """
    return (item["key"], *stage_sort_key(item["stage"]))


def dedupe_feed_items(items: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """One artifact per ``(key, stage)``, preferring JSON over CSV.

    Order is first-seen: when a later JSON replaces an earlier CSV, the item
    keeps the slot where the ``(key, stage)`` first appeared. That preserves
    the deterministic listing order the importer already relied on.
    """
    best: Dict[Tuple[str, str], Tuple[int, Dict[str, Any]]] = {}
    for raw in items:
        item = dict(raw)  # copy: never hand a caller's dict back
        ident = (item["key"], item["stage"])
        rank = format_rank(item.get("fmt", ""))
        previous = best.get(ident)
        if previous is None or rank < previous[0]:
            best[ident] = (rank, item)
    return [item for _, item in best.values()]
