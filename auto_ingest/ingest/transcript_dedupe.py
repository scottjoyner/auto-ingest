"""Pure, dependency-free helpers for de-duplicating ASR transcript output.

Whisper-style transcribers occasionally emit the same line twice in a row (a
stutter or a hallucination loop), and segment lists often carry empty or
near-identical rows. The helpers here clean that up without touching a model,
a database or the filesystem:

  * :func:`normalize_transcript_text` -- canonical comparison form of a line;
  * :func:`dedupe_lines` -- drop consecutive repeated lines, keeping order;
  * :func:`dedupe_segments` -- the same for ``{"text", "start", "end"}`` dicts,
    extending the surviving segment's ``end`` so the timeline stays coherent;
  * :func:`is_repetitive_loop` -- flag a run of the same line (ASR loop).

Only *consecutive* repeats are collapsed. A refrain that legitimately recurs
later in a conversation is not a stutter and must survive.

This module lives under ``auto_ingest.ingest`` because it operates on transcript
data, but it is intentionally importable on its own: unlike ``transcripts.py``
it imports no torch / transformers / Neo4j stack. Import it directly in a
cron-invoked script or a test without pulling in the ML dependencies.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Iterable, List, Mapping, Optional

__all__ = [
    "normalize_transcript_text",
    "dedupe_lines",
    "dedupe_segments",
    "is_repetitive_loop",
]

_WS_RE = re.compile(r"\s+")
# Anything that is not a letter/digit/underscore or whitespace is punctuation
# for comparison purposes. Whitespace is retained as a single separating space.
_NONWORD_RE = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_transcript_text(text: Optional[str]) -> str:
    """Return the canonical form of a transcript line used for comparisons.

    Unicode is NFKC-normalized, case-folded, punctuation is replaced by spaces
    and runs of whitespace collapse to one space. Thus ``"Hello,  WORLD!"`` and
    ``"hello world"`` compare equal, which is what an ASR stutter looks like in
    practice. ``None`` and empty input both normalize to ``""``.
    """
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).casefold()
    s = _NONWORD_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def dedupe_lines(lines: Iterable[Optional[str]], *, drop_empty: bool = True,
                 normalize: bool = True) -> List[str]:
    """Collapse consecutive repeated lines, preserving the original order.

    The first occurrence is kept verbatim (not normalized); only the comparison
    uses the canonical form. Non-consecutive repeats are intentionally kept.

    Args:
        drop_empty: skip blank/whitespace-only lines when True.
        normalize: compare canonical forms when True, otherwise compare exact
            (still trimmed) strings.
    """
    out: List[str] = []
    prev: Optional[str] = None
    for line in lines:
        raw = "" if line is None else str(line)
        key = normalize_transcript_text(raw) if normalize else raw.strip()
        if drop_empty and not key:
            continue
        if key == prev:
            continue
        out.append(raw)
        prev = key
    return out


def dedupe_segments(segments: Iterable[Mapping[str, Any]], *, drop_empty: bool = True,
                    normalize: bool = True, extend_end: bool = True) -> List[Dict[str, Any]]:
    """Drop consecutive duplicate transcript segments without mutating input.

    A segment is a mapping with at least a ``"text"`` key; ``"start"``/``"end"``
    are passed through untouched. When a run of equal-text segments is found,
    only the first is kept; by default its ``"end"`` is widened to the furthest
    ``"end"`` in the run so the segment still covers the whole utterance.

    Only consecutive duplicates are merged -- a line repeated later in the
    transcript is a real repetition, not a stutter.

    Returns fresh dicts; neither the input list nor its segment mappings are
    modified.
    """
    out: List[Dict[str, Any]] = []
    prev: Optional[str] = None
    for seg in segments:
        text = seg.get("text") or ""
        text = str(text)
        key = normalize_transcript_text(text) if normalize else text.strip()
        if drop_empty and not key:
            continue
        if out and key == prev:
            # Same text as the segment we just kept: fold it into that one.
            if extend_end and "end" in seg and "end" in out[-1]:
                try:
                    if float(seg["end"]) > float(out[-1]["end"]):
                        out[-1] = {**out[-1], "end": seg["end"]}
                except (TypeError, ValueError):
                    pass  # non-numeric timestamps: keep the original end
            continue
        out.append(dict(seg))
        prev = key
    return out


def is_repetitive_loop(lines: Iterable[Optional[str]], *, min_repeats: int = 3,
                       min_chars: int = 5, normalize: bool = True) -> bool:
    """True if some line repeats consecutively at least ``min_repeats`` times.

    Very short lines (shorter than ``min_chars`` after normalization) are
    ignored: "yeah yeah yeah" is ordinary speech, not an ASR loop. The scan is
    single-pass and does not retain the input.
    """
    streak = 0
    prev: Optional[str] = None
    for line in lines:
        raw = "" if line is None else str(line)
        key = normalize_transcript_text(raw) if normalize else raw.strip()
        if not key or len(key) < min_chars:
            streak = 0
            prev = None
            continue
        if key == prev:
            streak += 1
        else:
            prev = key
            streak = 1
        if streak >= min_repeats:
            return True
    return False
