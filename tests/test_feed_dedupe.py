"""Hermetic tests for the pure cleaned-intermediate *feed* dedupe contract.

``auto_ingest.ingest.feed_dedupe`` decides which artifact wins when the same
``(key, stage)`` is discovered in both JSON and CSV, and in which order stages
are imported. Both rules are lexical: no file is opened, no env/config is read,
no Neo4j driver is created, no model is loaded. We pass plain dicts and
nonexistent paths, so this suite runs on any machine. The one wiring test
monkeypatches the discovery/import boundaries, so it touches no filesystem
either.

Run with system python3:  python3 -m pytest tests/test_feed_dedupe.py
"""
from __future__ import annotations

import pytest

from auto_ingest import ingest_import
from auto_ingest.ingest import feed_dedupe as fd

OUT = "/opt/nonexistent/intermediates"  # never created, never stat'ed


def _item(key: str, stage: str, fmt: str) -> dict:
    return {
        "key": key,
        "stage": stage,
        "fmt": fmt,
        "path": f"{OUT}/{key}.{stage}.{fmt}",
    }


# ---------------------------------------------------------------------------
# rank helpers
# ---------------------------------------------------------------------------
def test_format_rank_prefers_json_over_csv_and_unknown():
    assert fd.format_rank("json") == 0
    assert fd.format_rank("csv") == 1
    assert fd.format_rank("parquet") == 1


def test_stage_rank_follows_canonical_pipeline_order():
    assert fd.stage_rank("transcription") < fd.stage_rank("segments")
    assert fd.stage_rank("segments") < fd.stage_rank("metadata")
    assert fd.stage_rank("metadata") < fd.stage_rank("summary")
    # Unknown stages sort after every known one, without raising.
    assert fd.stage_rank("custom") == len(fd.STAGE_ORDER)


def test_stage_sort_key_breaks_ties_by_name():
    assert fd.stage_sort_key("custom") == (len(fd.STAGE_ORDER), "custom")
    assert fd.stage_sort_key("alpha") < fd.stage_sort_key("omega")
    assert fd.stage_sort_key("segments") < fd.stage_sort_key("custom")


def test_sort_stages_puts_parents_first_and_leaves_input_alone():
    stages = ["summary", "metadata", "custom", "transcription", "segments"]
    got = fd.sort_stages(stages)
    assert got == ["transcription", "segments", "metadata", "summary", "custom"]
    assert stages == ["summary", "metadata", "custom", "transcription", "segments"]


# ---------------------------------------------------------------------------
# dedupe_feed_items
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("order", [("csv", "json"), ("json", "csv")])
def test_json_artifact_wins_over_csv_in_either_discovery_order(order):
    items = [_item("dashcam/CLT_F", "metadata", fmt) for fmt in order]
    got = fd.dedupe_feed_items(items)
    assert len(got) == 1
    assert got[0]["fmt"] == "json"
    assert got[0]["path"].endswith("metadata.json")


def test_promotion_keeps_the_first_seen_slot():
    items = [
        _item("a", "summary", "csv"),
        _item("b", "transcription", "json"),
        _item("a", "summary", "json"),
    ]
    got = fd.dedupe_feed_items(items)
    assert [(i["key"], i["stage"]) for i in got] == [
        ("a", "summary"), ("b", "transcription")
    ]
    assert got[0]["fmt"] == "json"


def test_distinct_keys_and_stages_survive():
    items = [
        _item("a", "metadata", "json"),
        _item("b", "metadata", "json"),
        _item("a", "segments", "json"),
    ]
    got = fd.dedupe_feed_items(items)
    assert [(i["key"], i["stage"]) for i in got] == [
        ("a", "metadata"), ("b", "metadata"), ("a", "segments")
    ]


def test_duplicate_preferred_format_keeps_the_first():
    first = _item("a", "metadata", "json")
    second = _item("a", "metadata", "json")
    got = fd.dedupe_feed_items([first, second])
    assert got[0]["path"] == first["path"]


def test_dedupe_does_not_mutate_inputs_and_returns_copies():
    items = [_item("a", "metadata", "csv"), _item("a", "metadata", "json")]
    before = [dict(i) for i in items]
    got = fd.dedupe_feed_items(items)
    assert items == before
    got[0]["stage"] = "changed"
    assert items[0]["stage"] == "metadata"


def test_dedupe_handles_empty_input():
    assert fd.dedupe_feed_items([]) == []


def test_feed_item_sort_key_groups_by_key_then_parent_stage():
    items = [
        _item("b", "metadata", "json"),
        _item("a", "metadata", "json"),
        _item("a", "transcription", "json"),
    ]
    got = sorted(items, key=fd.feed_item_sort_key)
    assert [(i["key"], i["stage"]) for i in got] == [
        ("a", "transcription"), ("a", "metadata"), ("b", "metadata")
    ]


# ---------------------------------------------------------------------------
# wiring: import_all consumes the pure contract at its boundaries
# ---------------------------------------------------------------------------
def test_import_all_uses_dedupe_and_stage_order(monkeypatch):
    """No files and no driver: patch discovery and import, assert the plan."""
    listing = [
        _item("k", "metadata", "csv"),
        _item("k", "metadata", "json"),
        _item("k", "transcription", "json"),
        _item("k", "custom", "json"),
    ]
    monkeypatch.setattr(
        ingest_import, "list_intermediates_for_import",
        lambda out_dir, key=None: listing,
    )
    calls = []

    def fake_import(driver, path, **kwargs):
        calls.append(path)
        return 1

    monkeypatch.setattr(ingest_import, "import_intermediate", fake_import)
    summary = ingest_import.import_all(OUT, object())

    assert [p.rsplit(".", 1)[-1] for p in calls] == ["json", "json", "json"]
    assert [p.split(".")[-2] for p in calls] == ["transcription", "metadata", "custom"]
    assert list(summary) == [
        "k/transcription", "k/metadata", "k/custom"
    ]


def test_import_all_stages_filter_uses_pure_selection(monkeypatch):
    listing = [
        _item("k", "transcription", "json"),
        _item("k", "metadata", "csv"),
        _item("k", "metadata", "json"),
    ]
    monkeypatch.setattr(
        ingest_import, "list_intermediates_for_import",
        lambda out_dir, key=None: listing,
    )
    calls = []
    monkeypatch.setattr(
        ingest_import, "import_intermediate",
        lambda driver, path, **kwargs: calls.append(path) or 1,
    )
    ingest_import.import_all(OUT, object(), stages=["metadata"])
    assert calls == [_item("k", "metadata", "json")["path"]]


def test_legacy_stage_sort_alias_delegates_to_pure_helper():
    assert ingest_import._sort_stages(["summary", "transcription"]) == [
        "transcription", "summary"
    ]
