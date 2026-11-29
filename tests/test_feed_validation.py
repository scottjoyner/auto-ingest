"""Hermetic tests for the pure *feed item validation* contract.

``auto_ingest.ingest.feed_validation`` decides whether a discovered
``{"key", "stage", "fmt", "path"}`` dict is usable by the dedupe/import step.
Every rule is lexical: no file is opened, no env/config is read, no driver is
created, no model is loaded. We pass plain dicts and nonexistent paths, so this
suite runs on any machine. The one wiring test monkeypatches discovery/import
and touches no filesystem either.

Run with system python3:  python3 -m pytest tests/test_feed_validation.py
"""
from __future__ import annotations

import pytest

from auto_ingest import ingest_import
from auto_ingest.ingest import feed_validation as fv

OUT = "/opt/nonexistent/intermediates"  # never created, never stat'ed
_UNSET = object()  # sentinel: distinguish "not provided" from an explicit None


def _item(key: str = "k", stage: str = "metadata", fmt: str = "json",
          path: object = _UNSET) -> dict:
    if path is _UNSET:
        path = f"{OUT}/{key}.{stage}.{fmt}"
    return {"key": key, "stage": stage, "fmt": fmt, "path": path}


# ---------------------------------------------------------------------------
# feed_item_error / is_valid_feed_item
# ---------------------------------------------------------------------------
def test_well_formed_item_has_no_error_and_is_valid():
    item = _item()
    assert fv.feed_item_error(item) is None
    assert fv.is_valid_feed_item(item) is True


@pytest.mark.parametrize("not_a_mapping", [None, 42, "k", ["k"], (), object()])
def test_non_mapping_item_is_rejected(not_a_mapping):
    assert fv.feed_item_error(not_a_mapping) == "feed item is not a mapping"
    assert fv.is_valid_feed_item(not_a_mapping) is False


@pytest.mark.parametrize("field", fv.FEED_ITEM_FIELDS)
def test_missing_any_required_field_is_rejected(field):
    item = _item()
    del item[field]
    reason = fv.feed_item_error(item)
    assert reason is not None and field in reason
    assert fv.is_valid_feed_item(item) is False


@pytest.mark.parametrize("bad", ["", "   ", None, 7, b"k"])
def test_key_must_be_nonempty_string(bad):
    item = _item()
    item["key"] = bad
    reason = fv.feed_item_error(item)
    assert reason is not None and "'key'" in reason


@pytest.mark.parametrize("bad", ["", "   ", None, 7, b"metadata"])
def test_stage_must_be_nonempty_string(bad):
    item = _item()
    item["stage"] = bad
    reason = fv.feed_item_error(item)
    assert reason is not None and "'stage'" in reason


@pytest.mark.parametrize("fmt", ["json", "csv"])
def test_supported_formats_are_valid(fmt):
    assert fv.is_valid_feed_item(_item(fmt=fmt)) is True


@pytest.mark.parametrize("bad", ["parquet", "txt", "JSON", "", None])
def test_unsupported_format_is_rejected(bad):
    item = _item(fmt=bad)
    reason = fv.feed_item_error(item)
    assert reason is not None and "format" in reason
    assert fv.is_valid_feed_item(item) is False


@pytest.mark.parametrize("bad", ["", "   ", None, 7, b"/out/k.json"])
def test_path_must_be_nonempty_string(bad):
    item = _item(path=bad)
    reason = fv.feed_item_error(item)
    assert reason is not None and "'path'" in reason


def test_nonexistent_path_is_still_structurally_valid():
    # Existence is an I/O concern at the import boundary, not a lexical rule.
    assert fv.is_valid_feed_item(_item(path="/no/such/file.json")) is True


def test_extra_keys_do_not_invalidate_an_item():
    item = _item()
    item["mtime"] = 123.0
    item["note"] = "anything"
    assert fv.feed_item_error(item) is None


# ---------------------------------------------------------------------------
# validate_feed_item
# ---------------------------------------------------------------------------
def test_validate_feed_item_accepts_valid_item():
    item = _item()
    assert fv.validate_feed_item(item) is None


def test_validate_feed_item_raises_with_reason():
    item = _item(fmt="parquet")
    with pytest.raises(ValueError, match="unsupported feed item format"):
        fv.validate_feed_item(item)


def test_validate_feed_item_does_not_mutate_input():
    item = _item()
    before = dict(item)
    fv.validate_feed_item(item)
    assert item == before


# ---------------------------------------------------------------------------
# filtering helpers
# ---------------------------------------------------------------------------
def test_valid_feed_items_keeps_only_good_items_in_order():
    good1 = _item(key="a", stage="transcription")
    bad = _item(key="b", stage="metadata", fmt="parquet")
    good2 = _item(key="c", stage="summary")
    assert fv.valid_feed_items([good1, bad, good2]) == [good1, good2]


def test_invalid_feed_items_reports_each_reason_in_order():
    missing = _item()
    del missing["stage"]
    bad_fmt = _item(key="x", fmt="txt")
    got = fv.invalid_feed_items([_item(), missing, bad_fmt])
    assert len(got) == 2
    assert got[0][0] is missing and "'stage'" in got[0][1]
    assert got[1][0] is bad_fmt and "format" in got[1][1]


def test_filtering_empty_input_and_preserves_identity():
    assert fv.valid_feed_items([]) == []
    assert fv.invalid_feed_items([]) == []
    item = _item()
    assert fv.valid_feed_items([item])[0] is item


# ---------------------------------------------------------------------------
# path consistency (stricter, still pure)
# ---------------------------------------------------------------------------
def test_feed_item_path_matches_canonical_artifact_name():
    assert fv.feed_item_path_matches(_item(key="k", stage="metadata", fmt="json")) is True
    assert fv.feed_item_path_matches(_item(stage="segments", fmt="csv")) is True


def test_feed_item_path_matches_uses_encoded_key_for_nested_media_key():
    from auto_ingest.ingest.artifact_keys import artifact_filename

    key, stage, fmt = "dashcam/2026-07-14/CLT", "metadata", "json"
    item = _item(key=key, stage=stage, fmt=fmt,
                 path=f"{OUT}/{artifact_filename(key, stage, fmt)}")
    assert fv.feed_item_path_matches(item) is True


def test_feed_item_path_mismatch_is_false():
    # Filename says metadata but item says segments.
    item = _item(key="k", stage="segments", fmt="json",
                 path=f"{OUT}/k.metadata.json")
    assert fv.feed_item_path_matches(item) is False


def test_feed_item_path_matches_is_false_for_malformed_item():
    assert fv.feed_item_path_matches({"key": "k", "stage": "metadata"}) is False
    assert fv.feed_item_path_matches(None) is False


# ---------------------------------------------------------------------------
# wiring: import_all filters through the pure contract at its boundary
# ---------------------------------------------------------------------------
def test_import_all_skips_malformed_discovered_items(monkeypatch):
    good = _item(key="k", stage="transcription", fmt="json")
    bad_missing = _item(key="k", stage="metadata", fmt="json")
    del bad_missing["path"]
    bad_fmt = _item(key="k", stage="entities", fmt="parquet")
    good2 = _item(key="k", stage="metadata", fmt="csv")

    monkeypatch.setattr(
        ingest_import, "list_intermediates_for_import",
        lambda out_dir, key=None: [good, bad_missing, bad_fmt, good2],
    )
    calls = []
    monkeypatch.setattr(
        ingest_import, "import_intermediate",
        lambda driver, path, **kwargs: calls.append(path) or 1,
    )
    summary = ingest_import.import_all(OUT, object())

    assert calls == [good["path"], good2["path"]]
    assert list(summary) == ["k/transcription", "k/metadata"]


def test_import_all_returns_empty_when_all_items_are_malformed(monkeypatch):
    bad = _item()
    del bad["key"]
    monkeypatch.setattr(
        ingest_import, "list_intermediates_for_import",
        lambda out_dir, key=None: [bad],
    )
    monkeypatch.setattr(
        ingest_import, "import_intermediate",
        lambda driver, path, **kwargs: pytest.fail("should not import"),
    )
    assert ingest_import.import_all(OUT, object()) == {}
