"""Hermetic tests for the row-level JSONL ledger extraction helpers.

``read_records`` / ``LedgerRecord.from_dict`` are the pure, read-only way to
read per-file detail out of a custody ledger. The aggregate API
(``summarize_ledger`` / ``reconcile_ledgers``) is covered elsewhere, but the
row-level entry point used by verification had no direct tests. Everything here
uses tmp_path only: no mounts, no network, no Neo4j, no GPU.
"""

import json

from auto_ingest.custody.ledger import LedgerRecord, read_records


def _write(path, lines):
    """Write a JSONL file where each item is a raw line (str or bytes)."""
    if isinstance(lines[0] if lines else "", bytes):
        path.write_bytes(b"\n".join(lines) + b"\n")
    else:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _row(**kwargs):
    return json.dumps(kwargs)


# --------------------------------------------------------------------------- #
# Read-only / missing-file behavior
# --------------------------------------------------------------------------- #
def test_missing_file_and_directory_are_empty(tmp_path):
    assert read_records(tmp_path / "absent.jsonl") == []
    assert read_records(tmp_path) == []


def test_read_records_does_not_modify_file(tmp_path):
    path = _write(tmp_path / "ledger.jsonl", [_row(key="a", status="verified")])
    before = path.read_bytes()
    read_records(path)
    assert path.read_bytes() == before


# --------------------------------------------------------------------------- #
# Line-level extraction
# --------------------------------------------------------------------------- #
def test_skips_blank_malformed_and_non_object_lines(tmp_path):
    path = _write(
        tmp_path / "ledger.jsonl",
        [
            "",
            "   ",
            "{not json}",
            json.dumps(["a", "list", "row"]),
            json.dumps("a string row"),
            json.dumps(None),
            _row(key="good", status="verified"),
        ],
    )
    records = read_records(path)
    assert len(records) == 1
    assert records[0].key == "good"
    assert records[0].status == "verified"


def test_limit_counts_valid_records_only(tmp_path):
    path = _write(
        tmp_path / "ledger.jsonl",
        [
            "{bad}",
            _row(key="one"),
            "",
            _row(key="two"),
            _row(key="three"),
        ],
    )
    assert [r.key for r in read_records(path, limit=2)] == ["one", "two"]
    assert [r.key for r in read_records(path)] == ["one", "two", "three"]
    # The cap is checked *after* appending, so limit=0 still yields one row.
    assert [r.key for r in read_records(path, limit=0)] == ["one"]


def test_replacement_decoding_keeps_later_rows(tmp_path):
    # A truncated UTF-8 sequence must not prevent extracting subsequent rows.
    path = tmp_path / "ledger.jsonl"
    path.write_bytes(
        b'{"key": "bad\xff"}'
        + b"\n"
        + _row(key="survivor", status="verified").encode("utf-8")
        + b"\n"
    )
    records = read_records(path)
    assert len(records) == 2
    assert records[0].key == "bad\ufffd"
    assert records[1].key == "survivor"


# --------------------------------------------------------------------------- #
# Row normalization: LedgerRecord.from_dict
# --------------------------------------------------------------------------- #
def test_defaults_for_empty_row():
    record = LedgerRecord.from_dict({})
    assert record == LedgerRecord(
        key="", path=None, size=0, digest=None, status="pending", phase="", detail=None
    )


def test_key_and_digest_aliases():
    record = LedgerRecord.from_dict({"path": "rel/a.bin", "sha256": "abc"})
    assert record.key == "rel/a.bin"
    assert record.path == "rel/a.bin"
    assert record.digest == "abc"
    # canonical fields win over aliases when both are present
    record = LedgerRecord.from_dict(
        {"key": "primary", "path": "secondary", "digest": "d1", "sha256": "d2"}
    )
    assert record.key == "primary"
    assert record.digest == "d1"


def test_size_alias_and_invalid_values():
    assert LedgerRecord.from_dict({"bytes": "42"}).size == 42
    assert LedgerRecord.from_dict({"size": 0, "bytes": 9}).size == 0
    assert LedgerRecord.from_dict({"size": "not-a-number"}).size == 0
    assert LedgerRecord.from_dict({"size": None}).size == 0


def test_status_normalized_and_optional_fields_kept():
    record = LedgerRecord.from_dict(
        {
            "key": "k",
            "status": "  VERIFIED  ",
            "phase": "copy",
            "detail": "retry 2",
        }
    )
    assert record.status == "verified"
    assert record.phase == "copy"
    assert record.detail == "retry 2"
    assert LedgerRecord.from_dict({"key": "k", "status": ""}).status == "pending"


def test_alias_precedence_end_to_end(tmp_path):
    path = _write(
        tmp_path / "ledger.jsonl",
        [_row(path="card/a.mp4", bytes="7", sha256="deadbeef", status=" HASHED ")],
    )
    record = read_records(path)[0]
    assert (record.key, record.size, record.digest, record.status) == (
        "card/a.mp4",
        7,
        "deadbeef",
        "hashed",
    )
