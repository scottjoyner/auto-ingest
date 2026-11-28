"""Inventory cross-check boundaries for hash-ledger coverage.

An empty-but-present hash ledger must not pass the cross-check when inventory
says objects exist, but a genuinely empty inventory (0 of 0) must still pass,
and a ledger that proves *more* than inventory must fail just as loudly.

Hermetic: JSONL fixtures in tmp_path only - no card, mount, graph or network.
"""
from __future__ import annotations

import json

import pytest

from auto_ingest.custody.ledger import (
    ReconciliationUnavailable,
    reconcile_ledgers,
)


def _ledger(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_empty_hash_ledger_fails_the_inventory_cross_check(tmp_path):
    """0 of N inventoried objects is a coverage shortfall, not a clean diff."""
    h = _ledger(tmp_path / "h.jsonl", [])
    d = _ledger(tmp_path / "d.jsonl", [])
    r = reconcile_ledgers(h, d, expected_source_objects=7)
    assert r.usable is False
    assert any("covers_0_of_7_inventoried_objects" in reason
               for reason in r.incoherent), r.incoherent
    assert r.complete is False
    assert r.proposal() is None


def test_empty_hash_ledger_cannot_propose_completed_custody(tmp_path):
    """to_evidence() must refuse, not claim verification_complete for 0 files."""
    h = _ledger(tmp_path / "h.jsonl", [])
    d = _ledger(tmp_path / "d.jsonl", [])
    r = reconcile_ledgers(h, d, expected_source_objects=7)
    with pytest.raises(ReconciliationUnavailable):
        r.to_evidence()


def test_empty_hash_ledger_without_an_inventory_stays_usable(tmp_path):
    """Control: no count available differs from a count that says 7, ledger 0."""
    h = _ledger(tmp_path / "h.jsonl", [])
    d = _ledger(tmp_path / "d.jsonl", [])
    r = reconcile_ledgers(h, d)
    assert r.usable is True
    assert r.complete is True


def test_empty_hash_ledger_with_zero_count_inventory_stays_usable(tmp_path):
    """0 of 0 is consistent: the cross-check must not void a truly empty card.

    Guards the empty-ledger fix against over-correction. Voiding *every* empty
    ledger would break a legitimately empty inventory, where there is nothing
    to cover and the diff is a clean one.
    """
    h = _ledger(tmp_path / "h.jsonl", [])
    d = _ledger(tmp_path / "d.jsonl", [])
    r = reconcile_ledgers(h, d, expected_source_objects=0)
    assert r.incoherent == ()
    assert r.usable is True
    assert r.complete is True
    evidence = r.to_evidence()
    assert evidence["destination"]["verified_files"] == 0
    assert evidence["destination"]["verification_complete"] is True


def test_hash_ledger_above_inventory_count_is_also_void(tmp_path):
    """The cross-check is symmetric: 5 of 3 contradicts inventory as much as 3 of 5.

    The guard uses ``!=``, not ``<``. A ledger that proves more objects than the
    inventory recorded is a mismatched scope, not a harmless surplus, and must
    not yield a proposal.
    """
    rows = [{"key": f"k{i}", "digest": f"d{i}", "status": "verified"}
            for i in range(5)]
    h = _ledger(tmp_path / "h.jsonl", rows)
    d = _ledger(tmp_path / "d.jsonl", rows)
    r = reconcile_ledgers(h, d, expected_source_objects=3)
    assert r.source_objects == 5
    assert r.usable is False
    assert r.proposal() is None
    assert any("covers_5_of_3_inventoried_objects" in reason
               for reason in r.incoherent), r.incoherent


def test_empty_ledger_refusal_names_the_coverage_shortfall(tmp_path):
    """to_evidence() must say *why* it refuses, not just that it does."""
    h = _ledger(tmp_path / "h.jsonl", [])
    d = _ledger(tmp_path / "d.jsonl", [])
    r = reconcile_ledgers(h, d, expected_source_objects=7)
    with pytest.raises(ReconciliationUnavailable) as exc:
        r.to_evidence()
    assert "hash_ledger_covers_0_of_7_inventoried_objects" in str(exc.value)
