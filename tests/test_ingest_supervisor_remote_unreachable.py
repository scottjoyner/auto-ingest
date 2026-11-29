"""Remote-host loss must back off clearly, not tight-loop or discard evidence.

Node x1-370 was lost after a failed hardware restart. The supervisor's optional
remote execution path (`INGEST_REMOTE`) used to treat SSH transport failures as
ordinary per-day nonzero exits: every remote-assigned day in the run would try
SSH, hammering a dead host and obscuring the real failure. These tests lock the
defensible recovery: detect unreachable hosts, classify them clearly, keep staged
ledger evidence, and keep the day retryable on the normal supervisor cadence.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ingest_supervisor.py"


def load_supervisor():
    spec = importlib.util.spec_from_file_location("ingest_supervisor_remote_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def sup():
    return load_supervisor()


@pytest.mark.parametrize(
    "rc, stdout, stderr, expected",
    [
        (255, "", "ssh: connect to host x1-370 port 22: Connection timed out", True),
        (255, "", "ssh: connect to host x1-370 port 22: No route to host", True),
        (255, "", "ssh: connect to host x1-370 port 22: Network is unreachable", True),
        (255, "", "ssh: Could not resolve hostname x1-370: Name or service not known", True),
        (255, "", "ssh: connect to host x1-370 port 22: Connection refused", True),
        (255, "Connection timed out", "", True),
        (1, "", "ssh: connect to host x1-370 port 22: Connection refused", False),
        (255, "", "some remote command failed with exit 255", False),
        (0, "", "", False),
    ],
)
def test_is_remote_unreachable_detects_transport_failures(sup, rc, stdout, stderr, expected):
    assert sup.is_remote_unreachable(rc, stdout, stderr) is expected


def test_classify_marks_remote_unreachable_clearly(sup):
    status, reason = sup.classify(255, -1, remote_unreachable=True)
    assert status == "fail"
    assert reason == "remote_unreachable"


def test_remote_unreachable_is_not_retired_as_ok(sup):
    status, reason = sup.classify(255, 12, remote_unreachable=True)
    assert status == "fail"
    assert reason == "remote_unreachable"


def test_remote_unreachable_day_stays_pending_without_evidence_loss(sup):
    days = {"2026/04/12": {"age_ok": True}}
    ledger = {
        "2026/04/12": {
            "attempts": 1,
            "last_rc": 255,
            "nodes": 7,
            "status": "fail",
            "reason": "remote_unreachable",
        }
    }
    pending = sup.pending_days(days, ledger)
    assert pending == {"2026_04": ["2026/04/12"]}
    # staged evidence / prior verification is preserved in the ledger entry
    assert ledger["2026/04/12"]["nodes"] == 7


def test_remote_unreachable_alerts_once_per_streak(sup):
    st = {"attempts": sup.MAX_ATTEMPTS, "status": "fail", "reason": "remote_unreachable", "alerted": False}
    assert sup.should_alert(st) is True
    st["alerted"] = True
    assert sup.should_alert(st) is False


def test_remote_unreachable_reason_distinct_from_normal_rc_failure(sup):
    assert sup.classify(255, -1, remote_unreachable=False) == ("fail", "nonzero_rc")
    assert sup.classify(255, -1, remote_unreachable=True) == ("fail", "remote_unreachable")
