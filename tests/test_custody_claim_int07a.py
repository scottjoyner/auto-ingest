"""Hermetic regression fences for custody evidence and ingest claims."""
import pytest

from auto_ingest.custody.evidence import SourceReleaseEvidence, _bounded
from auto_ingest.custody.policy import CustodyPolicy
from auto_ingest.ingest_claim import claim, create_job


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "2"])
def test_invalid_limits(limit):
    with pytest.raises(ValueError):
        _bounded(["a", "b"], limit)
    with pytest.raises(ValueError):
        CustodyPolicy.from_dict({"max_summary_entries": limit})
    with pytest.raises(ValueError):
        CustodyPolicy(max_summary_entries=limit)


def test_valid_limits():
    assert _bounded(["a", "b", "c"], 2) == ("a", "b")
    assert CustodyPolicy.from_dict({"max_summary_entries": 2}).max_summary_entries == 2


@pytest.mark.parametrize("value,expected", [("false", False), ("0", False), ("off", False), ("true", True)])
def test_release_inference(value, expected):
    result = SourceReleaseEvidence.from_dict({"complete": value}, 2)
    assert result.started == result.complete == expected


def test_release_count():
    assert SourceReleaseEvidence.from_dict({"released": {"files": 1}}, 2).started


class NoDriver:
    def session(self):
        pytest.fail("invalid input reached database session")


@pytest.mark.parametrize("key", ["", " ", None, 123])
def test_invalid_claim_keys(key):
    with pytest.raises(ValueError):
        claim(NoDriver(), key, "worker")
    with pytest.raises(ValueError):
        create_job(NoDriver(), key)


@pytest.mark.parametrize("ttl", [0, -1, True, 0.0001, float("nan"), float("inf"), 10**400, 2**63])
def test_invalid_ttl(ttl):
    with pytest.raises(ValueError):
        claim(NoDriver(), "key", "worker", ttl_sec=ttl)


@pytest.mark.parametrize("owner", [" ", 123, "", None])
def test_invalid_owner(owner):
    with pytest.raises(ValueError):
        claim(NoDriver(), "key", owner)
