"""Hermetic tests for the pure, ML-free helpers in content/build_summaries.py.

These helpers decide *which* transcript sidecar backs a summary, normalize the
LLM payload into the on-disk schema, and compute the adaptive throttle delay.
None of them call Ollama, Neo4j, or any model, so they can be pinned without a
GPU or a network. (The JSON-object extractor in the same module is covered
separately in test_json_object_extraction.py.)

Run with: python3 -m pytest tests/test_content_summary_helpers.py
"""
from __future__ import annotations

from types import SimpleNamespace

from auto_ingest.content import build_summaries as bs


# ---------------------------------------------------------------------------
# _detect_stem
# ---------------------------------------------------------------------------
def test_detect_stem_recognises_timestamp_stems():
    assert bs._detect_stem(_p("2025_1002_175045_F.txt")) == "2025_1002_175045"
    assert bs._detect_stem(_p("20251002175045.mp4")) == "20251002175045"
    assert bs._detect_stem(_p("20251002175045_123456.txt")) == \
        "20251002175045_123456"


def test_detect_stem_rejects_non_timestamp_names():
    assert bs._detect_stem(_p("IMG_4821.txt")) is None
    assert bs._detect_stem(_p("notes.md")) is None


# ---------------------------------------------------------------------------
# _choose_best_path
# ---------------------------------------------------------------------------
def test_choose_best_path_prefers_highest_priority_pattern(tmp_path):
    stem = "2025_1002_175045"
    for name in ("%s_transcription.txt" % stem,
                 "%s.txt" % stem,
                 "%s_large-v3_transcription.txt" % stem):
        (tmp_path / name).write_text("x", encoding="utf-8")
    candidates = [tmp_path / n for n in (
        "%s.txt" % stem, "%s_transcription.txt" % stem,
        "%s_large-v3_transcription.txt" % stem)]

    chosen = bs._choose_best_path(tmp_path, stem, candidates)
    assert chosen == tmp_path / ("%s_large-v3_transcription.txt" % stem)


def test_choose_best_path_falls_back_to_disk_when_candidates_incomplete(tmp_path):
    stem = "2025_1002_175045"
    # None of the supplied candidates matches a known pattern, so the disk
    # fallback in priority order must still locate the better sidecar.
    (tmp_path / "unrelated.tmp").write_text("x", encoding="utf-8")
    (tmp_path / ("%s.txt" % stem)).write_text("x", encoding="utf-8")
    (tmp_path / ("%s_large-v3_transcription.txt" % stem)).write_text(
        "x", encoding="utf-8")

    chosen = bs._choose_best_path(tmp_path, stem, [tmp_path / "unrelated.tmp"])
    assert chosen == tmp_path / ("%s_large-v3_transcription.txt" % stem)


def test_choose_best_path_returns_none_when_nothing_matches(tmp_path):
    assert bs._choose_best_path(tmp_path, "2025_1002_175045", []) is None


# ---------------------------------------------------------------------------
# _discover_stems
# ---------------------------------------------------------------------------
def test_discover_stems_buckets_by_dir_and_stem(tmp_path):
    d1 = tmp_path / "a"
    d2 = tmp_path / "b"
    d1.mkdir()
    d2.mkdir()
    stem1 = "2025_1002_175045"
    stem2 = "20251002175046"
    (d1 / (stem1 + "_large-v3_transcription.txt")).write_text("x", encoding="utf-8")
    (d1 / (stem1 + "_speakers.rttm")).write_text("x", encoding="utf-8")
    (d2 / (stem2 + ".vtt")).write_text("x", encoding="utf-8")
    (d1 / "unrelated.txt").write_text("x", encoding="utf-8")

    buckets = bs._discover_stems([tmp_path])
    keys = sorted((str(dp), st) for dp, st, _ in buckets)
    assert keys == [(str(d1), stem1), (str(d2), stem2)]

    by_key = {(str(dp), st): files for dp, st, files in buckets}
    assert len(by_key[(str(d1), stem1)]) == 2
    assert all("unrelated" not in f.name for f in by_key[(str(d1), stem1)])


def test_discover_stems_ignores_missing_roots(tmp_path):
    assert bs._discover_stems([tmp_path / "does-not-exist"]) == []


# ---------------------------------------------------------------------------
# _normalize_payload
# ---------------------------------------------------------------------------
def test_normalize_payload_fills_defaults_without_clobbering():
    out = bs._normalize_payload({
        "version": "2.1", "language": "en", "summary": "kept",
        "topics": ["rag"],
    })
    assert out["version"] == "2.1"
    assert out["language"] == "en"
    assert out["summary"] == "kept"
    assert out["topics"] == ["rag"]
    assert out["key_points"] == []
    assert out["people"] == []
    assert out["organizations"] == []
    assert out["places"] == []
    assert out["quality_notes"] == ""
    assert out["tasks"] == []


def test_normalize_payload_coerces_non_dict_inputs():
    assert bs._normalize_payload("just text")["summary"] == "just text"
    assert bs._normalize_payload([{"summary": "from list"}])["summary"] == \
        "from list"
    assert bs._normalize_payload([1, 2, 3])["summary"] == ""
    assert bs._normalize_payload(None)["summary"] == ""


def test_normalize_payload_normalises_a_single_task():
    out = bs._normalize_payload({"tasks": [{
        "title": "  Do the thing  ", "priority": "URGENT",
        "labels": ["a", "a", " ", "b"],
    }]})
    task = out["tasks"][0]
    assert task["title"] == "Do the thing"
    assert task["priority"] == "urgent"
    assert task["labels"] == ["a", "b"]
    assert task["description"] == ""
    assert task["agent"]["confidence"] == 0.0
    assert task["plan"] == []


def test_normalize_payload_drops_invalid_tasks_field():
    assert bs._normalize_payload({"tasks": {"not": "a list"}})["tasks"] == []


# ---------------------------------------------------------------------------
# _auto_sleep
# ---------------------------------------------------------------------------
def test_auto_sleep_resets_failures_on_success(monkeypatch):
    slept = []
    monkeypatch.setattr(bs, "time", SimpleNamespace(sleep=slept.append))
    state = {"consec_fail": 4, "auto_throttle": True}

    bs._auto_sleep(state, success=True, last_duration=1.0)

    assert state["consec_fail"] == 0
    # 0.25 * 1.0, clamped to the default [0.1, 2.0] window.
    assert slept == [0.25]


def test_auto_sleep_grows_with_consecutive_failures_and_clamps(monkeypatch):
    slept = []
    monkeypatch.setattr(bs, "time", SimpleNamespace(sleep=slept.append))
    state = {"auto_throttle": True, "sleep_min": 0.1, "sleep_max": 1.0}

    bs._auto_sleep(state, success=False, last_duration=100.0)
    assert state["consec_fail"] == 1
    assert slept[-1] == 1.0  # base 25.0 clamped to sleep_max

    bs._auto_sleep(state, success=False, last_duration=0.0)
    assert state["consec_fail"] == 2
    assert slept[-1] == 0.8  # base 0 + penalty 0.4 * 2, within [0.1, 1.0]


def test_auto_sleep_updates_state_but_skips_sleep_when_disabled(monkeypatch):
    slept = []
    monkeypatch.setattr(bs, "time", SimpleNamespace(sleep=slept.append))
    state = {"auto_throttle": False}

    bs._auto_sleep(state, success=False, last_duration=2.0)

    assert state["consec_fail"] == 1
    assert slept == []


def _p(name: str):
    from pathlib import Path
    return Path(name)
