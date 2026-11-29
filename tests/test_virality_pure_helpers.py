"""Focused, hermetic tests for the pure virality-scoring helpers.

These functions are deterministic over the model objects only — no Neo4j, no
moviepy, no network, no filesystem. They cover the small grading / heuristic
primitives that :func:`score_short` composes, which the broader planning tests
exercise only indirectly.
"""
from __future__ import annotations

from auto_ingest.shorts import virality as v
from auto_ingest.shorts.models import Brief, Cue, PlannedShort, Plan


def _short(id: str, cues=None) -> PlannedShort:
    return PlannedShort(id=id, brief_topic="t", title="T", cues=cues or [])


def test_grade_thresholds():
    grades = {t: v.ViralityScore(total=t, factors={}, suggestions=[]).grade()
              for t in (80, 65, 50, 35, 34.9, 0)}
    assert grades == {80: "A", 65: "B", 50: "C", 35: "D", 34.9: "F", 0: "F"}


def test_to_dict_rounds_and_copies():
    score = v.ViralityScore(total=73.26, factors={"hook": 81.45}, suggestions=["tip"])
    d = score.to_dict()
    assert d["grade"] == "B"
    assert d["total"] == 73.3
    assert d["factors"] == {"hook": 81.5}
    # Defensive copies: mutating the dict must not touch the score.
    d["suggestions"].append("extra")
    d["factors"]["hook"] = 0.0
    assert score.suggestions == ["tip"]
    assert score.factors == {"hook": 81.45}


def test_has_gap_is_case_insensitive_substring():
    assert v._has_gap("You've been using LLMs wrong") is True
    assert v._has_gap("WHY does this work") is True
    assert v._has_gap("A perfectly ordinary observation today") is False
    assert v._has_gap("") is False


def test_pacing_density_and_long_cues():
    assert v._pacing([], 10) == (45.0, ["Too few cues; video feels empty. Add points."])
    three = [Cue(0, 1, "a"), Cue(3, 4, "b"), Cue(6, 7, "c")]
    assert v._pacing(three, 10) == (70.0, [])  # ~0.3 cues/s is in range
    six = [Cue(i, i + 0.5, "x") for i in range(6)]
    assert v._pacing(six, 10)[0] == 50.0  # >0.4 cues/s is crammed
    long = [Cue(0, 7, "a"), Cue(7, 8, "b"), Cue(8, 9, "c")]
    assert v._pacing(long, 10)[0] == 60.0  # one >6s cue costs 10
    assert v._pacing(three, 0) == (50.0, [])  # degenerate duration is neutral


def test_shareability_rewards_myth_fact_or_reveal():
    assert v._shareability([])[0] == 40.0
    assert v._shareability([Cue(0, 1, "", kind="myth"),
                            Cue(1, 2, "", kind="fact")]) == (80.0, [])
    assert v._shareability([Cue(0, 1, "", kind="reveal")]) == (70.0, [])


def test_ctr_hook_line_and_series_lockup():
    assert v._ctr([])[0] == 40.0
    strong = [Cue(0, 1, "Nobody is talking about this", kind="hook")]
    assert v._ctr(strong) == (80.0, [])  # <=7 words and a gap
    weak = [Cue(0, 1, "A perfectly ordinary observation today", kind="hook")]
    assert v._ctr(weak)[0] == 55.0
    with_series = strong + [Cue(1, 2, "s", kind="series")]
    assert v._ctr(with_series) == (90.0, [])  # branded lockup adds 10


def test_best_short_ranks_and_empty_plan():
    weak = _short("weak")
    strong = _short("strong", cues=[
        Cue(0, 2, "Nobody gets this wrong", kind="hook"),
        Cue(2, 3, "m", kind="myth"), Cue(3, 4, "f", kind="fact"),
        Cue(4, 5, "remember this", kind="callback"),
        Cue(8, 10, "revealed", kind="reveal"), Cue(10, 11, "payoff", kind="payoff"),
        Cue(11, 12, "s", kind="series"),
    ])
    brief = Brief(topic="t", title="T", hook="h")
    plan = Plan(topic="t", brief=brief, shorts=[weak, strong])
    assert v.best_short(plan) == "strong"
    assert v.score_short(strong).total > v.score_short(weak).total
    # Deterministic ranking.
    assert v.best_short(plan) == v.best_short(plan)
    assert v.best_short(Plan(topic="t", brief=brief, shorts=[])) is None
