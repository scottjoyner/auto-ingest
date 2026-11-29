"""Hermetic tests for the pure "Trip Story" helpers in ``shorts.planner``.

``plan_trip_story`` orders DashcamClips whose ``startTime`` is NULL by parsing
the timestamp embedded in each clip key, then labels each clip with the nearest
``SummaryPlace``. Those two decisions live in tiny, dependency-free helpers:

  * ``_clip_start_from_key`` -- ``2025_0710_204641_F`` -> epoch seconds;
  * ``_nearest_place`` -- great-circle nearest place within a radius;
  * ``_nearest_stop`` -- nearest timestamped stop (legacy API).

No driver, no dashcam share, no LLM and no moviepy is involved: ``planner``
imports only ``backdrop`` and the dataclass models at module scope. The epoch
assertions pin ``TZ=UTC`` (and restore it afterwards), because a naive
``datetime.timestamp()`` interprets the embedded wall-clock in local time.
"""
from __future__ import annotations

import os
import time

import pytest

from auto_ingest.shorts.planner import (
    _clip_start_from_key,
    _nearest_place,
    _nearest_stop,
)


@pytest.fixture
def utc_tz():
    """Pin local time to UTC for the duration of a test, then restore it."""
    previous = os.environ.get("TZ")
    os.environ["TZ"] = "UTC"
    if hasattr(time, "tzset"):
        time.tzset()
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = previous
        if hasattr(time, "tzset"):
            time.tzset()


# --------------------------------------------------------------------------- #
# _clip_start_from_key -- dashcam key -> absolute start time
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "key",
    [
        "2025_0710_204641_F",   # front camera
        "2025_0710_204641_R",   # rear camera
        "2025_0710_204641",     # key stored without a view suffix
        "2025_0710_204641_FR",  # combined suffix: both markers stripped
    ],
)
def test_canonical_dashcam_keys_parse_to_embedded_instant(utc_tz, key):
    assert _clip_start_from_key(key) == 1752180401.0  # 2025-07-10 20:46:41 UTC


def test_leading_zero_components_are_not_lost(utc_tz):
    assert _clip_start_from_key("2025_0102_030405_R") == 1735787045.0
    assert _clip_start_from_key("2025_1231_235959_FR") == 1767225599.0


def test_extra_components_after_the_timestamp_are_ignored(utc_tz):
    """The parser reads the first three components only, never the suffix."""
    assert _clip_start_from_key("2025_0710_204641_extra") == 1752180401.0
    # A lowercase suffix is not stripped, but slicing off six digits still wins.
    assert _clip_start_from_key("2025_0710_204641_f") == 1752180401.0


@pytest.mark.parametrize(
    "key",
    [
        "",
        "garbage",
        "2025",
        "2025_0710",
        "2025_07_204641",   # short MMDD
        "2025_0710_2046",   # short HHMMSS
        "not_0710_204641_F",
    ],
)
def test_unparseable_keys_return_none(utc_tz, key):
    assert _clip_start_from_key(key) is None


@pytest.mark.parametrize(
    "key",
    [
        "2025_1302_204641_F",  # month 13
        "2025_0232_204641_F",  # day 32
        "2025_0710_256041_F",  # hour 25
        "2025_0710_206141_F",  # minute 61
        "2025_0000_000000_F",  # zero month and day
    ],
)
def test_impossible_calendar_values_return_none(utc_tz, key):
    assert _clip_start_from_key(key) is None


# --------------------------------------------------------------------------- #
# _nearest_place / _nearest_stop -- clip labelling
# --------------------------------------------------------------------------- #
NEAR = {"name": "Raleigh house", "lat": 35.01, "lon": -78.0}
FAR = {"name": "Charlotte office", "lat": 35.5, "lon": -78.0}


def test_nearest_place_picks_the_closest_place():
    picked = _nearest_place(35.0, -78.0, [FAR, NEAR])
    assert picked is NEAR


def test_nearest_place_honours_max_miles():
    places = [NEAR, FAR]
    assert _nearest_place(35.0, -78.0, places, max_miles=1.0) is NEAR
    assert _nearest_place(35.0, -78.0, places, max_miles=0.1) is None


def test_nearest_place_skips_places_without_coordinates():
    incomplete = [{"name": "no coords", "lat": None, "lon": -78.0},
                  {"name": "no lon", "lat": 35.0}, NEAR]
    assert _nearest_place(35.0, -78.0, incomplete) is NEAR


def test_nearest_place_tie_keeps_first_and_empty_returns_none():
    left = {"name": "left", "lat": 0.1, "lon": 0.0}
    right = {"name": "right", "lat": -0.1, "lon": 0.0}
    assert _nearest_place(0.0, 0.0, [left, right]) is left
    assert _nearest_place(0.0, 0.0, []) is None


def test_nearest_stop_picks_closest_timestamp():
    stops = [(50, "early"), (103, "close"), (200, "late")]
    assert _nearest_stop(100, stops) == "close"
    assert _nearest_stop("100.0", stops) == "close"


def test_nearest_stop_without_input_returns_empty_mapping():
    assert _nearest_stop(100, []) == {}
    assert _nearest_stop(100, None) == {}
    assert _nearest_stop(None, [(100, "close")]) == {}
