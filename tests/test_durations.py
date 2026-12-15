from datetime import datetime

from app.analytics.durations import activity_duration_s
from app.reports.builder import hms


def test_duration_uses_cctv_end_time_over_stored_value():
    start = datetime(2026, 11, 25, 10, 15)
    end = datetime(2026, 11, 25, 10, 21, 30)
    assert activity_duration_s(start, end, None, 0) == 390
    assert hms(activity_duration_s(start, end, None, 0)) == "6m 30s"


def test_open_event_uses_cctv_detection_time_and_invalid_duration_is_unknown():
    start = datetime(2026, 11, 25, 10, 15)
    detected = datetime(2026, 11, 25, 10, 20, 2)
    assert activity_duration_s(start, None, detected, 0) == 302
    assert activity_duration_s(start, start, None, 0) is None
    assert hms(None) == "N/A"


def test_positive_stored_duration_is_only_a_fallback():
    assert activity_duration_s(None, None, None, 25) == 25
    assert activity_duration_s(None, None, None, 0) is None
    assert hms(0.25) == "<1s"
