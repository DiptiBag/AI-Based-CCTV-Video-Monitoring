from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np

from app.video import camera_timestamp


def test_camera_timestamp_parser_accepts_cctv_dmy_overlay_and_ocr_digit_confusions():
    expected = datetime(2026, 11, 30, 14, 44, 15)
    assert camera_timestamp.parse_camera_timestamp("30-11-2026 14:44:15") == expected
    assert camera_timestamp.parse_camera_timestamp("3O-11-2O26 14:44:15") == expected
    assert camera_timestamp.parse_camera_timestamp("30-11-2026-11:44:15") == datetime(2026, 11, 30, 11, 44, 15)


def test_timestamp_ocr_retries_enhanced_bottom_left_crop(monkeypatch):
    seen_shapes = []

    def recognize(image):
        seen_shapes.append(image.shape[:2])
        if len(seen_shapes) == 3:
            return SimpleNamespace(txts=["30-11-2026-11:44:15"], scores=[0.95])
        if len(seen_shapes) == 4:
            return SimpleNamespace(txts=["614:44:15"], scores=[0.95])
        return SimpleNamespace(txts=[], scores=[])

    monkeypatch.setattr(camera_timestamp, "_engine", lambda: recognize)
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    assert camera_timestamp.timestamp_from_frame(frame) == datetime(2026, 11, 30, 14, 44, 15)
    assert len(seen_shapes) == 4
    assert seen_shapes[0] != frame.shape[:2]
    assert seen_shapes[0][1] > 200


def test_video_timestamp_scan_verifies_across_full_clip_when_first_sample_is_unreadable(monkeypatch):
    start = datetime(2026, 11, 30, 14, 44, 15)
    positions = (0.0, 10.0, 20.0, 30.0, 40.0)

    class Reader:
        info = SimpleNamespace(duration_s=50.0)

        def frames(self, step_s, start_s=0.0, skip_fn=None):
            assert step_s == 10.0
            for index, position in enumerate(positions):
                yield position, index, np.full((1, 1, 3), index, np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(camera_timestamp, "open_video", lambda _path: Reader())

    def read_timestamp(frame, **_kwargs):
        index = int(frame[0, 0, 0])
        return None if index == 0 else start + timedelta(seconds=positions[index])

    monkeypatch.setattr(camera_timestamp, "timestamp_from_frame", read_timestamp)
    progress = []
    result = camera_timestamp.verify_camera_timestamp(
        "sample.mp4", on_progress=lambda position, duration: progress.append((position, duration))
    )

    assert result.verified
    assert result.frames_checked == 5
    assert progress == [(position, 50.0) for position in positions]
    assert result.samples_recognized == len(result.anchors) == 4
    assert result.anchors[0][0] == 10.0
    assert result.anchors[-1][0] == 40.0
    assert abs((result.start_time - start).total_seconds()) < 0.01


def test_video_timestamp_scan_rejects_an_inconsistent_camera_clock(monkeypatch):
    start = datetime(2026, 11, 30, 14, 44, 15)
    positions = (0.0, 10.0, 20.0)

    class Reader:
        info = SimpleNamespace(duration_s=30.0)

        def frames(self, step_s, start_s=0.0, skip_fn=None):
            for index, position in enumerate(positions):
                yield position, index, np.full((1, 1, 3), index, np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(camera_timestamp, "open_video", lambda _path: Reader())
    monkeypatch.setattr(
        camera_timestamp,
        "timestamp_from_frame",
        lambda frame, **_kwargs: start + timedelta(seconds=(0, 10, 30)[int(frame[0, 0, 0])]),
    )

    result = camera_timestamp.verify_camera_timestamp("drifting.mp4")

    assert not result.verified
    assert result.reason == (
        "The displayed camera clock advances at an implausible rate (1.500x video time)."
    )


def test_video_timestamp_scan_accepts_consistent_camera_clock_rate_drift(monkeypatch):
    start = datetime(2026, 11, 30, 14, 44, 15)
    positions = (0.0, 10.0, 20.0, 30.0)

    class Reader:
        info = SimpleNamespace(duration_s=40.0)

        def frames(self, step_s, start_s=0.0, skip_fn=None):
            for index, position in enumerate(positions):
                yield position, index, np.full((1, 1, 3), index, np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(camera_timestamp, "open_video", lambda _path: Reader())
    monkeypatch.setattr(
        camera_timestamp,
        "timestamp_from_frame",
        lambda frame, **_kwargs: start + timedelta(seconds=(0, 10, 19, 29)[int(frame[0, 0, 0])]),
    )

    result = camera_timestamp.verify_camera_timestamp("consistent-drift.mp4")

    assert result.verified
    assert abs((result.start_time - start).total_seconds()) <= 1
    assert camera_timestamp.camera_time_at(start, 15.0, result.anchors) == start + timedelta(seconds=14.5)


def test_video_timestamp_scan_excludes_an_isolated_bad_ocr_sample(monkeypatch):
    start = datetime(2026, 11, 30, 14, 44, 15)
    positions = (0.0, 10.0, 20.0, 30.0)
    ocr_times = (
        start,
        start + timedelta(seconds=15),
        start + timedelta(seconds=20),
        start + timedelta(seconds=30),
    )

    class Reader:
        info = SimpleNamespace(duration_s=40.0)

        def frames(self, step_s, start_s=0.0, skip_fn=None):
            for index, position in enumerate(positions):
                yield position, index, np.full((1, 1, 3), index, np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(camera_timestamp, "open_video", lambda _path: Reader())
    monkeypatch.setattr(
        camera_timestamp,
        "timestamp_from_frame",
        lambda frame, **_kwargs: ocr_times[int(frame[0, 0, 0])],
    )

    result = camera_timestamp.verify_camera_timestamp("one-bad-sample.mp4")

    assert result.verified
    assert result.samples_recognized == 4
    assert len(result.anchors) == 3
    assert all(position != 10.0 for position, _ in result.anchors)


def test_video_timestamp_scan_repairs_hour_ocr_errors_using_continuity(monkeypatch):
    start = datetime(2026, 11, 30, 14, 44, 7)
    positions = (0.0, 10.0, 20.0, 30.0)
    ocr_times = (
        start,
        datetime(2086, 11, 30, 11, 44, 17),
        datetime(2086, 11, 30, 4, 44, 27),
        datetime(2026, 11, 30, 1, 44, 37),
    )

    class Reader:
        info = SimpleNamespace(duration_s=40.0)

        def frames(self, step_s, start_s=0.0, skip_fn=None):
            for index, position in enumerate(positions):
                yield position, index, np.full((1, 1, 3), index, np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(camera_timestamp, "open_video", lambda _path: Reader())
    monkeypatch.setattr(
        camera_timestamp,
        "timestamp_from_frame",
        lambda frame, **_kwargs: ocr_times[int(frame[0, 0, 0])],
    )

    result = camera_timestamp.verify_camera_timestamp("hour-confusions.mp4")

    assert result.verified
    assert result.anchors == tuple(zip(positions, (
        start,
        start + timedelta(seconds=10),
        start + timedelta(seconds=20),
        start + timedelta(seconds=30),
    )))


def test_camera_time_interpolates_between_verified_ocr_anchors():
    start = datetime(2026, 11, 30, 14, 44, 15)
    anchors = ((0.0, start), (10.0, start + timedelta(seconds=11)))

    assert camera_timestamp.camera_time_at(start, 5.0, anchors) == start + timedelta(seconds=5.5)
