from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np

from app.video import camera_timestamp


def test_camera_timestamp_parser_accepts_cctv_dmy_overlay_and_ocr_digit_confusions():
    expected = datetime(2026, 11, 30, 14, 44, 15)
    assert camera_timestamp.parse_camera_timestamp("30-11-2026 14:44:15") == expected
    assert camera_timestamp.parse_camera_timestamp("3O-11-2O26 14:44:15") == expected
    assert camera_timestamp.parse_camera_timestamp("30-11-2026-11:44:15") == datetime(2026, 11, 30, 11, 44, 15)


def test_edge_windows_skipped_when_main_pass_already_covers_begin_and_end():
    start = datetime(2026, 11, 30, 14, 44, 15)
    samples = [(0.5, start), (40.0, start + timedelta(seconds=40)), (95.0, start + timedelta(seconds=95))]
    assert camera_timestamp._edge_windows_needed(samples, 100.0, 10.0) == []
    assert camera_timestamp._edge_windows_needed([(50.0, start)], 100.0, 10.0) == [(0.0, 90.0)]
    assert camera_timestamp._edge_windows_needed([(50.0, start)], 200.0, 10.0) == [
        (0.0, 90.0), (110.0, 200.0),
    ]


def test_camera_timestamp_parser_accepts_slash_month_name_ampm_and_garbled_colons():
    assert camera_timestamp.parse_camera_timestamp("05/12/2026 11:00:20") == datetime(2026, 12, 5, 11, 0, 20)
    assert camera_timestamp.parse_camera_timestamp("2026-12-05 23:59:59") == datetime(2026, 12, 5, 23, 59, 59)
    assert camera_timestamp.parse_camera_timestamp("05-Dec-2026 11:00:20") == datetime(2026, 12, 5, 11, 0, 20)
    assert camera_timestamp.parse_camera_timestamp("Dec 05, 2026 01:00:20 PM") == datetime(2026, 12, 5, 13, 0, 20)
    # OCR reading the second colon as a digit or dash on a Dahua overlay.
    assert camera_timestamp.parse_camera_timestamp("05/12/2026 11500:20") == datetime(2026, 12, 5, 11, 0, 20)
    assert camera_timestamp.parse_camera_timestamp("05/12/2026 11:04-49") == datetime(2026, 12, 5, 11, 4, 49)


def test_unreadable_stretch_is_bridged_only_when_the_clock_is_continuous_across_it():
    start = datetime(2026, 12, 5, 11, 0, 0)
    positions = [float(p) for p in range(0, 950, 10)] + [float(p) for p in range(990, 1810, 10)]
    continuous = [(p, start + timedelta(seconds=p)) for p in positions]
    result = camera_timestamp._verification_from_samples(continuous, 1800.0, 10.0, len(positions))
    assert result.start_time == start

    jumped = [(p, start + timedelta(seconds=p + (25 if p >= 990 else 0))) for p in positions]
    result = camera_timestamp._verification_from_samples(jumped, 1800.0, 10.0, len(positions))
    assert result.start_time is None


def test_camera_timestamp_parser_honours_month_first_setting(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "camera_date_order", "mdy")
    assert camera_timestamp.parse_camera_timestamp("12/05/2026 11:00:20") == datetime(2026, 12, 5, 11, 0, 20)


def test_timestamp_ocr_retries_enhanced_bottom_left_crop(monkeypatch):
    seen_shapes = []

    def recognize(image):
        seen_shapes.append(image.shape[:2])
        # After a few preprocess variants, return a full date/time line.
        if len(seen_shapes) >= 3:
            return SimpleNamespace(txts=["30-11-2026 14:44:15"], scores=[0.95])
        return SimpleNamespace(txts=[], scores=[])

    monkeypatch.setattr(camera_timestamp, "_engine", lambda: recognize)
    monkeypatch.setattr(camera_timestamp, "_clock_from_frame", lambda *_args, **_kwargs: None)
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    assert camera_timestamp.timestamp_from_frame(frame) == datetime(2026, 11, 30, 14, 44, 15)
    assert len(seen_shapes) >= 3
    assert seen_shapes[0] != frame.shape[:2]
    assert seen_shapes[0][1] > 200


def test_camera_timestamp_parser_joins_split_date_and_time_boxes():
    assert camera_timestamp.parse_camera_timestamp(
        " ".join(camera_timestamp._candidate_timestamp_strings(["05/12/2026", "11:00:20"]))
    ) == datetime(2026, 12, 5, 11, 0, 20)
    joined = camera_timestamp._candidate_timestamp_strings(["05/12/2026", "11:00:20"])
    assert any(camera_timestamp.parse_camera_timestamp(item) == datetime(2026, 12, 5, 11, 0, 20) for item in joined)


def test_video_timestamp_scan_verifies_across_full_clip_when_first_sample_is_unreadable(monkeypatch):
    start = datetime(2026, 11, 30, 14, 44, 15)
    positions = (0.0, 10.0, 20.0, 30.0, 40.0)

    class Reader:
        info = SimpleNamespace(duration_s=50.0)

        def frames(self, step_s, start_s=0.0, skip_fn=None, max_bad=200):
            # Main pass uses fine retries; edge pass may use a denser step.
            assert step_s > 0
            for index, position in enumerate(positions):
                if position + 1e-9 < start_s:
                    continue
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
    assert result.frames_checked >= 5
    assert progress[0] == (0.0, 50.0)
    assert result.samples_recognized >= 4
    assert result.anchors[0][0] == 10.0
    assert result.anchors[-1][0] == 40.0
    assert abs((result.start_time - start).total_seconds()) < 0.01


def test_video_timestamp_scan_rejects_an_inconsistent_camera_clock(monkeypatch):
    start = datetime(2026, 11, 30, 14, 44, 15)
    positions = (0.0, 10.0, 20.0)
    result = _scan_with_readings(
        monkeypatch, positions,
        (start, start + timedelta(seconds=10), start + timedelta(seconds=30)),
        30.0,
    )
    assert not result.verified
    assert result.start_time is None and result.anchors == ()


def test_video_timestamp_scan_accepts_consistent_camera_clock_rate_drift(monkeypatch):
    start = datetime(2026, 11, 30, 14, 44, 15)
    positions = (0.0, 10.0, 20.0, 30.0)
    result = _scan_with_readings(
        monkeypatch, positions,
        tuple(start + timedelta(seconds=s) for s in (0, 10, 19, 29)),
        40.0,
    )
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
    result = _scan_with_readings(monkeypatch, positions, ocr_times, 40.0)
    assert result.verified
    assert result.samples_recognized == 4
    assert len(result.anchors) == 3
    assert all(position != 10.0 for position, _ in result.anchors)


def _scan_with_readings(monkeypatch, positions, ocr_times, duration_s, **kwargs):
    class Reader:
        info = SimpleNamespace(duration_s=duration_s)

        def frames(self, step_s, start_s=0.0, skip_fn=None, max_bad=200):
            for index, position in enumerate(positions):
                if position + 1e-9 < start_s:
                    continue
                yield position, index, np.full((1, 1, 3), index, np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(camera_timestamp, "open_video", lambda _path: Reader())
    monkeypatch.setattr(
        camera_timestamp,
        "timestamp_from_frame",
        lambda frame, **_kwargs: ocr_times[int(frame[0, 0, 0])],
    )
    return camera_timestamp.verify_camera_timestamp("chunk.mp4", **kwargs)


def test_video_timestamp_scan_falls_back_to_ffmpeg_after_opencv_undecodable(monkeypatch):
    from app.video.reader import VideoReadError

    start = datetime(2026, 11, 30, 14, 44, 15)
    positions = (0.0, 10.0, 20.0, 30.0)
    backends = []

    class BrokenOpenCv:
        backend = "opencv"
        info = SimpleNamespace(duration_s=40.0)

        def frames(self, step_s, start_s=0.0, skip_fn=None, max_bad=200):
            backends.append("opencv")
            raise VideoReadError("too many undecodable frames near frame 200")

        def close(self):
            pass

    class FfmpegReader:
        backend = "ffmpeg"
        info = SimpleNamespace(duration_s=40.0)

        def frames(self, step_s, start_s=0.0, skip_fn=None, max_bad=200):
            backends.append("ffmpeg")
            for index, position in enumerate(positions):
                if position + 1e-9 < start_s:
                    continue
                yield position, index, np.full((1, 1, 3), index, np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(camera_timestamp, "open_video", lambda _path: BrokenOpenCv())
    monkeypatch.setattr(camera_timestamp, "FFmpegPipeReader", lambda _path: FfmpegReader())
    monkeypatch.setattr(
        camera_timestamp,
        "timestamp_from_frame",
        lambda frame, **_kwargs: start + timedelta(seconds=positions[int(frame[0, 0, 0])]),
    )

    result = camera_timestamp.verify_camera_timestamp("damaged.mp4")

    assert backends[0] == "opencv"
    assert "ffmpeg" in backends
    assert result.verified
    assert abs((result.start_time - start).total_seconds()) < 0.01


def test_video_timestamp_scan_repairs_year_and_hour_digit_confusions_by_plurality(monkeypatch):
    start = datetime(2026, 11, 30, 14, 44, 7)
    positions = tuple(float(10 * index) for index in range(6))
    ocr_times = (
        start,
        datetime(2086, 11, 30, 11, 44, 17),
        start + timedelta(seconds=20),
        datetime(2026, 11, 30, 4, 44, 37),
        start + timedelta(seconds=40),
        datetime(2036, 11, 30, 1, 44, 57),
    )

    result = _scan_with_readings(monkeypatch, positions, ocr_times, 60.0)

    assert result.verified
    assert result.date_hour_source == "overlay_vote"
    assert result.ocr_corrections == 3
    assert result.anchors == tuple(
        (position, start + timedelta(seconds=position)) for position in positions
    )


def test_video_timestamp_scan_takes_date_hour_from_preceding_verified_chunk(monkeypatch):
    start = datetime(2026, 11, 30, 14, 48, 57)
    positions = (0.0, 10.0, 20.0, 30.0)
    # Every reading has a misread date/hour; minutes:seconds continue the previous chunk's clock.
    ocr_times = (
        datetime(2026, 11, 30, 4, 48, 57),
        datetime(2086, 11, 30, 11, 49, 7),
        datetime(2086, 11, 30, 1, 49, 17),
        datetime(2036, 11, 30, 4, 49, 27),
    )

    result = _scan_with_readings(
        monkeypatch, positions, ocr_times, 40.0, expected_start=start - timedelta(seconds=1),
    )

    assert result.verified
    assert result.date_hour_source == "preceding_verified_chunk"
    assert result.anchors == tuple(
        (position, start + timedelta(seconds=position)) for position in positions
    )


def test_video_timestamp_scan_reports_ambiguous_date_hour_instead_of_guessing(monkeypatch):
    start = datetime(2026, 11, 30, 14, 44, 7)
    positions = (0.0, 10.0, 20.0, 30.0)
    ocr_times = (
        start,
        datetime(2026, 11, 30, 11, 44, 17),
        start + timedelta(seconds=20),
        datetime(2026, 11, 30, 11, 44, 37),
    )

    result = _scan_with_readings(monkeypatch, positions, ocr_times, 40.0)

    assert not result.verified
    assert "ambiguous" in result.reason


def test_camera_time_interpolates_between_verified_ocr_anchors():
    start = datetime(2026, 11, 30, 14, 44, 15)
    anchors = ((0.0, start), (10.0, start + timedelta(seconds=11)))

    assert camera_timestamp.camera_time_at(start, 5.0, anchors) == start + timedelta(seconds=5.5)
