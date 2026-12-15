from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.video.reader import FFmpegPipeReader, OpenCvReader, VideoReadError, open_video, validate_video
from app.video.scanner import PathNotAllowed, iter_videos, list_dir, resolve_safe
from app.video.camera_timestamp import CameraTimestampVerification
from app.video.timeparse import camera_from_path, parse_start_from_name, resolve_start_time


def make_video(path: Path, fourcc: str, n=60, fps=10, size=(160, 120)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
    assert w.isOpened(), f"cannot write {fourcc}"
    for i in range(n):
        f = np.full((size[1], size[0], 3), 40, np.uint8)
        cv2.putText(f, str(i), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        w.write(f)
    w.release()


def mock_verified_camera_timestamp(monkeypatch, timestamp=datetime(2026, 11, 26, 9, 30)):
    import video_chunker

    monkeypatch.setattr(
        video_chunker, "verify_camera_timestamp",
        lambda _path: CameraTimestampVerification(
            timestamp, 20.0, 10.0, 3,
            ((0.0, timestamp), (10.0, timestamp + timedelta(seconds=10)),
             (20.0, timestamp + timedelta(seconds=20))),
            samples_recognized=3,
        ),
    )


def test_annotated_writer_fills_leading_and_trailing_timeline(monkeypatch, tmp_root):
    import imageio_ffmpeg

    from app.video.annotated_writer import AnnotatedVideoWriter

    class Encoder:
        def __init__(self):
            self.frames = []

        def send(self, payload):
            if payload is not None:
                self.frames.append(payload)

        def close(self):
            pass

    encoder = Encoder()
    monkeypatch.setattr(imageio_ffmpeg, "write_frames", lambda *args, **kwargs: encoder)
    writer = AnnotatedVideoWriter(tmp_root / "annotated.mp4", (2, 2), 1.0)
    first = np.full((2, 2, 3), 10, np.uint8)
    last = np.full((2, 2, 3), 20, np.uint8)

    writer.write(2.0, first)
    writer.write(3.0, last)
    writer.close(4.0)

    assert len(encoder.frames) == 4
    assert encoder.frames[0] == encoder.frames[1] == encoder.frames[2] == first.tobytes()
    assert encoder.frames[3] == last.tobytes()


@pytest.mark.parametrize("name,fourcc", [("a.avi", "MJPG"), ("b.mp4", "mp4v"), ("c.mkv", "MJPG"), ("d.mov", "mp4v")])
def test_formats_and_sampling(tmp_root, name, fourcc):
    p = tmp_root / "videos" / name
    make_video(p, fourcc)
    r = open_video(str(p))
    assert isinstance(r, OpenCvReader)
    assert (r.info.width, r.info.height) == (160, 120)
    frames = list(r.frames(step_s=1.0))
    r.close()
    # 6 s of video sampled once per second
    assert 5 <= len(frames) <= 7
    assert frames[0][2].shape == (120, 160, 3)


def test_ffmpeg_fallback_reader(tmp_root):
    p = tmp_root / "videos" / "ff.avi"
    make_video(p, "MJPG")
    r = FFmpegPipeReader(str(p))
    assert r.info.width == 160 and r.info.height == 120
    frames = list(r.frames(step_s=1.0))
    r.close()
    assert 5 <= len(frames) <= 7


def test_full_ffmpeg_validation_decodes_video_before_processing(tmp_root):
    p = tmp_root / "videos" / "validated.mp4"
    make_video(p, "mp4v", n=30, fps=10)
    progress = []

    info = validate_video(str(p), lambda position, duration: progress.append((position, duration)))

    assert info.backend == "ffmpeg" and info.duration_s == pytest.approx(3.0, abs=0.1)
    assert progress and progress[-1][0] == pytest.approx(info.duration_s, abs=0.1)


def test_skip_and_resume(tmp_root):
    p = tmp_root / "videos" / "skip.avi"
    make_video(p, "MJPG", n=200, fps=10)   # 20 s
    r = OpenCvReader(str(p))
    pos = [t for t, _, _ in r.frames(1.0, skip_fn=lambda t: 12.0 if 2 <= t < 3 else None)]
    r.close()
    assert any(t >= 12 for t in pos) and not any(4 < t < 11 for t in pos)
    r = OpenCvReader(str(p))
    pos2 = [t for t, _, _ in r.frames(1.0, start_s=15.0)]
    r.close()
    assert pos2 and min(pos2) >= 14.5


class _GrabProxy:
    """Wrap cv2.VideoCapture; its grab() method is read-only so tests proxy the object."""

    def __init__(self, real, fail_fn):
        self._real = real
        self._fail_fn = fail_fn
        self.calls = 0

    def grab(self):
        self.calls += 1
        if self._fail_fn(self.calls):
            return False
        return self._real.grab()

    def retrieve(self):
        return self._real.retrieve()

    def get(self, prop):
        return self._real.get(prop)

    def set(self, prop, value):
        return self._real.set(prop, value)

    def release(self):
        return self._real.release()


def test_opencv_reader_rewinds_for_second_frames_pass(tmp_root):
    """Edge OCR calls frames(start_s=0) after a full scan; must rewind, not thrash at EOF."""
    p = tmp_root / "videos" / "rewind.avi"
    make_video(p, "MJPG", n=60, fps=10)
    r = OpenCvReader(str(p))
    first = list(r.frames(step_s=1.0))
    second = list(r.frames(step_s=1.0, start_s=0.0))
    r.close()
    assert len(first) >= 4
    assert len(second) >= 4
    assert second[0][0] < 1.5


def test_opencv_reader_seeks_past_short_undecodable_stretch(tmp_root):
    p = tmp_root / "videos" / "soft_corrupt.avi"
    make_video(p, "MJPG", n=120, fps=10)  # 12 s
    r = OpenCvReader(str(p))
    # Brief undecodable burst early in the stream; reader should seek past it.
    r.cap = _GrabProxy(r.cap, lambda n: 8 <= n <= 25)
    frames = list(r.frames(step_s=1.0, max_bad=5))
    r.close()

    assert len(frames) >= 4
    assert frames[0][0] < 2.0
    assert frames[-1][0] >= 8.0


def test_opencv_reader_raises_after_persistent_undecodable_stretch(tmp_root):
    p = tmp_root / "videos" / "hard_corrupt.avi"
    make_video(p, "MJPG", n=80, fps=10)
    r = OpenCvReader(str(p))
    # Keep reported duration far ahead so skip/seek cannot treat the failure as EOF.
    r.info.duration_s = 10_000.0
    r.info.frame_count = 100_000
    r.cap = _GrabProxy(r.cap, lambda n: n > 3)
    with pytest.raises(VideoReadError, match="too many undecodable frames"):
        list(r.frames(step_s=1.0, max_bad=3))
    r.close()


def test_timeparse():
    assert parse_start_from_name("D:/cctv/CAM_03/ch01_20261126093000.mp4") == datetime(2026, 11, 26, 9, 30, 0)
    assert parse_start_from_name("x/2026-11-26 10-15-00.mkv") == datetime(2026, 11, 26, 10, 15, 0)
    assert parse_start_from_name("x/26-11-2026_101500.avi") == datetime(2026, 11, 26, 10, 15, 0)
    assert parse_start_from_name("x/random.mp4") is None
    assert camera_from_path("D:/cctv/Camera 03/a.mp4") == "CAMERA-03"
    assert camera_from_path("D:/cctv/floor2/a.mp4") == "FLOOR2"
    t, src = resolve_start_time("a_20261126093000.mp4", 10)
    assert src == "filename"
    t, src = resolve_start_time("a.mp4", 10, override=datetime(2026, 1, 1))
    assert src == "override"
    overlay = datetime(2026, 11, 26, 9, 29, 59)
    t, src = resolve_start_time("a_20261126093000.mp4", 10, metadata_time=datetime(2026, 11, 26, 9, 30),
                                overlay_time=overlay)
    assert (t, src) == (overlay, "overlay")
    t, src = resolve_start_time("a.mp4", 10)
    assert (t, src) == (None, "missing")


@pytest.mark.parametrize("text,expected", [
    ("CAM1 14/11/2026 14:00:00", datetime(2026, 11, 14, 14, 0, 0)),
    ("2026-11-14 14:00:00", datetime(2026, 11, 14, 14, 0, 0)),
    ("CAM1 39/11/2026 14:00:00", None),
])
def test_camera_overlay_timestamp_parser(text, expected):
    from app.video.camera_timestamp import parse_camera_timestamp

    assert parse_camera_timestamp(text) == expected


def test_unlabelled_uploaded_chunks_do_not_use_the_random_batch_folder_as_camera():
    from app.config import settings

    p = settings.data_dir / "video_uploads" / "batch-123" / "recording.mp4"
    assert camera_from_path(p) == "CAM-UNKNOWN"


def test_cctv_storage_root_is_not_treated_as_camera(monkeypatch, tmp_root):
    from app.config import settings

    monkeypatch.setattr(settings, "cctv_dir", tmp_root / "CCTV")
    assert camera_from_path(settings.cctv_dir / "recording.mp4") == "CAM-UNKNOWN"


def test_scanner_security(tmp_root):
    v = tmp_root / "videos"
    (v / "sub").mkdir(exist_ok=True)
    make_video(v / "sub" / "x.avi", "MJPG", n=5)
    (v / "sub" / "notes.txt").write_text("hi")
    assert [p.name for p in iter_videos([str(v / "sub")])] == ["x.avi"]
    assert list_dir(v / "sub")["files"][0]["name"] == "x.avi"
    with pytest.raises(PathNotAllowed):
        resolve_safe("/etc/passwd")
    with pytest.raises(PathNotAllowed):
        resolve_safe(str(v / ".." / ".."))


def test_configured_missing_root_is_allowed(tmp_root, monkeypatch):
    from app.config import settings

    root = tmp_root / "not-created"
    monkeypatch.setattr(settings, "video_roots", [root])
    assert resolve_safe(str(root / "recording.mp4")) == root / "recording.mp4"


def test_chunker_publishes_only_decodable_chunks_with_source_timestamps(tmp_root, monkeypatch):
    import json

    from video_chunker import split_video

    source = tmp_root / "videos" / "CAM-09_20261126093000.mp4"
    output = tmp_root / "chunks"
    make_video(source, "mp4v", n=26, fps=10)
    mock_verified_camera_timestamp(monkeypatch)
    progress = []

    chunks = [Path(p) for p in split_video(
        source, output, chunk_duration=1, progress_callback=progress.append
    )]

    assert len(chunks) == 3
    assert progress and progress[-1]["progress"] == pytest.approx(1.0)
    assert all(p.parent.name == "CAM-09" and ".partial." not in p.name for p in chunks)
    assert [p.name[:15] for p in chunks] == [
        "20261126_093000",
        "20261126_093001",
        "20261126_093002",
    ]
    for chunk in chunks:
        reader = open_video(str(chunk))
        assert list(reader.frames(step_s=0.5))
        reader.close()
    manifest = json.loads((chunks[0].parent / "CAM-09_20261126093000.manifest.json").read_text())
    assert [entry["source_start_offset_s"] for entry in manifest["chunks"]] == pytest.approx([0, 1, 2])
    assert [entry["source_end_offset_s"] for entry in manifest["chunks"]] == pytest.approx([1, 2, 2.6])
    assert manifest["selected_start_offset_s"] == 0
    assert manifest["selected_end_offset_s"] == pytest.approx(2.6)

    chunk_two = [Path(p) for p in split_video(
        source, tmp_root / "chunk-two", chunk_duration=1, start_offset_s=1, end_offset_s=2
    )]
    assert len(chunk_two) == 1
    assert chunk_two[0].name == "20261126_093001_chunk_002.mp4"


def test_default_chunking_covers_a_five_minute_boundary_and_short_tail(tmp_root, monkeypatch):
    import json

    from video_chunker import split_video

    source = tmp_root / "videos" / "CAM-10_20261126093000.mp4"
    make_video(source, "mp4v", n=301, fps=1)
    mock_verified_camera_timestamp(monkeypatch)

    chunks = [Path(path) for path in split_video(source, tmp_root / "five-minute-chunks")]
    manifest = json.loads((chunks[0].parent / "CAM-10_20261126093000.manifest.json").read_text())

    assert len(chunks) == 2
    assert [chunk["source_start_offset_s"] for chunk in manifest["chunks"]] == [0, 300]
    assert [chunk["source_end_offset_s"] for chunk in manifest["chunks"]] == [300, 301]
    assert [chunk["duration_s"] for chunk in manifest["chunks"]] == pytest.approx([300, 1], abs=1)
    assert manifest["selected_end_offset_s"] == pytest.approx(301, abs=1)


def test_probe_measures_duration_for_a_raw_ffmpeg_decodable_stream(tmp_root):
    import subprocess

    from app.video.reader import ffmpeg_exe, probe_ffmpeg

    source = tmp_root / "videos" / "source.avi"
    raw = tmp_root / "videos" / "source.h264"
    make_video(source, "mp4v", n=30, fps=10)
    result = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
         "-an", "-c:v", "libx264", "-f", "h264", str(raw)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr

    info = probe_ffmpeg(str(raw))

    assert info.duration_s == pytest.approx(3.0, abs=0.15)
    assert info.frame_count > 0


def test_chunker_retries_a_failed_chunk_before_failing(tmp_root, monkeypatch):
    import video_chunker

    source = tmp_root / "videos" / "CAM-05_20261126093000.mp4"
    make_video(source, "mp4v", n=20, fps=10)
    mock_verified_camera_timestamp(monkeypatch)
    run_ffmpeg = video_chunker._run_ffmpeg_chunk
    attempts = []

    def fail_once(command, callback, context, offset, total_duration):
        attempts.append(1)
        if len(attempts) == 1:
            return 1, "temporary FFmpeg failure"
        return run_ffmpeg(command, callback, context, offset, total_duration)

    monkeypatch.setattr(video_chunker, "_run_ffmpeg_chunk", fail_once)
    chunks = video_chunker.split_video(source, tmp_root / "retry-chunk", chunk_duration=1)

    assert len(attempts) == 3 and Path(chunks[0]).is_file()


def test_chunker_resumes_validated_chunks_after_a_later_chunk_failure(tmp_root, monkeypatch):
    import video_chunker

    source = tmp_root / "videos" / "CAM-06_20261126093000.mp4"
    output = tmp_root / "resume-chunks"
    make_video(source, "mp4v", n=20, fps=10)
    mock_verified_camera_timestamp(monkeypatch)
    run_ffmpeg = video_chunker._run_ffmpeg_chunk
    initial_calls = []

    def fail_second_chunk(command, callback, context, offset, total_duration):
        initial_calls.append(offset)
        if offset >= 1:
            return 1, "persistent second-chunk failure"
        return run_ffmpeg(command, callback, context, offset, total_duration)

    monkeypatch.setattr(video_chunker, "_run_ffmpeg_chunk", fail_second_chunk)
    with pytest.raises(RuntimeError, match="Chunk 2 failed"):
        video_chunker.split_video(source, output, chunk_duration=1)

    assert len(initial_calls) == 4
    retry_calls = []

    def count_retry_calls(command, callback, context, offset, total_duration):
        retry_calls.append(offset)
        return run_ffmpeg(command, callback, context, offset, total_duration)

    monkeypatch.setattr(video_chunker, "_run_ffmpeg_chunk", count_retry_calls)
    chunks = video_chunker.split_video(source, output, chunk_duration=1)

    assert len(chunks) == 2 and retry_calls == [1]


def test_chunker_can_create_an_exact_number_of_chunks(tmp_root, monkeypatch):
    from video_chunker import split_video

    source = tmp_root / "videos" / "CAM-04_20261126093000.mp4"
    make_video(source, "mp4v", n=26, fps=10)
    mock_verified_camera_timestamp(monkeypatch)

    chunks = [Path(p) for p in split_video(source, tmp_root / "two-chunks", target_chunks=2)]

    assert len(chunks) == 2
    assert all(chunk.is_file() for chunk in chunks)
    assert [chunk.name.rsplit("_", 1)[-1] for chunk in chunks] == ["001.mp4", "002.mp4"]


def test_chunker_uses_exclusive_end_frame_for_fractional_fps(tmp_root, monkeypatch):
    from video_chunker import split_video

    source = tmp_root / "videos" / "CAM-07_20261126093000.mp4"
    make_video(source, "mp4v", n=100, fps=24.968)
    mock_verified_camera_timestamp(monkeypatch)

    chunks = split_video(source, tmp_root / "fractional-fps", chunk_duration=300,
                         start_offset_s=1, end_offset_s=2)
    cap = cv2.VideoCapture(chunks[0], cv2.CAP_FFMPEG)
    try:
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 25
    finally:
        cap.release()


def test_chunk_validation_uses_duration_not_estimated_frame_count(tmp_root, monkeypatch):
    from types import SimpleNamespace

    import video_chunker

    monkeypatch.setattr(video_chunker, "validate_video", lambda _path: SimpleNamespace(
        duration_s=120.0, fps=14.3,
    ))

    assert video_chunker._validate_chunk(tmp_root / "chunk.mp4", 120.0) == 120.0


def test_chunk_validation_rejects_an_incomplete_duration(tmp_root, monkeypatch):
    from types import SimpleNamespace

    import video_chunker

    monkeypatch.setattr(video_chunker, "validate_video", lambda _path: SimpleNamespace(
        duration_s=119.0, fps=14.3,
    ))

    with pytest.raises(RuntimeError, match="playback duration"):
        video_chunker._validate_chunk(tmp_root / "chunk.mp4", 120.0)


def test_chunker_does_not_read_past_a_short_end_offset(tmp_root, monkeypatch):
    from video_chunker import split_video

    source = tmp_root / "videos" / "CAM-05_20261126093000.mp4"
    make_video(source, "mp4v", n=26, fps=10)
    mock_verified_camera_timestamp(monkeypatch)

    chunks = split_video(source, tmp_root / "short-segment", chunk_duration=1,
                         start_offset_s=1, end_offset_s=1.5)
    cap = cv2.VideoCapture(chunks[0], cv2.CAP_FFMPEG)
    try:
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 5
    finally:
        cap.release()


def test_chunker_probes_video_content_without_relying_on_extension(tmp_root, monkeypatch):
    from video_chunker import split_video

    encoded_source = tmp_root / "videos" / "camera.mp4"
    make_video(encoded_source, "mp4v", n=60, fps=10)
    source = encoded_source.with_suffix(".camera-export")
    encoded_source.replace(source)
    mock_verified_camera_timestamp(monkeypatch)

    chunks = split_video(source, tmp_root / "extension-independent", chunk_duration=3)

    assert len(chunks) == 2
    assert all(validate_video(path).duration_s == pytest.approx(3.0) for path in chunks)


def test_chunker_rejects_offsets_outside_source_duration(tmp_root, monkeypatch):
    from video_chunker import split_video

    source = tmp_root / "videos" / "CAM-06_20261126093000.mp4"
    make_video(source, "mp4v", n=26, fps=10)
    mock_verified_camera_timestamp(monkeypatch)

    with pytest.raises(ValueError, match="do not overlap the source recording"):
        split_video(source, tmp_root / "out-of-range", start_offset_s=10)


def test_scanner_ignores_partial_video_files(tmp_root):
    folder = tmp_root / "videos" / "partial-scan"
    folder.mkdir()
    make_video(folder / "complete.mp4", "mp4v", n=5)
    (folder / "incomplete.partial.mp4").write_bytes(b"unfinished")

    assert [p.name for p in iter_videos([str(folder)])] == ["complete.mp4"]


def test_incomplete_mp4_error_explains_that_the_chunk_needs_regenerating(tmp_root):
    source = tmp_root / "videos" / "incomplete.mp4"
    make_video(source, "mp4v", n=30)
    source.write_bytes(source.read_bytes()[: source.stat().st_size // 2])

    with pytest.raises(VideoReadError, match="incomplete or truncated"):
        open_video(str(source))


def test_job_rejects_originals_selected_with_rebuilt_chunks(tmp_root, monkeypatch):
    from app.config import settings
    from app.pipeline.jobs import create_job

    root = tmp_root / "CCTV"
    original = root / "camera.mp4"
    chunk = root / "chunks_rebuilt" / "CH1" / "camera_chunk_001.mp4"
    chunk.parent.mkdir(parents=True)
    original.write_bytes(b"original")
    chunk.write_bytes(b"chunk")
    monkeypatch.setattr(settings, "cctv_dir", root)

    with pytest.raises(ValueError, match="select either original recordings or rebuilt chunks"):
        create_job([str(root)])


def test_job_uses_manifest_offsets_to_order_relative_chunks(tmp_root, monkeypatch):
    import json
    from app.config import settings
    from app.db import JobVideo, SessionLocal, init_schema
    from app.pipeline.jobs import create_job

    root = tmp_root / "CCTV"
    chunks = root / "chunks_rebuilt" / "CAM-REL"
    chunks.mkdir(parents=True, exist_ok=True)
    first = chunks / "z_relative_chunk_001.mp4"
    second = chunks / "a_relative_chunk_002.mp4"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    (chunks / "source.manifest.json").write_text(json.dumps({
        "original_filename": "source.mp4",
        "timestamp_mode": "video_relative",
        "timestamp_source": "video_relative",
        "chunks": [
            {"chunk_filename": second.name, "sequence": 2, "source_start_offset_s": 30,
             "duration_s": 30, "camera_timestamp": None},
            {"chunk_filename": first.name, "sequence": 1, "source_start_offset_s": 0,
             "duration_s": 30, "camera_timestamp": None},
        ],
    }), encoding="utf-8")
    monkeypatch.setattr(settings, "cctv_dir", root)
    monkeypatch.setattr(settings, "allow_video_relative_time", True)
    init_schema()

    job_id = create_job([str(chunks)])

    with SessionLocal() as db:
        rows = db.query(JobVideo).filter_by(job_id=job_id).order_by(JobVideo.sort_key).all()
        assert [row.path for row in rows] == [str(first), str(second)]
        assert [row.source_start_offset_s for row in rows] == [0, 30]
        assert [row.time_source for row in rows] == ["video_relative", "video_relative"]


def test_job_rejects_partial_manifest_chunk_selection(tmp_root, monkeypatch):
    import json
    from app.config import settings
    from app.pipeline.jobs import create_job

    root = tmp_root / "CCTV"
    chunks = root / "chunks_rebuilt" / "CAM-REL-PARTIAL"
    chunks.mkdir(parents=True, exist_ok=True)
    first = chunks / "source_chunk_001.mp4"
    second = chunks / "source_chunk_002.mp4"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    (chunks / "source.manifest.json").write_text(json.dumps({
        "original_filename": "source.mp4",
        "timestamp_mode": "video_relative",
        "timestamp_source": "video_relative",
        "chunks": [
            {"chunk_filename": first.name, "source_start_offset_s": 0, "source_end_offset_s": 30,
             "duration_s": 30, "camera_timestamp": None},
            {"chunk_filename": second.name, "source_start_offset_s": 30, "source_end_offset_s": 60,
             "duration_s": 30, "camera_timestamp": None},
        ],
    }), encoding="utf-8")
    monkeypatch.setattr(settings, "cctv_dir", root)
    monkeypatch.setattr(settings, "allow_video_relative_time", True)

    with pytest.raises(ValueError, match="incomplete chunk selection"):
        create_job([str(first)])


def test_job_honors_requested_2x_speed_sample_rate(tmp_root, monkeypatch):
    from app.config import settings
    from app.db import SessionLocal, VideoJob, init_schema
    from app.pipeline.jobs import create_job

    root = tmp_root / "CCTV"
    root.mkdir(exist_ok=True)
    video = root / "CAM-01_20261126_100000.avi"
    video.write_bytes(b"video")
    monkeypatch.setattr(settings, "cctv_dir", root)
    monkeypatch.setattr(settings, "sample_fps", 0.5)
    init_schema()

    job_id = create_job([str(video)], params={"sample_fps": 0.5})

    with SessionLocal() as db:
        assert db.get(VideoJob, job_id).params["sample_fps"] == 0.5


def test_chunker_requires_verified_cctv_time_and_rejects_relative_fallback(tmp_root, monkeypatch):
    import video_chunker
    import json
    from app.config import settings

    source = tmp_root / "videos" / "CAM-03_20261126093000.mp4"
    make_video(source, "mp4v", n=5)
    monkeypatch.setattr(
        video_chunker, "verify_camera_timestamp",
        lambda _path: CameraTimestampVerification(
            None, 2.0, 1.0, 2, (), "Only 0 readable timestamp sample(s); at least 2 are needed."
        ),
    )

    # Default policy: no video-relative fallback; analysis clock must come from footage.
    monkeypatch.setattr(settings, "allow_video_relative_time", False)
    with pytest.raises(ValueError, match="verified CCTV date/time"):
        video_chunker.split_video(source, tmp_root / "relative-disabled")
    with pytest.raises(ValueError, match="manually supplied timestamps are not accepted"):
        video_chunker.split_video(source, tmp_root / "manual-time", start_time=datetime(2026, 1, 1))

    # Emergency escape hatch only when explicitly enabled.
    monkeypatch.setattr(settings, "allow_video_relative_time", True)
    chunks = video_chunker.split_video(source, tmp_root / "relative-chunks")
    manifest_path = Path(chunks[0]).parent / "CAM-03_20261126093000.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["timestamp_mode"] == "video_relative"
    assert manifest["verified_camera_start"] is None
    assert manifest["chunks"][0]["source_start_offset_s"] == 0
    assert "_relative_chunk_" in Path(chunks[0]).stem
