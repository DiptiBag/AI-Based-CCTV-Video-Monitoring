from collections import deque
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from app.db import Activity, Employee, EmployeeRecognition, JobVideo, SessionLocal, VideoJob, init_schema
from app.pipeline import worker
from app.pipeline.processor import EvidenceFrame, FaceBank, FaceCand, TrackState
from app.pipeline.store import purge_video_activities, rel, write_jpeg
from app.video.camera_timestamp import CameraTimestampVerification
from app.video.reader import VideoInfo
from app.video.timeparse import VIDEO_RELATIVE_EPOCH


def _camera_scan(start, duration_s=4.0):
    anchors = (
        ((0.0, start), (duration_s / 2, start + timedelta(seconds=duration_s / 2)),
         (duration_s, start + timedelta(seconds=duration_s)))
        if start is not None else ()
    )
    return CameraTimestampVerification(
        start, duration_s, max(0.5, duration_s / 2), 3, anchors,
        None if start is not None else "No consistent readable overlay timestamps.",
        len(anchors),
    )


def _write_video(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 2, (160, 120))
    assert writer.isOpened()
    for i in range(8):
        frame = np.full((120, 160, 3), 80 + i, np.uint8)
        writer.write(frame)
    writer.release()


def test_face_bank_supports_video_relative_timestamps():
    candidate = FaceCand(
        crop=np.zeros((1, 1, 3), dtype=np.uint8),
        q={"score": 1.0, "status": "ok"},
        ts=VIDEO_RELATIVE_EPOCH + timedelta(seconds=5),
    )
    bank = FaceBank()

    bank.add(candidate)

    assert bank.items == {0: candidate}


def test_track_evidence_selects_best_quality_frame_from_event_window():
    start = datetime(2026, 12, 1, 10)
    before = EvidenceFrame(b"before", (0, 0, 10, 10), start - timedelta(seconds=20), 0.99, {}, 99)
    candidate = EvidenceFrame(b"best", (0, 0, 10, 10), start + timedelta(seconds=30), 0.8, {}, 80)
    track = TrackState(evidence_samples=deque([before, candidate], maxlen=48))

    assert track.best_evidence(start, start + timedelta(seconds=120)) is candidate


def test_track_evidence_prefers_face_visible_frame_over_sharper_back():
    start = datetime(2026, 12, 1, 10)
    back = EvidenceFrame(b"back", (0, 0, 10, 10), start + timedelta(seconds=10), 0.95, {}, 95.0, 0.0)
    face = EvidenceFrame(b"face", (0, 0, 10, 10), start + timedelta(seconds=40), 0.7, {}, 70.0, 0.62)
    track = TrackState(evidence_samples=deque([back, face], maxlen=48))

    assert track.best_evidence(start, start + timedelta(seconds=120)) is face


def test_retry_cleanup_preserves_other_jobs_records_and_files(tmp_root):
    init_schema()
    video_path = str(tmp_root / "same-recording.mp4")
    report_date = date(2026, 12, 1)
    evidence_dir = worker.settings.evidence_dir / report_date.isoformat() / "CAM-01"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = worker.settings.data_dir / "processed_videos"
    processed_dir.mkdir(parents=True, exist_ok=True)
    frame = np.full((32, 32, 3), 80, np.uint8)
    stored = {}

    with SessionLocal() as db:
        db.add(Employee(employee_id="CLEANUP-EMP", name="Test", department="Operations"))
        old_job = VideoJob(status="completed", total_videos=1, done_videos=1)
        retry_job = VideoJob(status="queued", total_videos=1)
        db.add_all([old_job, retry_job])
        db.flush()
        stored["old_job_id"], stored["retry_job_id"] = old_job.id, retry_job.id
        old_processed = processed_dir / "old.mp4"
        retry_processed = processed_dir / "retry.mp4"
        old_processed.write_bytes(b"old processed video")
        retry_processed.write_bytes(b"retry processed video")
        db.add_all([
            JobVideo(job_id=old_job.id, path=video_path, status="done",
                     processed_path="processed_videos/old.mp4"),
            JobVideo(job_id=retry_job.id, path=video_path, status="done",
                     processed_path="processed_videos/retry.mp4"),
        ])
        for label, job in (("old", old_job), ("retry", retry_job)):
            activity = Activity(
                job_id=job.id, video_path=video_path, camera_id="CAM-01",
                activity_type="STANDING_LONG", start_time=datetime(2026, 12, 1, 10),
                report_date=report_date,
            )
            db.add(activity)
            db.flush()
            original = evidence_dir / f"{label}_{activity.id}_original.jpg"
            annotated = evidence_dir / f"{label}_{activity.id}_annotated.jpg"
            write_jpeg(original, frame)
            write_jpeg(annotated, frame)
            activity.original_path, activity.annotated_path = rel(original), rel(annotated)
            stored[label] = (activity.id, str(original), str(annotated))
            recognition_evidence = evidence_dir / f"{label}_recognition.jpg"
            write_jpeg(recognition_evidence, frame)
            db.add(EmployeeRecognition(
                job_id=job.id, video_path=video_path, employee_id="CLEANUP-EMP",
                employee_name="Test", designation="", department="Operations", tracking_id=1,
                first_seen=datetime(2026, 12, 1, 10), recognized_at=datetime(2026, 12, 1, 10),
                last_seen=datetime(2026, 12, 1, 10), recognition_confidence=0.9,
                within_two_minutes=True, evidence_path=rel(recognition_evidence),
            ))
            stored[f"{label}_recognition"] = str(recognition_evidence)
        db.commit()

    with SessionLocal() as db:
        removed = purge_video_activities(db, video_path, stored["retry_job_id"])
        assert removed == 2
        assert db.query(Activity).filter_by(job_id=stored["old_job_id"], video_path=video_path).count() == 1
        assert db.query(EmployeeRecognition).filter_by(job_id=stored["old_job_id"], video_path=video_path).count() == 1
        assert db.query(Activity).filter_by(job_id=stored["retry_job_id"], video_path=video_path).count() == 0
        assert db.query(EmployeeRecognition).filter_by(job_id=stored["retry_job_id"], video_path=video_path).count() == 0
        old_video = db.query(JobVideo).filter_by(job_id=stored["old_job_id"]).one()
        retry_video = db.query(JobVideo).filter_by(job_id=stored["retry_job_id"]).one()
        assert old_video.processed_path == "processed_videos/old.mp4"
        assert retry_video.processed_path is None

    old_activity = stored["old"]
    retry_activity = stored["retry"]
    assert all(Path(path).is_file() for path in old_activity[1:])
    assert all(not Path(path).exists() for path in retry_activity[1:])
    assert Path(stored["old_recognition"]).is_file()
    assert not Path(stored["retry_recognition"]).exists()
    assert (processed_dir / "old.mp4").is_file()
    assert not (processed_dir / "retry.mp4").exists()


def test_corrupt_chunk_does_not_stop_later_video(tmp_root, monkeypatch):
    init_schema()
    videos = tmp_root / "videos"
    corrupt = videos / "CAM-01_20261126100000_bad.mp4"
    valid = videos / "CAM-01_20261126100001_good.mp4"
    _write_video(corrupt)
    corrupt.write_bytes(corrupt.read_bytes()[: corrupt.stat().st_size // 2])
    _write_video(valid)
    processed = []
    processor_config = {}

    class Chain:
        def __init__(self, camera):
            self.camera = camera
            self.seat = SimpleNamespace(polygons=[])

    class Processor:
        stats = {"processed": 1}

        def new_chain(self, camera, timestamp_mode="verified_camera"):
            return Chain(camera)

        def run_video(self, meta, chain, resume):
            processed.append(meta.path)
            return {
                "backend": "ffmpeg", "frames": 8, "coverage_verified": True,
                "coverage_start_s": 0.0, "coverage_end_s": 4.0, "coverage_duration_s": 4.0,
            }

        def finish_chain(self, chain, meta):
            pass

    def build_processor(db, hooks):
        processor_config["enabled_activity_types"] = hooks.enabled_activity_types
        processor_config["detection_mode"] = db.get(VideoJob, hooks.job_id).params["detection_mode"]
        return Processor()

    monkeypatch.setattr(worker, "build_processor", build_processor)
    start = datetime(2026, 11, 26, 10)
    monkeypatch.setattr(
        worker, "verify_camera_timestamp",
        lambda path, **_kwargs: _camera_scan(start if path == str(valid) else None),
    )
    with SessionLocal() as db:
        job = VideoJob(status="queued", total_videos=2, params={})
        db.add(job)
        db.flush()
        job_id = job.id
        db.add_all([
            JobVideo(job_id=job_id, sort_key=0, path=str(corrupt), camera_id="CAM-01",
                     start_time=start, time_source="filename"),
            JobVideo(job_id=job_id, sort_key=1, path=str(valid), camera_id="CAM-01",
                     start_time=start.replace(second=1), time_source="filename"),
        ])
        db.commit()

    worker.run_job(job_id)

    with SessionLocal() as db:
        job = db.get(VideoJob, job_id)
        videos = db.query(JobVideo).filter_by(job_id=job_id).order_by(JobVideo.sort_key).all()
        assert job.status == "completed_with_errors"
        assert job.params["enabled_activity_types"] == [
            "STANDING_LONG", "INTERACTION", "GROUP_DISCUSSION",
        ]
        assert job.params["detection_mode"] == "standing_interaction"
        assert [v.status for v in videos] == ["failed", "done"]
        assert "missing required video metadata" in videos[0].error
    assert processor_config["enabled_activity_types"] == (
        "STANDING_LONG", "INTERACTION", "GROUP_DISCUSSION",
    )
    assert processor_config["detection_mode"] == "standing_interaction"
    assert processed == [str(valid)]


def test_worker_rejects_video_without_verified_sampled_coverage(tmp_root, monkeypatch):
    init_schema()
    video = tmp_root / "videos" / "CAM-01_20261126100000_recording.avi"
    _write_video(video)
    start = datetime(2026, 11, 26, 10)
    monkeypatch.setattr(worker, "verify_camera_timestamp", lambda _path, **_kwargs: _camera_scan(start))

    class Chain:
        camera = "CAM-01"
        seat = SimpleNamespace(polygons=[])

    class Processor:
        stats = {"processed": 1}

        def new_chain(self, camera, timestamp_mode="verified_camera"):
            return Chain()

        def run_video(self, meta, chain, resume):
            return {"backend": "ffmpeg", "frames": 8, "coverage_verified": False}

        def finish_chain(self, chain, meta):
            pass

    monkeypatch.setattr(worker, "build_processor", lambda db, hooks: Processor())
    with SessionLocal() as db:
        job = VideoJob(status="queued", total_videos=1, params={})
        db.add(job)
        db.flush()
        job_id = job.id
        db.add(JobVideo(
            job_id=job_id, sort_key=0, path=str(video), camera_id="CAM-01",
            start_time=start, time_source="overlay",
        ))
        db.commit()

    worker.run_job(job_id)

    with SessionLocal() as db:
        job = db.get(VideoJob, job_id)
        video_row = db.query(JobVideo).filter_by(job_id=job_id).one()
        assert job.status == "completed_with_errors"
        assert video_row.status == "failed"
        assert "did not verify complete sampled coverage" in video_row.error


def test_filename_timestamp_is_rejected_when_relative_time_is_disabled(tmp_root, monkeypatch):
    init_schema()
    video = tmp_root / "videos" / "CAM-01_20261126100000_recording.avi"
    _write_video(video)
    monkeypatch.setattr(worker, "verify_camera_timestamp", lambda path, **_kwargs: _camera_scan(None))
    monkeypatch.setattr(worker.settings, "allow_video_relative_time", False)

    class Chain:
        camera = "CAM-01"
        seat = SimpleNamespace(polygons=[])

    class Processor:
        stats = {"processed": 0}

        def new_chain(self, camera, timestamp_mode="verified_camera"):
            return Chain()

        def run_video(self, meta, chain, resume):
            raise AssertionError("an unverified filename timestamp must not start analysis")

        def finish_chain(self, chain, meta):
            pass

    monkeypatch.setattr(worker, "build_processor", lambda db, hooks: Processor())
    with SessionLocal() as db:
        job = VideoJob(status="queued", total_videos=1, params={})
        db.add(job)
        db.flush()
        job_id = job.id
        db.add(JobVideo(job_id=job_id, sort_key=0, path=str(video), camera_id="CAM-01",
                        time_source="filename"))
        db.commit()

    worker.run_job(job_id)

    with SessionLocal() as db:
        video_row = db.query(JobVideo).filter_by(job_id=job_id).one()
        assert video_row.status == "failed"
        assert "verified CCTV date/time" in video_row.error
        assert "Video-relative time fallback is disabled" in video_row.error


def test_worker_uses_video_relative_mode_without_verified_camera_time(tmp_root, monkeypatch):
    init_schema()
    video = tmp_root / "videos" / "CAM-01_20261126100000_recording.avi"
    _write_video(video)
    monkeypatch.setattr(worker, "verify_camera_timestamp", lambda _path, **_kwargs: _camera_scan(None))
    monkeypatch.setattr(worker, "validate_video", lambda path, progress: VideoInfo(
        fps=2, width=160, height=120, frame_count=8, duration_s=4.0,
        codec="mp4v", backend="ffmpeg",
    ))
    monkeypatch.setattr(worker.settings, "allow_video_relative_time", True)

    with SessionLocal() as db:
        job = VideoJob(status="queued", total_videos=1, params={})
        db.add(job)
        db.flush()
        video_row = JobVideo(job_id=job.id, sort_key=0, path=str(video), time_source="filename")
        db.add(video_row)
        db.flush()

        worker._prepare(db, video_row, {}, worker.WorkerHooks(job.id))

        assert video_row.start_time is None
        assert video_row.time_source == "video_relative"


def test_relative_activity_timer_continues_across_adjacent_chunks(tmp_root, monkeypatch):
    from app.analytics.engine import Obs, RuleConfig, RuleEngine, STANDING
    from app.video.timeparse import VIDEO_RELATIVE_EPOCH

    init_schema()
    paths = [tmp_root / "videos" / "clip_relative_chunk_001.mp4",
             tmp_root / "videos" / "clip_relative_chunk_002.mp4"]
    for path in paths:
        _write_video(path)
    monkeypatch.setattr(worker, "verify_camera_timestamp", lambda _path, **_kwargs: _camera_scan(None, 360.0))
    monkeypatch.setattr(worker, "validate_video", lambda path, progress: VideoInfo(
        fps=2, width=160, height=120, frame_count=720, duration_s=360.0,
        codec="mp4v", backend="ffmpeg",
    ))
    monkeypatch.setattr(worker.settings, "allow_video_relative_time", True)
    observed_events = []
    seen_chains = []

    class Chain:
        def __init__(self, camera, timestamp_mode):
            self.camera = camera
            self.timestamp_mode = timestamp_mode
            self.seat = SimpleNamespace(polygons=[])
            self.engine = RuleEngine(RuleConfig(), sample_s=60, enforce_schedule=False)

    class Processor:
        stats = {"processed": 1}

        def new_chain(self, camera, timestamp_mode):
            return Chain(camera, timestamp_mode)

        def run_video(self, meta, chain, resume):
            seen_chains.append(chain)
            for position in range(0, 360, 60):
                observed_events.extend(chain.engine.step(
                    meta.start + timedelta(seconds=position),
                    [Obs("T1", None, None, standing=True)],
                ))
            return {
                "backend": "ffmpeg", "frames": 6, "coverage_verified": True,
                "coverage_start_s": 0.0, "coverage_end_s": 360.0, "coverage_duration_s": 360.0,
            }

        def finish_chain(self, chain, meta):
            pass

    monkeypatch.setattr(worker, "build_processor", lambda db, hooks: Processor())
    with SessionLocal() as db:
        job = VideoJob(status="queued", total_videos=2, params={})
        db.add(job)
        db.flush()
        job_id = job.id
        db.add_all([
            JobVideo(job_id=job_id, sort_key=index, path=str(path), camera_id="CAM-01",
                     time_source="video_relative", source_start_offset_s=index * 360)
            for index, path in enumerate(paths)
        ])
        db.commit()

    worker.run_job(job_id)

    assert len(seen_chains) == 2 and seen_chains[0] is seen_chains[1]
    assert seen_chains[0].timestamp_mode == "video_relative"
    assert any(event.phase == "trigger" and event.kind == STANDING for event in observed_events)
    assert seen_chains[0].engine.subjects["T1"].eps[STANDING].start == VIDEO_RELATIVE_EPOCH


def test_verified_activity_timer_continues_when_next_chunk_uses_ocr_fallback(tmp_root, monkeypatch):
    from app.analytics.engine import Obs, RuleConfig, RuleEngine, STANDING

    init_schema()
    paths = [tmp_root / "videos" / "mixed_chunk_001.mp4",
             tmp_root / "videos" / "mixed_chunk_002.mp4"]
    for path in paths:
        _write_video(path)
    camera_start = datetime(2026, 11, 30, 14, 44, 7)
    monkeypatch.setattr(
        worker, "verify_camera_timestamp",
        lambda path, **_kwargs: _camera_scan(camera_start, 360.0) if path.endswith("001.mp4")
        else _camera_scan(None, 360.0),
    )
    monkeypatch.setattr(worker, "validate_video", lambda path, progress: VideoInfo(
        fps=2, width=160, height=120, frame_count=720, duration_s=360.0,
        codec="mp4v", backend="ffmpeg",
    ))
    monkeypatch.setattr(worker.settings, "allow_video_relative_time", True)
    observed_events = []
    seen_chains = []
    seen_metas = []

    class Chain:
        def __init__(self, camera, timestamp_mode):
            self.camera = camera
            self.timestamp_mode = timestamp_mode
            self.seat = SimpleNamespace(polygons=[])
            self.engine = RuleEngine(RuleConfig(), sample_s=60, enforce_schedule=False)

    class Processor:
        stats = {"processed": 1}

        def new_chain(self, camera, timestamp_mode):
            return Chain(camera, timestamp_mode)

        def run_video(self, meta, chain, resume):
            seen_chains.append(chain)
            seen_metas.append(meta)
            for position in range(0, 360, 60):
                observed_events.extend(chain.engine.step(
                    meta.start + timedelta(seconds=position),
                    [Obs("T1", None, None, standing=True)],
                ))
            return {
                "backend": "ffmpeg", "frames": 6, "coverage_verified": True,
                "coverage_start_s": 0.0, "coverage_end_s": 360.0, "coverage_duration_s": 360.0,
            }

        def finish_chain(self, chain, meta):
            pass

    monkeypatch.setattr(worker, "build_processor", lambda db, hooks: Processor())
    with SessionLocal() as db:
        job = VideoJob(status="queued", total_videos=2, params={})
        db.add(job)
        db.flush()
        job_id = job.id
        db.add_all([
            JobVideo(job_id=job_id, sort_key=index, path=str(path), camera_id="CAM-01",
                     time_source="filename", source_start_offset_s=index * 360)
            for index, path in enumerate(paths)
        ])
        db.commit()

    worker.run_job(job_id)

    assert len(seen_chains) == 2 and seen_chains[0] is seen_chains[1]
    assert [meta.timestamp_mode for meta in seen_metas] == ["verified_camera", "verified_camera"]
    assert seen_metas[1].start == camera_start + timedelta(seconds=360)
    assert any(event.phase == "trigger" and event.kind == STANDING for event in observed_events)
    with SessionLocal() as db:
        inferred = db.query(JobVideo).filter_by(job_id=job_id, sort_key=1).one()
        assert inferred.time_source == "inferred"
        assert inferred.recording_date == (camera_start + timedelta(seconds=360)).date()
        assert inferred.recording_date_source == "inferred"
        assert inferred.timestamp_verification["status"] == "inferred_from_adjacent_verified_chunk"
        assert "preceding verified contiguous chunk" in inferred.timestamp_verification["warning"]


def test_worker_migrates_schema_before_running_job(monkeypatch):
    calls = []
    monkeypatch.setattr(worker, "setup_logging", lambda *args: None)
    monkeypatch.setattr(worker, "init_schema", lambda: calls.append("schema"))
    monkeypatch.setattr(worker, "run_job", lambda job_id: calls.append(("job", job_id)))

    worker.worker_main(7)

    assert calls == ["schema", ("job", 7)]
