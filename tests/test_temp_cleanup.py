"""Temp chunk/original cleanup after job terminal states and orphan safety-net."""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

from app.config import settings
from app.db import Activity, JobVideo, SessionLocal, VideoJob, init_schema
from app.pipeline import temp_cleanup as tc


def test_chunk_output_root_is_under_data_temp_processing(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(settings, "data_dir", data)
    monkeypatch.setattr(settings, "temp_processing_dir", data / "temp_processing")
    root = tc.chunk_output_root("auto", "a" * 32)
    assert root == data / "temp_processing" / "chunks" / ("auto_" + "a" * 32)
    assert root.is_dir()


def test_cleanup_finds_upload_session_token_nested_under_source_camera_dirs(tmp_path, monkeypatch):
    """Start Analysis uses a fresh preparation_id; chunks still live under upload_<session>."""
    data = tmp_path / "data"
    staging = data / "upload_staging"
    temp = data / "temp_processing"
    monkeypatch.setattr(settings, "data_dir", data)
    monkeypatch.setattr(settings, "upload_staging_dir", staging)
    monkeypatch.setattr(settings, "temp_processing_dir", temp)
    monkeypatch.setattr(settings, "evidence_dir", data / "evidence")
    init_schema()

    session = "a" * 32
    prep = "b" * 32
    chunk_dir = temp / "chunks" / f"upload_{session}" / "source_0001" / "CAM-01"
    chunk_dir.mkdir(parents=True)
    chunk = chunk_dir / "cam_chunk_001.mp4"
    chunk.write_bytes(b"fake-chunk")
    (chunk_dir / "cam.manifest.json").write_text("{}", encoding="utf-8")
    session_dir = staging / ".upload_sessions" / session
    session_dir.mkdir(parents=True)
    (session_dir / "state.json").write_text("{}", encoding="utf-8")
    (session_dir / "source_0001.mp4").write_bytes(b"original")

    with SessionLocal() as db:
        job = VideoJob(
            status="completed",
            finished_at=datetime.now(),
            total_videos=1,
            done_videos=1,
            params={"preparation_id": prep},
        )
        db.add(job)
        db.flush()
        db.add(JobVideo(
            job_id=job.id, sort_key=0, path=str(chunk), camera_id="CAM-01",
            status="done", size_bytes=chunk.stat().st_size,
        ))
        db.commit()
        job_id = job.id

    result = tc.cleanup_job_temp_storage(job_id, reason="test_nested_upload")
    assert result.get("skipped") is None
    assert session in (result.get("related_tokens") or [])
    assert not chunk.exists()
    assert not (temp / "chunks" / f"upload_{session}").exists()
    assert not session_dir.exists()
    with SessionLocal() as db:
        job = db.get(VideoJob, job_id)
        db.query(JobVideo).filter_by(job_id=job_id).delete()
        db.delete(job)
        db.commit()


def test_cleanup_job_removes_chunks_originals_and_scrubs_db(tmp_path, monkeypatch):
    data = tmp_path / "data"
    staging = data / "upload_staging"
    temp = data / "temp_processing"
    monkeypatch.setattr(settings, "data_dir", data)
    monkeypatch.setattr(settings, "upload_staging_dir", staging)
    monkeypatch.setattr(settings, "temp_processing_dir", temp)
    monkeypatch.setattr(settings, "evidence_dir", data / "evidence")
    init_schema()

    prep = "b" * 32
    chunk_dir = temp / "chunks" / f"auto_{prep}" / "source_0001"
    chunk_dir.mkdir(parents=True)
    chunk = chunk_dir / "cam_chunk_001.mp4"
    chunk.write_bytes(b"fake-chunk")
    (chunk_dir / "cam.manifest.json").write_text("{}", encoding="utf-8")
    original = temp / "sources" / f"{prep}_0001_video.mp4"
    original.parent.mkdir(parents=True)
    original.write_bytes(b"fake-original")

    with SessionLocal() as db:
        job = VideoJob(
            status="completed",
            finished_at=datetime.now(),
            total_videos=1,
            done_videos=1,
            params={"preparation_id": prep},
        )
        db.add(job)
        db.flush()
        db.add(JobVideo(
            job_id=job.id, sort_key=0, path=str(chunk), camera_id="CAM-01",
            status="done", size_bytes=chunk.stat().st_size,
        ))
        db.add(Activity(
            job_id=job.id, video_path=str(chunk), camera_id="CAM-01",
            activity_type="INTERACTION", start_time=datetime.now(),
            duration_s=600, report_date=datetime.now().date(),
            face_status="unavailable",
        ))
        db.commit()
        job_id = job.id

    result = tc.cleanup_job_temp_storage(job_id, reason="test_success")
    assert result.get("skipped") is None
    assert not chunk.exists()
    assert not chunk_dir.exists()
    assert not original.exists()

    with SessionLocal() as db:
        job = db.get(VideoJob, job_id)
        video = db.query(JobVideo).filter_by(job_id=job_id).one()
        activity = db.query(Activity).filter_by(job_id=job_id).one()
        assert job.params["temp_storage_cleaned"] is True
        assert video.path.startswith("(cleaned)")
        assert activity.video_path is None
        db.query(Activity).filter_by(job_id=job_id).delete()
        db.query(JobVideo).filter_by(job_id=job_id).delete()
        db.delete(job)
        db.commit()


def test_cleanup_skipped_while_job_still_running(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(settings, "data_dir", data)
    monkeypatch.setattr(settings, "temp_processing_dir", data / "temp_processing")
    monkeypatch.setattr(settings, "upload_staging_dir", data / "upload_staging")
    init_schema()
    with SessionLocal() as db:
        job = VideoJob(status="running", total_videos=1, params={"preparation_id": "c" * 32})
        db.add(job)
        db.commit()
        job_id = job.id
    result = tc.cleanup_job_temp_storage(job_id, reason="test_running")
    assert result["skipped"] == "still_active"
    with SessionLocal() as db:
        db.query(VideoJob).filter_by(id=job_id).delete()
        db.commit()


def test_orphan_cleanup_removes_stale_unlinked_temp_dirs(tmp_path, monkeypatch):
    data = tmp_path / "data"
    temp = data / "temp_processing"
    monkeypatch.setattr(settings, "data_dir", data)
    monkeypatch.setattr(settings, "temp_processing_dir", temp)
    monkeypatch.setattr(settings, "upload_staging_dir", data / "upload_staging")
    init_schema()

    stale = temp / "chunks" / f"upload_{'d' * 32}"
    stale.mkdir(parents=True)
    (stale / "old.mp4").write_bytes(b"x")
    # Age the directory beyond 24h.
    old = time.time() - (25 * 3600)
    import os
    os.utime(stale, (old, old))

    active_token = "e" * 32
    active_dir = temp / "chunks" / f"upload_{active_token}"
    active_dir.mkdir(parents=True)
    (active_dir / "live.mp4").write_bytes(b"y")
    os.utime(active_dir, (old, old))

    with SessionLocal() as db:
        db.add(VideoJob(status="running", total_videos=1, params={"preparation_id": active_token}))
        db.commit()

    result = tc.cleanup_orphaned_temp_storage(max_age_s=2 * 3600)
    assert not stale.exists()
    assert active_dir.exists()
    assert str(stale) in result["removed"]
    with SessionLocal() as db:
        for job in db.query(VideoJob).all():
            db.delete(job)
        db.commit()


def test_cancel_queued_job_triggers_temp_cleanup(tmp_path, monkeypatch):
    from app.pipeline.jobs import cancel_job

    data = tmp_path / "data"
    temp = data / "temp_processing"
    monkeypatch.setattr(settings, "data_dir", data)
    monkeypatch.setattr(settings, "temp_processing_dir", temp)
    monkeypatch.setattr(settings, "upload_staging_dir", data / "upload_staging")
    monkeypatch.setattr(settings, "cctv_dir", tmp_path / "CCTV")
    monkeypatch.setattr(settings, "allow_video_relative_time", True)
    init_schema()

    prep = "f" * 32
    chunk_dir = temp / "chunks" / f"auto_{prep}" / "CAM"
    chunk_dir.mkdir(parents=True)
    chunk = chunk_dir / "20261125_093000_chunk_001.mp4"
    chunk.write_bytes(b"00")

    with SessionLocal() as db:
        job = VideoJob(
            status="queued", total_videos=1,
            params={"preparation_id": prep, "sample_fps": 0.5},
        )
        db.add(job)
        db.flush()
        db.add(JobVideo(job_id=job.id, sort_key=0, path=str(chunk), status="pending", size_bytes=2))
        db.commit()
        job_id = job.id

    cancel_job(job_id)
    assert not chunk.exists()
    with SessionLocal() as db:
        job = db.get(VideoJob, job_id)
        assert job.status == "cancelled"
        assert job.params.get("temp_storage_cleaned") is True
        assert db.query(JobVideo).filter_by(job_id=job_id).one().path.startswith("(cleaned)")
        db.query(JobVideo).filter_by(job_id=job_id).delete()
        db.delete(job)
        db.commit()
