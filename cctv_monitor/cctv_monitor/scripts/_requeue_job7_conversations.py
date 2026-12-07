"""Requeue Job #7 for conversation-only detection on overlapping chunks.

Preserves historical evidence image files on disk. Clears only Job #7 activity /
recognition / job-video rows so the job can be reanalyzed.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from app.db import Activity, EmployeeRecognition, JobVideo, SessionLocal, VideoJob, init_schema
from app.pipeline.store import abs_processed

MANIFEST = Path(r"C:\CCTV\chunks_job7_overlap\CAM-UNKNOWN\WhatsApp_Video_2026-11-30_at_4_43_46_PM_2_overlap.manifest.json")


def main() -> None:
    init_schema()
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    chunks = []
    for item in data["chunks"]:
        path = Path(item["path"])
        if not path.is_file():
            raise SystemExit(f"missing chunk {path}")
        chunks.append((path, float(item["source_start_offset_s"]), int(item["sequence"]) - 1))

    with SessionLocal() as db:
        job = db.get(VideoJob, 7)
        if job is None:
            raise SystemExit("Job #7 missing")
        if job.status in ("running", "queued"):
            raise SystemExit(f"Job #7 is {job.status}; cancel it first")

        acts = db.query(Activity).filter(Activity.job_id == 7).delete(synchronize_session=False)
        recs = db.query(EmployeeRecognition).filter(EmployeeRecognition.job_id == 7).delete(synchronize_session=False)
        for video in db.query(JobVideo).filter_by(job_id=7).all():
            processed = abs_processed(video.processed_path)
            if processed:
                processed.unlink(missing_ok=True)
            db.delete(video)
        db.flush()

        for sort_key, (path, offset, _) in enumerate(sorted(chunks, key=lambda row: row[2])):
            db.add(JobVideo(
                job_id=7, sort_key=sort_key, path=str(path), camera_id="CAM-UNKNOWN",
                size_bytes=path.stat().st_size, start_time=None, time_source="video_relative",
                source_start_offset_s=offset, recording_date=date(2026, 11, 30),
                recording_date_source="manual", status="pending", progress=0.0, resume_s=0.0,
                frames_processed=0, checkpoint=None, processed_path=None, error=None,
            ))

        job.status = "queued"
        job.cancel_requested = False
        job.error = None
        job.finished_at = None
        job.started_at = None
        job.progress = 0.0
        job.done_videos = 0
        job.failed_videos = 0
        job.total_videos = len(chunks)
        job.current_video = None
        job.pid = None
        job.retries = 0
        # Conversation-only; 1.0 fps is 2x the prior 0.5 fps Job #7 setting.
        job.params = {
            "camera_id": None,
            "sample_fps": 1.0,
            "render_annotated_video": False,
            "enabled_activity_types": ["INTERACTION", "GROUP_DISCUSSION"],
            "detection_mode": "conversations",
        }
        db.commit()
        print(f"requeued job 7 conversation-only chunks={len(chunks)} cleared_acts={acts} cleared_recs={recs}")


if __name__ == "__main__":
    main()
