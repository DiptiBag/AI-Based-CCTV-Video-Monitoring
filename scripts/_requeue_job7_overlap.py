"""Requeue Job #7 on overlapping denser chunks. Clears Job #7 DB rows only; keeps evidence files."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from app.db import Activity, EmployeeRecognition, JobVideo, SessionLocal, VideoJob, init_schema
from app.pipeline.store import abs_processed

MANIFEST = Path(r"C:\CCTV\chunks_job7_overlap\CAM-UNKNOWN\WhatsApp_Video_2026-11-30_at_4_43_46_PM_2_overlap.manifest.json")


def main() -> None:
    init_schema()
    if not MANIFEST.is_file():
        raise SystemExit(f"missing manifest {MANIFEST}")
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    chunks = data["chunks"]
    for chunk in chunks:
        path = Path(chunk["path"])
        if not path.is_file():
            raise SystemExit(f"missing chunk {path}")
    with SessionLocal() as db:
        job = db.get(VideoJob, 7)
        if job is None:
            raise SystemExit("Job #7 missing")
        if job.status in ("running", "queued"):
            raise SystemExit(f"Job #7 is {job.status}")
        # DB rows only — do not delete historical evidence image files.
        acts = db.query(Activity).filter(Activity.job_id == 7).delete(synchronize_session=False)
        recs = db.query(EmployeeRecognition).filter(EmployeeRecognition.job_id == 7).delete(synchronize_session=False)
        for video in db.query(JobVideo).filter_by(job_id=7).all():
            processed = abs_processed(video.processed_path)
            if processed:
                processed.unlink(missing_ok=True)
            db.delete(video)
        db.flush()
        for index, chunk in enumerate(chunks):
            path = Path(chunk["path"])
            db.add(JobVideo(
                job_id=7, sort_key=index, path=str(path), camera_id="CAM-UNKNOWN",
                size_bytes=path.stat().st_size, start_time=None, time_source="video_relative",
                source_start_offset_s=float(chunk["source_start_offset_s"]),
                recording_date=date(2026, 11, 30), recording_date_source="manual",
                status="pending", progress=0.0, resume_s=0.0, frames_processed=0,
                checkpoint=None, processed_path=None, error=None,
                duration_s=float(chunk.get("duration_s") or 0.0),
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
        job.params = {
            "camera_id": None,
            "sample_fps": 1.0,
            "render_annotated_video": False,
            "overlap_chunks": True,
            "overlap_s": data.get("overlap_s"),
            "chunk_duration_s": data.get("chunk_duration_s"),
        }
        db.commit()
        print(f"requeued job 7 overlap_chunks={len(chunks)} cleared_acts={acts} cleared_recs={recs} sample_fps=1.0")


if __name__ == "__main__":
    main()
