"""Requeue Job #7 on the two rebuilt chunks of the 30 Nov WhatsApp video."""
from datetime import date
from pathlib import Path

from app.db import Activity, EmployeeRecognition, JobVideo, SessionLocal, VideoJob, init_schema
from app.pipeline.store import abs_processed

CHUNKS = [
    (Path(r"C:\CCTV\chunks_rebuilt\CAM-UNKNOWN\WhatsApp_Video_2026-11-30_at_4_43_46_PM_2_relative_chunk_001.mp4"), 0.0),
    (Path(r"C:\CCTV\chunks_rebuilt\CAM-UNKNOWN\WhatsApp_Video_2026-11-30_at_4_43_46_PM_2_relative_chunk_002.mp4"), 299.97114608213656),
]


def main() -> None:
    init_schema()
    for path, _offset in CHUNKS:
        if not path.is_file():
            raise SystemExit(f"missing chunk {path}")
    with SessionLocal() as db:
        job = db.get(VideoJob, 7)
        if job is None:
            raise SystemExit("Job #7 missing")
        if job.status in ("running", "queued"):
            raise SystemExit(f"Job #7 is {job.status}")
        acts = db.query(Activity).filter(Activity.job_id == 7).delete(synchronize_session=False)
        recs = db.query(EmployeeRecognition).filter(EmployeeRecognition.job_id == 7).delete(synchronize_session=False)
        for video in db.query(JobVideo).filter_by(job_id=7).all():
            processed = abs_processed(video.processed_path)
            if processed:
                processed.unlink(missing_ok=True)
            db.delete(video)
        db.flush()
        for index, (path, offset) in enumerate(CHUNKS):
            db.add(JobVideo(
                job_id=7, sort_key=index, path=str(path), camera_id="CAM-UNKNOWN",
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
        job.total_videos = len(CHUNKS)
        job.current_video = None
        job.pid = None
        job.retries = 0
        job.params = {"camera_id": None, "sample_fps": 0.5, "render_annotated_video": False}
        db.commit()
        print(f"requeued job 7 chunks={len(CHUNKS)} cleared_acts={acts} cleared_recs={recs}")


if __name__ == "__main__":
    main()
