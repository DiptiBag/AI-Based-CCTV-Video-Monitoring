"""Re-run YOLO person detection on an existing CCTV chunk and print real counts.

Usage:
  python scripts/_verify_person_detections.py [video_path]
"""
from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.db import Activity, SessionLocal, VideoJob, JobVideo, init_schema  # noqa: E402
from app.pipeline.identity import IdentityBook  # noqa: E402
from app.pipeline.processor import VideoMeta, VideoProcessor  # noqa: E402
from app.pipeline.store import load_cctv_image  # noqa: E402
from app.vision.persons import PersonTracker  # noqa: E402
from app.vision.enhance import Enhancer  # noqa: E402


def _default_video() -> Path:
    candidates = sorted((ROOT / "data" / "upload_staging" / "chunks_rebuilt").rglob("*_chunk_001.mp4"))
    if not candidates:
        candidates = sorted((ROOT / "data" / "upload_staging" / ".upload_sessions").rglob("source_0001.mp4"))
    if not candidates:
        raise SystemExit("No CCTV video found under data/upload_staging")
    return candidates[0]


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a.split("=", 1)[0]: (a.split("=", 1)[1] if "=" in a else "1") for a in sys.argv[1:] if a.startswith("--")}
    video = Path(args[0]).resolve() if args else _default_video()
    max_s = float(flags.get("--max-s", "0") or 0)
    if not video.is_file():
        raise SystemExit(f"video not found: {video}")
    print(f"video: {video}")
    print(f"size: {video.stat().st_size / 1e6:.1f} MB")
    print(f"yolo: {settings.yolo_pose_model} exists={settings.yolo_pose_model.exists()}")
    print(f"device={settings.device!r} conf={settings.yolo_conf} imgsz={settings.yolo_imgsz}")

    init_schema()
    with SessionLocal() as db:
        job = VideoJob(status="running", total_videos=1, done_videos=0)
        db.add(job)
        db.flush()
        job_id = job.id
        db.add(JobVideo(
            job_id=job_id, sort_key=0, path=str(video), camera_id="VERIFY",
            start_time=datetime(1970, 1, 1), duration_s=None, status="running",
            time_source="metadata", recording_date=datetime.utcnow().date(),
            recording_date_source="filename",
        ))
        db.commit()

    sample_fps = max(float(settings.sample_fps), 2.0)
    detector = PersonTracker(sample_fps=sample_fps)
    processor = VideoProcessor(
        detector, None, None, Enhancer(), IdentityBook(), {},
        sample_fps=sample_fps,
        enabled_activity_types=("INTERACTION", "GROUP_DISCUSSION"),
    )
    meta = VideoMeta(
        str(video), "VERIFY", datetime(1970, 1, 1),
        job_id=job_id, timestamp_mode="video_relative",
        duration_s=max_s if max_s > 0 else None,
    )
    chain = processor.new_chain("VERIFY", timestamp_mode="video_relative")
    # Standing-focus mode verifies full coverage against duration_s; for a capped smoke test
    # disable that gate by using non-standing-focus kinds temporarily when --max-s is set.
    if max_s > 0:
        processor.enabled_activity_types = ("INTERACTION", "GROUP_DISCUSSION", "MOVEMENT")
        chain = processor.new_chain("VERIFY", timestamp_mode="video_relative")
        meta.duration_s = max_s
    wall0 = time.time()
    if max_s > 0:
        # Process only the first max_s seconds without full-coverage enforcement.
        from app.video.reader import open_video
        reader = open_video(video, "ffmpeg")
        first, n, last_pos = True, 0, None
        try:
            for pos, idx, frame in reader.frames(processor.step_s, 0.0, None):
                if pos > max_s:
                    break
                ts = meta.timestamp_at(pos)
                processor._frame(ts, pos, frame, first, meta, chain)
                first = False
                n += 1
                last_pos = pos
                processor.stats["frames"] += 1
        finally:
            reader.close()
        processor.finish_chain(chain, meta)
        result = {
            "frames": n,
            "coverage_duration_s": last_pos or max_s,
            "coverage_end_s": last_pos,
            "stage_diagnostics": dict(processor.stats),
        }
    else:
        result = processor.run_video(meta, chain)
        processor.finish_chain(chain, meta)
    wall = time.time() - wall0
    duration = float(result.get("coverage_duration_s") or result.get("coverage_end_s") or 0.0)
    realtime = (duration / wall) if wall > 0 and duration > 0 else 0.0

    with SessionLocal() as db:
        people = db.query(Activity).filter_by(job_id=job_id, activity_type="PERSON_DETECTED").all()
        interactions = db.query(Activity).filter_by(job_id=job_id, activity_type="INTERACTION").all()
        groups = db.query(Activity).filter_by(job_id=job_id, activity_type="GROUP_DISCUSSION").all()
        over_120 = [
            row for row in interactions + groups
            if (row.duration_s or 0) > 120
        ]
        annotated = sum(
            1 for row in people
            if load_cctv_image(db, activity_id=row.id, image_type="annotated") is not None
        )
        track_ids = sorted({int(row.track_id) for row in people if row.track_id is not None})

    print("\n=== RESULTS (real inference, not dummy) ===")
    print(f"1. Total person detection records: {len(people)}")
    print(f"2. Unique Tracking IDs: {len(track_ids)} -> {track_ids}")
    print(f"3. Standing-person samples: {processor.stats.get('standing_samples', 0)}")
    print(f"   Non-standing samples: {processor.stats.get('non_standing_samples', 0)}")
    print(f"   Person samples (all postures): {processor.stats.get('person_samples', 0)}")
    print(f"4. One-to-One interactions: {len(interactions)}")
    print(f"5. Group Discussions: {len(groups)}")
    print(f"6. Interactions exceeding 120s: {len(over_120)}")
    print(f"7. Evidence images with bounding boxes: {annotated}")
    print(f"\nProcessing wall time: {wall:.1f}s for {duration:.1f}s of video")
    print(f"Measured throughput: {realtime:.2f}x real-time")
    if realtime >= 2.0:
        print("2X speed: confirmed by this run")
    else:
        print("2X speed: NOT confirmed by this run (do not claim 2X)")
    print(f"stage_diagnostics: {result.get('stage_diagnostics')}")


if __name__ == "__main__":
    main()
