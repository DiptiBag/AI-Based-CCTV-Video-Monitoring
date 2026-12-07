"""Final verification for Job #7: counts, evidence files, and seated false-positive checks."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2

from app.db import Activity, JobVideo, SessionLocal, VideoJob
from app.pipeline.store import abs_evidence


def main() -> None:
    with SessionLocal() as db:
        job = db.get(VideoJob, 7)
        if job is None:
            raise SystemExit("Job #7 missing")
        print(f"status={job.status} progress={job.progress:.3f} done={job.done_videos}/{job.total_videos} failed={job.failed_videos}")
        print(f"tracked_people={(job.params or {}).get('tracked_people_count')}")
        for video in db.query(JobVideo).filter_by(job_id=7).order_by(JobVideo.sort_key):
            print(
                f"  chunk{video.sort_key} status={video.status} frames={video.frames_processed} "
                f"progress={video.progress:.3f} resume={video.resume_s:.1f}"
            )
        acts = db.query(Activity).filter_by(job_id=7).order_by(Activity.video_start_s, Activity.id).all()
        tracks = sorted({a.track_id for a in acts if a.track_id is not None})
        with_images = [a for a in acts if a.original_path and a.annotated_path]
        missing = [a for a in acts if not (a.original_path and a.annotated_path)]
        face_ok = [a for a in acts if a.face_status in ("available", "low_quality")]
        print(f"events={len(acts)} types={dict(Counter(a.activity_type for a in acts))}")
        print(f"qualifying_tracks={len(tracks)} tracks={tracks}")
        print(f"images_complete={len(with_images)} missing_images={len(missing)} face_captures={len(face_ok)}")
        bad_files = []
        for a in acts:
            for label, rel_path in (("orig", a.original_path), ("ann", a.annotated_path), ("face", a.face_path)):
                if not rel_path:
                    continue
                path = abs_evidence(rel_path)
                if path is None or not Path(path).is_file():
                    bad_files.append((a.id, label, rel_path))
                    continue
                if label in ("orig", "ann"):
                    img = cv2.imread(str(path))
                    if img is None:
                        bad_files.append((a.id, f"{label}_unreadable", rel_path))
                    elif label == "ann":
                        red = ((img[..., 2] > 200) & (img[..., 1] < 60) & (img[..., 0] < 60)).sum()
                        if red < 20:
                            bad_files.append((a.id, "ann_no_red_box", rel_path))
        print(f"bad_files={len(bad_files)}")
        for item in bad_files[:12]:
            print("  BAD", item)
        print("--- events ---")
        for a in acts:
            fq = a.frame_quality if isinstance(a.frame_quality, dict) else {}
            print(
                f"id={a.id} type={a.activity_type} track={a.track_id} "
                f"start={a.video_start_s:.1f}s dur={a.duration_s:.1f}s "
                f"face={a.face_status} face_score={fq.get('face_score')} "
                f"orig={bool(a.original_path)} ann={bool(a.annotated_path)}"
            )


if __name__ == "__main__":
    main()
