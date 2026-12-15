"""Full Job #7 verification: chunk coverage, employee-wise details, image counts."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import cv2

from app.db import Activity, JobVideo, SessionLocal, VideoJob
from app.pipeline.store import abs_evidence


def main() -> None:
    with SessionLocal() as db:
        job = db.get(VideoJob, 7)
        videos = db.query(JobVideo).filter_by(job_id=7).order_by(JobVideo.sort_key).all()
        acts = db.query(Activity).filter_by(job_id=7).order_by(Activity.video_start_s, Activity.id).all()
        print(f"status={job.status} progress={job.progress:.3f} failed={job.failed_videos}")
        print(f"tracked_people={(job.params or {}).get('tracked_people_count')}")
        print(f"chunks={len(videos)}")
        failed_ranges = []
        covered = []
        for v in videos:
            start = float(v.source_start_offset_s or 0.0)
            dur = float(v.duration_s or 0.0)
            end = start + dur
            print(
                f"  chunk{v.sort_key} status={v.status} frames={v.frames_processed} "
                f"range={start:.1f}-{end:.1f}s progress={v.progress:.3f} err={v.error}"
            )
            if v.status == "failed":
                failed_ranges.append((start, end, v.error))
            elif v.status == "done":
                covered.append((start, end))
            elif v.resume_s and v.resume_s + 1 < dur:
                failed_ranges.append((start + float(v.resume_s), end, "incomplete"))
        tracks = sorted({a.track_id for a in acts if a.track_id is not None})
        orig_ok = ann_ok = 0
        bad = []
        for a in acts:
            op = abs_evidence(a.original_path) if a.original_path else None
            ap = abs_evidence(a.annotated_path) if a.annotated_path else None
            if op and Path(op).is_file() and cv2.imread(str(op)) is not None:
                orig_ok += 1
            else:
                bad.append((a.id, "original"))
            if ap and Path(ap).is_file():
                img = cv2.imread(str(ap))
                if img is None:
                    bad.append((a.id, "annotated_unreadable"))
                else:
                    red = ((img[..., 2] > 200) & (img[..., 1] < 60) & (img[..., 0] < 60)).sum()
                    if red < 20:
                        bad.append((a.id, "annotated_no_red"))
                    else:
                        ann_ok += 1
            else:
                bad.append((a.id, "annotated"))
        print(f"events={len(acts)} types={dict(Counter(a.activity_type for a in acts))}")
        print(f"qualifying_employees={len(tracks)} tracks={tracks}")
        print(f"original_images={orig_ok} annotated_images={ann_ok} bad={bad[:10]}")
        by_track = defaultdict(list)
        for a in acts:
            by_track[a.track_id].append(a)
        print("--- employee-wise ---")
        for track_id in tracks:
            rows = by_track[track_id]
            for a in rows:
                print(
                    f"  Person {track_id}: {a.activity_type} "
                    f"start={a.video_start_s:.1f}s dur={a.duration_s:.1f}s "
                    f"face={a.face_status} orig={bool(a.original_path)} ann={bool(a.annotated_path)}"
                )
        # Gap analysis across covered ranges vs activity starts
        if covered and acts:
            starts = sorted(float(a.video_start_s or 0.0) for a in acts)
            print("--- activity timeline (s) ---")
            print(" ", ", ".join(f"{s:.0f}" for s in starts))
        print("failed_or_missed_ranges", failed_ranges or "none")


if __name__ == "__main__":
    main()
