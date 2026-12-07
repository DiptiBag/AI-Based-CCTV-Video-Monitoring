from collections import Counter
from app.db import Activity, JobVideo, SessionLocal, VideoJob

db = SessionLocal()
j = db.get(VideoJob, 7)
print(f"status={j.status} progress={j.progress:.3f} done={j.done_videos} failed={j.failed_videos}")
for v in db.query(JobVideo).filter_by(job_id=7).order_by(JobVideo.sort_key):
    print(f"  chunk{v.sort_key} {v.status} frames={v.frames_processed} progress={v.progress:.3f} resume={v.resume_s:.1f}")
acts = db.query(Activity).filter_by(job_id=7).all()
print("events", len(acts), dict(Counter(a.activity_type for a in acts)))
print("tracks", len({a.track_id for a in acts if a.track_id is not None}), "images", sum(1 for a in acts if a.original_path and a.annotated_path))
shorts = [a for a in acts if (a.duration_s or 0) <= 120]
print("under_or_eq_120", len(shorts), "over_120", len(acts) - len(shorts))
for a in sorted(acts, key=lambda row: row.video_start_s or 0)[:8]:
    print(f"  {a.activity_type} track={a.track_id} dur={a.duration_s:.1f}s start={a.video_start_s}")
print("tracked_people", (j.params or {}).get("tracked_people_count"))
db.close()
