"""Copy a sample of Job #7 annotated images for visual seated/standing review."""
from pathlib import Path
import shutil
import cv2
from app.db import Activity, SessionLocal
from app.pipeline.store import abs_evidence

OUT = Path(r"C:\Users\USER\Downloads\cctv_monitor\cctv_monitor\data\tmp_job7_verify2")
OUT.mkdir(parents=True, exist_ok=True)

with SessionLocal() as db:
    acts = db.query(Activity).filter_by(job_id=7).order_by(Activity.video_start_s).all()
    # sample: earliest, mid, late, longest, movement, departure
    picks = []
    picks.extend(acts[:3])
    picks.extend(acts[len(acts)//2:len(acts)//2+2])
    picks.extend(acts[-3:])
    longest = max(acts, key=lambda a: a.duration_s or 0)
    moves = [a for a in acts if a.activity_type != "STANDING_LONG"]
    picks.extend([longest] + moves[:4])
    seen = set()
    for a in picks:
        if a.id in seen:
            continue
        seen.add(a.id)
        src = abs_evidence(a.annotated_path)
        if not src:
            continue
        dest = OUT / f"{a.id}_t{a.track_id}_{a.activity_type}_{int(a.video_start_s or 0)}.jpg"
        shutil.copy2(src, dest)
        img = cv2.imread(str(dest))
        print(f"copied id={a.id} track={a.track_id} type={a.activity_type} start={a.video_start_s:.1f} shape={None if img is None else img.shape} -> {dest.name}")
