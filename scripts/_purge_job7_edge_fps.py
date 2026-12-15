"""Remove Job #7 activity rows whose stored boxes are edge-strip false positives.

Keeps distant-but-valid full-body detections. Does not delete evidence files.
"""
from __future__ import annotations

from app.db import Activity, SessionLocal
from app.pipeline.processor import VideoProcessor


def main() -> None:
    removed = []
    kept = 0
    with SessionLocal() as db:
        acts = db.query(Activity).filter_by(job_id=7).order_by(Activity.id).all()
        for a in acts:
            b = a.bbox if isinstance(a.bbox, dict) else None
            if not b or any(k not in b for k in ("x1", "y1", "x2", "y2", "w", "h")):
                kept += 1
                continue
            box = (b["x1"], b["y1"], b["x2"], b["y2"])
            if VideoProcessor._box_usable_for_activity(box, int(b["w"]), int(b["h"])):
                kept += 1
                continue
            removed.append((a.id, a.track_id, a.activity_type, round(a.video_start_s or 0, 1),
                            round(a.duration_s or 0, 1), box))
            db.delete(a)
        db.commit()
    print(f"kept={kept} removed={len(removed)}")
    for item in removed:
        print(" removed", item)


if __name__ == "__main__":
    main()
