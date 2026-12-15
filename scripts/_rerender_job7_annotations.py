"""Regenerate Job #7 annotated evidence from stored originals (no re-detect)."""
from __future__ import annotations

from datetime import datetime, timedelta

from app.analytics.engine import STANDING, MOVEMENT, DEPARTURE, PHONE, INTERACTION, GROUP_DISCUSSION
from app.db import Activity, SessionLocal
from app.pipeline.processor import ACTIVITY_LABEL, VideoProcessor, _timestamp_label
from app.pipeline.store import abs_evidence, evidence_dir_for, read_image, rel, write_jpeg
from app.video.timeparse import VIDEO_RELATIVE_EPOCH


def main() -> None:
    proc = object.__new__(VideoProcessor)
    with SessionLocal() as db:
        acts = db.query(Activity).filter_by(job_id=7).order_by(Activity.id).all()
        for row in acts:
            if not row.original_path:
                print("skip", row.id, "no original")
                continue
            orig = read_image(abs_evidence(row.original_path))
            if orig is None:
                print("skip", row.id, "unreadable original")
                continue
            fq = row.frame_quality if isinstance(row.frame_quality, dict) else {}
            evidence_video_s = fq.get("evidence_video_s")
            evidence_time = fq.get("evidence_time")
            if evidence_time:
                captured_at = datetime.fromisoformat(evidence_time)
            elif evidence_video_s is not None:
                captured_at = VIDEO_RELATIVE_EPOCH + timedelta(seconds=float(evidence_video_s))
            else:
                captured_at = row.trigger_time or row.start_time
            employee = row.employee_id
            person_label = (
                f"{row.employee_id}" if employee
                else (f"Person U{abs(row.track_id)}" if row.track_id is not None and row.track_id < 0
                      else f"Person {row.track_id}" if row.track_id is not None else "Unknown")
            )
            d = evidence_dir_for(row.report_date, row.camera_id)
            participants = fq.get("participant_boxes") or []
            proc._annotate(
                row, orig, d, person_label, row.start_time, row.duration_s or 0.0,
                row.activity_type, row.identity_source or "bytetrack",
                captured_at, participants, row.trigger_time, row.timestamp_mode or "video_relative",
            )
            db.add(row)
            print("rerendered", row.id, "track", row.track_id, "->", row.annotated_path)
        db.commit()


if __name__ == "__main__":
    main()
