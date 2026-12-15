"""Re-crop native face evidence for Job #7 from each event's original frame (same track bbox only).

Does not invent faces. Clears AI-enhanced face copies. Prefer a later reprocess for subsequent-frame
frontal search; this upgrades crop quality for already-saved events immediately.
"""
from __future__ import annotations

from app.db import Activity, SessionLocal
from app.pipeline.store import abs_evidence, evidence_dir_for, read_image, rel, write_jpeg
from app.vision.faces import FaceEngine
from app.vision.quality import face_quality


def _person_roi(bbox: dict | None, shape) -> tuple[int, int, int, int]:
    H, W = shape[:2]
    if not bbox:
        return 0, 0, W, H
    x1 = max(0, int(bbox.get("x1", 0)))
    y1 = max(0, int(bbox.get("y1", 0)))
    x2 = min(W, int(bbox.get("x2", W)))
    y2 = min(H, int(bbox.get("y2", H)))
    # Expand toward the head area while staying inside this employee's box.
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    top = max(0, y1 - int(bh * 0.08))
    bottom = min(H, y1 + int(bh * 0.55))
    left = max(0, x1 - int(bw * 0.08))
    right = min(W, x2 + int(bw * 0.08))
    if right <= left or bottom <= top:
        return x1, y1, x2, y2
    return left, top, right, bottom


def main() -> None:
    faces = FaceEngine()
    with SessionLocal() as db:
        acts = db.query(Activity).filter_by(job_id=7).order_by(Activity.id).all()
        updated = 0
        for row in acts:
            row.face_enhanced_path = None
            row.face_enhancement = None
            row.face_enhancement_ai = False
            d = evidence_dir_for(row.report_date, row.camera_id)
            (d / f"{row.id}_face_enh.jpg").unlink(missing_ok=True)

            if not row.original_path:
                if not row.face_path:
                    row.face_status = "unavailable"
                print(f"id={row.id} track={row.track_id} skip_no_original status={row.face_status}")
                continue
            frame = read_image(abs_evidence(row.original_path))
            if frame is None:
                print(f"id={row.id} unreadable original")
                continue
            roi = _person_roi(row.bbox if isinstance(row.bbox, dict) else None, frame.shape)
            dets = [
                det for det in faces.detect(frame, roi)
                if row.bbox is None or (
                    float(row.bbox["x1"]) <= det.box[0] + det.box[2] / 2 <= float(row.bbox["x2"])
                    and float(row.bbox["y1"]) <= det.box[1] + det.box[3] / 2 <= float(row.bbox["y2"])
                )
            ]
            if not dets:
                if not row.face_path:
                    row.face_status = "unavailable"
                print(f"id={row.id} track={row.track_id} no_face_in_original status={row.face_status}")
                continue
            det = max(dets, key=lambda f: f.score * f.box[2])
            crop = FaceEngine.aligned_crop(frame, det, margin=0.7)
            q = face_quality(crop, det.score, det.box[2], det.lmk)
            if q["status"] == "unusable" and row.face_path:
                print(f"id={row.id} track={row.track_id} keep_existing unusable_new")
                continue
            write_jpeg(d / f"{row.id}_face.jpg", crop, 98)
            row.face_path = rel(d / f"{row.id}_face.jpg")
            row.face_quality = q["score"]
            row.face_quality_detail = {**q, "track_id": row.track_id, "source": "job7_original_refresh"}
            row.face_status = "available" if q["status"] == "good" else "low_quality"
            row.face_source = "event_original"
            updated += 1
            print(
                f"id={row.id} track={row.track_id} face={row.face_status} "
                f"score={q['score']:.3f} size={crop.shape[1]}x{crop.shape[0]}"
            )
        db.commit()
        print(f"updated_faces={updated} total_events={len(acts)}")


if __name__ == "__main__":
    main()
