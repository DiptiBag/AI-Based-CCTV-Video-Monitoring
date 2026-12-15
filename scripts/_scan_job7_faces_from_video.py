"""For each Job #7 event, scan nearby video frames for a clearer face near that track's bbox.

Faces are accepted only when the face center lies inside an expanded person box so crops stay
matched to the same ByteTrack subject. No AI face invention/enhancement.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.db import Activity, SessionLocal
from app.pipeline.store import evidence_dir_for, rel, write_jpeg
from app.vision.faces import FaceEngine
from app.vision.quality import face_quality


def _expand(box: dict, shape, scale: float = 1.6) -> tuple[int, int, int, int]:
    H, W = shape[:2]
    x1, y1, x2, y2 = float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = (x2 - x1) * scale, (y2 - y1) * scale
    return (
        max(0, int(cx - bw / 2)),
        max(0, int(cy - bh / 2)),
        min(W, int(cx + bw / 2)),
        min(H, int(cy + bh / 2)),
    )


def _score(q: dict) -> float:
    yaw = float(q.get("yaw_ratio", 1.0) or 1.0)
    frontal = max(0.0, 1.0 - yaw / 0.55)
    return float(q.get("score", 0.0)) * 2.0 + frontal + (1.0 if q.get("status") == "good" else 0.0)


def main() -> None:
    faces = FaceEngine()
    with SessionLocal() as db:
        acts = db.query(Activity).filter_by(job_id=7).order_by(Activity.id).all()
        by_video: dict[str, list[Activity]] = {}
        for row in acts:
            if row.video_path:
                by_video.setdefault(row.video_path, []).append(row)

        improved = 0
        for video_path, rows in by_video.items():
            path = Path(video_path)
            if not path.is_file():
                print("missing video", video_path)
                continue
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                print("cannot open", video_path)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 14.0
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            print(f"scanning {path.name} events={len(rows)} fps={fps:.2f} frames={frame_count}")

            for row in rows:
                if not isinstance(row.bbox, dict):
                    continue
                start_s = float(row.video_start_s or 0.0)
                # Prefer faces during and after the event for this same person location.
                end_s = float(row.video_end_s or row.video_trigger_s or start_s) + 90.0
                start_f = max(0, int((start_s - 5.0) * fps))
                end_f = min(frame_count - 1, int(end_s * fps))
                step = max(1, int(round(fps / 2.0)))  # ~2 samples/sec
                best = None
                best_score = -1.0
                for fidx in range(start_f, end_f + 1, step):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    roi = _expand(row.bbox, frame.shape, 1.8)
                    dets = []
                    for det in faces.detect(frame, roi):
                        fx = det.box[0] + det.box[2] / 2
                        fy = det.box[1] + det.box[3] / 2
                        if roi[0] <= fx <= roi[2] and roi[1] <= fy <= roi[3]:
                            dets.append(det)
                    if not dets:
                        continue
                    det = max(dets, key=lambda d: d.score * d.box[2])
                    crop = FaceEngine.aligned_crop(frame, det, margin=0.7)
                    q = face_quality(crop, det.score, det.box[2], det.lmk)
                    if q["status"] == "unusable":
                        continue
                    score = _score(q)
                    if score > best_score:
                        best_score = score
                        best = (crop, q, fidx / fps)
                d = evidence_dir_for(row.report_date, row.camera_id)
                row.face_enhanced_path = row.face_enhancement = None
                row.face_enhancement_ai = False
                (d / f"{row.id}_face_enh.jpg").unlink(missing_ok=True)
                if best is None:
                    if not row.face_path:
                        row.face_status = "unavailable"
                    print(f"id={row.id} track={row.track_id} no_face_in_scan status={row.face_status}")
                    continue
                crop, q, face_s = best
                prev = float(row.face_quality or 0.0)
                if row.face_path and prev >= float(q["score"]) and row.face_status == "available" and q["status"] != "good":
                    print(f"id={row.id} track={row.track_id} keep_existing score={prev:.3f}")
                    continue
                if row.face_path and prev > float(q["score"]) + 0.02:
                    print(f"id={row.id} track={row.track_id} keep_better_existing score={prev:.3f}>{q['score']:.3f}")
                    continue
                write_jpeg(d / f"{row.id}_face.jpg", crop, 98)
                row.face_path = rel(d / f"{row.id}_face.jpg")
                row.face_quality = q["score"]
                row.face_quality_detail = {**q, "track_id": row.track_id, "source": "job7_video_scan",
                                          "face_video_s": face_s}
                row.face_status = "available" if q["status"] == "good" else "low_quality"
                row.face_source = "track_video_scan"
                improved += 1
                print(
                    f"id={row.id} track={row.track_id} face={row.face_status} "
                    f"score={q['score']:.3f} at={face_s:.1f}s size={crop.shape[1]}x{crop.shape[0]}"
                )
            cap.release()
        db.commit()
        print(f"improved_faces={improved} total_events={len(acts)}")


if __name__ == "__main__":
    main()
