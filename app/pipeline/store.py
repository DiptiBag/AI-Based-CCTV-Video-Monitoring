"""Database + file helpers shared by the processor, the API and the reports."""
from __future__ import annotations

import hashlib
import logging
import mimetypes
import shutil
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from ..analytics.breaks import session_breaks
from ..analytics.schedule import WorkSchedule
from ..config import settings
from ..db import (
    Activity, BreakSummary, CCTVImage, Employee, EmployeeRecognition, ImageBlob, JobVideo,
    SessionLocal, UnlinkedCCTVImage,
)

log = logging.getLogger(__name__)
EVIDENCE_COLS = ("original_path", "annotated_path", "face_path", "face_enhanced_path")


def evidence_dir_for(day: date, camera: str | None) -> Path:
    d = settings.evidence_dir / day.isoformat() / (camera or "CAM")
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_jpeg(path: Path, img: np.ndarray, quality: int = 92) -> None:
    path.write_bytes(encode_jpeg(img, quality))


def encode_jpeg(img: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError("JPEG encode failed")
    return buf.tobytes()


def store_cctv_image(
    db: Session,
    *,
    image_type: str,
    filename: str,
    content: bytes,
    captured_at: datetime,
    activity: Activity | None = None,
    recognition: EmployeeRecognition | None = None,
) -> str:
    if (activity is None) == (recognition is None):
        raise ValueError("exactly one activity or recognition owner is required")
    if activity is not None:
        if activity.id is None:
            db.flush()
        owner_id = activity.id
        job_id, employee_id = activity.job_id, activity.employee_id
        owner_column, owner_id_value = "activity_id", owner_id
    else:
        if recognition.id is None:
            db.flush()
        owner_id = recognition.id
        job_id, employee_id = recognition.job_id, recognition.employee_id
        owner_column, owner_id_value = "recognition_id", owner_id
    if owner_id_value is None:
        raise ValueError("image owner must have a persisted ID")

    digest = hashlib.sha256(content).hexdigest()
    dialect = db.get_bind().dialect.name
    if dialect == "postgresql":
        insert = pg_insert
    elif dialect == "sqlite":
        insert = sqlite_insert
    else:
        raise RuntimeError(f"image storage is unsupported for database dialect {dialect!r}")

    db.execute(insert(ImageBlob).values(
        sha256=digest, image_data=content, size_bytes=len(content), created_at=datetime.now(),
    ).on_conflict_do_nothing(index_elements=[ImageBlob.sha256]))
    mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    values = {
        owner_column: owner_id_value,
        "job_id": job_id,
        "employee_id": employee_id,
        "image_type": image_type,
        "filename": Path(filename).name,
        "mime_type": mime_type,
        "captured_at": captured_at,
        "sha256": digest,
        "created_at": datetime.now(),
    }
    db.execute(insert(CCTVImage).values(**values).on_conflict_do_update(
        index_elements=[owner_column, "image_type"],
        set_={key: value for key, value in values.items() if key != owner_column},
    ))
    return digest


def store_unlinked_cctv_image(
    db: Session,
    *,
    source_path: str,
    image_type: str,
    filename: str,
    content: bytes,
) -> str:
    digest = hashlib.sha256(content).hexdigest()
    dialect = db.get_bind().dialect.name
    if dialect == "postgresql":
        insert = pg_insert
    elif dialect == "sqlite":
        insert = sqlite_insert
    else:
        raise RuntimeError(f"image storage is unsupported for database dialect {dialect!r}")

    db.execute(insert(ImageBlob).values(
        sha256=digest, image_data=content, size_bytes=len(content), created_at=datetime.now(),
    ).on_conflict_do_nothing(index_elements=[ImageBlob.sha256]))
    values = {
        "source_path": source_path,
        "filename": Path(filename).name,
        "mime_type": mimetypes.guess_type(filename)[0] or "application/octet-stream",
        "image_type": image_type,
        "sha256": digest,
        "created_at": datetime.now(),
    }
    db.execute(insert(UnlinkedCCTVImage).values(**values).on_conflict_do_update(
        index_elements=[UnlinkedCCTVImage.source_path],
        set_={key: value for key, value in values.items() if key != "source_path"},
    ))
    return digest


def load_cctv_image(db: Session, *, activity_id: int | None = None,
                    recognition_id: int | None = None, image_type: str) -> tuple[bytes, str, str] | None:
    if (activity_id is None) == (recognition_id is None):
        raise ValueError("exactly one activity or recognition ID is required")
    owner_column = CCTVImage.activity_id if activity_id is not None else CCTVImage.recognition_id
    owner_id = activity_id if activity_id is not None else recognition_id
    result = db.execute(
        select(ImageBlob.image_data, CCTVImage.mime_type, CCTVImage.filename)
        .join(ImageBlob, ImageBlob.sha256 == CCTVImage.sha256)
        .where(owner_column == owner_id, CCTVImage.image_type == image_type)
    ).first()
    return tuple(result) if result else None


def fetch_cctv_image(*, activity_id: int | None = None, recognition_id: int | None = None,
                     image_type: str) -> tuple[bytes, str, str] | None:
    with SessionLocal() as db:
        return load_cctv_image(
            db, activity_id=activity_id, recognition_id=recognition_id, image_type=image_type,
        )


def activity_image_types(db: Session, activity_ids: list[int]) -> dict[int, set[str]]:
    if not activity_ids:
        return {}
    rows = db.query(CCTVImage.activity_id, CCTVImage.image_type).filter(
        CCTVImage.activity_id.in_(activity_ids)
    ).all()
    result: dict[int, set[str]] = defaultdict(set)
    for activity_id, image_type in rows:
        result[activity_id].add(image_type)
    return result


def copy_activity_images(db: Session, source: Activity, destination: Activity) -> None:
    if destination.id is None:
        db.flush()
    rows = db.query(CCTVImage.image_type, CCTVImage.filename, CCTVImage.mime_type,
                    CCTVImage.captured_at, CCTVImage.sha256).filter_by(activity_id=source.id).all()
    for image_type, filename, mime_type, captured_at, digest in rows:
        db.add(CCTVImage(
            activity_id=destination.id, job_id=destination.job_id, employee_id=destination.employee_id,
            image_type=image_type, filename=filename, mime_type=mime_type, captured_at=captured_at,
            sha256=digest,
        ))


def read_image(path: str | Path) -> Optional[np.ndarray]:
    try:
        return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def rel(path: Path | str) -> str:
    """Store evidence paths relative to EVIDENCE_DIR so the data folder can be moved."""
    try:
        return str(Path(path).resolve().relative_to(settings.evidence_dir.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def abs_evidence(relpath: str | None) -> Optional[Path]:
    if not relpath:
        return None
    p = (settings.evidence_dir / relpath).resolve()
    try:
        p.relative_to(settings.evidence_dir.resolve())
    except ValueError:
        return None
    return p if p.exists() else None


def abs_processed(relpath: str | None) -> Optional[Path]:
    if not relpath:
        return None
    root = (settings.data_dir / "processed_videos").resolve()
    p = (settings.data_dir / relpath).resolve()
    try:
        p.relative_to(root)
    except ValueError:
        return None
    return p if p.is_file() else None


def purge_video_activities(db: Session, video_path: str, job_id: int) -> int:
    """Clear only this job's prior output when retrying a video, preserving other jobs' history."""
    rows = db.query(Activity).filter(Activity.job_id == job_id, Activity.video_path == video_path,
                                     Activity.activity_type != "EXCESS_BREAK").all()
    for r in rows:
        for c in EVIDENCE_COLS:
            p = abs_evidence(getattr(r, c))
            if p:
                p.unlink(missing_ok=True)
        db.delete(r)
    recognitions = db.query(EmployeeRecognition).filter_by(job_id=job_id, video_path=video_path).all()
    for recognition in recognitions:
        p = abs_evidence(recognition.evidence_path)
        if p:
            p.unlink(missing_ok=True)
        db.delete(recognition)
    videos = db.query(JobVideo).filter_by(job_id=job_id, path=video_path).all()
    for video in videos:
        p = abs_processed(video.processed_path)
        if p:
            p.unlink(missing_ok=True)
        video.processed_path = None
    db.commit()
    return len(rows) + len(recognitions)


def recompute_breaks(db: Session, day: date) -> dict:
    """Derive per-session break totals and EXCESS_BREAK violations from the day's LEFT_SEAT intervals.
    Union of intervals per employee (two cameras seeing the same absence count once); lunch is never counted."""
    sched = WorkSchedule.from_settings()
    # remove derived rows first (they own no files: evidence paths are shared with the LEFT_SEAT row)
    db.query(Activity).filter(Activity.report_date == day, Activity.activity_type == "EXCESS_BREAK").delete()
    db.query(BreakSummary).filter(BreakSummary.report_date == day).delete()
    db.flush()
    left = db.query(Activity).filter(Activity.report_date == day, Activity.activity_type == "LEFT_SEAT") \
        .order_by(Activity.start_time).all()
    per: dict[str, list[Activity]] = defaultdict(list)
    tracked: dict[tuple[int | None, str | None, int], list[Activity]] = defaultdict(list)
    for r in left:
        if r.employee_id:
            per[r.employee_id].append(r)
        elif r.track_id is not None:
            tracked[(r.job_id, r.camera_id, r.track_id)].append(r)
    emps = {e.employee_id: e for e in db.query(Employee).filter(Employee.employee_id.in_(list(per))).all()} if per else {}
    n_viol = 0
    for emp, rows in per.items():
        ivs = [(r.start_time, r.end_time or (r.start_time + timedelta(seconds=r.duration_s))) for r in rows]
        for name, sb in session_breaks(ivs, sched).items():
            if sb.taken_s <= 0:
                continue
            db.add(BreakSummary(report_date=day, employee_id=emp, session=name, allowed_s=sb.allowed_s,
                                taken_s=sb.taken_s, excess_s=sb.excess_s))
            if sb.excess_s > 0:
                src = next((r for r in rows if r.start_time <= sb.exceeded_at <= (r.end_time or r.start_time) + timedelta(seconds=1)), rows[0])
                grp = src.department_group
                derived = Activity(
                    job_id=src.job_id, video_path=None, camera_id=src.camera_id, employee_id=emp,
                    identity_status="confirmed", identity_source=src.identity_source,
                    identity_confidence=src.identity_confidence, activity_type="EXCESS_BREAK",
                    department_group=grp, is_violation=True, status="closed",
                    start_time=sb.exceeded_at, end_time=sb.last_end, trigger_time=sb.exceeded_at,
                    duration_s=sb.excess_s, excess_s=sb.excess_s, report_date=day, session=name,
                    bbox=src.bbox, original_path=src.original_path, annotated_path=src.annotated_path,
                    face_path=src.face_path, face_enhanced_path=src.face_enhanced_path,
                    face_enhancement=src.face_enhancement, face_enhancement_ai=src.face_enhancement_ai,
                    face_status=src.face_status, face_quality=src.face_quality,
                    face_quality_detail=src.face_quality_detail, face_source=src.face_source, face_time=src.face_time,
                    frame_quality=src.frame_quality,
                    notes=f"{name} break {sb.taken_s / 60:.1f} min vs {sb.allowed_s / 60:.0f} min allowed "
                          f"(excess {sb.excess_s / 60:.1f} min). Evidence shared with LEFT_SEAT #{src.id}.")
                db.add(derived)
                db.flush()
                copy_activity_images(db, src, derived)
                n_viol += 1
    for (_, _, track_id), rows in tracked.items():
        ivs = [(r.start_time, r.end_time or (r.start_time + timedelta(seconds=r.duration_s))) for r in rows]
        for name, sb in session_breaks(ivs, sched).items():
            if sb.excess_s <= 0:
                continue
            src = next((r for r in rows if r.start_time <= sb.exceeded_at <=
                        (r.end_time or r.start_time) + timedelta(seconds=1)), rows[0])
            derived = Activity(
                job_id=src.job_id, video_path=None, camera_id=src.camera_id, employee_id=None,
                candidate_employee_id=None, identity_status="tracked", identity_source="bytetrack",
                track_id=track_id, activity_type="EXCESS_BREAK", department_group=None,
                is_violation=True, status="closed", start_time=sb.exceeded_at, end_time=sb.last_end,
                trigger_time=sb.exceeded_at, duration_s=sb.excess_s, excess_s=sb.excess_s,
                report_date=day, session=name, bbox=src.bbox, original_path=src.original_path,
                annotated_path=src.annotated_path, face_path=None, face_enhanced_path=None,
                face_status="unavailable", frame_quality=src.frame_quality,
                notes=f"{name} break {sb.taken_s / 60:.1f} min vs {sb.allowed_s / 60:.0f} min allowed "
                      f"(excess {sb.excess_s / 60:.1f} min). Evidence shared with LEFT_SEAT #{src.id}.")
            db.add(derived)
            db.flush()
            copy_activity_images(db, src, derived)
            n_viol += 1
    db.commit()
    return {"employees": len(per), "tracked_people": len(tracked), "excess_violations": n_viol}
