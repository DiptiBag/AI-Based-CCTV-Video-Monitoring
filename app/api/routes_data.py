"""Employees, activities, evidence images, dashboard overview."""
from __future__ import annotations

import tempfile
from datetime import date
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel
from sqlalchemy import and_, exists, func, not_, or_, tuple_

from ..analytics.durations import activity_duration_s, activity_duration_sql, duration_greater_than_sql
from ..analytics.engine import (
    PERSON_DETECTED, QUALIFYING_ACTIVITY_TYPES, QUALIFYING_LIMIT_S, activity_qualifies,
)
from ..auth import Auth
from ..config import department_group, settings
from ..db import Activity, CCTVImage, Employee, EmployeeFace, EmployeeRecognition, JobVideo, SessionLocal, VideoJob
from ..pipeline.store import activity_image_types, load_cctv_image
from ..reports.builder import participant_count, participant_details
from ..video.timeparse import VIDEO_RELATIVE_EPOCH, format_video_time

router = APIRouter(prefix="/api")


def _person_label(track_id: int) -> str:
    return f"Person U{abs(track_id)}" if track_id < 0 else f"Person {track_id}"


def _is_qualifying_violation(a: Activity, duration_s: float | None = None) -> bool:
    if not a.is_violation or a.activity_type not in QUALIFYING_ACTIVITY_TYPES:
        return False
    duration = duration_s if duration_s is not None else activity_duration_s(
        a.start_time, a.end_time, a.trigger_time, a.duration_s)
    return activity_qualifies(a.activity_type, duration)


def _qualifying_activity_filter(db):
    duration = activity_duration_sql(
        Activity.start_time, Activity.end_time, Activity.trigger_time, Activity.duration_s,
        db.get_bind().dialect.name,
    )
    return and_(
        Activity.activity_type.in_(QUALIFYING_ACTIVITY_TYPES),
        Activity.is_violation.is_(True),
        duration_greater_than_sql(duration, QUALIFYING_LIMIT_S, db.get_bind().dialect.name),
    )


# ------------------------------------------------------------------ employees
class EmployeeIn(BaseModel):
    employee_id: str
    name: str
    department: str
    designation: str = ""
    team_leader: str = ""
    seat_camera: str | None = None
    seat_polygon: list[list[float]] | None = None


@router.get("/employees")
def employees(user: str = Auth):
    with SessionLocal() as db:
        faces = dict(db.query(EmployeeFace.employee_id, func.count(EmployeeFace.id)).group_by(EmployeeFace.employee_id).all())
        return [{"employee_id": e.employee_id, "name": e.name, "department": e.department, "group": department_group(e.department),
                 "designation": e.designation, "team_leader": e.team_leader, "seat_camera": e.seat_camera,
                 "has_seat": bool(e.seat_polygon), "reference_faces": faces.get(e.employee_id, 0), "active": e.active}
                for e in db.query(Employee).order_by(Employee.employee_id).all()]


@router.post("/employees")
def upsert_employee(body: EmployeeIn, user: str = Auth):
    with SessionLocal() as db:
        e = db.get(Employee, body.employee_id) or Employee(employee_id=body.employee_id, name=body.name, department=body.department)
        for k, v in body.model_dump().items():
            setattr(e, k, v)
        db.add(e)
        db.commit()
    return {"ok": True}


@router.post("/employees/{employee_id}/faces")
async def add_reference_face(employee_id: str, file: UploadFile = File(...), user: str = Auth):
    """Reference photo upload (employee photos only - CCTV videos are never uploaded)."""
    from ..pipeline.identity import enroll_image
    from ..vision.faces import FaceEngine
    with SessionLocal() as db:
        if db.get(Employee, employee_id) is None:
            raise HTTPException(404, "unknown employee")
        d = settings.reference_faces_dir / employee_id
        d.mkdir(parents=True, exist_ok=True)
        dest = d / Path(file.filename or "ref.jpg").name
        dest.write_bytes(await file.read())
        try:
            ok, msg = enroll_image(db, FaceEngine(), employee_id, dest)
        except FileNotFoundError as e:
            raise HTTPException(503, str(e))
        db.commit()
    if not ok:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, msg)
    return {"ok": True, "message": msg}


@router.post("/employees/reindex")
def reindex_faces(user: str = Auth):
    from ..pipeline.identity import enroll_directory
    from ..vision.faces import FaceEngine
    try:
        fe = FaceEngine()
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    with SessionLocal() as db:
        return enroll_directory(db, fe)


# ------------------------------------------------------------------ activities
def _verified_job_video_exists():
    return exists().where(
        JobVideo.job_id == Activity.job_id,
        JobVideo.path == Activity.video_path,
        JobVideo.time_source.in_(("overlay", "metadata")),
    )


def _inferred_job_video_exists():
    return exists().where(
        JobVideo.job_id == Activity.job_id,
        JobVideo.path == Activity.video_path,
        JobVideo.time_source == "inferred",
    )


def _recording_date_video_exists(day: date):
    return exists().where(
        JobVideo.job_id == Activity.job_id,
        JobVideo.path == Activity.video_path,
        JobVideo.recording_date == day,
    )


def _manual_recording_date_exists():
    return exists().where(
        JobVideo.job_id == Activity.job_id,
        JobVideo.path == Activity.video_path,
        JobVideo.recording_date_source == "manual",
    )


def _activity_day_filter(day: date, timestamp_mode: str | None = None):
    if timestamp_mode == "verified_camera":
        return and_(
            Activity.timestamp_mode == "verified_camera",
            Activity.report_date == day,
            _verified_job_video_exists(),
        )
    if timestamp_mode == "video_relative":
        return and_(
            Activity.timestamp_mode == "video_relative",
            _recording_date_video_exists(day),
        )
    return or_(
        and_(
            Activity.timestamp_mode == "verified_camera",
            Activity.report_date == day,
            _verified_job_video_exists(),
            not_(_manual_recording_date_exists()),
        ),
        and_(
            Activity.timestamp_mode == "verified_camera",
            Activity.report_date == day,
            _inferred_job_video_exists(),
            not_(_manual_recording_date_exists()),
        ),
        _recording_date_video_exists(day),
    )


def _activity_video_metadata(db, activities: list[Activity]) -> dict[tuple[int, str], dict]:
    keys = {(a.job_id, a.video_path) for a in activities
            if a.job_id is not None and a.video_path}
    if not keys:
        return {}
    rows = (db.query(JobVideo.job_id, JobVideo.path, JobVideo.id, JobVideo.time_source,
                     JobVideo.recording_date, JobVideo.recording_date_source,
                     JobVideo.timestamp_verification)
            .filter(tuple_(JobVideo.job_id, JobVideo.path).in_(keys)).all())
    job_ids = {job_id for job_id, *_ in rows}
    jobs = {
        job.id: job
        for job in db.query(VideoJob).filter(VideoJob.id.in_(job_ids)).all()
    } if job_ids else {}
    out = {}
    for job_id, path, video_id, source, recording_date, recording_date_source, verification in rows:
        job = jobs.get(job_id)
        report = verification if isinstance(verification, dict) else {}
        footage_name = (
            report.get("original_filename")
            or (Path(path).name if path else None)
        )
        out[(job_id, path)] = {
            "video_id": video_id,
            "timestamp_source": source,
            "recording_date": recording_date.isoformat() if recording_date else None,
            "recording_date_source": recording_date_source,
            "footage_name": footage_name,
            "video_date": job.video_date.isoformat() if job and job.video_date else None,
            "floor": job.floor if job else None,
            "video_remarks": job.video_remarks if job else None,
        }
    return out


def _act(a: Activity, emp: Employee | None, video_metadata: dict | None = None,
         image_types: set[str] | None = None) -> dict:
    duration_s = activity_duration_s(a.start_time, a.end_time, a.trigger_time, a.duration_s)
    relative = a.timestamp_mode == "video_relative"
    timestamp_source = (video_metadata or {}).get("timestamp_source")
    recording_date = (video_metadata or {}).get("recording_date")
    recording_date_source = (video_metadata or {}).get("recording_date_source")
    available = image_types or set()
    evidence_available = {
        "original": "original" in available,
        "annotated": "annotated" in available,
        "face": "face" in available,
        "face_enhanced": "face_enhanced" in available,
    }
    return {
        "id": a.id, "job_id": a.job_id, "video_id": (video_metadata or {}).get("video_id"),
        "video_path": a.video_path,
        "video_reference": Path(a.video_path).name if a.video_path else None,
        "evidence_ref": f"EV-{a.id:06d}", "type": a.activity_type,
        "is_violation": _is_qualifying_violation(a, duration_s), "status": a.status,
        "employee_id": a.employee_id, "employee_name": emp.name if emp else None, "department": emp.department if emp else None,
        "person_id": _person_label(a.track_id) if a.track_id is not None and not a.employee_id else None,
        "track_id": a.track_id,
        "team_leader": emp.team_leader if emp else None, "group": a.department_group,
        "identity_status": a.identity_status, "identity_source": a.identity_source, "identity_confidence": a.identity_confidence,
        "candidate": a.candidate_employee_id, "camera": a.camera_id,
        "start_time": None if relative else a.start_time,
        "end_time": None if relative else a.end_time,
        "detection_time": None if relative else a.trigger_time,
        "start_video_time": format_video_time(a.video_start_s) if relative else None,
        "end_video_time": format_video_time(a.video_end_s) if relative else None,
        "detection_video_time": format_video_time(a.video_trigger_s) if relative else None,
        "timestamp_mode": a.timestamp_mode,
        "timestamp_source": "video_relative" if relative else timestamp_source,
        "timestamp_verified": not relative and timestamp_source in ("overlay", "metadata"),
        "recording_date": recording_date,
        "recording_date_source": recording_date_source,
        "footage_name": (video_metadata or {}).get("footage_name"),
        "video_date": (video_metadata or {}).get("video_date"),
        "floor": (video_metadata or {}).get("floor"),
        "video_remarks": (video_metadata or {}).get("video_remarks"),
        "timestamp_warning": (
            f"Calendar-based daily reports require verified CCTV time. This event uses video-relative time. Recording date is grouped by "
            f"{recording_date_source} and is not a verified CCTV timestamp."
            if relative and recording_date_source else
            "Calendar-based daily reports require verified CCTV time. This event uses video-relative time."
            if relative else
            "Event time is inferred from the preceding verified contiguous chunk, not directly OCR-verified here."
            if timestamp_source == "inferred" else None
        ),
        "duration_s": duration_s,
        "confidence": (
            a.frame_quality.get("detection_confidence")
            if isinstance(a.frame_quality, dict) else None
        ),
        "participants": [
            {
                **participant,
                "face_url": (
                    f"/api/evidence/{a.id}/{participant['face_image_type']}"
                    if participant.get("face_image_type") in available else None
                ),
            }
            for participant in participant_details(a)
        ],
        "participant_count": participant_count(a),
        "excess_s": a.excess_s, "session": a.session,
        "report_date": None if relative else a.report_date, "notes": a.notes,
        "bbox": a.bbox, "face_status": a.face_status, "face_quality": a.face_quality, "face_quality_detail": a.face_quality_detail,
        "face_source": a.face_source, "face_time": None if relative else a.face_time,
        "face_video_time": format_video_time(
            (a.face_time - VIDEO_RELATIVE_EPOCH).total_seconds()
        ) if relative and a.face_time else None,
        "face_enhancement": a.face_enhancement,
        "face_enhancement_ai": a.face_enhancement_ai, "frame_quality": a.frame_quality,
        "has": evidence_available,
        "evidence_urls": {
            kind: f"/api/evidence/{a.id}/{kind}" if available else None
            for kind, available in evidence_available.items()
        },
    }


def _activities_query(db, day: date | None = None, employee_id: str | None = None, type: str | None = None,
                      camera_id: str | None = None, track_id: int | None = None,
                      violations_only: bool = False, unidentified: bool = False, include_detections: bool = False,
                      exclude_detections: bool = False, qualifying_only: bool = False,
                      timestamp_mode: str | None = None, job_id: int | None = None):
    q = db.query(Activity, Employee).outerjoin(Employee, Employee.employee_id == Activity.employee_id)
    # Default: standing-interaction activities only (>600s). Person Detection is opt-in via
    # include_detections / type=PERSON_DETECTED so Activity Log and Detections stay separable.
    want_person_detections = (
        (include_detections and not qualifying_only and not violations_only)
        or type == PERSON_DETECTED
    )
    if type == PERSON_DETECTED:
        q = q.filter(Activity.activity_type == PERSON_DETECTED)
    elif want_person_detections:
        q = q.filter(or_(
            _qualifying_activity_filter(db),
            Activity.activity_type == PERSON_DETECTED,
        ))
    else:
        q = q.filter(_qualifying_activity_filter(db))
    if job_id is not None:
        q = q.filter(Activity.job_id == job_id)
    if timestamp_mode not in (None, "verified_camera", "video_relative"):
        raise HTTPException(422, "timestamp_mode must be verified_camera or video_relative")
    if timestamp_mode:
        q = q.filter(Activity.timestamp_mode == timestamp_mode)
        if timestamp_mode == "verified_camera":
            q = q.filter(_verified_job_video_exists())
    if day:
        q = q.filter(_activity_day_filter(day, timestamp_mode))
    if employee_id:
        q = q.filter(Activity.employee_id == employee_id)
    if camera_id:
        q = q.filter(Activity.camera_id == camera_id)
    if track_id is not None:
        q = q.filter(Activity.track_id == track_id)
    if type and type != PERSON_DETECTED:
        q = q.filter(Activity.activity_type == type)
    if unidentified:
        q = q.filter(Activity.employee_id.is_(None), Activity.track_id.is_(None))
    if exclude_detections:
        q = q.filter(Activity.activity_type != PERSON_DETECTED)
    return q.order_by(Activity.start_time.desc(), Activity.id.desc())


def _activity_items(db, rows) -> list[dict]:
    activities = [a for a, _ in rows]
    video_metadata = _activity_video_metadata(db, activities)
    images = activity_image_types(db, [a.id for a in activities])
    return [
        _act(a, e, video_metadata.get((a.job_id, a.video_path)), images.get(a.id, set()))
        for a, e in rows
    ]


def detection_items(db, day: date, job_id: int | None = None, timestamp_mode: str | None = None,
                    employee_id: str | None = None, camera_id: str | None = None,
                    type: str | None = None) -> list[dict]:
    """Every record the Detections page lists for these filters (all pages, same order)."""
    q = _activities_query(db, day=day, employee_id=employee_id, type=type, camera_id=camera_id,
                          include_detections=True, timestamp_mode=timestamp_mode, job_id=job_id)
    return _activity_items(db, q.all())


@router.get("/activities")
def activities(day: date | None = None, employee_id: str | None = None, type: str | None = None,
               camera_id: str | None = None, track_id: int | None = None,
               violations_only: bool = False, unidentified: bool = False, include_detections: bool = False,
               exclude_detections: bool = False, qualifying_only: bool = False,
               timestamp_mode: str | None = None, job_id: int | None = None,
               limit: int = 60, offset: int = 0, user: str = Auth):
    with SessionLocal() as db:
        q = _activities_query(
            db, day=day, employee_id=employee_id, type=type, camera_id=camera_id, track_id=track_id,
            violations_only=violations_only, unidentified=unidentified,
            include_detections=include_detections, exclude_detections=exclude_detections,
            qualifying_only=qualifying_only, timestamp_mode=timestamp_mode, job_id=job_id,
        )
        total = q.count()
        rows = q.offset(offset).limit(min(limit, 200)).all()
        return {"total": total, "items": _activity_items(db, rows)}


def _list_scope_filter(db, include_detections: bool = False):
    if include_detections:
        return or_(
            _qualifying_activity_filter(db),
            Activity.activity_type == PERSON_DETECTED,
        )
    return _qualifying_activity_filter(db)


@router.get("/activity-persons")
def activity_persons(day: date | None = None, timestamp_mode: str | None = None,
                     job_id: int | None = None, include_detections: bool = False,
                     user: str = Auth):
    with SessionLocal() as db:
        if timestamp_mode not in (None, "verified_camera", "video_relative"):
            raise HTTPException(422, "timestamp_mode must be verified_camera or video_relative")
        query = (db.query(Activity, Employee.name)
                 .outerjoin(Employee, Employee.employee_id == Activity.employee_id))
        query = query.filter(_list_scope_filter(db, include_detections))
        if job_id is not None:
            query = query.filter(Activity.job_id == job_id)
        if timestamp_mode:
            query = query.filter(Activity.timestamp_mode == timestamp_mode)
            if timestamp_mode == "verified_camera":
                query = query.filter(_verified_job_video_exists())
        if day:
            query = query.filter(_activity_day_filter(day, timestamp_mode))
        rows = query.order_by(Activity.employee_id, Activity.camera_id, Activity.track_id).all()
        rows = [
            (activity, name) for activity, name in rows
            if activity.activity_type == PERSON_DETECTED or _is_qualifying_violation(activity)
        ]
        people = {}
        for activity, name in rows:
            employee_id, camera, track_id = activity.employee_id, activity.camera_id, activity.track_id
            if employee_id:
                key = ("employee", employee_id)
                people[key] = {"employee_id": employee_id, "track_id": None, "camera": None,
                               "person_id": f"{employee_id} · {name}" if name else employee_id}
            elif track_id is not None:
                key = ("track", camera, track_id)
                people[key] = {"employee_id": None, "track_id": track_id, "camera": camera,
                               "person_id": _person_label(track_id)}
            else:
                key = ("unknown",)
                people[key] = {"employee_id": None, "track_id": None, "camera": None,
                               "person_id": "Unknown"}
        return sorted(people.values(), key=lambda p: (p["person_id"].casefold(), p["camera"] or ""))


@router.get("/activity-types")
def activity_types(day: date | None = None, timestamp_mode: str | None = None,
                   job_id: int | None = None, include_detections: bool = False,
                   user: str = Auth):
    with SessionLocal() as db:
        if timestamp_mode not in (None, "verified_camera", "video_relative"):
            raise HTTPException(422, "timestamp_mode must be verified_camera or video_relative")
        mode = timestamp_mode or "all"
        query = db.query(Activity).filter(_list_scope_filter(db, include_detections))
        if job_id is not None:
            query = query.filter(Activity.job_id == job_id)
        if mode != "all":
            query = query.filter(Activity.timestamp_mode == mode)
        if mode == "verified_camera":
            query = query.filter(_verified_job_video_exists())
        if day:
            query = query.filter(_activity_day_filter(day, None if mode == "all" else mode))
        rows = query.order_by(Activity.activity_type).all()
        return sorted({
            row.activity_type for row in rows
            if row.activity_type == PERSON_DETECTED or _is_qualifying_violation(row)
        })


@router.get("/activity-cameras")
def activity_cameras(day: date | None = None, timestamp_mode: str | None = None,
                     job_id: int | None = None, include_detections: bool = False,
                     user: str = Auth):
    with SessionLocal() as db:
        if timestamp_mode not in (None, "verified_camera", "video_relative"):
            raise HTTPException(422, "timestamp_mode must be verified_camera or video_relative")
        mode = timestamp_mode or "all"
        query = db.query(Activity).filter(
            Activity.camera_id.isnot(None),
            _list_scope_filter(db, include_detections),
        )
        if job_id is not None:
            query = query.filter(Activity.job_id == job_id)
        if mode != "all":
            query = query.filter(Activity.timestamp_mode == mode)
        if mode == "verified_camera":
            query = query.filter(_verified_job_video_exists())
        if day:
            query = query.filter(_activity_day_filter(day, None if mode == "all" else mode))
        rows = query.all()
        return sorted({
            row.camera_id for row in rows
            if row.camera_id and (
                row.activity_type == PERSON_DETECTED or _is_qualifying_violation(row)
            )
        })


@router.get("/activities/{aid}")
def activity(aid: int, user: str = Auth):
    with SessionLocal() as db:
        a = db.get(Activity, aid)
        if not a:
            raise HTTPException(404, "not found")
        video_metadata = _activity_video_metadata(db, [a])
        image_types = activity_image_types(db, [a.id]).get(a.id, set())
        return _act(a, db.get(Employee, a.employee_id) if a.employee_id else None,
                    video_metadata.get((a.job_id, a.video_path)), image_types)


@router.get("/evidence/{aid}/{kind}")
def evidence(aid: int, kind: str, user: str = Auth):
    participant_face = kind.startswith("face_t") and kind[6:].lstrip("-").isdigit()
    if kind not in {"original", "annotated", "face", "face_enhanced"} and not participant_face:
        raise HTTPException(404, "unknown evidence kind")
    with SessionLocal() as db:
        image = load_cctv_image(db, activity_id=aid, image_type=kind)
    if image is None:
        raise HTTPException(404, "image not available")
    content, mime_type, filename = image
    return Response(content, media_type=mime_type, headers={
        "Cache-Control": "private, max-age=300",
        "Content-Disposition": f'inline; filename="{filename}"',
    })


@router.get("/recognitions/{recognition_id}/evidence")
def recognition_evidence(recognition_id: int, user: str = Auth):
    with SessionLocal() as db:
        image = load_cctv_image(db, recognition_id=recognition_id, image_type="recognition")
    if image is None:
        raise HTTPException(404, "recognition evidence not available")
    content, mime_type, filename = image
    return Response(content, media_type=mime_type, headers={
        "Cache-Control": "private, max-age=300",
        "Content-Disposition": f'inline; filename="{filename}"',
    })


# ------------------------------------------------------------------ dashboard
@router.get("/dashboard/overview")
def overview(day: date | None = None, job_id: int | None = None, user: str = Auth):
    with SessionLocal() as db:
        if day is None:
            candidate_query = db.query(Activity).filter(
                Activity.timestamp_mode == "verified_camera",
                _verified_job_video_exists(),
                Activity.activity_type.in_(QUALIFYING_ACTIVITY_TYPES), Activity.is_violation.is_(True))
            if job_id is not None:
                candidate_query = candidate_query.filter(Activity.job_id == job_id)
            candidates = candidate_query.order_by(Activity.report_date.desc(), Activity.id.desc()).all()
            day = next((a.report_date for a in candidates if _is_qualifying_violation(a)), date.today())
        day_filter = _activity_day_filter(day)
        if job_id is not None:
            day_filter = and_(day_filter, Activity.job_id == job_id)
        candidates = db.query(Activity).filter(
            day_filter,
            Activity.activity_type.in_(QUALIFYING_ACTIVITY_TYPES),
            Activity.is_violation.is_(True)).all()
        qualifying = [a for a in candidates if _is_qualifying_violation(a)]
        qualifying_ids = [a.id for a in qualifying]
        base = db.query(Activity).filter(Activity.id.in_(qualifying_ids))
        qualifying_filter = Activity.id.in_(qualifying_ids)
        detection_records = len(qualifying)
        persons_detected = len({
            (activity.job_id, activity.camera_id, activity.track_id)
            for activity in qualifying if activity.track_id is not None
        })
        by_type = dict(base.with_entities(Activity.activity_type, func.count(Activity.id))
                       .group_by(Activity.activity_type).all())
        recent = (db.query(Activity, Employee).outerjoin(Employee, Employee.employee_id == Activity.employee_id)
                  .filter(qualifying_filter, exists().where(
                      CCTVImage.activity_id == Activity.id, CCTVImage.image_type == "annotated"
                  ))
                  .order_by(Activity.trigger_time.desc(), Activity.id.desc()).limit(8).all())
        recent_video_metadata = _activity_video_metadata(db, [a for a, _ in recent])
        top = (db.query(Activity.employee_id, func.count(Activity.id)).filter(
                   qualifying_filter, Activity.employee_id.isnot(None))
               .group_by(Activity.employee_id).order_by(func.count(Activity.id).desc()).limit(5).all())
        names = {e.employee_id: e.name for e in db.query(Employee).all()}
        active_jobs_query = db.query(VideoJob).filter(VideoJob.status.in_(("running", "queued")))
        if job_id is not None:
            active_jobs_query = active_jobs_query.filter(VideoJob.id == job_id)
        active_jobs = active_jobs_query.order_by(VideoJob.created_at.desc()).all()
        employee_activity = (db.query(Activity.employee_id, func.count(Activity.id))
                             .filter(qualifying_filter, Activity.employee_id.isnot(None))
                             .group_by(Activity.employee_id).order_by(func.count(Activity.id).desc()).limit(10).all())
        person_activity = (db.query(Activity.job_id, Activity.camera_id, Activity.track_id,
                                    func.count(Activity.id), func.min(Activity.start_time), func.max(Activity.end_time))
                           .filter(qualifying_filter, Activity.track_id.isnot(None))
                           .group_by(Activity.job_id, Activity.camera_id, Activity.track_id)
                           .order_by(func.count(Activity.id).desc()).limit(10).all())
        persons_with_activity = (db.query(Activity.job_id, Activity.camera_id, Activity.track_id)
                                 .filter(qualifying_filter, Activity.track_id.isnot(None))
                                 .distinct().count())
        employees_detected = len({activity.employee_id for activity in qualifying if activity.employee_id})
        recent_activities = [a for a, _ in recent]
        recent_images = activity_image_types(db, [a.id for a in recent_activities])
        return {
            "date": day, "employees": db.query(Employee).filter(Employee.active.is_(True)).count(),
            # Distinct employees identified from processed qualifying footage (not the roster).
            "active_employees": employees_detected,
            "employees_detected": employees_detected,
            "persons_with_activity": persons_with_activity,
            "persons_detected": persons_detected,
            "detection_records": detection_records,
            "total_events": base.count(),
            "violations": base.count(),
            "violations_by_type": by_type,
            "unidentified": base.filter(Activity.employee_id.is_(None), Activity.track_id.is_(None)).count(),
            "faces_clear": base.filter(Activity.face_status == "available").count(),
            "faces_unclear": base.filter(Activity.face_status != "available").count(),
            "active_jobs": len(active_jobs),
            "processing_jobs": [{"id": j.id, "status": j.status, "progress": round(j.progress or 0, 4),
                                 "current_video": j.current_video, "done_videos": j.done_videos,
                                 "total_videos": j.total_videos} for j in active_jobs],
            "employee_summaries": [{"employee_id": eid, "name": names.get(eid, eid), "activities": count}
                                   for eid, count in employee_activity],
            "person_summaries": [{"person_id": _person_label(track_id), "camera": camera, "job_id": job_id,
                                  "records": count, "first_seen": first_seen, "last_seen": last_seen}
                                 for job_id, camera, track_id, count, first_seen, last_seen in person_activity],
            "top_employees": [{"employee_id": e, "name": names.get(e, e), "violations": n} for e, n in top],
            "recent": [
                _act(a, e, recent_video_metadata.get((a.job_id, a.video_path)), recent_images.get(a.id, set()))
                for a, e in recent
            ],
        }
