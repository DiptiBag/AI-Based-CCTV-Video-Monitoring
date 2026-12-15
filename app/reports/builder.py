"""Assemble the daily report data structure (employee-wise and team-leader-wise) from the database."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path

from sqlalchemy import and_, exists, not_, or_
from sqlalchemy.orm import Session

from ..analytics.breaks import merge_intervals, session_breaks
from ..analytics.durations import activity_duration_s
from ..analytics.engine import QUALIFYING_ACTIVITY_TYPES, activity_qualifies
from ..analytics.schedule import WorkSchedule
from ..config import department_group
from ..db import Activity, BreakSummary, CCTVImage, Employee, JobVideo, VideoJob
from ..video.timeparse import format_video_time
from .dates import recording_dates

TYPE_LABEL = {
    "STANDING_LONG": "Standing alone > 10 min",
    "MOVEMENT": "Walking / repeated movement > 2 min",
    "WORKSTATION_DEPARTURE": "Workstation departure > 2 min",
    "INTERACTION": "One-to-one interaction > 10 min",
    "GROUP_DISCUSSION": "Group Discussion (GD) > 10 min",
    "STANDING_PHONE_USAGE": "Standing phone usage > 2 min",
    "PERSON_DETECTED": "Person detected",
}

# Contiguous chunks may inherit camera time from a prior verified chunk.
_CAMERA_TIME_SOURCES = ("overlay", "metadata", "inferred")



def person_label(track_id: int) -> str:
    return f"Person U{abs(track_id)}" if track_id < 0 else f"Person {track_id}"


def hms(sec: float | None) -> str:
    if sec is None:
        return "N/A"
    if 0 < sec < 1:
        return "<1s"
    s = int(round(sec or 0))
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def participant_details(a: Activity) -> list[dict]:
    """Conversation participants (evidence-frame order) with each one's own face-image status."""
    quality = a.frame_quality if isinstance(a.frame_quality, dict) else {}
    faces = quality.get("participant_faces") or {}
    out = []
    for participant in quality.get("participant_boxes") or []:
        track_id = participant.get("track_id")
        face = faces.get(str(track_id)) if track_id is not None else None
        face = face or {}
        available = face.get("status") == "available" and bool(face.get("image_type"))
        out.append({
            **participant,
            "face_status": "available" if available else "unavailable",
            "face_image_type": face.get("image_type") if available else None,
            "face_view": face.get("view") if available else None,
            "face_quality": face.get("quality") if available else None,
        })
    return out


def participant_count(a: Activity) -> int:
    quality = a.frame_quality if isinstance(a.frame_quality, dict) else {}
    return max(
        int(quality.get("participant_count") or 0),
        len(quality.get("participant_members") or ()),
        len(quality.get("participant_boxes") or ()),
    )


def act_dict(a: Activity, video_id: int | None = None, recording_date: date | None = None,
             recording_date_source: str | None = None) -> dict:
    duration_s = activity_duration_s(a.start_time, a.end_time, a.trigger_time, a.duration_s)
    is_violation = (a.is_violation and a.activity_type in QUALIFYING_ACTIVITY_TYPES
                    and activity_qualifies(a.activity_type, duration_s))
    relative = a.timestamp_mode == "video_relative"
    return {
        "id": a.id, "video_id": video_id, "evidence_ref": f"EV-{a.id:06d}", "type": a.activity_type,
        "job_id": a.job_id, "video_path": a.video_path,
        "video_reference": Path(a.video_path).name if a.video_path else None,
        "recording_date": recording_date,
        "recording_date_source": recording_date_source,
        "timestamp_mode": a.timestamp_mode,
        "timestamp_verified": a.timestamp_mode == "verified_camera",
        "person_id": person_label(a.track_id) if a.track_id is not None and not a.employee_id else None,
        "track_id": a.track_id,
        "label": TYPE_LABEL.get(a.activity_type, a.activity_type),
        "is_violation": is_violation,
        "start": None if relative else a.start_time,
        "end": None if relative else a.end_time,
        "detection_time": None if relative else a.trigger_time,
        "start_video_time": format_video_time(a.video_start_s) if relative else None,
        "end_video_time": format_video_time(a.video_end_s) if relative else None,
        "detection_video_time": format_video_time(a.video_trigger_s) if relative else None,
        "duration_s": duration_s, "excess_s": a.excess_s,
        "confidence": (
            a.frame_quality.get("detection_confidence")
            if isinstance(a.frame_quality, dict) else None
        ),
        "participants": participant_details(a),
        "participant_count": participant_count(a),
        "session": a.session, "camera": a.camera_id, "identity_status": a.identity_status,
        "identity_source": a.identity_source, "candidate": a.candidate_employee_id,
        "face_status": a.face_status, "face_quality": a.face_quality, "face_source": a.face_source,
        "face_path": a.face_path, "annotated_path": a.annotated_path, "original_path": a.original_path,
        "notes": a.notes, "group": a.department_group,
    }


def _activity_counts(activities: list[dict]) -> dict[str, int]:
    counts = Counter(activity["type"] for activity in activities)
    return {
        "total_activities": sum(counts.values()),
        "group_discussions": counts["GROUP_DISCUSSION"],
        "interactions": counts["INTERACTION"],
        "phone_usage": counts["STANDING_PHONE_USAGE"],
        "workstation_departures": counts["WORKSTATION_DEPARTURE"],
        "standing_wandering": counts["STANDING_LONG"],
        "movement_events": counts["MOVEMENT"],
    }


def _intersected_seconds(left: list[tuple[datetime, datetime]],
                         right: list[tuple[datetime, datetime]]) -> float:
    return sum((min(le, re) - max(ls, rs)).total_seconds()
               for ls, le in left for rs, re in right if min(le, re) > max(ls, rs))


def _covered_work_intervals(videos: list[JobVideo], camera: str | None, day: date,
                            schedule: WorkSchedule) -> list[tuple[datetime, datetime]]:
    if not camera:
        return []
    lo, hi = datetime.combine(day, time.min), datetime.combine(day, time.min) + timedelta(days=1)
    intervals = []
    for video in videos:
        if (video.camera_id or "").casefold() != camera.casefold() or not video.start_time or not video.duration_s:
            continue
        start, end = video.start_time, video.start_time + timedelta(seconds=max(0.0, video.duration_s))
        if start < hi and end > lo:
            intervals.extend((s, e) for _, s, e in schedule.clip(start, end))
    return merge_intervals(intervals)


def build_daily_report(db: Session, day: date, job_id: int | None = None) -> dict:
    hi = datetime.combine(day, time.min) + timedelta(days=1)
    video_query = (db.query(JobVideo, VideoJob.status)
                   .join(VideoJob, VideoJob.id == JobVideo.job_id)
                   .filter(or_(
                       JobVideo.recording_date == day,
                       and_(JobVideo.time_source.in_(_CAMERA_TIME_SOURCES),
                            JobVideo.start_time.isnot(None), JobVideo.start_time < hi),
                   )))
    if job_id is not None:
        video_query = video_query.filter(JobVideo.job_id == job_id)
    video_candidates = video_query.order_by(
        JobVideo.start_time, JobVideo.job_id, JobVideo.sort_key,
    ).all()
    day_video_rows = [
        (video, job_status) for video, job_status in video_candidates
        if (
            video.recording_date == day if video.recording_date_source == "manual"
            else day in recording_dates(video.start_time, video.duration_s)
            if video.time_source in _CAMERA_TIME_SOURCES and video.start_time
            else video.recording_date == day
        )
    ]
    video_by_key = {(video.job_id, video.path): video for video, _ in day_video_rows}
    job_ids = {video.job_id for video, _ in day_video_rows if video.job_id is not None}
    jobs_by_id = {
        job.id: job
        for job in db.query(VideoJob).filter(VideoJob.id.in_(job_ids)).all()
    } if job_ids else {}

    image_types_by_activity: dict[int, set[str]] = {}

    def activity_dict(activity: Activity) -> dict:
        video = video_by_key.get((activity.job_id, activity.video_path))
        job = jobs_by_id.get(activity.job_id) if activity.job_id is not None else None
        result = act_dict(
            activity,
            video.id if video else None,
            video.recording_date if video else None,
            video.recording_date_source if video else None,
        )
        report = video.timestamp_verification if video and isinstance(video.timestamp_verification, dict) else {}
        result["footage_name"] = (
            report.get("original_filename")
            or (Path(video.path).name if video and video.path else None)
            or result.get("video_reference")
        )
        result["video_date"] = job.video_date.isoformat() if job and job.video_date else None
        result["floor"] = job.floor if job else None
        result["video_remarks"] = job.video_remarks if job else None
        result["image_types"] = image_types_by_activity.get(activity.id, set())
        return result

    vids = [video for video, _ in day_video_rows if video.status == "done"]
    video_entries = [{
        "video_id": video.id,
        "job_id": video.job_id,
        "chunk": Path(video.path).name,
        "path": video.path,
        "camera": video.camera_id,
        "status": video.status,
        "job_status": job_status,
        "timestamp_source": video.time_source,
        "recording_date": video.recording_date,
        "recording_date_source": video.recording_date_source,
        "start_time": video.start_time if video.time_source in _CAMERA_TIME_SOURCES else None,
        "duration_s": video.duration_s,
        "progress": video.progress,
        "frames_processed": video.frames_processed,
        "error": video.error,
    } for video, job_status in day_video_rows]

    verified_source = exists().where(
        JobVideo.job_id == Activity.job_id,
        JobVideo.path == Activity.video_path,
        JobVideo.time_source.in_(("overlay", "metadata")),
    )
    inferred_source = exists().where(
        JobVideo.job_id == Activity.job_id,
        JobVideo.path == Activity.video_path,
        JobVideo.time_source == "inferred",
    )
    fallback_recording_day = exists().where(
        JobVideo.job_id == Activity.job_id,
        JobVideo.path == Activity.video_path,
        JobVideo.recording_date == day,
    )
    manual_recording_date = exists().where(
        JobVideo.job_id == Activity.job_id,
        JobVideo.path == Activity.video_path,
        JobVideo.recording_date_source == "manual",
    )
    activity_day = or_(
        and_(Activity.timestamp_mode == "verified_camera", Activity.report_date == day,
             verified_source, not_(manual_recording_date)),
        and_(Activity.timestamp_mode == "verified_camera", Activity.report_date == day,
             inferred_source, not_(manual_recording_date)),
        fallback_recording_day,
    )
    if job_id is not None:
        activity_day = and_(activity_day, Activity.job_id == job_id)
    scoped_job = db.get(VideoJob, job_id) if job_id is not None else None
    sample_fps = (scoped_job.params or {}).get("sample_fps") if scoped_job else None
    acts = (db.query(Activity).filter(
        activity_day,
        Activity.activity_type.in_(QUALIFYING_ACTIVITY_TYPES),
        Activity.is_violation.is_(True)).order_by(Activity.start_time).all())
    detection_acts = (db.query(Activity).filter(
        activity_day,
        Activity.activity_type == "PERSON_DETECTED",
    ).order_by(Activity.start_time).all())
    image_rows = db.query(CCTVImage.activity_id, CCTVImage.image_type).filter(
        CCTVImage.activity_id.in_([activity.id for activity in acts + detection_acts])
    ).all() if (acts or detection_acts) else []
    image_types_by_activity = defaultdict(set)
    for activity_id, image_type in image_rows:
        image_types_by_activity[activity_id].add(image_type)
    acts = [a for a in acts if activity_dict(a)["is_violation"]]
    detection_records = len(acts)
    persons_detected = len({
        (activity.job_id, activity.camera_id, activity.track_id)
        for activity in acts + detection_acts if activity.track_id is not None
    })
    away_activities = db.query(Activity).filter(
        activity_day,
        Activity.activity_type == "WORKSTATION_DEPARTURE",
        Activity.employee_id.isnot(None),
        Activity.is_violation.is_(True),
    ).all()
    emps = {e.employee_id: e for e in db.query(Employee).filter(Employee.active.is_(True)).all()}
    coverage_vids = vids
    cams = {v.camera_id for v in coverage_vids if v.camera_id}
    camera_keys = {c.casefold() for c in cams if c}
    monitored = {e for e, x in emps.items() if (x.seat_camera or "").casefold() in camera_keys}
    br: dict[str, dict] = defaultdict(dict)
    break_rows = db.query(BreakSummary).filter(BreakSummary.report_date == day).all() if job_id is None else []
    for b in break_rows:
        br[b.employee_id][b.session] = {"allowed_s": b.allowed_s, "taken_s": b.taken_s,
                                        "excess_s": b.excess_s, "periods": []}

    by_emp: dict[str, list] = defaultdict(list)
    away_by_emp: dict[str, list[tuple[datetime, datetime]]] = defaultdict(list)
    by_person: dict[tuple[int | None, str | None, int], list[Activity]] = defaultdict(list)
    unidentified = []
    for a in away_activities:
        if a.employee_id is not None:
            end = a.end_time or a.start_time + timedelta(seconds=max(0.0, a.duration_s))
            away_by_emp[a.employee_id].append((a.start_time, end))
    # Person/employee activity lists hold qualifying events only; plain person detections
    # are counted above but are not report events.
    for a in acts:
        if a.employee_id:
            by_emp[a.employee_id].append(activity_dict(a))
        elif a.track_id is not None:
            by_person[(a.job_id, a.camera_id, a.track_id)].append(a)
        else:
            unidentified.append(activity_dict(a))
    monitored |= set(by_emp)

    sched = WorkSchedule.from_settings()
    expected_work_s = sum((end - start).total_seconds() for start, end in sched.sessions(day).values())
    people = []
    for eid in sorted(monitored):
        e = emps.get(eid)
        if e is None:
            continue
        al = sorted(by_emp.get(eid, []), key=lambda item: (
            item.get("start") or datetime.min,
            item.get("id") or 0,
        ))
        viol = [x for x in al if x["is_violation"]]
        away = merge_intervals(away_by_emp.get(eid, []))
        periods: dict[str, list[tuple[datetime, datetime]]] = defaultdict(list)
        for start, end in away:
            for name, clipped_start, clipped_end in sched.clip(start, end):
                periods[name].append((clipped_start, clipped_end))
        break_totals = session_breaks(away, sched)
        for session, intervals in periods.items():
            intervals = merge_intervals(intervals)
            totals = break_totals[session]
            existing = br[eid].setdefault(session, {"allowed_s": sched.allowance_s, "taken_s": 0.0,
                                                    "excess_s": 0.0, "periods": []})
            existing.update({"allowed_s": totals.allowed_s, "taken_s": totals.taken_s,
                             "excess_s": totals.excess_s})
            existing["periods"] = [
                {"start": start, "end": end, "duration_s": (end - start).total_seconds()}
                for start, end in intervals
            ]
        covered = _covered_work_intervals(coverage_vids, e.seat_camera, day, sched)
        coverage_s = sum((end - start).total_seconds() for start, end in covered)
        away_s = _intersected_seconds(away, covered)
        working_s = max(0.0, coverage_s - away_s)
        people.append({
            "employee_id": eid, "name": e.name, "department": e.department, "designation": e.designation,
            "team_leader": e.team_leader or "(none)", "group": department_group(e.department),
            "activities": al, "breaks": br.get(eid, {}),
            "activity_counts": _activity_counts(al),
            "totals": {
                "violations": len(viol),
                "working_s": working_s, "coverage_s": coverage_s,
                "coverage_pct": min(100.0, coverage_s / expected_work_s * 100.0) if expected_work_s else 0.0,
                "standing_s": sum(x["duration_s"] for x in al if x["type"] == "STANDING_LONG"),
                "movement_s": sum(x["duration_s"] for x in al if x["type"] == "MOVEMENT"),
                "phone_events": sum(1 for x in al if x["type"] == "STANDING_PHONE_USAGE"),
                "left_seat_events": sum(1 for x in al if x["type"] == "LEFT_SEAT"),
                "away_s": sum((end - start).total_seconds() for start, end in away),
                "excess_break_s": sum(x["excess_s"] or 0 for x in al if x["type"] == "EXCESS_BREAK"),
            }})
    tracked_people = []
    for (job_id, camera, track_id), rows in sorted(
            by_person.items(), key=lambda item: (item[0][1] or "", item[0][0] or 0, item[0][2])):
        activities = [
            activity_dict(a) for a in sorted(
                rows, key=lambda item: (item.start_time or datetime.min, item.id or 0)
            )
        ]
        away = merge_intervals([
            (a.start_time, a.end_time or a.start_time + timedelta(seconds=max(0.0, a.duration_s)))
            for a in rows if a.activity_type == "WORKSTATION_DEPARTURE"
        ])
        away_s = sum((end - start).total_seconds() for start, end in away)
        break_totals = session_breaks(away, sched)
        person_breaks: dict[str, dict] = {}
        for session, total in break_totals.items():
            periods = []
            for start, end in away:
                periods.extend((clipped_start, clipped_end) for name, clipped_start, clipped_end in sched.clip(start, end)
                               if name == session)
            periods = merge_intervals(periods)
            if total.taken_s or total.excess_s:
                person_breaks[session] = {
                    "allowed_s": total.allowed_s, "taken_s": total.taken_s, "excess_s": total.excess_s,
                    "periods": [{"start": start, "end": end, "duration_s": (end - start).total_seconds()}
                                for start, end in periods],
                }
        violations = [a for a in activities if a["is_violation"]]
        tracked_people.append({
            "person_id": person_label(track_id), "track_id": track_id, "job_id": job_id, "camera": camera,
            "activities": activities, "breaks": person_breaks, "activity_counts": _activity_counts(activities),
            "totals": {
                "violations": len(violations), "working_s": None, "coverage_s": None,
                "standing_s": sum(a["duration_s"] for a in activities if a["type"] == "STANDING_LONG"),
                "movement_s": sum(a["duration_s"] for a in activities if a["type"] == "MOVEMENT"),
                "left_seat_events": sum(1 for a in activities if a["type"] == "LEFT_SEAT"),
                "phone_events": sum(1 for a in activities if a["type"] == "STANDING_PHONE_USAGE"),
                "away_s": away_s, "excess_break_s": sum(a["excess_s"] or 0 for a in activities
                                                          if a["type"] == "EXCESS_BREAK"),
            },
        })
    tls: dict[str, list] = defaultdict(list)
    for p in people:
        tls[p["team_leader"]].append(p)
    team_leaders = [{"team_leader": tl, "employees": ps,
                     "totals": {"employees": len(ps), "violations": sum(p["totals"]["violations"] for p in ps),
                                "standing_s": sum(p["totals"]["standing_s"] for p in ps),
                                "movement_s": sum(p["totals"]["movement_s"] for p in ps),
                                "excess_break_s": sum(p["totals"]["excess_break_s"] for p in ps)}}
                    for tl, ps in sorted(tls.items())]
    allv = ([x for p in people for x in p["activities"] if x["is_violation"]]
            + [x for p in tracked_people for x in p["activities"] if x["is_violation"]])
    by_type: dict[str, int] = defaultdict(int)
    for x in allv:
        by_type[x["type"]] += 1
    summary = {
        "date": day.isoformat(), "job_id": job_id, "sample_fps": sample_fps,
        "video_date": scoped_job.video_date.isoformat() if scoped_job and scoped_job.video_date else None,
        "floor": scoped_job.floor if scoped_job else None,
        "video_remarks": scoped_job.video_remarks if scoped_job else None,
        "employees_monitored": len(people),
        "persons_with_activities": len(tracked_people),
        "employees_with_violations": sum(1 for p in people if p["totals"]["violations"]),
        "total_violations": len(allv), "violations_by_type": dict(by_type),
        "total_working_s": sum(p["totals"]["working_s"] for p in people),
        "total_coverage_s": sum(p["totals"]["coverage_s"] for p in people),
        "total_standing_s": sum(p["totals"]["standing_s"] for p in people + tracked_people),
        "total_movement_s": sum(p["totals"]["movement_s"] for p in people + tracked_people),
        "total_excess_break_s": sum(p["totals"]["excess_break_s"] for p in people + tracked_people),
        "tracked_person_events": sum(len(p["activities"]) for p in tracked_people),
        "persons_detected": persons_detected, "tracked_people_count": persons_detected,
        "detection_records": detection_records,
        "unidentified_events": len(unidentified),
        "seat_assigned_identity_events": sum(1 for p in people for x in p["activities"] if x["identity_source"] == "seat"),
        "faces_unavailable_or_low": sum(1 for p in people for x in p["activities"] if x["is_violation"] and x["face_status"] != "available"),
        "videos_processed": len(vids), "cameras": sorted(cams),
        "videos_total": len(video_entries),
        "videos_failed": sum(video["status"] == "failed" for video in video_entries),
        "videos_running": sum(video["status"] == "running" for video in video_entries),
        "videos_pending": sum(video["status"] == "pending" for video in video_entries),
        "videos_skipped": sum(video["status"] == "skipped" for video in video_entries),
        "recording_date_sources": sorted({video.recording_date_source for video, _ in day_video_rows
                                          if video.recording_date_source}),
        "timestamp_warning": (
            "Video-relative events without a recording-date grouping are excluded. Filename/manual dates are grouping "
            "labels only; event times remain video-relative and are not verified CCTV timestamps."
        ),
    }
    return {"date": day.isoformat(), "generated_at": datetime.now(), "summary": summary,
            "team_leaders": team_leaders, "people": people, "tracked_people": tracked_people,
            "unidentified": unidentified, "videos": video_entries,
            "person_detections": [activity_dict(a) for a in detection_acts]}
