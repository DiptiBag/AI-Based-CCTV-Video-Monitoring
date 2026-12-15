from datetime import date, datetime
from pathlib import Path

import numpy as np

from app.db import Activity, JobVideo, SessionLocal, VideoJob, init_schema
from app.pipeline.store import encode_jpeg, store_cctv_image
from app.reports.builder import build_daily_report
from app.reports.pdf import _detection_card, build_pdf, flatten_detection_activities
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet


def _styles():
    ss = getSampleStyleSheet()
    small = ParagraphStyle("SM", parent=ss["BodyText"], fontSize=7.5, leading=9)
    body = ParagraphStyle("B", parent=ss["BodyText"], fontSize=8.5, leading=10.5)
    return small, body


def test_detection_card_includes_images_and_remarks():
    day = datetime(2026, 11, 30).date()
    image = np.full((40, 64, 3), 110, dtype=np.uint8)
    content = encode_jpeg(image)
    init_schema()
    with SessionLocal() as db:
        activity = Activity(
            activity_type="PERSON_DETECTED",
            start_time=datetime(2026, 11, 30, 10, 0),
            end_time=datetime(2026, 11, 30, 10, 5),
            trigger_time=datetime(2026, 11, 30, 10, 2),
            duration_s=300,
            report_date=day,
            identity_status="tracked",
            face_status="available",
            track_id=7,
            camera_id="CAM-02",
            notes="Spoke near desk CAM-02",
        )
        db.add(activity)
        db.flush()
        for image_type in ("original", "annotated", "face"):
            store_cctv_image(
                db, image_type=image_type, filename=f"{activity.id}_{image_type}.jpg",
                content=content, captured_at=activity.start_time, activity=activity,
            )
        db.commit()
        activity_id = activity.id

    small, body = _styles()
    card = _detection_card(
        {
            "id": activity_id,
            "evidence_ref": f"EV-{activity_id:06d}",
            "label": "Person detected",
            "type": "PERSON_DETECTED",
            "start": datetime(2026, 11, 30, 10, 0),
            "end": datetime(2026, 11, 30, 10, 5),
            "duration_s": 300,
            "track_id": 7,
            "person_id": "Person 7",
            "camera": "CAM-02",
            "identity_status": "tracked",
            "face_status": "available",
            "notes": "Spoke near desk CAM-02",
            "is_violation": False,
        },
        small, body,
    )
    details = card._cellvalues[1][0].text
    assert "Spoke near desk CAM-02" in details
    assert "Remarks:" in details
    assert "Person detected" in details


def test_build_pdf_is_detections_report(tmp_path: Path):
    day = datetime(2026, 11, 30).date()
    contents = {
        "original": encode_jpeg(np.full((48, 72, 3), 40, dtype=np.uint8)),
        "annotated": encode_jpeg(np.full((48, 72, 3), 120, dtype=np.uint8)),
        "face": encode_jpeg(np.full((64, 64, 3), 200, dtype=np.uint8)),
    }
    init_schema()
    with SessionLocal() as db:
        activity = Activity(
            activity_type="PERSON_DETECTED",
            start_time=datetime(2026, 11, 30, 10, 0),
            end_time=datetime(2026, 11, 30, 10, 5),
            trigger_time=datetime(2026, 11, 30, 10, 2),
            duration_s=300,
            report_date=day,
            identity_status="tracked",
            face_status="available",
            track_id=3,
            camera_id="CAM-02",
            notes="Employee remark for PDF",
            session="morning",
        )
        db.add(activity)
        db.flush()
        for image_type, content in contents.items():
            store_cctv_image(
                db, image_type=image_type, filename=f"{activity.id}_{image_type}.jpg",
                content=content, captured_at=activity.start_time, activity=activity,
            )
        db.commit()
        activity_id = activity.id

    report = {
        "date": day.isoformat(),
        "generated_at": datetime(2026, 12, 9, 12, 0),
        "summary": {
            "date": day.isoformat(),
            "job_id": None,
            "cameras": ["CAM-02"],
            "videos_processed": 1,
            "videos_total": 1,
            "videos_failed": 0,
            "videos_pending": 0,
            "employees_monitored": 0,
            "persons_with_activities": 1,
            "total_violations": 0,
            "employees_with_violations": 0,
            "total_working_s": 0,
            "total_coverage_s": 0,
            "total_standing_s": 0,
            "total_movement_s": 0,
            "total_excess_break_s": 0,
            "persons_detected": 1,
            "detection_records": 0,
            "unidentified_events": 0,
            "tracked_person_events": 1,
            "violations_by_type": {},
        },
        "team_leaders": [],
        "tracked_people": [{
            "person_id": "Person 3",
            "track_id": 3,
            "job_id": None,
            "camera": "CAM-02",
            "activities": [{
                "id": activity_id,
                "evidence_ref": f"EV-{activity_id:06d}",
                "label": "Person detected",
                "type": "PERSON_DETECTED",
                "is_violation": False,
                "job_id": None,
                "video_reference": "recording.mp4",
                "person_id": "Person 3",
                "track_id": 3,
                "start": datetime(2026, 11, 30, 10, 0),
                "end": datetime(2026, 11, 30, 10, 5),
                "detection_time": datetime(2026, 11, 30, 10, 2),
                "duration_s": 300,
                "confidence": 0.91,
                "identity_status": "tracked",
                "session": "morning",
                "face_status": "available",
                "notes": "Employee remark for PDF",
                "camera": "CAM-02",
            }],
            "breaks": {},
            "activity_counts": {
                "total_activities": 1, "group_discussions": 0, "interactions": 0,
                "phone_usage": 0, "workstation_departures": 0, "standing_wandering": 0,
                "movement_events": 0,
            },
            "totals": {
                "violations": 0, "working_s": 0, "coverage_s": 0, "standing_s": 0,
                "movement_s": 0, "left_seat_events": 0, "away_s": 0,
            },
        }],
        "unidentified": [],
        "videos": [],
        "people": [],
    }
    assert len(flatten_detection_activities(report)) == 1
    path = build_pdf(report, tmp_path / "detections_report.pdf")
    data = path.read_bytes()
    assert data.startswith(b"%PDF")
    assert data.count(b"/DCTDecode") >= 2
    small, body = _styles()
    card = _detection_card(report["tracked_people"][0]["activities"][0], small, body)
    assert "Employee remark for PDF" in card._cellvalues[1][0].text
    assert "Person detected" in card._cellvalues[1][0].text


def test_daily_report_includes_inferred_chunk_detections_and_images(tmp_path: Path):
    day = date(2026, 11, 30)
    init_schema()
    content = encode_jpeg(np.full((36, 48, 3), 70, dtype=np.uint8))
    with SessionLocal() as db:
        job = VideoJob(status="completed", total_videos=2, done_videos=2)
        db.add(job)
        db.flush()
        first = JobVideo(
            job_id=job.id, sort_key=0, path="chunk-001.mp4", camera_id="CAM-09",
            start_time=datetime(2026, 11, 30, 10, 0), duration_s=300, status="done",
            time_source="overlay", recording_date=day, recording_date_source="overlay",
        )
        second = JobVideo(
            job_id=job.id, sort_key=1, path="chunk-002.mp4", camera_id="CAM-09",
            start_time=datetime(2026, 11, 30, 10, 5), duration_s=900, status="done",
            time_source="inferred", recording_date=day, recording_date_source="inferred",
        )
        db.add_all([first, second])
        db.flush()
        detected = Activity(
            job_id=job.id, video_path=second.path, camera_id="CAM-09", track_id=4,
            activity_type="PERSON_DETECTED", identity_status="tracked", status="closed",
            start_time=datetime(2026, 11, 30, 10, 6), end_time=datetime(2026, 11, 30, 10, 8),
            trigger_time=datetime(2026, 11, 30, 10, 8), duration_s=120, report_date=day,
            notes="Seen on inferred chunk",
        )
        conversation = Activity(
            job_id=job.id, video_path=second.path, camera_id="CAM-09", track_id=4,
            activity_type="INTERACTION", identity_status="tracked", status="closed",
            is_violation=True, start_time=datetime(2026, 11, 30, 10, 7),
            end_time=datetime(2026, 11, 30, 10, 18), trigger_time=datetime(2026, 11, 30, 10, 17, 1),
            duration_s=660, report_date=day,
        )
        db.add_all([detected, conversation])
        db.flush()
        for image_type in ("original", "annotated"):
            store_cctv_image(
                db, image_type=image_type, filename=f"{detected.id}_{image_type}.jpg",
                content=content, captured_at=detected.start_time, activity=detected,
            )
        db.commit()
        job_id = job.id

    with SessionLocal() as db:
        report = build_daily_report(db, day, job_id)
    detections = flatten_detection_activities(report)
    assert report["summary"]["videos_total"] == 2
    assert {video["timestamp_source"] for video in report["videos"]} == {"overlay", "inferred"}
    assert {activity["type"] for activity in detections} == {"PERSON_DETECTED", "INTERACTION"}
    path = build_pdf(report, tmp_path / "inferred_report.pdf")
    assert path.read_bytes().startswith(b"%PDF")
    assert path.stat().st_size > 2_000


def test_pdf_lists_exactly_the_detections_page_records_for_the_same_filters(tmp_path: Path):
    from app.api.routes_data import activities, detection_items
    from app.api.routes_reports import _with_detections

    day = date(2026, 11, 29)
    init_schema()
    with SessionLocal() as db:
        job = VideoJob(status="completed", total_videos=1, done_videos=1)
        db.add(job)
        db.flush()
        db.add(JobVideo(
            job_id=job.id, sort_key=0, path="detections-page.mp4", camera_id="CAM-21",
            start_time=datetime(2026, 11, 29, 14, 44, 7), duration_s=900, status="done", time_source="overlay",
        ))
        common = dict(job_id=job.id, video_path="detections-page.mp4", camera_id="CAM-21",
                      identity_status="tracked", status="closed", report_date=day)
        rows = [
            Activity(activity_type="PERSON_DETECTED", track_id=5, start_time=datetime(2026, 11, 29, 14, 44, 7),
                     end_time=datetime(2026, 11, 29, 14, 50), duration_s=353, **common),
            Activity(activity_type="STANDING_LONG", track_id=5, is_violation=True,
                     start_time=datetime(2026, 11, 29, 14, 45), end_time=datetime(2026, 11, 29, 14, 55, 30),
                     duration_s=630, notes="Person 5: Employee remained standing alone for more than 10 minutes.",
                     **common),
            # Under the 600 s threshold: hidden on the Detections page, so it must not be in the PDF.
            Activity(activity_type="STANDING_LONG", track_id=6, is_violation=True,
                     start_time=datetime(2026, 11, 29, 14, 48), end_time=datetime(2026, 11, 29, 14, 49),
                     duration_s=60, **common),
        ]
        db.add_all(rows)
        db.commit()
        job_id = job.id

    page = activities(day=day, include_detections=True, job_id=job_id, limit=200, offset=0, user="test")
    with SessionLocal() as db:
        listed = detection_items(db, day, job_id)
        report = _with_detections(db, build_daily_report(db, day, job_id), day, job_id, {"type": "STANDING_LONG"})
    assert [item["id"] for item in listed] == [item["id"] for item in page["items"]]
    assert {item["type"] for item in listed} == {"PERSON_DETECTED", "STANDING_LONG"} and len(listed) == 2
    assert [item["type"] for item in report["detections"]] == ["STANDING_LONG"]

    small, body = _styles()
    text = _detection_card(report["detections"][0], small, body)._cellvalues[-1][0].text
    assert "Standing alone &gt; 10 min" in text or "Standing alone > 10 min" in text
    assert "Camera timestamp: CCTV overlay OCR" in text
    assert "remained standing alone" in text
    assert build_pdf(report, tmp_path / "filtered.pdf").read_bytes().startswith(b"%PDF")


def test_conversation_card_shows_participants_and_each_clear_face():
    init_schema()
    face = encode_jpeg(np.random.RandomState(5).randint(40, 220, (64, 64, 3), dtype=np.uint8))
    body = encode_jpeg(np.full((48, 72, 3), 120, dtype=np.uint8))
    with SessionLocal() as db:
        activity = Activity(
            activity_type="INTERACTION", start_time=datetime(2026, 11, 30, 11, 0),
            end_time=datetime(2026, 11, 30, 11, 11), trigger_time=datetime(2026, 11, 30, 11, 10, 1),
            duration_s=660, report_date=date(2026, 11, 30), identity_status="unknown",
            is_violation=True, track_id=21, camera_id="CAM-05",
        )
        db.add(activity)
        db.flush()
        for image_type, content in (("annotated", body), ("face_t21", face)):
            store_cctv_image(db, image_type=image_type, filename=f"{activity.id}_{image_type}.jpg",
                             content=content, captured_at=activity.start_time, activity=activity)
        db.commit()
        activity_id = activity.id

    small, body_style = _styles()
    card = _detection_card({
        "id": activity_id, "type": "INTERACTION", "label": "One-to-one interaction > 10 min",
        "is_violation": True, "start": datetime(2026, 11, 30, 11, 0), "end": datetime(2026, 11, 30, 11, 11),
        "duration_s": 660, "track_id": 21, "camera": "CAM-05", "participant_count": 2,
        "participants": [
            {"track_id": 21, "label": "EMP9 | Asha", "employee_id": "EMP9",
             "face_status": "available", "face_image_type": "face_t21", "face_view": "front"},
            {"track_id": 22, "label": "Person 22", "face_status": "unavailable", "face_image_type": None},
        ],
    }, small, body_style)
    details = card._cellvalues[-1][0].text
    assert "Participants (2):" in details and "EMP9 · Asha" in details and "Person 22" in details
    assert "Start" in details and "End" in details
    faces = card._cellvalues[2][0]
    texts = [getattr(cell, "text", "") for cell in faces._cellvalues[0]]
    assert "Face image unavailable" in texts[1]
    assert not hasattr(faces._cellvalues[0][0], "text")    # first participant renders an image
