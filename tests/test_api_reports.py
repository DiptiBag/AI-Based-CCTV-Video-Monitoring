import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

os.environ["DISABLE_JOB_MANAGER"] = "1"
os.environ["DISABLE_TEMP_CLEANUP"] = "1"
from app.config import settings  # noqa: E402
from app.db import (Activity, BreakSummary, CCTVImage, DailyReport, Employee, ImageBlob,
                    JobVideo, SessionLocal, UnlinkedCCTVImage, VideoJob, init_schema)  # noqa: E402
from app.main import app  # noqa: E402
from app.pipeline.store import (encode_jpeg, load_cctv_image, store_cctv_image,
                                store_unlinked_cctv_image)  # noqa: E402
from tests.test_video import make_video  # noqa: E402

DAY = date(2026, 11, 25)


def seed():
    init_schema()
    with SessionLocal() as db:
        db.add_all([Employee(employee_id="EMP101", name="Meera Nair", department="FIC", designation="Agent", team_leader="Vikram Rao",
                            seat_camera="CAM-02"),
                    Employee(employee_id="EMP102", name="Karan Singh", department="Resale", designation="Executive", team_leader="Vikram Rao")])
        job = VideoJob(status="completed", total_videos=1, done_videos=1)
        db.add(job)
        db.flush()
        db.add(JobVideo(job_id=job.id, sort_key=0, path="recording.mp4", camera_id="CAM-02",
                        start_time=datetime(2026, 11, 25, 10), duration_s=3600, status="done",
                        time_source="overlay"))
        failed_job = VideoJob(status="completed_with_errors", total_videos=1, failed_videos=1)
        pending_job = VideoJob(status="queued", total_videos=1)
        db.add_all([failed_job, pending_job])
        db.flush()
        db.add_all([
            JobVideo(job_id=failed_job.id, sort_key=0, path="failed_chunk.mp4", camera_id="CAM-02",
                     start_time=datetime(2026, 11, 25, 11), duration_s=300, time_source="overlay",
                     status="failed", progress=1.0, frames_processed=42, error="decoder failure"),
            JobVideo(job_id=pending_job.id, sort_key=0, path="pending_chunk.mp4", camera_id="CAM-03",
                     start_time=datetime(2026, 12, 1, 9), duration_s=300, time_source="metadata",
                     status="pending"),
        ])
        db.commit()
        img = np.full((360, 640, 3), 80, np.uint8)
        cv2.rectangle(img, (200, 80), (300, 300), (0, 0, 255), 3)
        face = np.random.RandomState(1).randint(60, 200, (96, 96, 3), np.uint8)
        a = Activity(employee_id="EMP101", job_id=job.id, video_path="recording.mp4",
                     activity_type="WORKSTATION_DEPARTURE", department_group="DIALER", is_violation=True, status="closed",
                     start_time=datetime(2026, 11, 25, 10, 0), end_time=datetime(2026, 11, 25, 10, 14), duration_s=840, report_date=DAY,
                     trigger_time=datetime(2026, 11, 25, 10, 5, 2), session="morning", camera_id="CAM-02",
                     identity_status="confirmed", identity_source="face", face_status="available", face_quality=0.8)
        b = Activity(employee_id=None, job_id=job.id, video_path="recording.mp4", activity_type="GROUP_DISCUSSION",
                     is_violation=True, status="closed", identity_status="unknown",
                     start_time=datetime(2026, 11, 25, 11, 0), end_time=datetime(2026, 11, 25, 11, 12), duration_s=720, report_date=DAY,
                     camera_id="CAM-02", face_status="unavailable")
        db.add_all([a, b]); db.flush()
        db.add(Activity(employee_id=None, job_id=job.id, camera_id="CAM-02", track_id=9,
                        video_path="recording.mp4", identity_status="tracked", identity_source="bytetrack",
                        activity_type="INTERACTION", is_violation=True, status="closed",
                        start_time=datetime(2026, 11, 25, 10, 10),
                        end_time=datetime(2026, 11, 25, 10, 21), trigger_time=datetime(2026, 11, 25, 10, 20, 1),
                        duration_s=660, report_date=DAY,
                        session="morning"))
        detected = Activity(employee_id=None, job_id=job.id, video_path="recording.mp4", camera_id="CAM-02",
                            track_id=9, identity_status="tracked", identity_source="bytetrack",
                            activity_type="PERSON_DETECTED", is_violation=False, status="closed",
                            start_time=datetime(2026, 11, 25, 10, 2), end_time=datetime(2026, 11, 25, 10, 5),
                            trigger_time=datetime(2026, 11, 25, 10, 5), duration_s=180, report_date=DAY,
                            session="morning", bbox={"x1": 200, "y1": 80, "x2": 300, "y2": 300, "w": 640, "h": 360})
        db.add(detected)
        short_interaction = Activity(employee_id="EMP102", job_id=job.id, video_path="recording.mp4",
                                     activity_type="INTERACTION", is_violation=True,
                                     status="closed", start_time=datetime(2026, 11, 25, 12),
                                     end_time=datetime(2026, 11, 25, 12, 10),
                                     trigger_time=datetime(2026, 11, 25, 12, 10), duration_s=600,
                                     report_date=DAY, session="morning", camera_id="CAM-02",
                                     identity_status="confirmed")
        db.add(short_interaction)
        db.add(Activity(employee_id=None, job_id=job.id, video_path="recording.mp4", camera_id="CAM-02",
                        track_id=77, activity_type="INTERACTION", is_violation=True, status="closed",
                        start_time=datetime(2026, 11, 25, 12, 30),
                        end_time=datetime(2026, 11, 25, 12, 30),
                        trigger_time=datetime(2026, 11, 25, 12, 30), duration_s=0,
                        report_date=DAY, identity_status="tracked"))
        db.add(Activity(employee_id="EMP101", job_id=job.id, video_path="recording.mp4",
                        activity_type="PHONE_WHILE_STANDING", department_group="DIALER",
                        is_violation=True, status="closed", start_time=datetime(2026, 11, 25, 10, 15),
                        end_time=datetime(2026, 11, 25, 10, 16), duration_s=60, report_date=DAY,
                        session="morning", camera_id="CAM-02", identity_status="confirmed"))
        db.add(Activity(employee_id="EMP101", job_id=job.id, video_path="recording.mp4",
                        activity_type="LEFT_SEAT", department_group="DIALER",
                        is_violation=False, status="closed", start_time=datetime(2026, 11, 25, 10, 30),
                        end_time=datetime(2026, 11, 25, 10, 50), duration_s=1200, report_date=DAY,
                        session="morning", camera_id="CAM-02", identity_status="confirmed"))
        db.flush()
        for owner, image_type, filename, image in (
            (a, "original", f"{a.id}_original.jpg", img),
            (a, "annotated", f"{a.id}_annotated.jpg", img),
            (a, "face", f"{a.id}_face.jpg", face),
            (detected, "original", f"{detected.id}_original.jpg", img),
            (detected, "annotated", f"{detected.id}_annotated.jpg", img),
        ):
            store_cctv_image(
                db, image_type=image_type, filename=filename, content=encode_jpeg(image),
                captured_at=owner.trigger_time or owner.start_time, activity=owner,
            )
        db.add(BreakSummary(report_date=DAY, employee_id="EMP101", session="morning", allowed_s=900, taken_s=1200, excess_s=300))
        db.add(Activity(employee_id="EMP101", job_id=job.id, video_path="recording.mp4",
                        activity_type="EXCESS_BREAK", department_group="DIALER", is_violation=True, status="closed",
                        start_time=datetime(2026, 11, 25, 10, 45), end_time=datetime(2026, 11, 25, 10, 50), duration_s=300, excess_s=300,
                        report_date=DAY, session="morning", identity_status="confirmed", face_status="unavailable", notes="test"))
        db.commit()


def test_evidence_api_serves_deduplicated_bytea_without_local_files():
    init_schema()
    image = np.full((24, 32, 3), 80, np.uint8)
    content = encode_jpeg(image)
    with SessionLocal() as db:
        job = VideoJob(status="completed")
        db.add(job)
        db.flush()
        activity = Activity(
            job_id=job.id, activity_type="INTERACTION", start_time=datetime(2026, 11, 25, 10),
            report_date=DAY,
        )
        db.add(activity)
        db.flush()
        digests = [
            store_cctv_image(
                db, image_type="original", filename=filename, content=content,
                captured_at=activity.start_time, activity=activity,
            )
            for filename in ("first.jpg", "duplicate.jpg")
        ]
        db.commit()
        activity_id = activity.id
        stored = load_cctv_image(db, activity_id=activity_id, image_type="original")
        assert stored is not None
        assert digests[0] == digests[1]
        assert db.query(CCTVImage).filter_by(activity_id=activity_id, image_type="original").count() == 1
        assert db.query(ImageBlob).filter_by(sha256=digests[0]).count() == 1
        assert activity.original_path is None

    with TestClient(app) as client:
        assert client.post(
            "/api/auth/login", json={"username": "admin", "password": "testpass"}
        ).status_code == 200
        response = client.get(f"/api/evidence/{activity_id}/original")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        assert response.content == stored[0]


def test_unlinked_image_storage_preserves_unknown_activity_metadata():
    init_schema()
    content = encode_jpeg(np.zeros((12, 16, 3), np.uint8))
    source_path = "1970-01-01/CAM-UNKNOWN/old_face.jpg"
    with SessionLocal() as db:
        digests = [
            store_unlinked_cctv_image(
                db, source_path=source_path, image_type="face", filename="old_face.jpg",
                content=content,
            )
            for _ in range(2)
        ]
        db.commit()
        stored = db.query(UnlinkedCCTVImage).filter_by(source_path=source_path).one()
        blob = db.get(ImageBlob, digests[0])
        assert digests[0] == digests[1]
        assert stored.image_type == "face" and stored.captured_at is None
        assert blob is not None and blob.image_data == content
        assert db.query(UnlinkedCCTVImage).filter_by(source_path=source_path).count() == 1


def test_api_flow(tmp_root, monkeypatch):
    seed()
    with TestClient(app) as c:
        assert c.get("/api/dashboard/overview").status_code == 401
        assert c.post("/api/auth/login", json={"username": "admin", "password": "bad"}).status_code == 401
        assert c.post("/api/auth/login", json={"username": "admin", "password": "testpass"}).status_code == 200
        ov = c.get("/api/dashboard/overview?day=2026-11-25").json()
        assert ov["violations"] == 2 and ov["unidentified"] == 1 and ov["faces_clear"] == 0
        assert ov["persons_with_activity"] == 1 and ov["persons_detected"] == 1
        assert ov["detection_records"] == 2
        assert ov["person_summaries"][0]["person_id"] == "Person 9"
        assert all(a["type"] != "PERSON_DETECTED" for a in ov["recent"])
        tracked = c.get("/api/activities?day=2026-11-25&type=INTERACTION").json()["items"]
        person_event = next(a for a in tracked if a["track_id"] == 9)
        assert person_event["person_id"] == "Person 9"
        people = c.get("/api/activities?day=2026-11-25&type=PERSON_DETECTED").json()
        assert people["total"] == 1 and people["items"][0]["type"] == "PERSON_DETECTED"
        assert people["items"][0]["person_id"] == "Person 9"
        assert people["items"][0]["is_violation"] is False
        assert c.get("/api/activities?day=2026-11-25&type=PERSON_DETECTED&qualifying_only=true").json()["total"] == 1
        with SessionLocal() as db:
            legacy_id = (
                db.query(Activity.id)
                .filter_by(activity_type="PERSON_DETECTED", report_date=DAY, video_path="recording.mp4")
                .scalar()
            )
            short_id = (
                db.query(Activity.id)
                .filter_by(activity_type="INTERACTION", duration_s=600, video_path="recording.mp4")
                .scalar()
            )
        assert c.get(f"/api/activities/{legacy_id}").status_code == 200
        assert c.get(f"/api/activities/{short_id}").json()["is_violation"] is False
        assert c.get("/api/activities?day=2026-11-25&type=WORKSTATION_DEPARTURE").json()["total"] == 0
        assert c.get("/api/activities?day=2026-11-25&camera_id=CAM-02").json()["total"] > 0
        assert c.get("/api/activities?day=2026-11-25&camera_id=CAM-99").json()["total"] == 0
        log_records = c.get("/api/activities?day=2026-11-25&limit=200").json()
        assert log_records["total"] == 2
        assert all(a["type"] in {"INTERACTION", "GROUP_DISCUSSION"} for a in log_records["items"])
        assert c.get("/api/activities?day=2026-11-25&track_id=77").json()["total"] == 0
        assert not any(a["duration_s"] <= 600 for a in log_records["items"])
        with_detections = c.get("/api/activities?day=2026-11-25&include_detections=true&limit=200").json()
        assert with_detections["total"] == 3
        assert {a["type"] for a in with_detections["items"]} == {"INTERACTION", "GROUP_DISCUSSION", "PERSON_DETECTED"}
        assert c.get("/api/activities?day=2026-11-25&unidentified=true").json()["total"] == 1
        acts = c.get("/api/activities?day=2026-11-25&violations_only=true").json()
        assert acts["total"] == 2
        assert all(a["type"] in {"INTERACTION", "GROUP_DISCUSSION"} for a in acts["items"])
        assert c.get("/api/activity-types?day=2026-11-25").json() == ["GROUP_DISCUSSION", "INTERACTION"]
        log_people = c.get("/api/activity-persons?day=2026-11-25").json()
        assert any(p["person_id"].startswith("Person 9") for p in log_people)
        assert not any(p["track_id"] == 77 for p in log_people)
        assert all(p["employee_id"] != "EMP101" for p in log_people)
        phone = c.get("/api/activities?day=2026-11-25&type=PHONE_WHILE_STANDING").json()
        assert phone["total"] == 0 and phone["items"] == []
        aid = legacy_id
        r = c.get(f"/api/evidence/{aid}/annotated")
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
        assert c.get(f"/api/evidence/{aid}/face_enhanced").status_code == 404
        assert c.get("/api/evidence/999999/face").status_code == 404

        rep = c.post("/api/reports/2026-11-25/generate").json()
        assert rep["summary"]["total_violations"] == 1
        assert rep["summary"]["videos_total"] == 2
        assert rep["summary"]["videos_processed"] == 1
        assert rep["summary"]["videos_failed"] == 1
        failed_video = next(video for video in rep["videos"] if video["chunk"] == "failed_chunk.mp4")
        assert failed_video["job_status"] == "completed_with_errors"
        assert failed_video["frames_processed"] == 42 and failed_video["error"] == "decoder failure"
        assert c.post("/api/reports/2026-11-25/recompute-breaks").status_code == 410
        assert rep["summary"]["unidentified_events"] == 1
        assert "Filename/manual dates are grouping labels only" in rep["summary"]["timestamp_warning"]
        assert rep["summary"]["persons_with_activities"] == 1
        assert rep["summary"]["tracked_person_events"] == 1
        assert rep["summary"]["persons_detected"] == 1
        assert rep["summary"]["detection_records"] == 2
        assert all(activity["track_id"] != 77
                   for person in rep["tracked_people"] for activity in person["activities"])
        assert rep["tracked_people"][0]["person_id"] == "Person 9"
        assert all(a["type"] != "PERSON_DETECTED" for a in rep["tracked_people"][0]["activities"])
        assert rep["tracked_people"][0]["activity_counts"]["total_activities"] == 1
        assert all(activity["type"] in {"INTERACTION", "GROUP_DISCUSSION"}
                   for activity in rep["tracked_people"][0]["activities"])
        assert rep["tracked_people"][0]["totals"]["working_s"] is None
        assert rep["tracked_people"][0]["totals"]["coverage_s"] is None
        assert rep["summary"]["total_coverage_s"] == sum(p["totals"]["coverage_s"] for p in rep["people"])
        report_dates = c.get("/api/reports/dates").json()
        assert "2026-12-01" in report_dates
        assert report_dates == sorted(report_dates, reverse=True)
        pending_report = c.get("/api/reports/2026-12-01").json()
        assert pending_report["summary"]["videos_total"] == 1
        assert pending_report["summary"]["videos_pending"] == 1
        person = next(p for p in rep["people"] if p["employee_id"] == "EMP101")
        assert person["totals"]["coverage_s"] == 3600
        assert person["totals"]["working_s"] == 2760
        assert person["breaks"]["morning"]["periods"][0]["start"] == "2026-11-25T10:00:00"
        assert person["breaks"]["morning"]["periods"][0]["end"] == "2026-11-25T10:14:00"
        with SessionLocal() as db:
            saved_report = db.query(DailyReport).filter_by(report_date=DAY).one()
            saved_export_paths = (saved_report.pdf_path, saved_report.xlsx_path)
            saved_generated_at = saved_report.generated_at
        pdf = c.get("/api/reports/2026-11-25/pdf")
        assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF" and len(pdf.content) > 3000
        x = c.get("/api/reports/2026-11-25/xlsx")
        assert x.status_code == 200 and x.content[:2] == b"PK"
        html = c.get("/api/reports/2026-11-25/html")
        assert html.status_code == 200 and html.headers["content-type"].startswith("text/html")
        assert b"Standing Activity Report" in html.content
        assert (settings.data_dir / "reports" / "2026-11-25" /
                "cctv_report_2026-11-25.html").is_file()
        with SessionLocal() as db:
            saved_report = db.query(DailyReport).filter_by(report_date=DAY).one()
            assert (saved_report.pdf_path, saved_report.xlsx_path) == saved_export_paths
            assert saved_report.generated_at == saved_generated_at
        from openpyxl import load_workbook
        import io
        wb = load_workbook(io.BytesIO(x.content))
        assert {"Summary", "Video processing", "Employee-wise", "Person-wise", "Team-leader-wise",
                "Activities", "Break periods"} <= set(wb.sheetnames)
        assert all(cell.value != "Person 77" for row in wb["Activities"].iter_rows() for cell in row)
        summary = {row[0].value: row[1].value for row in wb["Summary"].iter_rows(min_row=1, max_col=2)}
        assert summary["People in conversations (temporary IDs)"] == 1
        assert summary["Conversation event records"] == 2
        assert summary["Total violations"] == 1
        assert "Detection timestamp" in [cell.value for cell in wb["Activities"][1]]
        video_sheet = wb["Video processing"]
        assert any(row[1].value == "failed_chunk.mp4" and row[3].value == "failed"
                   for row in video_sheet.iter_rows(min_row=2))
        assert all(row[8].value != "PERSON_DETECTED" for row in wb["Activities"].iter_rows(min_row=2))

        # video browsing + job creation (no copy / upload of videos)
        vdir = settings.video_roots[0]
        make_video(vdir / "CAM-03_20261125_093000.avi", "MJPG", n=20)
        b = c.get("/api/videos/browse", params={"path": str(vdir)}).json()
        assert any(f["name"].startswith("CAM-03") for f in b["files"])
        assert c.get("/api/videos/browse", params={"path": "/etc"}).status_code == 403
        p = c.get("/api/videos/probe", params={"path": str(vdir / "CAM-03_20261125_093000.avi")}).json()
        assert p["width"] == 160
        preview_path = vdir / "CAM-03_20261125_093100.mp4"
        make_video(preview_path, "mp4v", n=20)
        preview = c.get("/api/videos/preview", params={"path": str(preview_path)}, headers={"Range": "bytes=0-63"})
        assert preview.status_code == 206 and preview.headers["content-type"] == "video/mp4"
        assert preview.headers["content-range"].startswith("bytes 0-63/")
        assert c.get("/api/videos/preview", params={"path": str(vdir / "CAM-03_20261125_093000.avi")}).status_code == 415
        assert c.get("/api/videos/preview", params={"path": "C:/Windows/win.ini"}).status_code == 403
        monkeypatch.setattr(settings, "cctv_dir", tmp_root / "CCTV")
        import video_chunker
        from app.video.camera_timestamp import CameraTimestampVerification
        overlay_start = datetime(2026, 11, 25, 9, 30)
        monkeypatch.setattr(
            video_chunker, "verify_camera_timestamp",
            lambda _path: CameraTimestampVerification(
                overlay_start, 2.0, 1.0, 3,
                ((0.0, overlay_start), (1.0, overlay_start + timedelta(seconds=1)),
                 (2.0, overlay_start + timedelta(seconds=2))),
                samples_recognized=3,
            ),
        )
        preparation_id = "a" * 32
        j = c.post("/api/jobs", json={
            "paths": [str(vdir / "CAM-03_20261125_093000.avi")],
            "preparation_id": preparation_id,
            "video_date": "2026-11-25", "floor": "5th Floor",
            "video_remarks": "API flow test upload",
        }).json()
        jd = c.get(f"/api/jobs/{j['id']}").json()
        auto_chunk = Path(jd["videos"][0]["path"])
        assert jd["status"] == "queued" and jd["videos"][0]["camera"] == "CAM-03"
        assert auto_chunk.suffix == ".mp4" and auto_chunk.is_file()
        assert settings.temp_processing_dir / "chunks" in auto_chunk.parents
        assert jd["videos"][0]["time_source"] == "overlay"
        assert jd["videos"][0]["recording_date_source"] == "overlay"
        assert jd["sample_fps"] == settings.sample_fps and jd["videos"][0]["timestamp_verified"] is True
        assert jd["params"]["enabled_activity_types"] == [
            "STANDING_LONG", "INTERACTION", "GROUP_DISCUSSION",
        ]
        assert jd["params"]["detection_mode"] == "standing_interaction"
        preparation = c.get(f"/api/jobs/preparations/{preparation_id}").json()
        assert preparation["phase"] == "queued" and preparation["progress"] == 1
        assert "request" not in preparation
        assert c.post(f"/api/jobs/{j['id']}/cancel").status_code == 200
        assert c.get(f"/api/jobs/{j['id']}").json()["status"] == "cancelled"
        sampled = c.post("/api/jobs", json={
            "paths": [str(vdir / "CAM-03_20261125_093000.avi")], "sample_fps": 2.0,
            "video_date": "2026-11-25", "floor": "8th Floor",
        }).json()
        sampled_detail = c.get(f"/api/jobs/{sampled['id']}").json()
        assert sampled_detail["sample_fps"] == 2.0
        assert c.post(f"/api/jobs/{sampled['id']}/cancel").status_code == 200
        assert c.post("/api/jobs", json={
            "paths": [str(vdir / "CAM-03_20261125_093000.avi")], "sample_fps": 61,
            "video_date": "2026-11-25", "floor": "5th Floor",
        }).status_code == 422
        unsupported = vdir / "not_a_video.bin"
        unsupported.write_text("not a video", encoding="utf-8")
        assert c.post("/api/jobs", json={
            "paths": [str(unsupported)], "video_date": "2026-11-25", "floor": "5th Floor",
        }).status_code == 422
        assert c.post("/api/jobs", json={
            "paths": [str(vdir / "CAM-03_20261125_093000.avi")],
        }).status_code == 422
        floors = c.get("/api/job-floors").json()
        assert "5th Floor" in floors["floors"] and "12th Floor" in floors["required"]
        upload_source = tmp_root / "videos" / "upload_20261125093000.avi"
        make_video(upload_source, "MJPG", n=20)
        uploaded = c.post("/api/videos/upload", files=[("files", ("upload_20261125093000.camera-export",
                                                                  upload_source.read_bytes(), "video/x-msvideo"))],
                       data={"camera_id": "CAM-09"})
        assert uploaded.status_code == 200, uploaded.text
        upload_result = uploaded.json()
        assert upload_result["total_videos"] == 1 and upload_result["uploaded_files"] == 1
        assert len(upload_result["manifests"]) == 1 and Path(upload_result["manifests"][0]).is_file()
        # Form upload deletes staged originals after chunking so disk stays clean.
        assert upload_result["originals"] == []
        assert Path(upload_result["chunks"][0]).is_file()
        assert settings.temp_processing_dir / "chunks" in Path(upload_result["chunks"][0]).parents
        assert Path(upload_result["chunks_dir"]).parent == settings.temp_processing_dir / "chunks"
        assert upload_result["chunks_dir"].startswith(str(settings.temp_processing_dir / "chunks" / "batch_"))
        listed = c.get("/api/videos/browse", params={"path": str(Path(upload_result["chunks"][0]).parent)}).json()
        assert any(file["path"] == upload_result["chunks"][0] for file in listed["files"])
        queued = c.post("/api/jobs", json={
            "paths": upload_result["chunks"], "recursive": False, "camera_id": "CAM-09",
            "render_annotated_video": True,
            "video_date": "2026-11-25", "floor": "12th Floor", "video_remarks": "chunked upload",
        }).json()
        upload_job_id = queued["id"]
        assert queued["total_videos"] == upload_result["total_videos"]
        upload_job = c.get(f"/api/jobs/{upload_job_id}").json()
        assert upload_job["status"] == "queued" and len(upload_job["videos"]) == 1
        assert upload_job["videos"][0]["status"] == "pending" and upload_job["videos"][0]["path"].endswith(".mp4")
        assert upload_job["videos"][0]["time_source"] == "overlay"
        assert upload_job["videos"][0]["source_start_offset_s"] == 0
        assert upload_job["params"]["render_annotated_video"] is True
        assert upload_job["video_date"] == "2026-11-25" and upload_job["floor"] == "12th Floor"
        assert upload_job["video_remarks"] == "chunked upload"
        assert all(video["camera"] == "CAM-09" for video in upload_job["videos"])

        payload = upload_source.read_bytes()
        part_at = len(payload) // 2
        from app.api import routes_core

        make_upload_state = routes_core.upload_sessions.create_state

        def fail_for_no_space(*_args, **_kwargs):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(routes_core.upload_sessions, "create_state", fail_for_no_space)
        storage_error = c.post("/api/videos/upload-sessions", json={
            "files": [{"name": "no-space.mp4", "size": len(payload)}],
        })
        assert storage_error.status_code == 507
        assert "No space left on device" in storage_error.json()["detail"]
        monkeypatch.setattr(routes_core.upload_sessions, "create_state", make_upload_state)
        large_upload_size = 200 * 1024 ** 3
        large_session = c.post("/api/videos/upload-sessions", json={
            "files": [{"name": "large-usb-video.mp4", "size": large_upload_size}],
        })
        assert large_session.status_code == 200
        assert large_session.json()["total_bytes"] == large_upload_size

        long_upload_name = f"USB capture (special) {'x' * 220}.camera-export"
        session = c.post("/api/videos/upload-sessions", json={
            "files": [{"name": long_upload_name, "size": len(payload), "last_modified": 1234}],
            "camera_id": "CAM-09",
        }).json()
        session_id = session["session_id"]
        upload_file = session["files"][0]
        upload_url = f"/api/videos/upload-sessions/{session_id}/files/{upload_file['id']}/chunk"
        part_path = routes_core.upload_sessions.part_path

        def fail_part_write(*_args, **_kwargs):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(routes_core.upload_sessions, "part_path", fail_part_write)
        part_storage_error = c.put(
            upload_url, data={"offset": "0", "chunk_bytes": str(part_at)},
            files={"chunk": ("part.bin", payload[:part_at], "application/octet-stream")},
        )
        assert part_storage_error.status_code == 507
        assert "No space left on device" in part_storage_error.json()["detail"]
        monkeypatch.setattr(routes_core.upload_sessions, "part_path", part_path)
        first_part = c.put(
            upload_url, data={"offset": "0", "chunk_bytes": str(part_at)},
            files={"chunk": ("part.bin", payload[:part_at], "application/octet-stream")},
        )
        assert first_part.status_code == 200 and first_part.json()["uploaded_bytes"] == part_at
        stale_part = c.put(
            upload_url, data={"offset": "0", "chunk_bytes": str(part_at)},
            files={"chunk": ("part.bin", payload[:part_at], "application/octet-stream")},
        )
        assert stale_part.status_code == 409 and stale_part.json()["detail"]["expected_offset"] == part_at
        final_part = c.put(
            upload_url, data={"offset": str(part_at), "chunk_bytes": str(len(payload) - part_at)},
            files={"chunk": ("part.bin", payload[part_at:], "application/octet-stream")},
        )
        assert final_part.status_code == 200 and final_part.json()["progress"] == 1
        split_source = routes_core.split_video
        split_attempts = []

        def fail_first_split(*args, **kwargs):
            split_attempts.append(1)
            if len(split_attempts) == 1:
                raise RuntimeError("temporary chunker failure")
            return split_source(*args, **kwargs)

        monkeypatch.setattr(routes_core, "split_video", fail_first_split)
        failed_upload = c.post(f"/api/videos/upload-sessions/{session_id}/complete")
        assert failed_upload.status_code == 422
        failed_state = c.get(f"/api/videos/upload-sessions/{session_id}").json()
        assert failed_state["phase"] == "failed"
        assert "temporary chunker failure" in failed_state["error"]
        completed_upload = c.post(f"/api/videos/upload-sessions/{session_id}/complete")
        assert completed_upload.status_code == 200, completed_upload.text
        completed_state = completed_upload.json()
        assert completed_state["phase"] == "completed" and completed_state["progress"] == 1
        assert len(split_attempts) == 2
        assert len(completed_state["chunks"]) == 1 and Path(completed_state["chunks"][0]).is_file()
        repeated_completion = c.post(f"/api/videos/upload-sessions/{session_id}/complete").json()
        assert repeated_completion["chunks"] == completed_state["chunks"]
        assert len(split_attempts) == 2
        assert Path(completed_state["originals"][0]).name == "source_0001"
        manifest = json.loads(Path(completed_state["manifests"][0]).read_text(encoding="utf-8"))
        assert manifest["original_filename"] == long_upload_name
        job_request = {
            "paths": completed_state["chunks"], "recursive": False, "camera_id": "CAM-09",
            "render_annotated_video": True, "preparation_id": session_id,
            "video_date": "2026-11-25", "floor": "5th Floor", "video_remarks": "resumable session",
        }
        queued_upload = c.post("/api/jobs", json=job_request).json()
        queued_retry = c.post("/api/jobs", json=job_request).json()
        assert queued_retry["id"] == queued_upload["id"]
        assert queued_upload["total_videos"] == len(completed_state["chunks"])
        assert c.get("/api/system/status").json()["ffmpeg"] is True

        with SessionLocal() as db:
            now = datetime.now()
            live = VideoJob(status="running", progress=0.5, started_at=now - timedelta(seconds=60),
                            current_video="live.mp4", fps_actual=0.5, params={"sample_fps": 1.0},
                            total_videos=1)
            db.add(live)
            db.flush()
            db.add(JobVideo(job_id=live.id, sort_key=0, path="live.mp4", status="running",
                            start_time=datetime(2026, 11, 25, 10), duration_s=100, progress=0.55,
                            time_source="overlay"))
            live_id = live.id
            db.commit()
        live_status = c.get(f"/api/jobs/{live_id}").json()
        assert live_status["sample_fps"] == 1.0
        assert live_status["fps_actual"] == 0.5 and live_status["source_time_rate"] == 0.5
        assert live_status["current_camera_time"] == "2026-11-25T10:00:50"
        assert abs(live_status["current_position_s"] - 50) < 1e-6
        assert live_status["current_duration_s"] == 100
        assert live_status["estimated_remaining_s"] >= 50


def test_date_filters_include_only_selected_verified_day_and_all_recording_dates(tmp_root):
    init_schema()
    day_a = date(2026, 11, 26)
    day_b = date(2026, 11, 27)
    video_only_day = date(2026, 11, 28)
    with SessionLocal() as db:
        job = VideoJob(status="completed", total_videos=1, done_videos=1)
        db.add(job)
        db.flush()
        crossing_video = JobVideo(
            job_id=job.id, sort_key=0, path="crossing-midnight.mp4", camera_id="CAM-04",
            start_time=datetime(2026, 11, 26, 23, 39), duration_s=1980, status="done",
            time_source="overlay",
        )
        video_only_job = VideoJob(status="completed", total_videos=1, done_videos=1)
        db.add(video_only_job)
        db.flush()
        video_only = JobVideo(
            job_id=video_only_job.id, sort_key=0, path="video-only.mp4", camera_id="CAM-05",
            start_time=datetime(2026, 11, 28, 10), duration_s=300, status="done",
            time_source="metadata",
        )
        db.add_all([crossing_video, video_only])
        db.flush()
        activity_a = Activity(
            job_id=job.id, video_path=crossing_video.path, camera_id="CAM-04", track_id=101,
            activity_type="INTERACTION", identity_status="tracked", is_violation=True, status="closed",
            start_time=datetime(2026, 11, 26, 23, 50, 20), end_time=datetime(2026, 11, 27, 0, 2, 20),
            trigger_time=datetime(2026, 11, 27, 0, 2, 20), duration_s=720, report_date=day_a,
        )
        activity_b = Activity(
            job_id=job.id, video_path=crossing_video.path, camera_id="CAM-04", track_id=101,
            activity_type="PERSON_DETECTED", identity_status="tracked", status="closed",
            start_time=datetime(2026, 11, 27, 0, 0, 10), end_time=datetime(2026, 11, 27, 0, 0, 30),
            trigger_time=datetime(2026, 11, 27, 0, 0, 30), duration_s=20, report_date=day_b,
        )
        event_a = Activity(
            job_id=job.id, video_path=crossing_video.path, camera_id="CAM-04", track_id=101,
            activity_type="STANDING_LONG", identity_status="tracked", status="closed", is_violation=True,
            start_time=datetime(2026, 11, 26, 23, 40), end_time=datetime(2026, 11, 26, 23, 58),
            trigger_time=datetime(2026, 11, 26, 23, 50, 1), duration_s=1080, report_date=day_a,
        )
        event_b = Activity(
            job_id=job.id, video_path=crossing_video.path, camera_id="CAM-04", track_id=101,
            activity_type="INTERACTION", identity_status="tracked", status="closed", is_violation=True,
            start_time=datetime(2026, 11, 27, 0, 1), end_time=datetime(2026, 11, 27, 0, 12),
            trigger_time=datetime(2026, 11, 27, 0, 11, 1), duration_s=660, report_date=day_b,
        )
        db.add_all([activity_a, activity_b, event_a, event_b])
        db.flush()
        activity_ids = (activity_a.id, activity_b.id)
        job_id, video_id = job.id, crossing_video.id
        db.commit()

    with TestClient(app) as client:
        assert client.post("/api/auth/login", json={"username": "admin", "password": "testpass"}).status_code == 200
        selected = client.get("/api/activities", params={
            "day": day_a.isoformat(), "timestamp_mode": "verified_camera",
            "type": "INTERACTION", "include_detections": "true",
        }).json()
        assert selected["total"] == 1
        assert selected["items"][0]["id"] == activity_ids[0]
        assert selected["items"][0]["job_id"] == job_id
        assert selected["items"][0]["video_id"] == video_id
        assert selected["items"][0]["video_reference"] == "crossing-midnight.mp4"

        assert client.get("/api/activities", params={
            "day": "2026-11-30", "timestamp_mode": "verified_camera",
        }).json()["total"] == 0
        relative_day = client.get("/api/activities", params={
            "day": day_a.isoformat(), "timestamp_mode": "video_relative",
        })
        assert relative_day.status_code == 200 and relative_day.json()["total"] == 0

        available = client.get("/api/reports/dates").json()
        assert day_a.isoformat() in available and day_b.isoformat() in available
        assert video_only_day.isoformat() in available
        assert available == sorted(available, reverse=True)

        report_b = client.get(f"/api/reports/{day_b.isoformat()}").json()
        assert report_b["summary"]["videos_total"] == 1
        assert report_b["videos"][0]["video_id"] == video_id
        assert report_b["videos"][0]["job_id"] == job_id
        assert report_b["summary"]["detection_records"] == 1
        assert report_b["summary"]["total_violations"] == 1
        assert [a["id"] for p in report_b["tracked_people"] for a in p["activities"]] == [event_b.id]

        with SessionLocal() as db:
            bulk_job = VideoJob(status="completed", total_videos=125, done_videos=125)
            db.add(bulk_job)
            db.flush()
            db.add_all([
                JobVideo(
                    job_id=bulk_job.id, sort_key=index, path=f"historical-{index}.mp4",
                    start_time=datetime(2025, 1, 1) + timedelta(days=index),
                    duration_s=60, status="done", time_source="overlay",
                )
                for index in range(125)
            ])
            db.commit()
        all_dates = client.get("/api/reports/dates").json()
        assert len(all_dates) > 120
        assert "2025-01-01" in all_dates


def test_video_relative_activity_is_labeled_and_excluded_from_calendar_reports(tmp_root):
    init_schema()
    relative_start = datetime(1970, 1, 1)
    with SessionLocal() as db:
        job = VideoJob(status="completed", total_videos=1, done_videos=1)
        db.add(job)
        db.flush()
        db.add(JobVideo(job_id=job.id, sort_key=0, path="relative.mp4", camera_id="CAM-REL",
                        start_time=None, time_source="video_relative", source_start_offset_s=0,
                        duration_s=900, status="done"))
        activity = Activity(job_id=job.id, video_path="relative.mp4", camera_id="CAM-REL", track_id=41,
                            identity_status="tracked", activity_type="INTERACTION", is_violation=True,
                            status="closed", start_time=relative_start, end_time=relative_start + timedelta(seconds=625),
                            trigger_time=relative_start + timedelta(seconds=601), timestamp_mode="video_relative",
                            video_start_s=0, video_end_s=625, video_trigger_s=601, duration_s=625,
                            report_date=relative_start.date())
        db.add(activity)
        db.commit()
        activity_id = activity.id

    with TestClient(app) as client:
        assert client.post("/api/auth/login", json={"username": "admin", "password": "testpass"}).status_code == 200
        relative = client.get(f"/api/activities/{activity_id}").json()
        assert relative["timestamp_mode"] == "video_relative"
        assert relative["start_time"] is None and relative["end_time"] is None
        assert relative["start_video_time"] == "Video Time 00:00:00"
        assert relative["detection_video_time"] == "Video Time 00:10:01"
        assert relative["report_date"] is None
        assert "Calendar-based daily reports require verified CCTV time" in relative["timestamp_warning"]
        relative_list = client.get("/api/activities?timestamp_mode=video_relative&qualifying_only=true").json()
        assert relative_list["total"] == 1 and relative_list["items"][0]["id"] == activity_id
        assert "INTERACTION" in client.get("/api/activity-types?timestamp_mode=video_relative").json()
        assert client.get("/api/activities?day=1970-01-01").json()["total"] == 0
        report = client.get("/api/reports/1970-01-01").json()
        assert report["summary"]["total_violations"] == 0
        assert "Video-relative events without a recording-date grouping are excluded" in report["summary"]["timestamp_warning"]
        assert "1970-01-01" not in client.get("/api/reports/dates").json()


def test_filename_recording_date_groups_relative_events_and_can_be_corrected(tmp_root):
    init_schema()
    relative_start = datetime(1970, 1, 1)
    source_name = "WhatsApp Video 2026-11-30 at 4.43.46 PM (2).mp4"
    with SessionLocal() as db:
        job = VideoJob(status="completed", total_videos=1, done_videos=1)
        db.add(job)
        db.flush()
        video = JobVideo(
            job_id=job.id, sort_key=0, path=source_name, camera_id="CAM-WA",
            time_source="video_relative", source_start_offset_s=0, duration_s=900, status="done",
        )
        db.add(video)
        db.flush()
        tracked = Activity(
            job_id=job.id, video_path=source_name, camera_id="CAM-WA", track_id=10,
            activity_type="INTERACTION", identity_status="tracked", is_violation=True, status="closed",
            start_time=relative_start + timedelta(seconds=10),
            end_time=relative_start + timedelta(seconds=640),
            trigger_time=relative_start + timedelta(seconds=611), duration_s=630,
            report_date=relative_start.date(), timestamp_mode="video_relative",
            video_start_s=10, video_end_s=640, video_trigger_s=611,
        )
        unknown = Activity(
            job_id=job.id, video_path=source_name, camera_id="CAM-WA",
            activity_type="GROUP_DISCUSSION", identity_status="unknown", is_violation=True, status="closed",
            start_time=relative_start + timedelta(seconds=30),
            end_time=relative_start + timedelta(seconds=670),
            trigger_time=relative_start + timedelta(seconds=631), duration_s=640,
            report_date=relative_start.date(), timestamp_mode="video_relative",
            video_start_s=30, video_end_s=670, video_trigger_s=631,
        )
        db.add_all([tracked, unknown])
        db.flush()
        activity_id, unknown_id, video_id, job_id = tracked.id, unknown.id, video.id, job.id
        image = np.full((120, 160, 3), 90, np.uint8)
        for kind in ("original", "annotated"):
            store_cctv_image(
                db, image_type=kind, filename=f"{tracked.id}_{kind}.jpg",
                content=encode_jpeg(image), captured_at=tracked.trigger_time or tracked.start_time,
                activity=tracked,
            )
        db.commit()
    init_schema()

    from app.reports.pdf import _activity_time
    with TestClient(app) as client:
        assert client.post("/api/auth/login", json={"username": "admin", "password": "testpass"}).status_code == 200
        available = client.get("/api/reports/dates").json()
        assert "2026-11-30" in available
        assert available == sorted(available, reverse=True)

        selected = client.get("/api/activities", params={
            "day": "2026-11-30",
            "qualifying_only": "true", "limit": 20,
        }).json()
        assert selected["total"] == 2
        event = next(item for item in selected["items"] if item["id"] == activity_id)
        assert event["video_id"] == video_id and event["job_id"] == job_id
        assert event["timestamp_mode"] == "video_relative"
        assert event["start_time"] is None and event["detection_time"] is None
        assert event["start_video_time"] == "Video Time 00:00:10"
        assert event["detection_video_time"] == "Video Time 00:10:11"
        assert event["recording_date"] == "2026-11-30"
        assert event["recording_date_source"] == "filename"
        assert event["has"]["original"] and event["has"]["annotated"]
        assert client.get(event["evidence_urls"]["original"]).status_code == 200
        assert client.get(event["evidence_urls"]["annotated"]).status_code == 200
        assert client.get(f"/api/activities?day=2026-11-30&type=INTERACTION").json()["total"] == 1

        report = client.get("/api/reports/2026-11-30", params={"job_id": job_id}).json()
        assert report["summary"]["videos_total"] == report["summary"]["videos_processed"] == 1
        assert report["summary"]["total_violations"] == 1
        assert report["videos"][0]["recording_date_source"] == "filename"
        assert report["videos"][0]["timestamp_source"] == "video_relative"
        assert report["videos"][0]["start_time"] is None
        report_event = next(a for p in report["tracked_people"] for a in p["activities"])
        assert report_event["recording_date"] == "2026-11-30"
        assert report_event["start_video_time"] == "Video Time 00:00:10"
        assert _activity_time(report["unidentified"][0], "start") == "Video Time 00:00:30"

        pdf = client.get("/api/reports/2026-11-30/pdf")
        assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
        xlsx = client.get("/api/reports/2026-11-30/xlsx")
        assert xlsx.status_code == 200 and xlsx.content.startswith(b"PK")
        from openpyxl import load_workbook
        import io
        workbook = load_workbook(io.BytesIO(xlsx.content), data_only=True)
        activities = workbook["Activities"]
        row = next(row for row in activities.iter_rows(min_row=2) if row[2].value == f"EV-{activity_id:06d}")
        assert row[11].value.date() == date(2026, 11, 30)
        assert row[12].value == "filename"
        assert row[13].value == "video_relative"
        assert row[14].value == "Video Time 00:00:10"
        assert row[17].value == "Video Time 00:10:11"

        corrected = client.patch(
            f"/api/jobs/{job_id}/videos/{video_id}/recording-date",
            json={"recording_date": "2026-12-01"},
        )
        assert corrected.status_code == 200
        assert corrected.json()["recording_date"] == "2026-12-01"
        assert corrected.json()["recording_date_source"] == "manual"
        assert client.get("/api/activities?day=2026-11-30").json()["total"] == 0
        moved = client.get("/api/activities?day=2026-12-01").json()
        assert {item["id"] for item in moved["items"]} == {activity_id, unknown_id}
        corrected_report = client.get("/api/reports/2026-12-01").json()
        assert corrected_report["summary"]["total_violations"] == 1
        assert corrected_report["videos"][0]["recording_date_source"] == "manual"
        for endpoint in ("/api/activities", "/api/activity-persons", "/api/activity-types", "/api/activity-cameras"):
            invalid_mode = client.get(endpoint, params={"timestamp_mode": "recording_date"})
            assert invalid_mode.status_code == 422
            assert invalid_mode.json()["detail"] == "timestamp_mode must be verified_camera or video_relative"


def test_job_scoped_activity_pages_and_reports_exclude_other_videos(tmp_root):
    init_schema()
    day = date(2026, 11, 30)
    relative_epoch = datetime(1970, 1, 1)
    with SessionLocal() as db:
        jobs = []
        for name, chunks in (("older-video.mp4", ["older-video.mp4"]),
                             ("latest-video.mp4", ["latest-chunk-001.mp4", "latest-chunk-002.mp4"])):
            job = VideoJob(status="completed", total_videos=len(chunks), done_videos=len(chunks))
            db.add(job)
            db.flush()
            for index, chunk in enumerate(chunks):
                path = f"{job.id}/{chunk}"
                db.add(JobVideo(
                    job_id=job.id, sort_key=index, path=path, camera_id="CAM-UNKNOWN",
                    time_source="video_relative", source_start_offset_s=index * 300,
                    recording_date=day, recording_date_source="filename",
                    duration_s=300, status="done", progress=1.0, frames_processed=600,
                ))
                if name == "older-video.mp4" or index == 0:
                    track_id = 10 if name == "older-video.mp4" else 21
                    activity_type = "STANDING_LONG" if name == "older-video.mp4" else "INTERACTION"
                    start_s = index * 300 + 10
                    db.add(Activity(
                        job_id=job.id, video_path=path, camera_id="CAM-UNKNOWN", track_id=track_id,
                        identity_status="unknown", identity_source="bytetrack",
                        activity_type=activity_type, is_violation=True, status="closed",
                        start_time=relative_epoch + timedelta(seconds=start_s),
                        end_time=relative_epoch + timedelta(seconds=start_s + 625),
                        trigger_time=relative_epoch + timedelta(seconds=start_s + 601),
                        timestamp_mode="video_relative", video_start_s=start_s,
                        video_end_s=start_s + 625, video_trigger_s=start_s + 601,
                        duration_s=625, report_date=relative_epoch.date(),
                    ))
            jobs.append(job)
        db.commit()
        older_job_id, latest_job_id = jobs[0].id, jobs[1].id

    with TestClient(app) as client:
        assert client.post("/api/auth/login", json={"username": "admin", "password": "testpass"}).status_code == 200
        sources = client.get(f"/api/reports/{day}/sources").json()
        source_ids = [source["job_id"] for source in sources]
        assert source_ids.index(latest_job_id) < source_ids.index(older_job_id)
        latest_source = next(source for source in sources if source["job_id"] == latest_job_id)
        assert latest_source["chunk_count"] == 2 and latest_source["job_status"] == "completed"

        activities = client.get("/api/activities", params={
            "day": day.isoformat(), "job_id": latest_job_id, "qualifying_only": "true",
        }).json()
        assert activities["total"] == 1
        assert activities["items"][0]["job_id"] == latest_job_id
        assert activities["items"][0]["type"] == "INTERACTION"
        assert client.get("/api/activity-types", params={
            "day": day.isoformat(), "job_id": latest_job_id,
        }).json() == ["INTERACTION"]
        assert client.get("/api/activity-cameras", params={
            "day": day.isoformat(), "job_id": latest_job_id,
        }).json() == ["CAM-UNKNOWN"]
        people = client.get("/api/activity-persons", params={
            "day": day.isoformat(), "job_id": latest_job_id,
        }).json()
        assert len(people) == 1 and people[0]["track_id"] == 21
        overview = client.get("/api/dashboard/overview", params={
            "day": day.isoformat(), "job_id": latest_job_id,
        }).json()
        assert overview["violations"] == 1 and overview["persons_detected"] == 1

        report = client.get(f"/api/reports/{day}", params={"job_id": latest_job_id}).json()
        assert report["summary"]["job_id"] == latest_job_id
        assert report["summary"]["videos_total"] == report["summary"]["videos_processed"] == 2
        assert report["summary"]["total_violations"] == 1
        assert len(report["tracked_people"]) == 1
        assert report["tracked_people"][0]["job_id"] == latest_job_id
        assert report["tracked_people"][0]["activities"][0]["type"] == "INTERACTION"
        pdf = client.get(f"/api/reports/{day}/pdf", params={"job_id": latest_job_id})
        assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
        xlsx = client.get(f"/api/reports/{day}/xlsx", params={"job_id": latest_job_id})
        assert xlsx.status_code == 200 and xlsx.content.startswith(b"PK")
        from openpyxl import load_workbook
        import io
        workbook = load_workbook(io.BytesIO(xlsx.content), data_only=True)
        activity_row = next(
            row for row in workbook["Activities"].iter_rows(min_row=2)
            if row[2].value == f"EV-{activities['items'][0]['id']:06d}"
        )
        assert activity_row[16].value == "625.00 s (10m 25s)"
