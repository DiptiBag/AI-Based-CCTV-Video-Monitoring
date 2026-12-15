import io
from datetime import datetime, timedelta

import cv2
import numpy as np

from app.config import settings
from app.db import Employee, EmployeeFace, EmployeeRecognition, JobVideo, SessionLocal, VideoJob, init_schema
from app.pipeline.identity import (
    S3_FACE_IMAGE_BASE_PATH,
    TARGET_EMPLOYEE,
    IdentityBook,
    enroll_target_employee,
)
from app.pipeline.processor import VideoMeta, VideoProcessor
from app.pipeline.store import load_cctv_image
from app.vision.faces import FaceDet
from app.vision.persons import Person
from app.video.reader import VideoInfo


class FakeFaceEngine:
    embedding_model = "insightface-buffalo_l-v1"

    def __init__(self):
        self.detect_calls = 0

    def detect(self, frame, roi=None, min_side=320):
        self.detect_calls += 1
        landmarks = np.array([[50, 30], [70, 30], [60, 40], [50, 50], [70, 50]], np.float32)
        return [FaceDet((40, 20, 60, 50), 0.99, landmarks)]

    def embed(self, frame, face):
        embedding = np.zeros(512, np.float32)
        embedding[0] = 1.0
        return embedding


def test_target_employee_s3_images_are_cached_and_enrolled_once(monkeypatch, tmp_root):
    init_schema()
    monkeypatch.setattr(settings, "reference_faces_dir", tmp_root / "reference_faces")
    requested = []

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def fake_urlopen(request, timeout=None):
        requested.append(request.full_url)
        image = np.full((160, 160, 3), len(requested) * 40, np.uint8)
        encoded, buffer = cv2.imencode(".jpg", image)
        assert encoded
        assert timeout is None or timeout >= 15
        return Response(buffer.tobytes())

    monkeypatch.setattr("app.pipeline.identity.urlopen", fake_urlopen)
    faces = FakeFaceEngine()
    with SessionLocal() as db:
        report = enroll_target_employee(db, faces)
        db.add(EmployeeFace(
            employee_id="FI-0901", image_path="unrelated.jpg", file_hash="unrelated",
            embedding_model="opencv-sface",
            embedding=np.zeros(128, np.float32).tobytes(),
        ))
        db.flush()
        book = IdentityBook.from_db(
            db, {TARGET_EMPLOYEE["employee_code"]}, report["reference_hashes"],
            embedding_model=faces.embedding_model,
        )
        rows = db.query(EmployeeFace).filter_by(employee_id="FI-0901").all()
        employee = db.get(Employee, "FI-0901")
        assert report["loaded"] == 3
        assert report["enrolled"] == 3
        assert len(report["reference_hashes"]) == 3
        assert len(rows) == 4 and book.ids == ["FI-0901"] * 3
        assert employee.name == "Akash Tiwari"
        assert employee.designation == "Escalation Manager"
        assert employee.department == "Operations OLI"

        calls_after_first_enrollment = faces.detect_calls
        second_report = enroll_target_employee(db, faces)
        assert second_report["loaded"] == 3
        assert second_report["embeddings"] == 4
        assert faces.detect_calls == calls_after_first_enrollment

    assert requested == [
        S3_FACE_IMAGE_BASE_PATH + filename for filename in TARGET_EMPLOYEE["image_filenames"]
    ]


def test_confirmed_target_track_saves_timestamped_red_box_evidence(monkeypatch, tmp_root):
    import app.pipeline.processor as processor_module

    init_schema()
    monkeypatch.setattr(settings, "sample_fps", 0.5)
    monkeypatch.setattr(settings, "data_dir", tmp_root / "data")
    monkeypatch.setattr(settings, "evidence_dir", tmp_root / "evidence")
    monkeypatch.setattr(settings, "min_face_votes", 2)
    monkeypatch.setattr(settings, "face_match_threshold", 0.4)
    monkeypatch.setattr(settings, "face_match_margin", 0.05)
    monkeypatch.setattr(settings, "face_min_px", 40)
    monkeypatch.setattr(processor_module, "frame_quality", lambda frame: {"flags": []})
    monkeypatch.setattr(
        processor_module, "face_quality",
        lambda *args: {"status": "good", "score": 0.9, "view": "front", "yaw_ratio": 0.05},
    )
    def standing_posture(self, *args):
        self.state = "standing"
        return self.state

    monkeypatch.setattr(processor_module.TrackPosture, "update", standing_posture)
    overlay_labels = []
    draw_evidence = processor_module.draw_evidence

    def capture_overlay(*args, **kwargs):
        overlay_labels.extend(args[2] if len(args) > 2 else [])
        overlay_labels.extend(line for _, lines in kwargs.get("extra_boxes", []) for line in lines)
        return draw_evidence(*args, **kwargs)

    monkeypatch.setattr(processor_module, "draw_evidence", capture_overlay)

    class Reader:
        backend = "opencv"
        info = VideoInfo(2, 200, 140, 2, 2.5, "test", "opencv")

        def frames(self, step_s, start_s=0.0, skip_fn=None):
            for index in range(5):
                yield index * 0.5, index, np.zeros((140, 200, 3), np.uint8)

        def close(self):
            pass

    class Detector:
        def track(self, frame, first):
            index = getattr(self, "index", 0)
            self.index = index + 1
            # Alternate positions so displacement exceeds the walk threshold (~48px)
            # while the fixed fake face (center ~70,45) stays inside this track's box.
            x = 10 if index % 2 == 0 else 60
            return [Person(9, (x, 10, x + 100, 130), 0.95, None)]

    monkeypatch.setattr(processor_module, "open_video", lambda *args, **kwargs: Reader())
    writer_rates = []
    writer = processor_module.AnnotatedVideoWriter

    def capture_writer(path, size, sample_fps):
        writer_rates.append(sample_fps)
        return writer(path, size, sample_fps)

    monkeypatch.setattr(processor_module, "AnnotatedVideoWriter", capture_writer)
    faces = FakeFaceEngine()
    book = IdentityBook()
    book.ids = ["FI-0901"]
    book.mat = np.zeros((1, 512), np.float32)
    book.mat[0, 0] = 1.0

    start = datetime(2026, 11, 26, 10, 0)
    with SessionLocal() as db:
        if db.get(Employee, "FI-0901") is None:
            db.add(Employee(employee_id="FI-0901", name="Akash Tiwari", department="Operations OLI",
                            designation="Escalation Manager"))
        job = VideoJob(status="running")
        db.add(job)
        db.commit()
        job_id = job.id

    video_path = str(tmp_root / "CAM-01_test.avi")
    processor = VideoProcessor(Detector(), faces, None, None, book, {}, render_output=True, sample_fps=2.0)
    chain = processor.new_chain("CAM-01")
    video_result = processor.run_video(VideoMeta(video_path, "CAM-01", start, job_id), chain)

    with SessionLocal() as db:
        result = db.query(EmployeeRecognition).filter_by(job_id=job_id).one()
        assert result.employee_id == "FI-0901"
        assert result.tracking_id == 9
        assert result.within_two_minutes is True
        assert result.recognized_at - result.first_seen <= timedelta(seconds=120)
        assert result.visible_duration_s >= 1.5
        assert result.movement_duration_s > 0
        assert result.recognition_confidence > 0.9
        stored = load_cctv_image(db, recognition_id=result.id, image_type="recognition")
        assert stored is not None and stored[1] == "image/jpeg"
        annotated = cv2.imdecode(np.frombuffer(stored[0], np.uint8), cv2.IMREAD_COLOR)
        red_pixels = ((annotated[..., 2] > 200) & (annotated[..., 1] < 60) & (annotated[..., 0] < 60)).sum()
        assert red_pixels > 50
        from app.api.routes_core import _job_dict

        payload = _job_dict(db.get(VideoJob, job_id), with_videos=True, db=db)
        recognition = payload["employee_recognitions"][0]
        assert recognition["employee_name"] == "Akash Tiwari"
        assert recognition["evidence_url"] == f"/api/recognitions/{result.id}/evidence"

    assert {
        "Employee Code: FI-0901",
        "Employee Name: Akash Tiwari",
        "Designation: Escalation Manager",
        "Department: Operations OLI",
        "Tracking ID: 9",
        "Recognition Confidence: 100%",
    }.issubset(set(overlay_labels))
    assert writer_rates == [2.0]
    processed_video = settings.data_dir / video_result["processed_path"]
    capture = cv2.VideoCapture(str(processed_video))
    assert capture.isOpened()
    ok, annotated = capture.read()
    capture.release()
    assert ok
    red_pixels = ((annotated[..., 2] > 170) & (annotated[..., 1] < 90) & (annotated[..., 0] < 90)).sum()
    assert red_pixels == 0


def test_annotated_video_covers_off_hours_and_evaluates_conversations(monkeypatch, tmp_root):
    import app.pipeline.processor as processor_module

    init_schema()
    monkeypatch.setattr(settings, "sample_fps", 2.0)
    monkeypatch.setattr(settings, "data_dir", tmp_root / "data")
    monkeypatch.setattr(processor_module, "frame_quality", lambda frame: {"flags": []})

    class Reader:
        backend = "opencv"
        info = VideoInfo(2, 200, 140, 2, 2.5, "test", "opencv")

        def frames(self, step_s, start_s=0.0, skip_fn=None):
            for index in range(5):
                yield index * 0.5, index, np.zeros((140, 200, 3), np.uint8)

        def close(self):
            pass

    class Detector:
        def track(self, frame, first):
            return [Person(4, (20, 10, 120, 130), 0.95, None)]

    monkeypatch.setattr(processor_module, "open_video", lambda *args, **kwargs: Reader())
    with SessionLocal() as db:
        job = VideoJob(status="running")
        db.add(job)
        db.commit()
        job_id = job.id

    processor = VideoProcessor(Detector(), None, None, None, IdentityBook(), {}, render_output=True)
    chain = processor.new_chain("CAM-01")
    evaluated_at = []
    engine_step = chain.engine.step

    def evaluate(ts, *args):
        evaluated_at.append(ts)
        return engine_step(ts, *args)

    monkeypatch.setattr(chain.engine, "step", evaluate)
    result = processor.run_video(
        VideoMeta("CAM-01_off_hours.mp4", "CAM-01", datetime(2026, 11, 26, 20), job_id), chain
    )

    assert result["coverage_verified"] is True
    assert len(evaluated_at) == 5
    assert result["processed_path"].startswith(f"processed_videos/{job_id}/")
    output = settings.data_dir / result["processed_path"]
    assert output.is_file()
    capture = cv2.VideoCapture(str(output))
    assert capture.isOpened()
    assert capture.get(cv2.CAP_PROP_FPS) == 2.0
    assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 5
    annotated_ok, annotated = capture.read()
    capture.release()
    assert annotated_ok
    red_pixels = ((annotated[..., 2] > 170) & (annotated[..., 1] < 90) & (annotated[..., 0] < 90)).sum()
    assert red_pixels == 0


def test_processed_video_endpoint_requires_auth_and_serves_job_chunk(monkeypatch, tmp_root):
    import os

    from fastapi.testclient import TestClient

    os.environ["DISABLE_JOB_MANAGER"] = "1"
    os.environ["DISABLE_TEMP_CLEANUP"] = "1"
    from app.main import app

    init_schema()
    monkeypatch.setattr(settings, "data_dir", tmp_root / "data")
    output = settings.data_dir / "processed_videos" / "job-video-test.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 2, (32, 24))
    for _ in range(2):
        writer.write(np.zeros((24, 32, 3), np.uint8))
    writer.release()
    expected_content = output.read_bytes()
    relative_path = "processed_videos/job-video-test.mp4"

    with SessionLocal() as db:
        job = VideoJob(status="completed", total_videos=1, done_videos=1)
        db.add(job)
        db.flush()
        video = JobVideo(job_id=job.id, sort_key=0, path="source.dav", status="done",
                         processed_path=relative_path)
        db.add(video)
        db.commit()
        job_id, video_id = job.id, video.id

    with TestClient(app) as client:
        url = f"/api/jobs/{job_id}/videos/{video_id}/processed"
        assert client.get(url).status_code == 401
        assert client.post("/api/auth/login", json={"username": "admin", "password": "testpass"}).status_code == 200
        response = client.get(url)
        assert response.status_code == 200
        assert response.headers["content-type"] == "video/mp4"
        assert "attachment" not in response.headers.get("content-disposition", "")
        assert response.content == expected_content
        partial_response = client.get(url, headers={"Range": "bytes=0-63"})
        assert partial_response.status_code == 206
        assert partial_response.headers["content-range"].startswith("bytes 0-63/")
        payload = client.get(f"/api/jobs/{job_id}").json()
        assert payload["videos"][0]["processed_video_url"] == url
        assert client.get(f"/api/jobs/{job_id}/videos/999/processed").status_code == 404
