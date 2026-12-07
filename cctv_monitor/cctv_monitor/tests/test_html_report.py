from datetime import datetime

import numpy as np

from app.db import Activity, SessionLocal, init_schema
from app.pipeline.store import encode_jpeg, store_cctv_image
from app.reports.html import _image_data, build_html


def test_html_report_embeds_evidence_and_keeps_each_person_with_events(tmp_path):
    day = datetime(2026, 11, 30).date()
    image = np.full((32, 48, 3), 120, dtype=np.uint8)
    content = encode_jpeg(image)
    init_schema()
    with SessionLocal() as db:
        first = Activity(
            activity_type="INTERACTION", start_time=datetime(2026, 11, 30, 10),
            report_date=day, timestamp_mode="video_relative",
        )
        second = Activity(
            activity_type="GROUP_DISCUSSION", start_time=datetime(2026, 11, 30, 11),
            report_date=day, timestamp_mode="video_relative",
        )
        db.add_all([first, second])
        db.flush()
        store_cctv_image(
            db, image_type="annotated", filename=f"{first.id}_annotated.jpg",
            content=content, captured_at=first.start_time, activity=first,
        )
        store_cctv_image(
            db, image_type="face", filename=f"{first.id}_face.jpg",
            content=content, captured_at=first.start_time, activity=first,
        )
        db.commit()
        first_id, second_id = first.id, second.id
    rep = {
        "date": day.isoformat(),
        "generated_at": datetime(2026, 12, 3, 10, 0),
        "summary": {"job_id": 7, "persons_detected": 1},
        "people": [{
            "employee_id": "EMP-1",
            "name": "Alice <script>",
            "department": "Operations",
            "designation": "Associate",
            "team_leader": "Lead",
            "activities": [
                {
                    "id": first_id,
                    "type": "INTERACTION",
                    "is_violation": True,
                    "label": "Standing and Talking",
                    "track_id": 14,
                    "person_id": "Person 14",
                    "start_video_time": "Video Time 00:01:00",
                    "end_video_time": "Video Time 00:01:30",
                    "detection_video_time": "Video Time 00:01:05",
                    "timestamp_mode": "video_relative",
                    "duration_s": 30,
                    "confidence": 0.9,
                    "face_status": "available",
                    "image_types": {"annotated", "face"},
                },
                {
                    "id": second_id,
                    "type": "GROUP_DISCUSSION",
                    "is_violation": True,
                    "label": "Standing and Talking",
                    "track_id": 14,
                    "start_video_time": "Video Time 00:02:00",
                    "end_video_time": "Video Time 00:02:20",
                    "detection_video_time": "Video Time 00:02:05",
                    "timestamp_mode": "video_relative",
                    "duration_s": 20,
                    "confidence": None,
                    "face_status": "unavailable",
                },
            ],
        }],
        "tracked_people": [],
        "unidentified": [],
    }

    path = build_html(rep, tmp_path / "report.html")
    document = path.read_text(encoding="utf-8")

    assert document.index("EMP-1") < document.index("Interaction evidence")
    assert "Alice &lt;script&gt;" in document
    assert "<script>" not in document
    assert document.count('src="data:image/jpeg;base64,') == 2
    assert "Face image unavailable" in document
    assert "Video Time 00:01:00" in document
    assert "Unique tracked persons</span><strong>1</strong>" in document


def test_html_report_treats_empty_image_as_unavailable():
    init_schema()
    assert _image_data(999999, "original") is None
