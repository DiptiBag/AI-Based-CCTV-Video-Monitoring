"""End-to-end pipeline test: real video file -> reader -> processor -> rules -> evidence -> DB -> breaks -> reports.
Only the neural detector is replaced by a scripted fake (models are not needed to test the logic)."""
from datetime import date, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.config import settings
from app.db import Activity, Employee, JobVideo, SessionLocal, VideoJob, init_schema
from app.pipeline.identity import IdentityBook
from app.pipeline.processor import VideoMeta, VideoProcessor
from app.pipeline.store import load_cctv_image
from app.reports.builder import build_daily_report
from app.vision.persons import Person
from app.video.reader import VideoInfo, VideoReadError

POLY = [[0.3, 0.2], [0.7, 0.2], [0.7, 0.9], [0.3, 0.9]]


class FakeDetector:
    def __init__(self, step=0.5):
        self.n, self.step = 0, step

    def track(self, frame, first):
        t = self.n * self.step
        self.n += 1
        if 800 <= t < 900:
            return [Person(1, (120, 10, 155, 110), 0.9, None)]  # visibly away from the mapped workstation
        if 60 <= t < 380:
            return [Person(1, (120, 10, 155, 110), 0.9, None)]      # standing and away from the mapped workstation
        return [Person(1, (50, 40, 110, 110), 0.9, None)]          # wide box -> sitting


class FakePhoneDetector:
    def __init__(self):
        self.n = 0

    def phone_in_use(self, frame, person):
        t = self.n * 0.5
        self.n += 1
        return 500 <= t < 820


def make_video(path, seconds=930, fps=2):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 120))
    for i in range(seconds * fps):
        f = np.full((120, 160, 3), 90, np.uint8)
        cv2.putText(f, str(i % 100), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        w.write(f)
    w.release()


def test_end_to_end(tmp_root):
    settings.seat_identity_min_s = 10
    settings.sample_fps = 2.0
    init_schema()
    video = tmp_root / "videos" / "CAM-01_20261126_100000.avi"
    recording_start = datetime(2026, 11, 26, 10, 0, 0)
    with SessionLocal() as db:
        db.add(Employee(employee_id="EMP001", name="Asha Verma", department="HR", designation="Executive",
                        team_leader="Rohit Mehta", seat_camera="CAM-01", seat_polygon=POLY))
        job = VideoJob(status="completed", total_videos=1, done_videos=1)
        db.add(job)
        db.flush()
        db.add(JobVideo(job_id=job.id, sort_key=0, path=str(video), camera_id="CAM-01",
                        start_time=recording_start, time_source="overlay", duration_s=930, status="done"))
        db.commit()
        job_id = job.id
    make_video(video)
    emps = {"EMP001": {"name": "Asha Verma", "group": "C2C", "polygon": POLY, "seat_camera": "CAM-01"}}
    proc = VideoProcessor(
        FakeDetector(), None, FakePhoneDetector(), None, IdentityBook(), emps,
        enabled_activity_types=("INTERACTION", "GROUP_DISCUSSION"),
    )
    v = VideoMeta(str(video), "CAM-01", recording_start, job_id=job_id)
    st = proc.new_chain("CAM-01")
    res = proc.run_video(v, st)
    proc.finish_chain(st, v)
    assert res["frames"] > 1800
    assert proc.stats["person_samples"] > 0
    assert proc.stats["non_standing_samples"] > 0
    assert proc.stats["standing_samples"] == 0
    assert proc.stats["conversation_eligible_samples"] == 0
    assert proc.stats["rule_interaction_observations"] == 0
    assert proc.stats["interaction_triggers"] == 0
    assert res["stage_diagnostics"]["person_samples"] == proc.stats["person_samples"]
    assert res["stage_diagnostics"]["standing_samples"] == 0
    assert res["stage_diagnostics"]["peak_interaction_episode_s"] == 0

    with SessionLocal() as db:
        rows = db.query(Activity).filter(Activity.video_path == str(video)).order_by(Activity.start_time).all()
        # Seated people must not create PERSON_DETECTED rows, evidence, or conversations.
        assert rows == []
        rep = build_daily_report(db, date(2026, 11, 26), job_id=job_id)
        assert rep["summary"]["detection_records"] == 0
        assert rep["tracked_people"] == [] and rep["unidentified"] == []


def test_person_detection_closes_at_last_standing_time_not_recording_end(tmp_root):
    from app.pipeline.processor import TrackState

    init_schema()
    stood = datetime(2026, 12, 5, 11, 0, 0)
    with SessionLocal() as db:
        row = Activity(
            camera_id="CAM1", track_id=1, activity_type="PERSON_DETECTED", is_violation=False, status="open",
            start_time=stood, end_time=stood + timedelta(seconds=5), trigger_time=stood + timedelta(seconds=5),
            duration_s=5.0, timestamp_mode="verified_camera", report_date=stood.date(),
        )
        db.add(row)
        db.commit()
        row_id = row.id
    proc = VideoProcessor(FakeDetector(), None, None, None, IdentityBook(), {})
    st = proc.new_chain("CAM1")
    st.tracks[1] = TrackState(
        person_detection_id=row_id, standing_since=stood, last_standing=stood + timedelta(seconds=7),
    )
    proc._close_person_detections(st, stood + timedelta(minutes=15))
    with SessionLocal() as db:
        row = db.get(Activity, row_id)
        assert row.status == "closed"
        assert row.end_time == stood + timedelta(seconds=7)
        assert row.duration_s == 7.0


def test_standing_alone_after_a_tracking_break_continues_the_same_event(tmp_root):
    init_schema()
    start = datetime(2026, 12, 5, 11, 38, 12)
    end = datetime(2026, 12, 5, 11, 43, 29)
    with SessionLocal() as db:
        job = VideoJob(status="running", total_videos=1)
        db.add(job)
        db.flush()
        row = Activity(
            job_id=job.id, camera_id="CAM1", track_id=3434, activity_type="STANDING_LONG", is_violation=True,
            status="closed", start_time=start, end_time=end, trigger_time=start, duration_s=317.0,
            timestamp_mode="verified_camera", report_date=start.date(),
            bbox={"x1": 400, "y1": 0, "x2": 520, "y2": 330, "w": 1920, "h": 1080},
        )
        db.add(row)
        db.commit()
        job_id, row_id = job.id, row.id
    proc = VideoProcessor(FakeDetector(), None, None, None, IdentityBook(), {})
    v = VideoMeta("chunk.mp4", "CAM1", start, job_id=job_id)
    resumed = end + timedelta(seconds=18)
    assert proc._standing_continuation(v, (395, 4, 512, 328), resumed) == row_id
    assert proc._standing_continuation(v, (1200, 300, 1320, 630), resumed) is None
    assert proc._standing_continuation(v, (395, 4, 512, 328), end + timedelta(minutes=3)) is None


def test_opencv_decode_error_continues_from_ffmpeg(monkeypatch, tmp_root):
    import app.pipeline.processor as processor_module

    frame = np.zeros((120, 160, 3), np.uint8)
    calls = []

    class Reader:
        def __init__(self, backend):
            self.backend = backend
            self.info = VideoInfo(25, 160, 120, 25, 1.0, "test", backend)

        def frames(self, step_s, start_s=0.0, skip_fn=None):
            if self.backend == "opencv":
                yield 0.0, 0, frame
                raise VideoReadError("simulated damaged packet")
            assert start_s == 0.5
            yield 0.5, 12, frame

        def close(self):
            pass

    def open_reader(path, backend=None):
        calls.append(backend)
        return Reader(backend or "opencv")

    class EmptyDetector:
        def track(self, frame, first):
            return []

    monkeypatch.setattr(processor_module, "open_video", open_reader)
    monkeypatch.setattr(settings, "reader_backend", "auto")
    proc = VideoProcessor(
        EmptyDetector(), None, None, None, IdentityBook(), {},
        enabled_activity_types=("MOVEMENT",),
    )
    st = proc.new_chain("CAM-01")
    meta = VideoMeta(str(tmp_root / "broken.mp4"), "CAM-01", datetime(2026, 11, 26, 10))
    result = proc.run_video(meta, st)
    assert result["backend"] == "ffmpeg" and result["frames"] == 2
    assert calls == [None, "ffmpeg"]


def test_sitting_tracks_keep_no_person_or_standing_evidence(monkeypatch, tmp_root):
    import app.pipeline.processor as processor_module

    class OnePerson:
        def track(self, frame, first):
            return [Person(7, (20, 10, 70, 110), 0.9, None)]

    class FaceEngine:
        pass

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    monkeypatch.setattr(processor_module, "frame_quality", lambda _frame: {"score": 100, "flags": []})
    processor = VideoProcessor(OnePerson(), FaceEngine(), None, None, IdentityBook(), {})
    face_calls = []
    recognition_calls = []
    persist_calls = []
    monkeypatch.setattr(processor, "_face_step", lambda *args: face_calls.append(args))
    monkeypatch.setattr(processor, "_save_recognition", lambda *args, **kwargs: recognition_calls.append(args))
    real_persist = processor._persist_person_detections

    def wrapped_persist(*args, **kwargs):
        persist_calls.append(True)
        return real_persist(*args, **kwargs)

    monkeypatch.setattr(processor, "_persist_person_detections", wrapped_persist)
    chain = processor.new_chain("CAM-01")
    now = datetime(2026, 11, 26, 10, 0)
    video = VideoMeta(str(tmp_root / "seated.mp4"), "CAM-01", now, job_id=1)

    processor._frame(now, 0.0, frame, True, video, chain)
    processor._flush_recognition_tracks(video, chain)

    track = chain.tracks[7]
    assert track.posture.state == "sitting"
    # Seated people are never PERSON_DETECTED; conversation evidence may be kept for
    # standing↔sitting interactions, but recognition still requires standing.
    assert not track.person_evidence_samples and track.last_person_sample is None
    assert track.person_detection_id is None
    assert persist_calls  # called, but standing gate skips the seated track
    assert recognition_calls == []
    assert face_calls  # clear-face bank for a possible standing partner interaction


def test_face_evidence_requires_a_quality_approved_crop():
    import app.pipeline.processor as processor_module

    processor = VideoProcessor(FakeDetector(), None, None, None, IdentityBook(), {})
    stamp = datetime(2026, 11, 26, 10, 0)
    bank = processor_module.FaceBank()
    bank.add(processor_module.FaceCand(
        np.zeros((64, 64, 3), dtype=np.uint8), {"status": "low_quality", "score": 0.5}, stamp
    ))

    assert processor._pick_face(bank, stamp, stamp) == (None, None)


def test_tracker_state_is_preserved_across_contiguous_video_chunks(monkeypatch, tmp_root):
    import app.pipeline.processor as processor_module

    frame = np.zeros((120, 160, 3), np.uint8)
    calls = []

    class Reader:
        info = VideoInfo(2, 160, 120, 2, 1.0, "test", "opencv")
        backend = "opencv"

        def frames(self, step_s, start_s=0.0, skip_fn=None):
            yield 0.0, 0, frame
            yield 0.5, 1, frame

        def close(self):
            pass

    class Detector:
        def track(self, frame, first):
            calls.append(first)
            return [Person(7, (50, 20, 100, 110), 0.9, None)]

    monkeypatch.setattr(processor_module, "open_video", lambda path, backend=None: Reader())
    proc = VideoProcessor(Detector(), None, None, None, IdentityBook(), {})
    st = proc.new_chain("CAM-01")
    start = datetime(2026, 11, 26, 10)

    proc.run_video(VideoMeta(str(tmp_root / "one.mp4"), "CAM-01", start), st)
    first_state = st.tracks[7]
    proc.run_video(VideoMeta(str(tmp_root / "two.mp4"), "CAM-01", start.replace(second=1)), st)
    proc.finish_chain(st, None)

    assert calls == [True, False, False, False]
    assert st.tracks[7] is first_state and len(first_state.posture.history) == 4
    with SessionLocal() as db:
        rows = db.query(Activity).filter_by(camera_id="CAM-01", video_path=str(tmp_root / "one.mp4")).all()
        assert rows == []


def test_conversation_pipeline_scans_verified_video_outside_work_hours(monkeypatch, tmp_root):
    import app.pipeline.processor as processor_module

    frame = np.zeros((120, 160, 3), np.uint8)
    calls = []
    reader_backends = []

    class Reader:
        info = VideoInfo(1, 160, 120, 2, 2.0, "test", "opencv")
        backend = "opencv"

        def frames(self, step_s, start_s=0.0, skip_fn=None):
            assert skip_fn(0.0) is None
            yield 0.0, 0, frame
            yield 0.5, 1, frame
            yield 1.0, 2, frame
            yield 1.5, 3, frame

        def close(self):
            pass

    class Detector:
        def track(self, frame, first):
            calls.append(first)
            return []

    def open_reader(path, backend=None):
        reader_backends.append(backend)
        return Reader()

    monkeypatch.setattr(processor_module, "open_video", open_reader)
    processor = VideoProcessor(Detector(), None, None, None, IdentityBook(), {})
    chain = processor.new_chain("CAM-01", timestamp_mode="verified_camera")
    video = VideoMeta(
        str(tmp_root / "before-opening.mp4"), "CAM-01", datetime(2026, 11, 26, 8, 0)
    )

    result = processor.run_video(video, chain)

    assert result["frames"] == 4
    assert reader_backends == ["ffmpeg"]
    assert calls == [True, False, False, False]
    assert chain.engine.enforce_schedule is True


@pytest.mark.parametrize(
    "positions,error",
    [
        ([0.0], "analysis ended"),
        ([0.0, 0.5, 1.75, 2.0], "sampling gap"),
    ],
)
def test_conversation_pipeline_rejects_incomplete_temporal_coverage(
    monkeypatch, tmp_root, positions, error
):
    import app.pipeline.processor as processor_module

    frame = np.zeros((120, 160, 3), np.uint8)

    class Reader:
        info = VideoInfo(2, 160, 120, 4, 2.0, "test", "opencv")
        backend = "opencv"

        def frames(self, step_s, start_s=0.0, skip_fn=None):
            for index, position in enumerate(positions):
                yield position, index, frame

        def close(self):
            pass

    class Detector:
        def track(self, frame, first):
            return []

    monkeypatch.setattr(processor_module, "open_video", lambda path, backend=None: Reader())
    processor = VideoProcessor(Detector(), None, None, None, IdentityBook(), {})
    chain = processor.new_chain("CAM-01")
    video = VideoMeta(
        str(tmp_root / "incomplete.mp4"), "CAM-01", datetime(2026, 11, 26, 10), duration_s=2.0
    )

    with pytest.raises(VideoReadError, match=error):
        processor.run_video(video, chain)


def test_conversation_participant_triggers_create_one_event(tmp_root):
    from app.analytics.engine import EngineEvent, Episode, EpisodeInfo, INTERACTION, Subject

    processor = VideoProcessor(FakeDetector(), None, None, None, IdentityBook(), {})
    start = datetime(2026, 11, 26, 10)
    info = EpisodeInfo(start, start + timedelta(seconds=121), 121, None)
    first_episode = Episode(start, info.end, True)
    second_episode = Episode(start, info.end, True)
    participants = ("T1", "T2")
    events = [
        EngineEvent("trigger", INTERACTION, Subject("T1", participants=participants), info, first_episode),
        EngineEvent("trigger", INTERACTION, Subject("T2", participants=participants), info, second_episode),
    ]
    persisted = []

    def persist(event, *_args):
        persisted.append(event)
        event.episode.activity_id = 17

    processor._on_trigger = persist
    processor._handle(events, None, None, None, info.end)

    assert len(persisted) == 1
    assert first_episode.activity_id == second_episode.activity_id == 17


def test_group_close_keeps_joint_evidence_for_every_participant(tmp_root):
    from app.analytics.engine import EngineEvent, Episode, EpisodeInfo, INTERACTION, Subject
    import app.pipeline.processor as processor_module

    init_schema()
    start = datetime(2026, 11, 26, 10)
    sample_time = start + timedelta(seconds=121)
    frame = np.full((120, 160, 3), 80, np.uint8)
    ok, encoded = cv2.imencode(".jpg", frame)
    assert ok
    first_box, second_box = (15, 15, 55, 110), (95, 15, 135, 110)
    participant_boxes = [
        {"track_id": 1, "employee_id": None, "label": "Person 1", "box": list(first_box)},
        {"track_id": 2, "employee_id": None, "label": "Person 2", "box": list(second_box)},
    ]
    with SessionLocal() as db:
        row = Activity(
            camera_id="CAM-01", activity_type=INTERACTION, is_violation=True, status="open",
            track_id=1, start_time=start, trigger_time=sample_time, duration_s=121,
            report_date=start.date(), bbox={"x1": 15, "y1": 15, "x2": 55, "y2": 110},
            frame_quality={"evidence_rank_score": 0.0, "participant_boxes": participant_boxes},
        )
        db.add(row)
        db.flush()
        from app.pipeline.store import store_cctv_image

        store_cctv_image(
            db, image_type="original", filename=f"{row.id}_original.jpg",
            content=encoded.tobytes(), captured_at=sample_time, activity=row,
        )
        db.commit()
        activity_id = row.id

    processor = VideoProcessor(FakeDetector(), None, None, None, IdentityBook(), {})
    chain = processor.new_chain("CAM-01")
    for track_id, box in ((1, first_box), (2, second_box)):
        chain.tracks[track_id] = processor_module.TrackState()
        chain.tracks[track_id].evidence_samples.append(processor_module.EvidenceFrame(
            encoded.tobytes(), box, sample_time, 0.9, {"score": 95}, 95,
        ))
    close_time = start + timedelta(seconds=150)
    event = EngineEvent(
        "close", INTERACTION, Subject("T1", participants=("T1", "T2")),
        EpisodeInfo(start, close_time, 150, activity_id), Episode(),
    )

    processor._on_close(event, chain)

    with SessionLocal() as db:
        saved = db.get(Activity, activity_id)
        assert {item["track_id"] for item in saved.frame_quality["participant_boxes"]} == {1, 2}
        stored = load_cctv_image(db, activity_id=activity_id, image_type="annotated")
        assert stored is not None and stored[1] == "image/jpeg"
        image = cv2.imdecode(np.frombuffer(stored[0], np.uint8), cv2.IMREAD_COLOR)
        assert image is not None
        red_pixels = (
            (image[..., 2] > 180) & (image[..., 1] < 80) & (image[..., 0] < 80)
        ).sum()
        assert red_pixels > 20


def test_activity_persistence_errors_fail_processing():
    from types import SimpleNamespace

    proc = VideoProcessor(FakeDetector(), None, None, None, IdentityBook(), {})

    def fail(_event, _state):
        raise OSError("evidence write failed")

    proc._on_close = fail
    event = SimpleNamespace(
        phase="close", kind="STANDING_LONG", info=SimpleNamespace(activity_id=None)
    )
    try:
        proc._handle([event], None, None, None, None)
    except OSError as error:
        assert str(error) == "evidence write failed"
    else:
        raise AssertionError("event persistence failure must fail processing")


def test_conversation_overlap_dedupes_across_activity_type_changes(tmp_root):
    init_schema()
    with SessionLocal() as db:
        job = VideoJob(status="completed")
        db.add(job)
        db.flush()
        row = Activity(
            job_id=job.id, video_path="first-chunk.mp4", camera_id="CAM-01", track_id=7,
            activity_type="GROUP_DISCUSSION", is_violation=True, status="closed",
            start_time=datetime(2026, 11, 26, 10), end_time=datetime(2026, 11, 26, 10, 1),
            duration_s=60, report_date=date(2026, 11, 26),
            bbox={"x1": 50, "y1": 20, "x2": 100, "y2": 120},
        )
        db.add(row)
        db.commit()
        job_id, activity_id = job.id, row.id

    processor = VideoProcessor(FakeDetector(), None, None, None, IdentityBook(), {})
    video = VideoMeta("second-chunk.mp4", "CAM-01", datetime(2026, 11, 26, 10), job_id=job_id)
    assert processor._duplicate_standing_conversation(
        video, 7, (55, 22, 105, 122), datetime(2026, 11, 26, 10, 0, 30),
        datetime(2026, 11, 26, 10, 0, 40),
    ) == activity_id
    assert processor._duplicate_standing_conversation(
        video, 8, (55, 22, 105, 122), datetime(2026, 11, 26, 10, 0, 30),
        datetime(2026, 11, 26, 10, 0, 40),
    ) is None
    assert processor._duplicate_standing_conversation(
        video, 7, (300, 22, 350, 122), datetime(2026, 11, 26, 10, 0, 30),
        datetime(2026, 11, 26, 10, 0, 40),
    ) is None
    with SessionLocal() as db:
        row = db.get(Activity, activity_id)
        row.end_time = datetime(2026, 11, 26, 10, 0, 31)
        row.duration_s = 31
        db.commit()
    assert processor._duplicate_standing_conversation(
        video, 7, (55, 22, 105, 122), datetime(2026, 11, 26, 10, 0, 30),
        datetime(2026, 11, 26, 10, 0, 40),
    ) is None


def test_conversation_overlap_dedupes_confirmed_employee_across_tracker_ids(tmp_root):
    init_schema()
    with SessionLocal() as db:
        db.add(Employee(employee_id="DEDUP-EMP", name="Dedup Employee", department="FIC"))
        job = VideoJob(status="completed")
        db.add(job)
        db.flush()
        row = Activity(
            job_id=job.id, video_path="first-chunk.mp4", camera_id="CAM-01",
            employee_id="DEDUP-EMP", track_id=7, activity_type="INTERACTION", is_violation=True,
            status="closed", start_time=datetime(2026, 11, 26, 10),
            end_time=datetime(2026, 11, 26, 10, 1), duration_s=60,
            report_date=date(2026, 11, 26),
            bbox={"x1": 50, "y1": 20, "x2": 100, "y2": 120},
        )
        db.add(row)
        db.commit()
        job_id, activity_id = job.id, row.id

    processor = VideoProcessor(FakeDetector(), None, None, None, IdentityBook(), {})
    video = VideoMeta("second-chunk.mp4", "CAM-01", datetime(2026, 11, 26, 10), job_id=job_id)

    assert processor._duplicate_standing_conversation(
        video, 8, (55, 22, 105, 122), datetime(2026, 11, 26, 10, 0, 30),
        datetime(2026, 11, 26, 10, 0, 40), employee_id="DEDUP-EMP",
    ) == activity_id


def test_each_conversation_participant_gets_own_clear_face_or_unavailable():
    import app.pipeline.processor as processor_module
    from app.pipeline.store import activity_image_types
    from app.reports.builder import participant_count, participant_details

    init_schema()
    processor = VideoProcessor(FakeDetector(), None, None, None, IdentityBook(), {})
    chain = processor.new_chain("CAM-01")
    stamp = datetime(2026, 11, 26, 11, 0)
    rng = np.random.RandomState(3)

    def cand(view, score, seed):
        crop = np.random.RandomState(seed).randint(0, 255, (96, 96, 3), dtype=np.uint8)
        return processor_module.FaceCand(
            crop, {"status": "good", "score": score, "view": view, "yaw_ratio": 0.1}, stamp,
        )

    front_track = processor_module.TrackState()
    front_track.bank.add(cand("front", 0.9, 1))
    profile_track = processor_module.TrackState()
    profile_track.bank.add(cand("left_profile", 0.85, 2))
    rear_track = processor_module.TrackState()
    rear_track.bank.add(cand("backside", 0.99, 3))
    chain.tracks.update({11: front_track, 12: profile_track, 13: rear_track})
    assert rng is not None

    with SessionLocal() as db:
        row = Activity(
            activity_type="GROUP_DISCUSSION", camera_id="CAM-01", track_id=11,
            start_time=stamp, end_time=stamp + timedelta(seconds=150), trigger_time=stamp + timedelta(seconds=121),
            duration_s=150, report_date=stamp.date(), identity_status="unknown", status="open",
            frame_quality={"participant_boxes": [
                {"track_id": 11, "box": [0, 0, 10, 20], "label": "Person 11", "subject_key": "T11"},
                {"track_id": 12, "box": [20, 0, 30, 20], "label": "Person 12", "subject_key": "T12"},
                {"track_id": 13, "box": [40, 0, 50, 20], "label": "Person 13", "subject_key": "T13"},
            ]},
        )
        db.add(row)
        db.flush()
        processor._apply_participant_faces(db, row, chain, stamp, stamp + timedelta(seconds=150),
                                           ("T11", "T12", "T13", "T14"))
        db.commit()
        db.refresh(row)
        types = activity_image_types(db, [row.id])[row.id]
        details = {p["track_id"]: p for p in participant_details(row)}
        assert {"face_t11", "face_t12"} <= types and "face_t13" not in types
        assert details[11]["face_status"] == "available" and details[11]["face_view"] == "front"
        assert details[12]["face_status"] == "available" and details[12]["face_view"] == "left_profile"
        # Rear-head view is never attached; status is reported as unavailable instead.
        assert details[13]["face_status"] == "unavailable" and details[13]["face_image_type"] is None
        # A participant who joined/left outside the evidence frame is still counted once.
        assert participant_count(row) == 4


def test_conversation_trigger_allows_seated_participant_with_standing_partner(monkeypatch):
    import app.pipeline.processor as processor_module
    from app.analytics.engine import EngineEvent, Episode, EpisodeInfo, INTERACTION, Subject

    processor = VideoProcessor(FakeDetector(), None, None, None, IdentityBook(), {})
    chain = processor.new_chain("CAM-01")
    standing, seated = processor_module.TrackState(), processor_module.TrackState()
    standing.posture.state, seated.posture.state = "standing", "sitting"
    for tid, track in ((1, standing), (2, seated)):
        track.last_box, track.last_seen = (10, 10, 40, 100), datetime(2026, 11, 26, 11, 2, 1)
        chain.tracks[tid] = track
    subject = Subject("T1", participants=("T1", "T2"))
    start = datetime(2026, 11, 26, 11, 0)
    event = EngineEvent("trigger", INTERACTION, subject,
                        EpisodeInfo(start, start + timedelta(seconds=601), 601, None, ("T1", "T2")), Episode())

    class _ReachedDb(Exception):
        pass

    class _FakeSession:
        def __enter__(self):
            raise _ReachedDb()

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(processor_module, "SessionLocal", _FakeSession)
    frame = np.zeros((120, 160, 3), np.uint8)
    video = VideoMeta("stand-sit-talk.mp4", "CAM-01", start, job_id=1)
    try:
        processor._on_trigger(event, frame, video, chain, start + timedelta(seconds=601), {}, {}, 160, 120)
        assert False, "expected DB path for standing+sitting interaction"
    except _ReachedDb:
        pass

    # Sitting-only cluster (no standing partner) is still skipped before any DB write.
    seated_only = Subject("T2", participants=("T2", "T3"))
    seated2 = processor_module.TrackState()
    seated2.posture.state = "sitting"
    seated2.last_box, seated2.last_seen = (50, 10, 80, 80), datetime(2026, 11, 26, 11, 2, 1)
    chain.tracks[3] = seated2
    writes = []
    monkeypatch.setattr(processor_module, "SessionLocal", lambda: writes.append(True))
    event2 = EngineEvent(
        "trigger", INTERACTION, seated_only,
        EpisodeInfo(start, start + timedelta(seconds=601), 601, None, ("T2", "T3")), Episode(),
    )
    processor._on_trigger(event2, frame, video, chain, start + timedelta(seconds=601), {}, {}, 160, 120)
    assert writes == []


def test_evidence_prefers_a_sharp_view_of_the_employee_but_a_clear_face_still_wins():
    from app.pipeline.processor import EvidenceFrame, _clearest_evidence

    stamp = datetime(2026, 11, 30, 14, 44, 7)

    def sample(score, sharpness, face=0.0, quality=None):
        return EvidenceFrame(b"", (0, 0, 10, 10), stamp, 0.9, quality or {}, score,
                             face_score=face, person_sharpness=sharpness)

    blurred, sharp = sample(90.0, 900.0), sample(80.0, 4000.0)
    assert _clearest_evidence([blurred, sharp]) is sharp
    with_face = sample(70.0, 1500.0, face=0.8)
    assert _clearest_evidence([blurred, sharp, with_face]) is with_face


def test_evidence_rejects_hazy_blurry_frames_when_a_clear_scenario_exists():
    """2× sampling often freezes motion-blur / haze; remarks must use a clear still instead."""
    from app.pipeline.processor import EvidenceFrame, _clearest_evidence, _retain_evidence_sample
    from collections import deque

    stamp = datetime(2026, 11, 30, 14, 44, 7)
    hazy = EvidenceFrame(
        b"hazy", (0, 0, 40, 120), stamp, 0.95,
        {"score": 95.0, "flags": ["hazy", "blurry"], "sharpness": 8.0, "haze": 140.0},
        95.0, face_score=0.0, person_sharpness=40.0,
    )
    clear = EvidenceFrame(
        b"clear", (0, 0, 42, 130), stamp + timedelta(seconds=2), 0.9,
        {"score": 82.0, "flags": [], "sharpness": 55.0, "haze": 70.0},
        82.0, face_score=0.0, person_sharpness=2200.0,
    )
    clear_face = EvidenceFrame(
        b"face", (0, 0, 44, 140), stamp + timedelta(seconds=4), 0.88,
        {"score": 78.0, "flags": [], "sharpness": 48.0, "haze": 75.0, "source": "face_visible"},
        78.0, face_score=0.72, face_frontal=0.8, person_sharpness=1800.0,
    )
    assert _clearest_evidence([hazy, clear]) is clear
    assert _clearest_evidence([hazy, clear, clear_face]) is clear_face

    bank = deque(maxlen=2)
    _retain_evidence_sample(bank, hazy)
    _retain_evidence_sample(bank, clear)
    _retain_evidence_sample(bank, clear_face)
    assert hazy not in bank
    assert clear in bank and clear_face in bank


def _standing_kpts(box):
    x1, y1, x2, y2 = box
    cx, h = (x1 + x2) / 2, y2 - y1
    kpts = np.zeros((17, 3), np.float32)
    for index, ratio in {5: 0.2, 6: 0.2, 11: 0.5, 12: 0.5, 13: 0.75, 14: 0.75, 15: 0.97, 16: 0.97}.items():
        kpts[index] = (cx, y1 + ratio * h, 0.9)
    return kpts


def test_standing_alone_needs_a_stationary_person_and_gets_its_remark(monkeypatch, tmp_root):
    import app.pipeline.processor as processor_module

    frame = np.zeros((240, 640, 3), np.uint8)
    seconds = 615

    class Reader:
        info = VideoInfo(2, 640, 240, seconds * 2, float(seconds), "test", "ffmpeg")
        backend = "ffmpeg"

        def frames(self, step_s, start_s=0.0, skip_fn=None):
            for index in range(seconds * 2):
                yield index * 0.5, index, frame

        def close(self):
            pass

    class Detector:
        n = 0

        def track(self, frame, first):
            index, Detector.n = Detector.n, Detector.n + 1
            still = (40.0, 60.0, 70.0, 160.0)
            # Slow walker: 5 px per sample is under the per-sample motion threshold but roams the room.
            sweep = index * 5 % 720
            x = 200 + (sweep if sweep <= 360 else 720 - sweep)
            roamer = (float(x), 60.0, float(x + 30), 160.0)
            return [Person(3, still, 0.9, _standing_kpts(still)),
                    Person(4, roamer, 0.9, _standing_kpts(roamer))]

    monkeypatch.setattr(processor_module, "open_video", lambda path, backend=None: Reader())
    monkeypatch.setattr(processor_module, "frame_quality", lambda _frame: {"score": 100, "flags": []})
    init_schema()
    with SessionLocal() as db:
        job = VideoJob(status="running", total_videos=1, done_videos=0)
        db.add(job)
        db.commit()
        job_id = job.id
    proc = VideoProcessor(
        Detector(), None, None, None, IdentityBook(), {},
        enabled_activity_types=("STANDING_LONG", "INTERACTION", "GROUP_DISCUSSION"),
    )
    chain = proc.new_chain("CAM-01", timestamp_mode="verified_camera")
    path = str(tmp_root / "standing-alone.mp4")
    video = VideoMeta(path, "CAM-01", datetime(2026, 11, 30, 14, 44, 7), job_id=job_id)
    proc.run_video(video, chain)
    proc.finish_chain(chain, video)

    with SessionLocal() as db:
        rows = db.query(Activity).filter_by(video_path=path, activity_type="STANDING_LONG").all()
        assert [row.track_id for row in rows] == [3]
        assert rows[0].duration_s > 600
        assert "remained standing alone for more than 10 minutes without participating" in rows[0].notes
        # The slow roamer is walking, not a monitored activity: no person-detection record either.
        assert not db.query(Activity).filter_by(video_path=path, track_id=4).count()
        assert "CCTV time" in rows[0].notes
