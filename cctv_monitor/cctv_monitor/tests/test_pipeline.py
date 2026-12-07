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
        assert rows == []
        rep = build_daily_report(db, date(2026, 11, 26), job_id=job_id)
        assert rep["summary"]["detection_records"] == 0
        assert rep["tracked_people"] == [] and rep["unidentified"] == []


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
        enabled_activity_types=("STANDING_LONG",),
    )
    st = proc.new_chain("CAM-01")
    meta = VideoMeta(str(tmp_root / "broken.mp4"), "CAM-01", datetime(2026, 11, 26, 10))
    result = proc.run_video(meta, st)
    assert result["backend"] == "ffmpeg" and result["frames"] == 2
    assert calls == [None, "ffmpeg"]


def test_sitting_tracks_do_not_create_face_or_evidence_samples(monkeypatch, tmp_root):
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
    monkeypatch.setattr(processor, "_face_step", lambda *args: face_calls.append(args))
    monkeypatch.setattr(processor, "_save_recognition", lambda *args, **kwargs: recognition_calls.append(args))
    chain = processor.new_chain("CAM-01")
    now = datetime(2026, 11, 26, 10, 0)
    video = VideoMeta(str(tmp_root / "seated.mp4"), "CAM-01", now)

    processor._frame(now, 0.0, frame, True, video, chain)
    processor._flush_recognition_tracks(video, chain)

    track = chain.tracks[7]
    assert track.posture.state == "sitting"
    assert not track.evidence_samples and track.last_evidence_sample is None
    assert processor.stats["faces"] == 0
    assert face_calls == [] and recognition_calls == []


def test_sitting_tracks_do_not_create_face_or_evidence_samples(monkeypatch, tmp_root):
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
    monkeypatch.setattr(processor, "_face_step", lambda *args: face_calls.append(args))
    monkeypatch.setattr(processor, "_save_recognition", lambda *args, **kwargs: recognition_calls.append(args))
    chain = processor.new_chain("CAM-01")
    now = datetime(2026, 11, 26, 10, 0)
    video = VideoMeta(str(tmp_root / "seated.mp4"), "CAM-01", now)

    processor._frame(now, 0.0, frame, True, video, chain)
    processor._flush_recognition_tracks(video, chain)

    track = chain.tracks[7]
    assert track.posture.state == "sitting"
    assert not track.evidence_samples and track.last_evidence_sample is None
    assert processor.stats["faces"] == 0
    assert face_calls == [] and recognition_calls == []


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
    assert chain.engine.enforce_schedule is False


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
