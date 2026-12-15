"""Replay real CCTV frames of a standing pair for >120 s through the full production chain.

Uses the real detector, posture, conversation classifier, rule engine, face pipeline, evidence
storage, report builder and PDF — against a scratch SQLite database (production data untouched).
"""
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

SCRATCH = Path(tempfile.mkdtemp(prefix="cctv_replay_"))
os.environ["DATABASE_URL"] = f"sqlite:///{SCRATCH}/replay.db"
os.environ["DATA_DIR"] = str(SCRATCH / "data")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

import app.pipeline.processor as processor_module  # noqa: E402
from app.analytics.engine import STANDING_FOCUS_ACTIVITY_TYPES  # noqa: E402
from app.db import Activity, SessionLocal, VideoJob, init_schema  # noqa: E402
from app.pipeline.identity import IdentityBook  # noqa: E402
from app.pipeline.processor import VideoMeta, VideoProcessor  # noqa: E402
from app.pipeline.store import activity_image_types, load_cctv_image  # noqa: E402
from app.reports.builder import build_daily_report  # noqa: E402
from app.reports.pdf import build_pdf, flatten_detection_activities  # noqa: E402
from app.video.reader import VideoInfo  # noqa: E402
from app.vision.faces import FaceEngine  # noqa: E402
from app.vision.persons import PersonTracker  # noqa: E402

SOURCE = Path(r"D:\CCTV\data\upload_staging\chunks_rebuilt\upload_96e4394367f8483bb6bc6c2bc6dc253f"
              r"\source_0001\96E4394367F8483BB6BC6C2BC6DC253F\source_0001_relative_chunk_002.mp4")
WINDOW = (238.5, 242.5)          # real frames where two people stand together at the back of the room
REPLAY_S = float(os.environ.get("REPLAY_S", "130"))
SAMPLE_FPS = 2.0
OUT = Path(r"D:\CCTV\data\_review_replay")


def load_window() -> list:
    cap = cv2.VideoCapture(str(SOURCE))
    frames, t = [], WINDOW[0]
    while t <= WINDOW[1]:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
        t += 1.0 / SAMPLE_FPS
    cap.release()
    return frames + frames[-2:0:-1]          # ping-pong keeps motion continuous for the tracker


class ReplayReader:
    def __init__(self, frames):
        self.frames = frames
        h, w = frames[0].shape[:2]
        n = int(REPLAY_S * SAMPLE_FPS)
        self.info = VideoInfo(SAMPLE_FPS, w, h, n, REPLAY_S, "h264", "replay")
        self.backend = "replay"

    def frames_iter(self, step_s, start_s=0.0, skip_fn=None):
        n = int(REPLAY_S * SAMPLE_FPS)
        for i in range(n):
            yield i / SAMPLE_FPS, i, self.frames[i % len(self.frames)]

    def close(self):
        pass


def main() -> None:
    init_schema()
    frames = load_window()
    reader = ReplayReader(frames)
    processor_module.open_video = lambda path, backend=None: _Reader(reader)
    with SessionLocal() as db:
        job = VideoJob(status="running", params={"replay": True})
        db.add(job)
        db.commit()
        job_id = job.id
    processor = VideoProcessor(
        PersonTracker(sample_fps=SAMPLE_FPS), FaceEngine(), None, None, IdentityBook(), {},
        sample_fps=SAMPLE_FPS, enabled_activity_types=STANDING_FOCUS_ACTIVITY_TYPES,
    )
    start = datetime(2026, 11, 30, 14, 52, 46)
    chain = processor.new_chain("CAM-REPLAY", timestamp_mode="verified_camera")
    if os.environ.get("REPLAY_DEBUG"):
        from app.vision.interaction import _pair_talking
        original_update = chain.conversations.update
        frame_no = [0]

        def traced(subjects):
            frame_no[0] += 1
            out = original_update(subjects)
            if frame_no[0] % 10 == 0 or out:
                talk = [(a[0], b[0]) for i, a in enumerate(subjects) for b in subjects[i + 1:]
                        if _pair_talking(a[1], b[1], True)]
                print(f"f{frame_no[0]} eligible={[(k, tuple(int(v) for v in p.box)) for k, p, _ in subjects]} "
                      f"geom_pairs={talk} out={out}")
            return out

        chain.conversations.update = traced
    video = VideoMeta(str(SOURCE), "CAM-REPLAY", start, job_id=job_id, duration_s=REPLAY_S)
    result = processor.run_video(video, chain)
    processor.finish_chain(chain, video)
    print("stage diagnostics:", result["stage_diagnostics"])

    OUT.mkdir(parents=True, exist_ok=True)
    with SessionLocal() as db:
        rows = db.query(Activity).filter(Activity.job_id == job_id).order_by(Activity.id).all()
        conv = [a for a in rows if a.activity_type in ("INTERACTION", "GROUP_DISCUSSION")]
        print(f"activities={[(a.id, a.activity_type) for a in rows]}")
        images = activity_image_types(db, [a.id for a in rows])
        for a in conv:
            fq = a.frame_quality or {}
            print(f"CONVERSATION id={a.id} type={a.activity_type} start={a.start_time} end={a.end_time} "
                  f"dur={a.duration_s:.1f}s count={fq.get('participant_count')} "
                  f"members={fq.get('participant_members')} images={sorted(images.get(a.id, ()))}")
            print("   participant faces:", fq.get("participant_faces"))
            for kind in sorted(images.get(a.id, ())):
                stored = load_cctv_image(db, activity_id=a.id, image_type=kind)
                (OUT / f"{a.id}_{kind}.jpg").write_bytes(stored[0])
        report = build_daily_report(db, start.date(), job_id=job_id)
    detections = flatten_detection_activities(report)
    for d in detections:
        if d["type"] in ("INTERACTION", "GROUP_DISCUSSION"):
            print("REPORT", d["type"], d["start"], d["end"], round(d["duration_s"], 1), "participants",
                  d["participant_count"], [(p.get("label"), p["face_status"]) for p in d["participants"]])
    pdf = build_pdf(report, OUT / "replay_detections.pdf")
    print("pdf", pdf, pdf.stat().st_size)
    print("scratch", SCRATCH)


class _Reader:
    def __init__(self, replay: ReplayReader):
        self.replay = replay
        self.info = replay.info
        self.backend = replay.backend

    def frames(self, step_s, start_s=0.0, skip_fn=None):
        return self.replay.frames_iter(step_s, start_s, skip_fn)

    def close(self):
        pass


if __name__ == "__main__":
    main()
