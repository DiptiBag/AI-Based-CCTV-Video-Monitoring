"""Frame-by-frame CCTV analysis: detection -> tracking -> posture -> workstation rules -> evidence."""
from __future__ import annotations

import gc
import hashlib
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from sqlalchemy import or_

from ..analytics.engine import (CONVERSATION_ACTIVITY_TYPES, DEPARTURE, GROUP_DISCUSSION,
                                IMMEDIATE_ACTIVITY_TYPES, INTERACTION, MOVEMENT, PERSON_DETECTED,
                                PHONE, STANDING, STANDING_FOCUS_ACTIVITY_TYPES, EngineEvent, Obs,
                                RuleConfig, RuleEngine, is_standing_focus_mode)
from ..analytics.schedule import WorkSchedule
from ..analytics.seats import SeatModel, anchor_of
from ..config import department_group, settings
from ..db import Activity, CCTVImage, EmployeeRecognition, SessionLocal
from ..vision.enhance import Enhancer
from ..vision.evidence import draw_evidence, evidence_lines, fmt_duration
from ..vision.interaction import (ConversationClassifier, is_conversation_participant,
                                    is_standing_conversation_participant)
from ..vision.faces import FaceDet, FaceEngine, head_roi
from ..vision.persons import L_EYE, NOSE, R_EYE
from ..vision.posture import TrackPosture
from ..vision.quality import face_quality, face_view_allowed, frame_quality
from ..video.camera_timestamp import camera_time_at
from ..video.reader import VideoReadError, open_video
from ..video.timeparse import VIDEO_RELATIVE_EPOCH, format_video_time
from ..video.annotated_writer import AnnotatedVideoWriter
from .identity import Identity, IdentityBook, IdentityResolver, TARGET_EMPLOYEE, TrackIdentity
from .store import encode_jpeg, load_cctv_image, store_cctv_image

log = logging.getLogger(__name__)

ACTIVITY_LABEL = {
    STANDING: "STANDING ALONE > 10 MIN",
    MOVEMENT: "WALKING / ROAMING",
    DEPARTURE: "LEAVING WORKSTATION",
    PHONE: "STANDING PHONE USAGE > 2 MIN",
    INTERACTION: "ONE-TO-ONE INTERACTION > 10 MIN",
    GROUP_DISCUSSION: "GROUP DISCUSSION (GD) > 10 MIN",
    PERSON_DETECTED: "PERSON DETECTED",
}
VIOLATION = {kind: kind != PERSON_DETECTED for kind in ACTIVITY_LABEL}
PERSON_DETECTION_SAMPLE_GAP_S = 2.0
PERSON_DETECTION_SAVE_GAP_S = 8.0
# Continuous stationary standing needed before a person is recorded; walkers turning or
# pausing for a moment while passing through never reach it.
PERSON_DETECTION_MIN_STILL_S = 10.0
# Slow walking/roaming: net displacement of at least this many body heights within the window.
ROAM_WINDOW_S = 8.0
ROAM_DISPLACEMENT_HEIGHTS = 0.75
# A standing-alone event resuming at the same spot within this gap continues the earlier one
# (occlusion or a missed detection gave the same person a new tracker ID).
STANDING_CONTINUATION_S = 60.0
# Soft floor: frames tagged blurry/hazy are kept only when nothing clearer exists (2× sampling
# otherwise tends to freeze a motion-blurred or washed-out moment as the evidence still).
_HAZY_EVIDENCE_FLAGS = frozenset({"blurry", "hazy"})
# At 0.5 sample_fps (~2× wall-clock) a FIFO bank of 36 covers ~72 s; keep enough clear
# face/scenario picks across a full >10 min qualifying episode.
_EVIDENCE_SAMPLE_MAX = 96
_PERSON_EVIDENCE_SAMPLE_MAX = 48


FACE_KEYPOINT_CONF = 0.4


def _quality_flags(quality: dict | None) -> set[str]:
    if not isinstance(quality, dict):
        return set()
    flags = quality.get("flags") or ()
    return {str(flag) for flag in flags}


def _evidence_clarity_factor(quality: dict | None, person_sharpness: Optional[float] = None) -> float:
    """0.25..1.0 multiplier: down-rank hazy / soft CCTV stills so remarks attach to a clear scene."""
    if not isinstance(quality, dict):
        return 1.0
    flags = _quality_flags(quality)
    factor = 1.0
    if "blurry" in flags:
        factor *= 0.45
    if "hazy" in flags:
        factor *= 0.50
    sharp = float(quality.get("sharpness") or 0.0)
    if sharp and sharp < 25.0:
        factor *= max(0.40, sharp / 25.0)
    haze = float(quality.get("haze") or 0.0)
    if haze > 110.0:
        factor *= max(0.45, 1.0 - (haze - 110.0) / 120.0)
    if person_sharpness is not None and person_sharpness < 80.0:
        factor *= max(0.50, person_sharpness / 80.0)
    return max(0.25, min(1.0, factor))


def _evidence_is_clear(quality: dict | None, face_score: float = 0.0,
                       person_sharpness: Optional[float] = None) -> bool:
    """True when the still is usable as behaviour evidence (scenario readable; face preferred)."""
    if face_score >= settings.face_quality_good:
        # A verified clear face on the subject outweighs mild whole-frame haze from distant glass.
        return _evidence_clarity_factor(quality, person_sharpness) >= 0.40
    flags = _quality_flags(quality)
    if flags & _HAZY_EVIDENCE_FLAGS:
        return False
    return _evidence_clarity_factor(quality, person_sharpness) >= 0.70


def _retain_evidence_sample(bank: deque, sample: "EvidenceFrame") -> None:
    """Keep the clearest face/scenario stills; at 2× do not FIFO-drop a sharp face for a hazy newer frame."""
    if bank.maxlen is None or len(bank) < bank.maxlen:
        bank.append(sample)
        return

    def rank(item: "EvidenceFrame") -> float:
        return item.evidence_rank_score * _evidence_clarity_factor(item.quality, item.person_sharpness)

    new_rank = rank(sample)
    worst_i, worst = min(enumerate(bank), key=lambda pair: rank(pair[1]))
    if new_rank <= rank(worst):
        return
    # Replace the weakest retained still (order only matters for debugging).
    items = list(bank)
    items[worst_i] = sample
    bank.clear()
    bank.extend(items)


def _head_keypoints(kpts: Optional[np.ndarray]) -> list[tuple[float, float]]:
    """This person's confident nose / eye pose keypoints."""
    if kpts is None:
        return []
    return [(float(kpts[i, 0]), float(kpts[i, 1])) for i in (NOSE, L_EYE, R_EYE) if kpts[i, 2] > FACE_KEYPOINT_CONF]


def _face_on_pose(face: FaceDet, points: list[tuple[float, float]]) -> bool:
    """The detected face lies on this person's own head, not on someone behind or beside them."""
    x, y, w, h = face.box
    mx, my = w * 0.25, h * 0.25
    return any(x - mx <= px <= x + w + mx and y - my <= py <= y + h + my for px, py in points)


def _video_offset(ts: datetime, timestamp_mode: str) -> float | None:
    return (ts - VIDEO_RELATIVE_EPOCH).total_seconds() if timestamp_mode == "video_relative" else None


def _timestamp_label(ts: datetime, timestamp_mode: str) -> str:
    if timestamp_mode == "video_relative":
        return format_video_time(_video_offset(ts, timestamp_mode)) or "Video Time unavailable"
    return ts.strftime("%Y-%m-%d %H:%M:%S")


class JobCancelled(Exception):
    pass


@dataclass
class VideoMeta:
    path: str
    camera: str
    start: datetime
    job_id: Optional[int] = None
    timestamp_mode: str = "verified_camera"
    source_start_offset_s: float = 0.0
    duration_s: Optional[float] = None
    camera_time_anchors: tuple[tuple[float, datetime], ...] = ()

    def timestamp_at(self, position_s: float) -> datetime:
        if self.timestamp_mode == "verified_camera":
            return camera_time_at(self.start, position_s, self.camera_time_anchors)
        return self.start + timedelta(seconds=position_s)


@dataclass
class FaceCand:
    crop: np.ndarray
    q: dict
    ts: datetime


@dataclass
class EvidenceFrame:
    jpeg: bytes
    box: tuple[float, float, float, float]
    ts: datetime
    confidence: float
    quality: dict
    score: float
    face_score: float = 0.0
    face_frontal: float = 0.0
    person_sharpness: Optional[float] = None

    @property
    def evidence_rank_score(self) -> float:
        clarity = _evidence_clarity_factor(self.quality, self.person_sharpness)
        return (self.face_score * 4.0 + self.face_frontal * 2.0 + self.score / 100.0) * clarity


def _clearest_evidence(candidates: list[EvidenceFrame], tiebreak_confidence: bool = False) -> EvidenceFrame:
    """Best frame: clear face + sharp body, never a hazy/blurry still when a clearer one exists.

    Crop Laplacian variance depends on scene texture and crop size, so person sharpness is only
    compared within one person's own candidates, never against an absolute threshold. Whole-frame
    haze/blur flags (common when 2× sampling lands on motion) are absolute penalties.
    """
    # Prefer a readable scenario (and face when available) over any soft/hazy alternative.
    clear = [
        sample for sample in candidates
        if _evidence_is_clear(sample.quality, sample.face_score, sample.person_sharpness)
    ]
    pool = clear or list(candidates)
    peak = max((s.person_sharpness or 0.0) for s in pool)
    tallest = max(max(s.box[3] - s.box[1], 0.0) for s in pool)

    def clarity(sample: EvidenceFrame) -> float:
        frame_clarity = _evidence_clarity_factor(sample.quality, sample.person_sharpness)
        if not peak or sample.person_sharpness is None:
            return frame_clarity
        relative = 0.6 + 0.4 * min(1.0, sample.person_sharpness / (0.6 * peak))
        return frame_clarity * relative

    def proximity(sample: EvidenceFrame) -> float:
        # Same person nearer the camera (taller box) shows face and behaviour more clearly.
        return 0.8 + 0.2 * max(sample.box[3] - sample.box[1], 0.0) / tallest if tallest else 1.0

    def key(sample: EvidenceFrame):
        score = sample.score * clarity(sample) * proximity(sample)
        has_face = 1 if sample.face_score >= settings.face_quality_good else 0
        not_hazy = 0 if (_quality_flags(sample.quality) & _HAZY_EVIDENCE_FLAGS) else 1
        rank = sample.face_score * 4.0 + sample.face_frontal * 2.0 + score / 100.0
        return (
            has_face, not_hazy, rank, sample.face_score, score,
            sample.confidence if tiebreak_confidence else 0.0,
        )

    return max(pool, key=key)


class FaceBank:
    """Best face candidates for one ByteTrack subject. Dense buckets keep frontal moments during an episode."""

    def __init__(self):
        self.items: dict[int, FaceCand] = {}

    def add(self, c: FaceCand) -> None:
        # 15 s buckets: enough density to catch a later frontal face for the same track ID.
        b = int((c.ts - VIDEO_RELATIVE_EPOCH).total_seconds() // 15)
        cur = self.items.get(b)
        if cur is None or c.q["score"] > cur.q["score"]:
            self.items[b] = c
        if len(self.items) > 800:
            self.items.pop(min(self.items))

    def merge(self, other: "FaceBank") -> None:
        for c in other.items.values():
            self.add(c)

    def best(self, t0: datetime, t1: datetime) -> Optional[FaceCand]:
        # Only clear front / left / right profiles — never backside or unknown views.
        c = [
            x for x in self.items.values()
            if t0 <= x.ts <= t1
            and x.q.get("status") == "good"
            and face_view_allowed(str(x.q.get("view") or ""))
        ]
        if not c:
            return None
        view_rank = {"front": 2, "left_profile": 1, "right_profile": 1}
        return max(
            c,
            key=lambda x: (
                view_rank.get(str(x.q.get("view") or ""), 0),
                float(x.q.get("score", 0.0)) * 2.0
                + max(0.0, 1.0 - float(x.q.get("yaw_ratio", 1.0) or 1.0) / 0.55),
                float(x.q.get("score", 0.0)),
            ),
        )


@dataclass
class TrackState:
    posture: TrackPosture = field(default_factory=TrackPosture)
    ident: TrackIdentity = field(default_factory=TrackIdentity)
    bank: FaceBank = field(default_factory=FaceBank)
    last_seen: Optional[datetime] = None
    last_face_t: Optional[datetime] = None
    last_phone_t: Optional[datetime] = None
    phone_hist: deque = field(default_factory=lambda: deque(maxlen=3))
    confirmed_emp: Optional[str] = None
    first_seen: Optional[datetime] = None
    identified_at: Optional[datetime] = None
    recognition_confidence: float = 0.0
    visible_duration_s: float = 0.0
    movement_duration_s: float = 0.0
    last_position: Optional[tuple[float, float]] = None
    recent_centers: deque = field(default_factory=lambda: deque(maxlen=64))
    last_box: Optional[tuple[float, float, float, float]] = None
    activity_label: str = "Stationary"
    recognition_saved_at: Optional[datetime] = None
    evidence_samples: deque[EvidenceFrame] = field(
        default_factory=lambda: deque(maxlen=_EVIDENCE_SAMPLE_MAX)
    )
    last_evidence_sample: Optional[datetime] = None
    # Standing-only person-evidence bank (seated tracks never store samples here).
    person_evidence_samples: deque[EvidenceFrame] = field(
        default_factory=lambda: deque(maxlen=_PERSON_EVIDENCE_SAMPLE_MAX)
    )
    last_person_sample: Optional[datetime] = None
    person_detection_id: Optional[int] = None
    last_person_detection_save: Optional[datetime] = None
    # Camera time this track was first / most recently seen standing (seated time is never counted).
    standing_since: Optional[datetime] = None
    last_standing: Optional[datetime] = None
    still_since: Optional[datetime] = None
    best_person_evidence_score: float = -1.0

    def best_evidence(self, start: datetime, end: datetime) -> Optional[EvidenceFrame]:
        candidates = [sample for sample in self.evidence_samples if start <= sample.ts <= end]
        if not candidates:
            return None
        # Prefer clear frontal faces first, then a sharp (not motion-blurred) view of the employee.
        return _clearest_evidence(candidates)

    def best_person_evidence(self) -> Optional[EvidenceFrame]:
        if not self.person_evidence_samples:
            return None
        return _clearest_evidence(list(self.person_evidence_samples), tiebreak_confidence=True)


@dataclass
class ChainState:
    """State shared by consecutive recordings of the same camera (so a 12-minute stand split over two files is
    still one event)."""
    camera: str
    engine: RuleEngine
    seat: SeatModel
    timestamp_mode: str = "verified_camera"
    seen_tracks: set[str] = field(default_factory=set)
    track_seats: dict[int, str] = field(default_factory=dict)
    implicit_anchors: dict[int, tuple[float, float]] = field(default_factory=dict)
    emp_banks: dict = field(default_factory=dict)
    tracks: dict = field(default_factory=dict)
    conversations: ConversationClassifier = field(default_factory=ConversationClassifier)
    last_pos: Optional[float] = None
    last_ts: Optional[datetime] = None


class Hooks:
    """Implemented by the worker: progress / cancel / checkpoint / memory watchdog."""
    def tick(self, v: VideoMeta, pos_s: float, frames: int, fps: float) -> None: ...
    def checkpoint(self, v: VideoMeta, pos_s: float, state: ChainState) -> None: ...


class VideoProcessor:
    def __init__(self, detector, faces: Optional[FaceEngine], phone, enhancer: Optional[Enhancer],
                 book: IdentityBook, employees: dict[str, dict], hooks: Hooks | None = None,
                 schedule: WorkSchedule | None = None, render_output: bool = False,
                 sample_fps: float | None = None,
                 enabled_activity_types: tuple[str, ...] | list[str] | None = None):
        self.det, self.faces, self.phone, self.enh = detector, faces, phone, enhancer or Enhancer()
        self.book = book
        self.resolver = IdentityResolver(book)
        self.emps = {employee_id: dict(info) for employee_id, info in employees.items()}
        target = self.emps.setdefault(TARGET_EMPLOYEE["employee_code"], {})
        target.setdefault("name", TARGET_EMPLOYEE["employee_name"])
        target.setdefault("designation", TARGET_EMPLOYEE["designation"])
        target.setdefault("department", TARGET_EMPLOYEE["department"])
        self.hooks = hooks or Hooks()
        self.sched = schedule or WorkSchedule.from_settings()
        self.render_output = render_output
        self.sample_fps = sample_fps if sample_fps is not None else settings.sample_fps
        self.step_s = 1.0 / max(self.sample_fps, 0.1)
        self.enabled_activity_types = (
            tuple(enabled_activity_types) if enabled_activity_types is not None
            else STANDING_FOCUS_ACTIVITY_TYPES
        )
        self.stats = {
            "frames": 0,
            "detections": 0,
            "enhanced": 0,
            "faces": 0,
            "person_samples": 0,
            "standing_samples": 0,
            "non_standing_samples": 0,
            "stationary_standing_samples": 0,
            "conversation_eligible_samples": 0,
            "classified_interaction_samples": 0,
            "classified_group_samples": 0,
            "rule_interaction_observations": 0,
            "rule_group_observations": 0,
            "peak_interaction_episode_s": 0.0,
            "peak_group_episode_s": 0.0,
            "interaction_triggers": 0,
            "group_triggers": 0,
        }
        self._active_chunk_peaks: dict[str, float] | None = None
        self.tracked_person_ids: set[int] = set()

    # ------------------------------------------------------------------ chain state
    def new_chain(self, camera: str, timestamp_mode: str = "verified_camera") -> ChainState:
        polys = {e: i["polygon"] for e, i in self.emps.items()
                 if i.get("polygon") and (i.get("seat_camera") or "").upper() == camera.upper()}
        standing_focus = is_standing_focus_mode(self.enabled_activity_types)
        # Lunch / off-hours exclusion applies only when CCTV overlay/metadata time is verified.
        # Video-relative (unverified) timelines never invent a lunch window.
        eng = RuleEngine(
            RuleConfig.from_settings(), self.sched, sample_s=self.step_s,
            enforce_schedule=(timestamp_mode == "verified_camera"),
            enabled_kinds=self.enabled_activity_types,
        )
        return ChainState(camera, eng, SeatModel(polys), timestamp_mode=timestamp_mode)

    # ------------------------------------------------------------------ one recording
    def run_video(self, v: VideoMeta, st: ChainState, resume_s: float = 0.0) -> dict:
        # Standing/conversation timing depends on regular frame PTS; OpenCV can report multi-second gaps.
        standing_focus = is_standing_focus_mode(self.enabled_activity_types)
        reader_backend = "ffmpeg" if standing_focus else None
        reader = open_video(v.path, reader_backend)
        stats_before = dict(self.stats)
        self._active_chunk_peaks = {
            "peak_interaction_episode_s": 0.0,
            "peak_group_episode_s": 0.0,
        }
        info = reader.info
        log.info("processing %s [%s %dx%d %.1ffps codec=%s backend=%s]", v.path, v.camera, info.width, info.height,
                 info.fps, info.codec, info.backend)

        final_path = self._processed_video_path(v) if self.render_output and v.job_id is not None else None
        partial_path = final_path.with_name(f"{final_path.stem}.partial{final_path.suffix}") if final_path else None
        writer = None

        def skip_fn(pos: float) -> Optional[float]:
            # Seek past excluded schedule windows only with verified CCTV time. Never invent
            # lunch on video-relative timelines. Annotated-video renders still sample frames.
            if self.render_output or v.timestamp_mode != "verified_camera":
                return None
            ts = v.timestamp_at(pos)
            if standing_focus:
                # Standing-interaction jobs: skip lunch only (13:30–14:00).
                if not self.sched.is_lunch(ts):
                    return None
                nxt = self.sched.next_after_lunch(ts)
            else:
                if self.sched.is_active_time(ts):
                    return None
                nxt = self.sched.next_active_after(ts)
            return (nxt - v.start).total_seconds() if nxt else (info.duration_s or pos + 1e6)

        first, n, t_wall = not bool(st.tracks), 0, time.time()
        last_pos = None
        first_sample_pos = None
        max_sample_gap_s = 0.0
        last_sample_ts = st.last_ts
        was_inactive = False

        def consume(source, start_s: float) -> None:
            nonlocal first, n, last_pos, first_sample_pos, max_sample_gap_s, last_sample_ts, was_inactive
            for pos, idx, frame in source.frames(self.step_s, start_s, skip_fn):
                ts = v.timestamp_at(pos)
                gap = (ts - last_sample_ts).total_seconds() if last_sample_ts is not None else 0
                if last_sample_ts is not None and (gap < 0 or gap > st.engine.max_sample_gap_s):
                    lunch_bridge = (
                        gap > 0
                        and v.timestamp_mode == "verified_camera"
                        and st.engine.enforce_schedule
                        and st.engine.sched.gap_is_inactive(
                            last_sample_ts, ts, lunch_only=st.engine.lunch_only
                        )
                    )
                    if lunch_bridge:
                        # Keep open activity episodes; only reset transient ByteTrack state.
                        st.engine.last_ts = last_sample_ts
                        if self.render_output:
                            self._flush_recognition_tracks(v, st)
                        st.tracks.clear()
                        st.seen_tracks.clear()
                        st.track_seats.clear()
                        first = True
                        was_inactive = False
                    else:
                        self._handle(st.engine.close_all(), None, v, st, ts)
                        if self.render_output:
                            self._flush_recognition_tracks(v, st)
                        st.tracks.clear()
                        st.seen_tracks.clear()
                        st.track_seats.clear()
                        first = True
                        was_inactive = False
                if first_sample_pos is None:
                    first_sample_pos = pos
                if last_pos is not None:
                    sample_gap = pos - last_pos
                    if sample_gap <= 0:
                        raise VideoReadError(f"non-increasing frame timestamps near {pos:.3f}s")
                    max_sample_gap_s = max(max_sample_gap_s, sample_gap)
                last_pos = pos
                last_sample_ts = ts
                excluded_now = (
                    v.timestamp_mode == "verified_camera"
                    and st.engine.enforce_schedule
                    and (
                        self.sched.is_lunch(ts) if standing_focus
                        else not self.sched.is_active_time(ts)
                    )
                )
                if excluded_now:
                    # No behaviour records / evidence during lunch; engine pauses without closing.
                    st.engine.step(ts, [])
                    if self.render_output:
                        if not was_inactive:
                            self._flush_recognition_tracks(v, st)
                            st.tracks.clear()
                            st.seen_tracks.clear()
                            st.track_seats.clear()
                            first = True
                        rendered = self._frame(ts, pos, frame, first, v, st, evaluate_rules=False)
                        if writer is not None and rendered is not None:
                            writer.write(pos, rendered)
                        first = False
                        was_inactive = True
                        n += 1
                        self.stats["frames"] += 1
                        self.hooks.tick(v, pos, n, n / max(time.time() - t_wall, 1e-6))
                        self.hooks.checkpoint(v, pos, st)
                    else:
                        st.tracks.clear()
                        st.seen_tracks.clear()
                        st.track_seats.clear()
                        first = True
                        was_inactive = True
                    continue
                if was_inactive:
                    self._flush_recognition_tracks(v, st)
                    st.tracks.clear()
                    st.seen_tracks.clear()
                    st.track_seats.clear()
                    first = True
                    was_inactive = False
                rendered = self._frame(ts, pos, frame, first, v, st)
                if writer is not None and rendered is not None:
                    writer.write(pos, rendered)
                first = False
                n += 1
                self.stats["frames"] += 1
                self.hooks.tick(v, pos, n, n / max(time.time() - t_wall, 1e-6))
                self.hooks.checkpoint(v, pos, st)

        completed = False
        try:
            if partial_path is not None:
                partial_path.unlink(missing_ok=True)
                writer = AnnotatedVideoWriter(partial_path, (info.width, info.height), self.sample_fps)
            try:
                consume(reader, resume_s)
            except VideoReadError:
                if reader.backend != "opencv" or settings.reader_backend != "auto":
                    raise
                next_s = max(resume_s, last_pos + self.step_s if last_pos is not None else resume_s)
                log.warning("OpenCV decode failed for %s near %.2fs; continuing with ffmpeg", v.path, next_s)
                reader.close()
                reader = open_video(v.path, "ffmpeg")
                consume(reader, next_s)
            expected_duration_s = v.duration_s if v.duration_s is not None else info.duration_s
            coverage_verified = False
            if standing_focus:
                if expected_duration_s is None or expected_duration_s <= 0:
                    raise VideoReadError(f"cannot verify complete analysis coverage: duration unavailable for {v.path}")
                fps = max(float(info.fps), 1.0)
                end_tolerance_s = max(self.step_s * 1.1, 1.5 / fps)
                max_gap_s = max(self.step_s * 1.5, 2.0 / fps)
                if n == 0 or first_sample_pos is None or last_pos is None:
                    raise VideoReadError(f"analysis decoded no frames for {v.path}")
                if first_sample_pos > resume_s + end_tolerance_s:
                    raise VideoReadError(
                        f"analysis started at {first_sample_pos:.3f}s instead of {resume_s:.3f}s for {v.path}"
                    )
                if last_pos < expected_duration_s - end_tolerance_s:
                    raise VideoReadError(
                        f"analysis ended at {last_pos:.3f}s of {expected_duration_s:.3f}s for {v.path}"
                    )
                if last_pos > expected_duration_s + end_tolerance_s:
                    raise VideoReadError(
                        f"analysis exceeded the known duration for {v.path}: "
                        f"{last_pos:.3f}s > {expected_duration_s:.3f}s"
                    )
                if max_sample_gap_s > max_gap_s:
                    raise VideoReadError(
                        f"analysis sampling gap {max_sample_gap_s:.3f}s exceeds {max_gap_s:.3f}s for {v.path}"
                    )
                coverage_verified = True
                log.info(
                    "coverage verified: %s sampled %.3f-%.3fs of %.3fs at %.2f fps "
                    "(%d frames; max gap %.3fs)",
                    v.path, first_sample_pos, last_pos, expected_duration_s,
                    self.sample_fps, n, max_sample_gap_s,
                )
            completed = True
        finally:
            reader.close()
            if writer is not None:
                output_duration = info.duration_s if completed else (
                    (last_pos or 0.0) + 1.0 / max(settings.sample_fps, 1.0)
                )
                writer.close(output_duration)
                if completed and final_path is not None and partial_path is not None:
                    os.replace(partial_path, final_path)
                elif partial_path is not None:
                    partial_path.unlink(missing_ok=True)
        for track_id, track in st.tracks.items():
            if (track.confirmed_emp and track.last_seen
                    and track.posture.state == "standing"
                    and track.last_seen >= v.start and track.last_box):
                self._save_recognition(v, track_id, track.last_box, track, track.last_seen, None, force=True)
        st.last_pos, st.last_ts = last_pos, last_sample_ts
        gc.collect()
        stage_diagnostics = {
            key: value - stats_before.get(key, 0)
            for key, value in self.stats.items()
            if not key.startswith("peak_")
        }
        stage_diagnostics.update(self._active_chunk_peaks or {})
        self._active_chunk_peaks = None
        return {
            "frames": n,
            "codec": info.codec,
            "backend": reader.backend,
            "processed_path": self._relative_processed_path(final_path) if final_path and final_path.is_file() else None,
            "coverage_verified": coverage_verified,
            "coverage_start_s": first_sample_pos,
            "coverage_end_s": last_pos,
            "coverage_duration_s": expected_duration_s,
            "coverage_max_sample_gap_s": max_sample_gap_s,
            "stage_diagnostics": stage_diagnostics,
        }

    def finish_chain(self, st: ChainState, v: Optional[VideoMeta]) -> None:
        """End of recording and nothing continues it: close all open events."""
        self._handle(st.engine.close_all(), None, v, st, st.last_ts)
        self._close_person_detections(st, st.last_ts)

    # ------------------------------------------------------------------ one frame
    def _frame(self, ts: datetime, pos: float, frame: np.ndarray, first: bool, v: VideoMeta, st: ChainState,
               evaluate_rules: bool = True) -> np.ndarray | None:
        H, W = frame.shape[:2]
        fq = frame_quality(frame)
        work = frame
        if settings.auto_enhance and fq["flags"]:
            work, steps = self.enh.enhance_frame(frame, fq)
            if steps:
                fq["enhancement"] = "+".join(steps)
                self.stats["enhanced"] += 1
        persons = self.det.track(work, first)
        self.stats["person_samples"] += len(persons)
        self.tracked_person_ids.update(person.track_id for person in persons)
        if first:
            st.tracks.clear()

        cur: dict[str, tuple] = {}          # subject key -> (person, TrackState, Identity)
        phone_use: dict[str, bool] = {}
        in_seat: set[str] = set()
        encoded_frame: bytes | None = None
        for p in persons:
            tr = st.tracks.setdefault(p.track_id, TrackState())
            previous_seen = tr.last_seen
            tr.first_seen = tr.first_seen or ts
            elapsed = (ts - previous_seen).total_seconds() if previous_seen else 0.0
            if 0 < elapsed <= max(5.0, self.step_s * 3):
                tr.visible_duration_s += elapsed
            tr.last_seen = ts
            tr.last_box = p.box
            posture = tr.posture.update(p.kpts, p.box)
            standing = posture == "standing"
            self.stats["standing_samples" if standing else "non_standing_samples"] += 1
            if standing:
                tr.standing_since = tr.standing_since or ts
                tr.last_standing = ts
            if not standing:
                # Seated people are never PERSON_DETECTED; clear that bank only.
                # evidence_samples stay so standing↔sitting conversation faces/boxes can be saved.
                tr.person_evidence_samples.clear()
                tr.last_person_sample = None
            center = ((p.box[0] + p.box[2]) / 2, (p.box[1] + p.box[3]) / 2)
            moving = False
            if tr.last_position is not None and 0 < elapsed <= max(5.0, self.step_s * 3):
                dx, dy = center[0] - tr.last_position[0], center[1] - tr.last_position[1]
                # Ignore in-place sway; only a real walk counts as moving.
                # Slight posture shifts must not reset conversation / tracking continuity.
                move_threshold = max(40.0, (p.box[3] - p.box[1]) * 0.40)
                if standing:
                    moving = (dx * dx + dy * dy) ** 0.5 >= move_threshold
                    if moving:
                        tr.movement_duration_s += elapsed
                else:
                    # Seated sway is never treated as walking for conversation gates.
                    moving = False
            elif tr.last_position is not None and elapsed > max(5.0, self.step_s * 3):
                tr.recent_centers.clear()
            tr.recent_centers.append((ts, center))
            while tr.recent_centers and (ts - tr.recent_centers[0][0]).total_seconds() > ROAM_WINDOW_S:
                tr.recent_centers.popleft()
            if standing and not moving and len(tr.recent_centers) >= 2:
                ox, oy = tr.recent_centers[0][1]
                roam = ((center[0] - ox) ** 2 + (center[1] - oy) ** 2) ** 0.5
                # Slow walking never crosses the per-sample threshold but drifts across the room.
                moving = roam >= (p.box[3] - p.box[1]) * ROAM_DISPLACEMENT_HEIGHTS
            if standing and not moving:
                self.stats["stationary_standing_samples"] += 1
                tr.still_since = tr.still_since or ts
            else:
                tr.still_since = None
            tr.last_position = center
            # Standing: person-detection + conversation banks. Seated stationary: conversation
            # evidence only (used when interacting with a qualifying standing employee).
            if evaluate_rules and standing and (
                    tr.last_person_sample is None
                    or (ts - tr.last_person_sample).total_seconds() >= PERSON_DETECTION_SAMPLE_GAP_S):
                encoded_frame = self._encode_evidence_frame(frame, encoded_frame)
                if encoded_frame is not None:
                    sample = self._build_evidence_frame(
                        encoded_frame, p, ts, fq, W, H, person_sharpness=self._person_sharpness(frame, p.box),
                    )
                    # Skip storing soft/hazy stills when a clearer recent sample already exists —
                    # 2× sampling often lands mid-motion; remarks must not freeze that frame.
                    if (
                        _evidence_is_clear(sample.quality, sample.face_score, sample.person_sharpness)
                        or not tr.person_evidence_samples
                        or not any(
                            _evidence_is_clear(s.quality, s.face_score, s.person_sharpness)
                            for s in tr.person_evidence_samples
                        )
                    ):
                        _retain_evidence_sample(tr.person_evidence_samples, sample)
                        tr.last_person_sample = ts
                        _retain_evidence_sample(tr.evidence_samples, sample)
                        tr.last_evidence_sample = ts
            elif (evaluate_rules and not moving and
                    (tr.last_evidence_sample is None
                     or (ts - tr.last_evidence_sample).total_seconds() >= PERSON_DETECTION_SAMPLE_GAP_S)):
                encoded_frame = self._encode_evidence_frame(frame, encoded_frame)
                if encoded_frame is not None:
                    sample = self._build_evidence_frame(
                        encoded_frame, p, ts, fq, W, H, person_sharpness=self._person_sharpness(frame, p.box),
                    )
                    if (
                        _evidence_is_clear(sample.quality, sample.face_score, sample.person_sharpness)
                        or not tr.evidence_samples
                        or not any(
                            _evidence_is_clear(s.quality, s.face_score, s.person_sharpness)
                            for s in tr.evidence_samples
                        )
                    ):
                        _retain_evidence_sample(tr.evidence_samples, sample)
                        tr.last_evidence_sample = ts
            ax, ay = anchor_of(p.box)
            key = f"T{p.track_id}"
            seats = st.seat.seats_containing(ax, ay, W, H)
            assigned_seat = st.track_seats.get(p.track_id)
            if assigned_seat is None and len(seats) == 1:
                assigned_seat = seats[0]
                st.track_seats[p.track_id] = assigned_seat
            if st.seat.polygons:
                at_workstation = assigned_seat is not None and assigned_seat in seats
                if at_workstation:
                    st.seen_tracks.add(key)
                    in_seat.add(key)
            else:
                # No mapped seats for this camera: remember where the person sits, then
                # treat a later move away from that spot as leaving the workstation.
                anchor = st.implicit_anchors.get(p.track_id)
                if not standing and not moving:
                    st.implicit_anchors[p.track_id] = center
                    anchor = center
                    at_workstation = True
                elif anchor is not None:
                    dist = ((center[0] - anchor[0]) ** 2 + (center[1] - anchor[1]) ** 2) ** 0.5
                    at_workstation = dist <= max(56.0, (p.box[2] - p.box[0]) * 1.4)
                else:
                    at_workstation = False
                if anchor is not None:
                    assigned_seat = assigned_seat or "implicit"
                    st.seen_tracks.add(key)
                    if at_workstation:
                        in_seat.add(key)
            tr.activity_label = (
                "Leaving Workstation" if moving and standing and assigned_seat and not at_workstation
                else "Walking / Moving" if moving and standing
                else "Stationary"
            )

            # Faces for standing people always; for seated only while stationary so a
            # standing↔sitting interaction can attach each participant's own clear face.
            if self.faces is not None and (standing or not moving):
                self._face_step(frame, p, tr, ts)

            ident = self.resolver.resolve(tr.ident) if self.faces is not None else Identity()
            if ident.status == "confirmed" and ident.employee_id:
                if tr.confirmed_emp != ident.employee_id:
                    self._on_confirmed(p.track_id, tr, ident, st)
                tr.identified_at = tr.identified_at or ts
                tr.recognition_confidence = max(tr.recognition_confidence, ident.confidence)
                if standing:
                    self._save_recognition(v, p.track_id, p.box, tr, ts, frame)
            subject_key = ident.employee_id if ident.status == "confirmed" and ident.employee_id else key

            prev = cur.get(subject_key)
            if prev is not None and prev[0].conf >= p.conf:
                continue                                          # duplicate track for the same person
            cur[subject_key] = (p, tr, ident, standing, moving)
            if at_workstation:
                in_seat.discard(key)
                in_seat.add(subject_key)
            phone_use[subject_key] = bool(
                evaluate_rules and standing and self.phone and PHONE in self.enabled_activity_types
                and self.phone.phone_in_use(work, p)
            )

        self.stats["detections"] += len(cur)

        if evaluate_rules and v.job_id is not None and STANDING in self.enabled_activity_types:
            # Standing-focus jobs also store one PERSON_DETECTED row per standing track
            # (evidence helper). Seated people never create PERSON_DETECTED rows or images.
            self._persist_person_detections(frame, v, st, ts, cur, fq, W, H)

        if evaluate_rules:
            # Standing still, or sitting still (only kept in a pair with a standing partner
            # by the classifier). Walkers never enter conversation subjects.
            conversation_subjects = [
                (key, person, moving, standing)
                for key, (person, _, _, standing, moving) in cur.items()
                if is_conversation_participant(standing, moving)
            ]
            self.stats["conversation_eligible_samples"] += sum(
                1 for _, _, _, standing in conversation_subjects
                if is_standing_conversation_participant(standing, False)
            )
            conversation_map = st.conversations.update(conversation_subjects)
            self.stats["classified_interaction_samples"] += sum(
                kind == INTERACTION for kind, _ in conversation_map.values()
            )
            self.stats["classified_group_samples"] += sum(
                kind == GROUP_DISCUSSION for kind, _ in conversation_map.values()
            )
            obs: list[Obs] = []
            for key, (_, _, ident, standing, moving) in cur.items():
                employee_id = ident.employee_id if ident.status == "confirmed" else None
                info = self.emps.get(employee_id, {}) if employee_id else {}
                interaction = None
                participants: tuple[str, ...] = ()
                if key in conversation_map and is_conversation_participant(standing, moving):
                    interaction, participants = conversation_map[key]
                obs.append(Obs(
                    key, employee_id, info.get("group"), standing,
                    phone=phone_use.get(key, False), moving=moving,
                    interaction=interaction, participants=participants,
                    identity_source=ident.source, identity_confidence=ident.confidence if employee_id else None,
                ))

            self.stats["rule_interaction_observations"] += sum(
                observation.interaction == INTERACTION for observation in obs
            )
            self.stats["rule_group_observations"] += sum(
                observation.interaction == GROUP_DISCUSSION for observation in obs
            )
            expected = {}
            for track_key in st.seen_tracks:
                track_id = int(track_key[1:])
                track = st.tracks.get(track_id)
                employee_id = track.confirmed_emp if track else None
                subject_key = employee_id or track_key
                info = self.emps.get(employee_id, {}) if employee_id else {}
                expected[subject_key] = info.get("group")
            events = st.engine.step(ts, obs, expected, in_seat)
            for subject in st.engine.subjects.values():
                for kind, stat_key in (
                    (INTERACTION, "peak_interaction_episode_s"),
                    (GROUP_DISCUSSION, "peak_group_episode_s"),
                ):
                    episode = subject.eps.get(kind)
                    if episode is not None:
                        self.stats[stat_key] = max(self.stats[stat_key], episode.duration_s)
                        if self._active_chunk_peaks is not None:
                            self._active_chunk_peaks[stat_key] = max(
                                self._active_chunk_peaks[stat_key], episode.duration_s
                            )
            self.stats["interaction_triggers"] += sum(
                event.phase == "trigger" and event.kind == INTERACTION for event in events
            )
            self.stats["group_triggers"] += sum(
                event.phase == "trigger" and event.kind == GROUP_DISCUSSION for event in events
            )
            self._handle(events, frame, v, st, ts, cur, fq, W, H)

        # forget tracks not seen for 10 minutes
        if self.stats["frames"] % 200 == 0:
            for tid in [t for t, s in st.tracks.items() if s.last_seen and (ts - s.last_seen).total_seconds() > 600]:
                del st.tracks[tid]
        if self.render_output:
            boxes = []
            active = {
                key: (kind, episode.duration_s)
                for key, subject in st.engine.subjects.items()
                for kind, episode in subject.eps.items() if episode.active and episode.triggered
            }
            for key, (person, track, ident, _, _) in cur.items():
                if key not in active:
                    continue
                kind, duration = active[key]
                employee_id = ident.employee_id if ident.status == "confirmed" else None
                employee = self.emps.get(employee_id, {}) if employee_id else {}
                who = (
                    f"{employee_id} | {employee.get('name', '')}" if employee_id
                    else self._person_label(person.track_id)
                )
                lines = [who, ACTIVITY_LABEL[kind], f"Duration: {fmt_duration(duration)}"]
                boxes.append((person.box, lines))
            return draw_evidence(
                frame, None, [], caption=f"{v.camera}  {_timestamp_label(ts, v.timestamp_mode)}", extra_boxes=boxes
            )
        return None

    def _flush_recognition_tracks(self, v: VideoMeta, st: ChainState) -> None:
        for track_id, track in st.tracks.items():
            if (track.confirmed_emp and track.last_seen and track.last_box
                    and track.posture.state == "standing"):
                self._save_recognition(v, track_id, track.last_box, track, track.last_seen, None, force=True)

    @staticmethod
    def _processed_video_path(v: VideoMeta) -> Path:
        video_key = hashlib.sha256(v.path.encode("utf-8")).hexdigest()[:16]
        path = settings.data_dir / "processed_videos" / str(v.job_id) / f"{video_key}.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def _relative_processed_path(path: Path) -> str:
        return str(path.resolve().relative_to(settings.data_dir.resolve())).replace("\\", "/")

    def _save_recognition(self, v: VideoMeta, track_id: int, box: tuple, tr: TrackState, ts: datetime,
                          frame: np.ndarray | None, force: bool = False) -> None:
        if v.job_id is None or tr.identified_at is None:
            return
        if not force and tr.recognition_saved_at is not None:
            if (ts - tr.recognition_saved_at).total_seconds() < 10:
                return

        employee = self.emps.get(tr.confirmed_emp, {})
        with SessionLocal() as db:
            # One identity per employee per camera for the whole job: later chunks and re-acquired
            # tracker IDs update the same record instead of listing the employee again.
            row = db.query(EmployeeRecognition).filter_by(
                job_id=v.job_id, camera_id=v.camera, employee_id=tr.confirmed_emp,
            ).order_by(EmployeeRecognition.id).first()
            if row is None:
                row = EmployeeRecognition(
                    job_id=v.job_id, video_path=v.path, camera_id=v.camera,
                    employee_id=tr.confirmed_emp, employee_name=employee.get("name", tr.confirmed_emp),
                    designation=employee.get("designation", ""), department=employee.get("department", ""),
                    tracking_id=track_id, first_seen=tr.first_seen or tr.identified_at,
                    recognized_at=tr.identified_at, last_seen=tr.last_seen or ts,
                    recognition_confidence=tr.recognition_confidence, within_two_minutes=False,
                    visible_duration_s=0.0, movement_duration_s=0.0,
                    activity=tr.activity_label,
                )
                db.add(row)

            db.flush()
            has_evidence = db.query(CCTVImage.id).filter_by(
                recognition_id=row.id, image_type="recognition"
            ).first()
            if has_evidence is None and frame is not None:
                lines = [
                    "EMPLOYEE IDENTIFIED",
                    f"Employee Code: {tr.confirmed_emp}",
                    f"Employee Name: {employee.get('name', tr.confirmed_emp)}",
                    f"Designation: {employee.get('designation', '')}",
                    f"Department: {employee.get('department', '')}",
                    f"Tracking ID: {track_id}",
                    f"Recognition Confidence: {tr.recognition_confidence:.0%}",
                    f"Detection Time: {_timestamp_label(tr.identified_at, v.timestamp_mode)}",
                    f"Activity: {tr.activity_label}",
                ]
                video_key = hashlib.sha256(v.path.encode("utf-8")).hexdigest()[:10]
                filename = f"recognition_{v.job_id}_{video_key}_{track_id}.jpg"
                box = tuple(int(round(value)) for value in box)
                annotated = draw_evidence(
                    frame, box, lines, caption=f"{v.camera}  {_timestamp_label(tr.identified_at, v.timestamp_mode)}"
                )
                store_cctv_image(
                    db, image_type="recognition", filename=filename, content=encode_jpeg(annotated, 96),
                    captured_at=tr.identified_at, recognition=row,
                )

            row.first_seen = min(row.first_seen, tr.first_seen or tr.identified_at)
            row.recognized_at = min(row.recognized_at, tr.identified_at)
            row.last_seen = max(row.last_seen, tr.last_seen or ts)
            row.visible_duration_s = max(row.visible_duration_s, tr.visible_duration_s)
            row.movement_duration_s = max(row.movement_duration_s, tr.movement_duration_s)
            row.recognition_confidence = max(row.recognition_confidence, tr.recognition_confidence)
            row.within_two_minutes = (row.recognized_at - row.first_seen).total_seconds() <= 120
            if tr.activity_label != "Stationary":
                row.activity = tr.activity_label
            elif row.movement_duration_s <= 0:
                row.activity = "Stationary"
            db.commit()
        tr.recognition_saved_at = ts

    @staticmethod
    def _person_label(track_id: int) -> str:
        return f"Person U{abs(track_id)}" if track_id < 0 else f"Person {track_id}"

    def _persist_person_detections(self, frame, v: VideoMeta, st: ChainState, ts: datetime,
                                   cur: dict, fq: dict | None, W: int, H: int) -> None:
        """Upsert one PERSON_DETECTED row per standing track with red-box evidence.

        Seated people are never persisted: no activity row and no evidence images.
        """
        if not cur or frame is None or v.job_id is None:
            return
        for key, (person, track, ident, standing, moving) in cur.items():
            # Walking / roaming / passing through is not a monitored activity.
            if not standing or moving or track.posture.state != "standing":
                continue
            if track.person_detection_id is None and (
                    track.still_since is None
                    or (ts - track.still_since).total_seconds() < PERSON_DETECTION_MIN_STILL_S):
                continue
            sample = track.best_person_evidence()
            if sample is None:
                # Do not invent seated/fallback evidence; standing sample bank is required.
                continue
            score = float(sample.evidence_rank_score)
            due = (
                track.person_detection_id is None
                or track.last_person_detection_save is None
                or (ts - track.last_person_detection_save).total_seconds() >= PERSON_DETECTION_SAVE_GAP_S
                or score > track.best_person_evidence_score + 0.05
            )
            if not due:
                continue
            employee_id = (
                ident.employee_id if ident is not None and getattr(ident, "status", None) == "confirmed"
                else track.confirmed_emp
            )
            track_source = (
                (ident.source if ident is not None and employee_id else None)
                or ("iou_fallback" if person.track_id is not None and person.track_id < 0 else "bytetrack")
            )
            identity_status = "confirmed" if employee_id else "tracked"
            person_label = (
                f"{employee_id} | {self.emps.get(employee_id, {}).get('name', '')}" if employee_id
                else self._person_label(person.track_id)
            )
            box = sample.box
            stood_from = track.standing_since or ts
            decoded = cv2.imdecode(np.frombuffer(sample.jpeg, np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                continue
            eh, ew = decoded.shape[:2]
            group = department_group(self.emps.get(employee_id, {}).get("department", "")) if employee_id else None
            with SessionLocal() as db:
                row = None
                if track.person_detection_id is not None:
                    row = db.get(Activity, track.person_detection_id)
                    if row is None or row.activity_type != PERSON_DETECTED:
                        row = None
                        track.person_detection_id = None
                if row is None:
                    row = (
                        db.query(Activity)
                        .filter(
                            Activity.job_id == v.job_id,
                            Activity.camera_id == v.camera,
                            Activity.track_id == person.track_id,
                            Activity.activity_type == PERSON_DETECTED,
                            Activity.timestamp_mode == v.timestamp_mode,
                        )
                        .order_by(Activity.id.desc())
                        .first()
                    )
                if row is None:
                    row = Activity(
                        job_id=v.job_id,
                        video_path=v.path,
                        camera_id=v.camera,
                        employee_id=employee_id,
                        identity_status=identity_status,
                        identity_source=track_source,
                        identity_confidence=(
                            float(ident.confidence) if ident is not None and employee_id else None
                        ),
                        track_id=int(person.track_id),
                        activity_type=PERSON_DETECTED,
                        department_group=group,
                        is_violation=False,
                        status="open",
                        start_time=stood_from,
                        end_time=ts,
                        trigger_time=ts,
                        duration_s=max(0.0, (ts - stood_from).total_seconds()),
                        timestamp_mode=v.timestamp_mode,
                        video_start_s=_video_offset(stood_from, v.timestamp_mode),
                        video_end_s=_video_offset(ts, v.timestamp_mode),
                        video_trigger_s=_video_offset(ts, v.timestamp_mode),
                        # report_date is NOT NULL in schema; for video-relative rows it is
                        # only a storage placeholder (calendar reports still exclude them).
                        report_date=stood_from.date(),
                        session=(
                            self.sched.session_of(stood_from)
                            if v.timestamp_mode == "verified_camera" else None
                        ),
                        bbox={
                            "x1": int(box[0]), "y1": int(box[1]),
                            "x2": int(box[2]), "y2": int(box[3]),
                            "w": ew, "h": eh,
                        },
                        frame_quality={
                            **dict(sample.quality),
                            "evidence_time": sample.ts.isoformat()
                            if v.timestamp_mode == "verified_camera" else None,
                            "evidence_video_s": _video_offset(sample.ts, v.timestamp_mode),
                            "timestamp_mode": v.timestamp_mode,
                            "detection_confidence": float(sample.confidence),
                            "posture": track.posture.state,
                            "activity_label": track.activity_label,
                            "evidence_rank_score": score,
                        },
                        notes="Standing person detection; not a standing-interaction activity.",
                    )
                    db.add(row)
                    db.flush()
                else:
                    row.video_path = v.path
                    row.end_time = max(row.end_time or ts, ts)
                    row.trigger_time = ts
                    row.duration_s = max(
                        row.duration_s or 0.0,
                        (row.end_time - row.start_time).total_seconds(),
                    )
                    row.video_end_s = _video_offset(row.end_time, v.timestamp_mode)
                    row.video_trigger_s = _video_offset(ts, v.timestamp_mode)
                    row.status = "open"
                    if employee_id and not row.employee_id:
                        row.employee_id = employee_id
                        row.identity_status = "confirmed"
                        row.identity_source = track_source
                        row.department_group = group
                improve = (
                    track.person_detection_id is None
                    or score > track.best_person_evidence_score + 0.02
                    or db.query(CCTVImage.id).filter_by(
                        activity_id=row.id, image_type="annotated"
                    ).first() is None
                )
                if improve:
                    row.bbox = {
                        "x1": int(box[0]), "y1": int(box[1]),
                        "x2": int(box[2]), "y2": int(box[3]),
                        "w": ew, "h": eh,
                    }
                    old_quality = row.frame_quality if isinstance(row.frame_quality, dict) else {}
                    row.frame_quality = {
                        **old_quality, **dict(sample.quality),
                        "evidence_time": sample.ts.isoformat()
                        if v.timestamp_mode == "verified_camera" else None,
                        "evidence_video_s": _video_offset(sample.ts, v.timestamp_mode),
                        "timestamp_mode": v.timestamp_mode,
                        "detection_confidence": float(sample.confidence),
                        "posture": track.posture.state,
                        "activity_label": track.activity_label,
                        "evidence_rank_score": score,
                    }
                    store_cctv_image(
                        db, image_type="original", filename=f"{row.id}_original.jpg",
                        content=encode_jpeg(decoded, 98), captured_at=sample.ts, activity=row,
                    )
                    self._annotate(
                        db, row, decoded, person_label, row.start_time, row.duration_s or 0.0,
                        PERSON_DETECTED, track_source, sample.ts, None, ts, v.timestamp_mode,
                    )
                    track.best_person_evidence_score = max(track.best_person_evidence_score, score)
                face, face_source = self._pick_face(track.bank, row.start_time, ts)
                self._apply_face(db, row, face, face_source)
                db.commit()
                track.person_detection_id = row.id
                track.last_person_detection_save = ts

    def _close_person_detections(self, st: ChainState, end_ts: Optional[datetime]) -> None:
        if end_ts is None:
            return
        # Each record ends when its person was last seen standing, not when the recording ends.
        ends = {
            track.person_detection_id: track.last_standing or end_ts
            for track in st.tracks.values()
            if track.person_detection_id is not None
        }
        if not ends:
            return
        with SessionLocal() as db:
            for row in db.query(Activity).filter(Activity.id.in_(list(ends))).all():
                last = ends[row.id]
                row.end_time = max(row.end_time or last, last)
                row.duration_s = max(
                    row.duration_s or 0.0,
                    (row.end_time - row.start_time).total_seconds(),
                )
                row.status = "closed"
                row.video_end_s = _video_offset(row.end_time, row.timestamp_mode)
            db.commit()

    @staticmethod
    def _encode_evidence_frame(frame, encoded_frame: bytes | None) -> bytes | None:
        if encoded_frame is not None:
            return encoded_frame
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 98])
        return buffer.tobytes() if ok else None

    @staticmethod
    def _person_sharpness(frame: np.ndarray, box) -> Optional[float]:
        """Laplacian variance of the person's own crop: motion blur on the employee, not the whole frame."""
        H, W = frame.shape[:2]
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(W, int(box[2])), min(H, int(box[3]))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        crop = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        # Fixed height so the same person nearer/farther from the camera stays comparable.
        scale = 128.0 / gray.shape[0]
        gray = cv2.resize(gray, (max(8, round(gray.shape[1] * scale)), 128), interpolation=cv2.INTER_AREA)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def _build_evidence_frame(encoded_frame: bytes, p, ts: datetime, fq: dict, W: int, H: int,
                              face_score: float = 0.0, face_frontal: float = 0.0,
                              person_sharpness: Optional[float] = None) -> EvidenceFrame:
        keypoint_coverage = (
            float(np.mean(p.kpts[:, 2] > 0.3)) if p.kpts is not None else 0.0
        )
        x1, y1, x2, y2 = p.box
        clipped = x1 <= 1 or y1 <= 1 or x2 >= W - 1 or y2 >= H - 1
        quality_score = float(fq.get("score", 0.0)) * (
            0.7 + 0.2 * p.conf + 0.1 * keypoint_coverage
        ) * (0.75 if clipped else 1.0)
        quality_score *= _evidence_clarity_factor(fq, person_sharpness)
        if person_sharpness is not None:
            fq = {**fq, "person_sharpness": round(person_sharpness, 1)}
        # Face-visible frames win over sharper back-views of the same episode.
        if face_score > 0:
            quality_score += 35.0 * face_score + 20.0 * face_frontal
        return EvidenceFrame(
            encoded_frame, p.box, ts, p.conf, dict(fq), quality_score,
            face_score=face_score, face_frontal=face_frontal, person_sharpness=person_sharpness,
        )

    # ------------------------------------------------------------------ faces
    def _face_step(self, frame, p, tr: TrackState, ts: datetime) -> None:
        # One recognition pass per second of CCTV time is enough to catch a clear face
        # during a two-minute conversation, and it keeps pose inference as the bottleneck.
        if tr.last_face_t is not None and (ts - tr.last_face_t).total_seconds() < 1.0:
            return
        tr.last_face_t = ts
        # Face identity stays locked to this person's current box / head ROI only.
        roi = head_roi(p.kpts, p.box, frame.shape)
        dets = [d for d in self.faces.detect(frame, roi)
                if p.box[0] <= d.box[0] + d.box[2] / 2 <= p.box[2]
                and p.box[1] <= d.box[1] + d.box[3] / 2 <= p.box[3]
                # Prefer faces in the upper body/head band of this track.
                and d.box[1] + d.box[3] / 2 <= p.box[1] + max((p.box[3] - p.box[1]) * 0.55, d.box[3])]
        head_points = _head_keypoints(p.kpts)
        if head_points:
            dets = [d for d in dets if _face_on_pose(d, head_points)]
        if not dets:
            return
        d = max(dets, key=lambda f: f.score * f.box[2])
        crop = FaceEngine.aligned_crop(frame, d)
        q = face_quality(crop, d.score, d.box[2], d.lmk)
        self.stats["faces"] += 1
        view = str(q.get("view") or "unknown")
        # Only clear front + left/right profiles. Backside / unknown never enter banks.
        usable = q.get("status") == "good" and face_view_allowed(view)
        # Face evidence also needs this person's own face keypoints on the face, proving it is theirs.
        if usable and head_points:
            tr.bank.add(FaceCand(crop, q, ts))
            yaw = float(q.get("yaw_ratio", 1.0) or 1.0)
            frontal = max(0.0, 1.0 - yaw / 0.55)
            face_score = float(q.get("score", 0.0) or 0.0)
            best_face = max((s.face_score for s in tr.evidence_samples), default=0.0)
            should_capture = (
                face_score >= settings.face_quality_good and (
                    tr.last_evidence_sample is None
                    or face_score >= best_face + 0.05
                    or (view == "front" and frontal >= 0.55)
                    or (ts - tr.last_evidence_sample).total_seconds() >= 2.0
                )
            )
            if should_capture:
                encoded = self._encode_evidence_frame(frame, None)
                if encoded is not None:
                    H, W = frame.shape[:2]
                    fq_face = frame_quality(frame)
                    # Keep native frame metrics so 2× picks cannot promote a soft/hazy face still
                    # just because a face was detected; clarity gates still apply.
                    fq_face = {
                        **fq_face,
                        "source": "face_visible",
                        "face_view": view,
                        "score": max(float(fq_face.get("score", 0.0)), 70.0),
                    }
                    sharp = self._person_sharpness(frame, p.box)
                    if _evidence_is_clear(fq_face, face_score, sharp) or face_score >= settings.face_quality_good:
                        face_sample = self._build_evidence_frame(
                            encoded, p, ts, fq_face, W, H,
                            face_score=face_score, face_frontal=frontal,
                            person_sharpness=sharp,
                        )
                        _retain_evidence_sample(tr.evidence_samples, face_sample)
                        tr.last_evidence_sample = ts
                        if tr.posture.state == "standing":
                            _retain_evidence_sample(tr.person_evidence_samples, face_sample)
                            tr.last_person_sample = ts
        if usable and d.box[2] >= settings.face_min_px and len(self.book):
            self.resolver.add_face(tr.ident, self.faces.embed(frame, d))

    def _on_confirmed(self, track_id: int, tr: TrackState, ident: Identity, st: ChainState) -> None:
        emp = ident.employee_id
        tr.confirmed_emp = emp
        bank = st.emp_banks.setdefault(emp, FaceBank())
        bank.merge(tr.bank)
        tr.bank = bank
        info = self.emps.get(emp, {})
        relabelled, orphans = st.engine.rekey(f"T{track_id}", emp, emp, info.get("group", "DIALER"))
        if relabelled or orphans:
            with SessionLocal() as db:
                for kind, aid in relabelled:
                    r = db.get(Activity, aid) if aid else None
                    # A conversation row is shared by its participants; only its primary person's
                    # identity may label it, so the full-body box and employee ID stay one individual.
                    if r and r.track_id in (None, track_id):
                        r.employee_id, r.identity_status, r.identity_source = emp, "confirmed", ident.source
                        r.identity_confidence, r.department_group = ident.confidence, info.get("group")
                for aid in orphans:
                    r = db.get(Activity, aid)
                    if r:
                        db.delete(r)
                db.commit()

    # ------------------------------------------------------------------ snapshots (evidence for LEFT_SEAT)
    def _snapshot(self, st: ChainState, key: str, frame, p, ts: datetime) -> None:
        old: Optional[Snap] = st.snaps.get(key)
        if old and (ts - old.ts).total_seconds() < 10:
            return
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if ok:
            st.snaps[key] = Snap(buf.tobytes(), p.box, ts, p.track_id, frame.shape[:2])

    # ------------------------------------------------------------------ events -> DB + evidence
    def _handle(self, events: list[EngineEvent], frame, v: Optional[VideoMeta], st: ChainState, ts,
                cur: dict | None = None, fq: dict | None = None, W: int = 0, H: int = 0) -> None:
        conversation_triggers: dict[tuple[str, tuple[str, ...]], EngineEvent] = {}
        closed_conversations: set[int] = set()

        def nearness(ev: EngineEvent) -> float:
            # The participant closest to the camera (tallest box) leads a shared conversation record.
            if ev.phase != "trigger" or ev.kind not in CONVERSATION_ACTIVITY_TYPES:
                return 0.0
            item = (cur or {}).get(ev.subject.key)
            return -float(item[0].box[3] - item[0].box[1]) if item else 0.0

        for ev in sorted(events, key=nearness):
            try:
                if ev.phase == "trigger":
                    if ev.kind in CONVERSATION_ACTIVITY_TYPES:
                        participants = tuple(sorted(ev.subject.participants or (ev.subject.key,)))
                        key = (ev.kind, participants)
                        previous = conversation_triggers.get(key)
                        if previous is not None:
                            ev.episode.activity_id = previous.episode.activity_id
                            continue
                        self._on_trigger(ev, frame, v, st, ts, cur or {}, fq, W, H)
                        conversation_triggers[key] = ev
                        continue
                    self._on_trigger(ev, frame, v, st, ts, cur or {}, fq, W, H)
                else:
                    activity_id = ev.info.activity_id
                    if ev.kind in CONVERSATION_ACTIVITY_TYPES and activity_id is not None:
                        if activity_id in closed_conversations:
                            continue
                        closed_conversations.add(activity_id)
                    self._on_close(ev, st)
            except Exception:
                log.exception("failed to handle %s %s", ev.phase, ev.kind)
                raise

    def _label(self, subj, ident_src: Optional[str]) -> tuple[Optional[str], Optional[str], str]:
        emp = subj.employee_id
        if emp:
            info = self.emps.get(emp, {})
            note = "seat-assigned" if ident_src == "seat" else ""
            return emp, info.get("name"), note
        return None, None, subj.key

    def _pick_face(self, bank: Optional[FaceBank], start: datetime, end: datetime):
        """Clearest face for this same track/employee bank across the episode and nearby track time."""
        if bank is None:
            return None, None
        # Search through the episode and subsequent frames of the same track, then earlier same-track faces.
        win = bank.best(start - timedelta(seconds=90), end + timedelta(seconds=90))
        recent = bank.best(start - timedelta(minutes=30), start - timedelta(seconds=90))
        if win and win.q["status"] == "good":
            return win, "event_window"
        if recent and recent.q["status"] == "good":
            return recent, "recent_track"
        return None, None

    def _apply_face(self, db, row: Activity, cand: Optional[FaceCand], source: Optional[str]) -> None:
        has_face = db.query(CCTVImage.id).filter_by(activity_id=row.id, image_type="face").first() is not None
        if cand is None or cand.q.get("status") != "good":
            if not has_face:
                row.face_status = "unavailable"
            return
        if row.face_quality is not None and cand.q["score"] <= float(row.face_quality) and has_face:
            return                                               # keep the better one we already stored
        # Native CCTV pixels only — never invent / AI-rewrite facial appearance for evidence.
        store_cctv_image(
            db, image_type="face", filename=f"{row.id}_face.jpg", content=encode_jpeg(cand.crop, 98),
            captured_at=cand.ts, activity=row,
        )
        row.face_quality, row.face_quality_detail = cand.q["score"], cand.q
        row.face_status = "available" if cand.q["status"] == "good" else "low_quality"
        row.face_source, row.face_time = source, cand.ts
        row.face_enhanced_path = row.face_enhancement = None
        row.face_enhancement_ai = False

    def _apply_participant_faces(self, db, row: Activity, st: ChainState,
                                 start: datetime, end: datetime, members: tuple[str, ...] = ()) -> None:
        """One clear face crop per conversation participant, from that participant's own bank.

        Stored as image type ``face_t<track_id>``; status lives in
        ``frame_quality['participant_faces']`` so a missing clear face is reported, never substituted.
        ``members`` (engine subject keys seen during the episode) accumulate into
        ``participant_members`` so people who joined or left are still counted once.
        """
        if row.activity_type not in CONVERSATION_ACTIVITY_TYPES or row.id is None:
            return
        quality = dict(row.frame_quality) if isinstance(row.frame_quality, dict) else {}
        known = set(quality.get("participant_members") or ())
        known.update(members)
        known.update(
            p.get("subject_key") for p in quality.get("participant_boxes") or [] if p.get("subject_key")
        )
        quality["participant_members"] = sorted(known)
        quality["participant_count"] = max(len(known), len(quality.get("participant_boxes") or []))
        faces = dict(quality.get("participant_faces") or {})
        used_banks: set[int] = set()
        used_digests: set[str] = set()
        for participant in quality.get("participant_boxes") or []:
            track_id = participant.get("track_id")
            if track_id is None:
                continue
            key = str(int(track_id))
            employee_id = participant.get("employee_id")
            track = st.tracks.get(int(track_id))
            bank = st.emp_banks.get(employee_id) if employee_id else (track.bank if track else None)
            previous = faces.get(key) or {}
            if bank is None or id(bank) in used_banks:
                faces.setdefault(key, {"status": "unavailable"})
                continue
            used_banks.add(id(bank))
            cand, source = self._pick_face(bank, start, end)
            if cand is None:
                faces.setdefault(key, {"status": "unavailable"})
                continue
            if (previous.get("status") == "available"
                    and float(previous.get("quality") or 0.0) >= float(cand.q["score"])):
                continue
            content = encode_jpeg(cand.crop, 98)
            digest = hashlib.sha256(content).hexdigest()
            if digest in used_digests:
                faces.setdefault(key, {"status": "unavailable"})
                continue
            used_digests.add(digest)
            image_type = f"face_t{int(track_id)}"
            store_cctv_image(
                db, image_type=image_type, filename=f"{row.id}_{image_type}.jpg", content=content,
                captured_at=cand.ts, activity=row,
            )
            faces[key] = {
                "status": "available", "image_type": image_type,
                "quality": float(cand.q["score"]), "view": cand.q.get("view"),
                "source": source, "employee_id": employee_id,
            }
        quality["participant_faces"] = faces
        row.frame_quality = quality

    def _apply_remark(self, row: Activity) -> None:
        """Human-readable remark (stored in ``notes``) for qualifying standing activities only."""
        if row.activity_type != STANDING and row.activity_type not in CONVERSATION_ACTIVITY_TYPES:
            return
        mode = row.timestamp_mode or "verified_camera"
        end = row.end_time or row.trigger_time or row.start_time
        when = (
            f"{'CCTV time' if mode == 'verified_camera' else 'Video time'} "
            f"{_timestamp_label(row.start_time, mode)} to {_timestamp_label(end, mode)}; "
            f"duration {fmt_duration(row.duration_s or 0.0)}"
        )
        employee = self.emps.get(row.employee_id, {}) if row.employee_id else {}
        who = (
            f"{row.employee_id} | {employee.get('name', '')}".strip(" |") if row.employee_id
            else self._person_label(row.track_id) if row.track_id is not None else "Unidentified person"
        )
        if row.activity_type == STANDING:
            row.notes = (
                f"{who}: Employee remained standing alone for more than 10 minutes without participating "
                f"in an interaction. {when}."
            )
            return
        quality = row.frame_quality if isinstance(row.frame_quality, dict) else {}
        boxes = quality.get("participant_boxes") or []
        names = [
            participant.get("label") or self._person_label(int(participant["track_id"]))
            for participant in boxes if participant.get("track_id") is not None
        ]
        count = max(int(quality.get("participant_count") or 0), len(names))
        kind = "group discussion" if row.activity_type == GROUP_DISCUSSION else "one-to-one interaction"
        row.notes = (
            f"{who}: Employee was standing and interacting with other employees continuously for more than "
            f"10 minutes ({kind}; {count} participants: {' + '.join(names) or who}). {when}."
        )

    def _bank_for(self, subj, st: ChainState, cur: dict) -> Optional[FaceBank]:
        if subj.employee_id:
            return st.emp_banks.get(subj.employee_id)
        item = cur.get(subj.key)
        return item[1].bank if item else None

    def _resolve_trigger_item(self, key: str, cur: dict, st: ChainState):
        """Prefer the live detection; fall back to the track's last box so a brief miss cannot drop the event."""
        item = cur.get(key)
        if item is not None:
            return item
        if not key.startswith("T"):
            # Identified employee briefly missed by the detector: use that employee's latest track.
            owned = [
                (tid, tr) for tid, tr in st.tracks.items()
                if tr.confirmed_emp == key and tr.last_box is not None and tr.last_seen is not None
            ]
            if not owned:
                return None
            track_id, track = max(owned, key=lambda pair: pair[1].last_seen)
        else:
            try:
                track_id = int(key[1:])
            except ValueError:
                return None
            track = st.tracks.get(track_id)
            if track is None or track.last_box is None:
                return None

        class _FallbackPerson:
            __slots__ = ("track_id", "box", "conf")

            def __init__(self, track_id: int, box, conf: float):
                self.track_id = track_id
                self.box = box
                self.conf = conf

        conf = 0.0
        if track.evidence_samples:
            conf = float(track.evidence_samples[-1].confidence)
        return (_FallbackPerson(track_id, track.last_box, conf), track, None, False, False)

    def _conversation_participant(self, key: str, item) -> dict:
        person, track = item[0], item[1]
        identity = item[2] if len(item) > 2 else None
        employee_id = (
            identity.employee_id if identity and identity.status == "confirmed"
            else track.confirmed_emp
        )
        employee = self.emps.get(employee_id, {}) if employee_id else {}
        label = (
            f"{employee_id} | {employee.get('name', '')}" if employee_id
            else self._person_label(person.track_id)
        )
        return {
            "track_id": int(person.track_id),
            "employee_id": employee_id,
            "label": label,
            "box": [int(round(value)) for value in person.box],
            "subject_key": key,
        }

    @staticmethod
    def _best_conversation_frame(participant_items, start: datetime, end: datetime, primary_track_id: int):
        by_track = {
            participant["track_id"]: (participant, track)
            for participant, track in participant_items
        }
        if len(by_track) < 2:
            return None
        sample_maps = {
            track_id: {
                sample.ts: sample for sample in track.evidence_samples
                if start <= sample.ts <= end
            }
            for track_id, (_, track) in by_track.items()
        }
        if any(not samples for samples in sample_maps.values()):
            return None
        common_times = set.intersection(*(set(samples) for samples in sample_maps.values()))
        if not common_times:
            return None
        def conversation_clarity(ts_key: datetime) -> tuple:
            samples = [sample_maps[track_id][ts_key] for track_id in sample_maps]
            clear_count = sum(
                1 for sample in samples
                if _evidence_is_clear(sample.quality, sample.face_score, sample.person_sharpness)
            )
            face_count = sum(1 for sample in samples if sample.face_score >= settings.face_quality_good)
            return (
                clear_count,
                face_count,
                min(sample.evidence_rank_score for sample in samples),
                sum(sample.evidence_rank_score for sample in samples),
            )

        timestamp = max(common_times, key=conversation_clarity)
        selected = {
            track_id: samples[timestamp] for track_id, samples in sample_maps.items()
        }
        primary_id = primary_track_id if primary_track_id in by_track else next(iter(by_track))
        primary = selected[primary_id]
        participants = [
            {
                **participant,
                "box": [int(round(value)) for value in selected[track_id].box],
            }
            for track_id, (participant, _) in by_track.items()
        ]
        return primary, participants, selected

    def _duplicate_standing_conversation(self, v: VideoMeta, track_id: int, box,
                                         start: datetime, end: datetime,
                                         employee_id: str | None = None,
                                         participants: list[dict] | None = None) -> int | None:
        """Find an overlapping event for any shared participant across chunks or type changes."""
        if v.job_id is None or not box:
            return None
        current_boxes = {
            int(participant["track_id"]): participant["box"]
            for participant in (participants or [])
            if participant.get("track_id") is not None and participant.get("box")
        }
        current_boxes.setdefault(int(track_id), box)
        with SessionLocal() as db:
            query = db.query(Activity).filter(
                Activity.job_id == v.job_id,
                Activity.camera_id == v.camera,
                Activity.activity_type.in_(CONVERSATION_ACTIVITY_TYPES),
                Activity.timestamp_mode == v.timestamp_mode,
                Activity.start_time <= end,
                or_(
                    Activity.end_time.is_(None),
                    Activity.end_time >= start - timedelta(seconds=settings.standing_gap_s),
                ),
            )
            rows = query.all()
        for row in rows:
            old_quality = row.frame_quality if isinstance(row.frame_quality, dict) else {}
            old_participants = {
                int(participant["track_id"]): participant.get("box")
                for participant in old_quality.get("participant_boxes", [])
                if participant.get("track_id") is not None and participant.get("box")
            }
            shared_tracks = current_boxes.keys() & old_participants.keys()
            identity_match = employee_id is not None and row.employee_id == employee_id
            same_primary_track = row.track_id == track_id
            if not shared_tracks and not identity_match and not same_primary_track:
                continue
            previous_end = row.end_time or row.start_time + timedelta(seconds=max(row.duration_s or 0, 0))
            previous_start = row.start_time
            current_duration = max((end - start).total_seconds(), 0.0)
            previous_duration = max((previous_end - previous_start).total_seconds(), 0.0)
            overlap_s = (min(previous_end, end) - max(previous_start, start)).total_seconds()
            shorter_duration = min(current_duration, previous_duration)
            if (
                shorter_duration <= 0
                or overlap_s < min(5.0, shorter_duration * 0.5)
                or overlap_s / shorter_duration < 0.5
            ):
                continue
            shared_track = next(iter(shared_tracks), None)
            current_box = current_boxes.get(shared_track, box)
            previous = (
                {"x1": old_participants[shared_track][0], "y1": old_participants[shared_track][1],
                 "x2": old_participants[shared_track][2], "y2": old_participants[shared_track][3]}
                if shared_track is not None else row.bbox or {}
            )
            if "x1" not in previous:
                continue
            ocx = (previous["x1"] + previous["x2"]) / 2
            ocy = (previous["y1"] + previous["y2"]) / 2
            previous_height = max(previous["y2"] - previous["y1"], 0)
            current_height = max(current_box[3] - current_box[1], 0)
            max_distance = max(20.0, min(previous_height, current_height) * 0.75)
            cx, cy = (current_box[0] + current_box[2]) / 2, (current_box[1] + current_box[3]) / 2
            if (cx - ocx) ** 2 + (cy - ocy) ** 2 <= max_distance ** 2:
                return row.id
        return None

    def _standing_continuation(self, v: VideoMeta, box, start: datetime) -> int | None:
        """A standing period that resumes at the same spot shortly after a tracking break is the same event."""
        if v.job_id is None or not box:
            return None
        with SessionLocal() as db:
            rows = (
                db.query(Activity)
                .filter(
                    Activity.job_id == v.job_id,
                    Activity.camera_id == v.camera,
                    Activity.activity_type == STANDING,
                    Activity.timestamp_mode == v.timestamp_mode,
                    Activity.start_time <= start,
                    Activity.end_time.isnot(None),
                    Activity.end_time >= start - timedelta(seconds=STANDING_CONTINUATION_S),
                )
                .order_by(Activity.end_time.desc())
                .all()
            )
        height = max(box[3] - box[1], 1.0)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        for row in rows:
            previous = row.bbox or {}
            if "x1" not in previous:
                continue
            previous_height = max(previous["y2"] - previous["y1"], 1.0)
            if min(previous_height, height) / max(previous_height, height) < 0.7:
                continue
            pcx, pcy = (previous["x1"] + previous["x2"]) / 2, (previous["y1"] + previous["y2"]) / 2
            if (cx - pcx) ** 2 + (cy - pcy) ** 2 <= (0.5 * min(previous_height, height)) ** 2:
                return row.id
        return None

    def _on_trigger(self, ev: EngineEvent, frame, v: VideoMeta, st: ChainState, ts: datetime, cur: dict, fq, W, H):
        s, info, kind = ev.subject, ev.info, ev.kind
        if kind not in IMMEDIATE_ACTIVITY_TYPES or frame is None or v is None:
            return
        member_keys = s.participants if kind in (INTERACTION, GROUP_DISCUSSION) else (s.key,)
        member_items = [(key, self._resolve_trigger_item(key, cur, st)) for key in member_keys]
        if not member_items or any(item is None for _, item in member_items):
            log.warning("skipping %s trigger for %s: no track/box available for evidence", kind, s.key)
            return
        if kind in CONVERSATION_ACTIVITY_TYPES:
            # Sitting participants are allowed only while at least one standing partner remains.
            standing_keys = [
                key for key, member in member_items if member[1].posture.state == "standing"
            ]
            if not standing_keys:
                log.info("skipping %s trigger for %s: no standing participant", kind, s.key)
                return
        item = self._resolve_trigger_item(s.key, cur, st) or member_items[0][1]
        if item is None:
            log.warning("skipping %s trigger for %s: subject evidence unavailable", kind, s.key)
            return
        track_id = item[0].track_id
        box = item[0].box
        evidence_time = ts
        evidence_confidence = item[0].conf
        evidence_quality = dict(fq or {})
        orig = frame
        participants = []
        participant_items = []
        live_clear = _evidence_is_clear(fq, 0.0, self._person_sharpness(frame, box) if frame is not None else None)
        if kind in CONVERSATION_ACTIVITY_TYPES:
            for key, participant_item in member_items:
                participant = self._conversation_participant(key, participant_item)
                participants.append(participant)
                participant_items.append((participant, participant_item[1]))
            joint = self._best_conversation_frame(
                participant_items, info.start, ts + timedelta(seconds=1), int(track_id)
            )
            if joint is not None:
                candidate, participants, selected = joint
                decoded = cv2.imdecode(np.frombuffer(candidate.jpeg, np.uint8), cv2.IMREAD_COLOR)
                if decoded is not None:
                    # Always prefer the banked clearest joint still over the live 2× sample when
                    # the live frame is soft/hazy, or when the banked pick has a clear face.
                    bank_clear = _evidence_is_clear(
                        candidate.quality, candidate.face_score, candidate.person_sharpness
                    )
                    if bank_clear or not live_clear or candidate.face_score > 0:
                        orig, evidence_time = decoded, candidate.ts
                        primary_sample = selected.get(int(track_id))
                        if primary_sample is not None:
                            box = primary_sample.box
                        evidence_confidence = sum(sample.confidence for sample in selected.values()) / len(selected)
                        evidence_quality = {
                            **dict(candidate.quality),
                            "face_score": candidate.face_score,
                            "face_frontal": candidate.face_frontal,
                            "evidence_rank_score": min(
                                sample.evidence_rank_score for sample in selected.values()
                            ),
                            "evidence_clear": bank_clear,
                        }
        elif len(member_keys) == 1:
            # Search the whole qualifying window (not only the last 30 s) so a clear face
            # captured earlier in a 10+ min stand is not discarded under 2× sampling.
            candidate = item[1].best_evidence(info.start, ts + timedelta(seconds=1))
            if candidate is not None:
                decoded = cv2.imdecode(np.frombuffer(candidate.jpeg, np.uint8), cv2.IMREAD_COLOR)
                if decoded is not None:
                    bank_clear = _evidence_is_clear(
                        candidate.quality, candidate.face_score, candidate.person_sharpness
                    )
                    if bank_clear or not live_clear or candidate.face_score > 0:
                        orig, box, evidence_time = decoded, candidate.box, candidate.ts
                        evidence_confidence, evidence_quality = candidate.confidence, dict(candidate.quality)
                        evidence_quality = {
                            **evidence_quality,
                            "face_score": candidate.face_score,
                            "face_frontal": candidate.face_frontal,
                            "evidence_rank_score": candidate.evidence_rank_score,
                            "evidence_clear": bank_clear,
                        }
        # Never persist a hazy live fallback when the remark image would be unreadable.
        if (
            orig is frame
            and not live_clear
            and kind in IMMEDIATE_ACTIVITY_TYPES
        ):
            fallback = item[1].best_evidence(info.start, ts + timedelta(seconds=1))
            if fallback is not None:
                decoded = cv2.imdecode(np.frombuffer(fallback.jpeg, np.uint8), cv2.IMREAD_COLOR)
                if decoded is not None:
                    orig, box, evidence_time = decoded, fallback.box, fallback.ts
                    evidence_confidence = fallback.confidence
                    evidence_quality = {
                        **dict(fallback.quality),
                        "face_score": fallback.face_score,
                        "face_frontal": fallback.face_frontal,
                        "evidence_rank_score": fallback.evidence_rank_score,
                        "evidence_clear": _evidence_is_clear(
                            fallback.quality, fallback.face_score, fallback.person_sharpness
                        ),
                    }
        evidence_quality = {
            **evidence_quality,
            "evidence_clear": bool(
                evidence_quality.get("evidence_clear", _evidence_is_clear(
                    evidence_quality,
                    float(evidence_quality.get("face_score", 0.0) or 0.0),
                    evidence_quality.get("person_sharpness"),
                ))
            ),
        }
        H, W = orig.shape[:2]
        if kind not in CONVERSATION_ACTIVITY_TYPES:
            participants = [
                {"track_id": int(person[0].track_id), "box": [int(round(value)) for value in person[0].box]}
                for _, person in member_items if person is not None
            ]
        track_source = s.identity_source or ("iou_fallback" if track_id is not None and track_id < 0 else "bytetrack")
        employee_id = s.employee_id
        employee = self.emps.get(employee_id, {}) if employee_id else {}
        person_label = (
            f"{employee_id} | {employee.get('name', '')}" if employee_id
            else self._person_label(track_id) if track_id is not None
            else "Unknown"
        )
        face, face_source = self._pick_face(self._bank_for(s, st, cur), info.start, ts)
        duplicate_id = (
            self._duplicate_standing_conversation(
                v, track_id, box, info.start, ts, employee_id, participants
            )
            if kind in CONVERSATION_ACTIVITY_TYPES
            else self._standing_continuation(v, box, info.start) if kind == STANDING
            else None
        )
        if duplicate_id is not None:
            with SessionLocal() as db:
                row = db.get(Activity, duplicate_id)
                if row is not None:
                    old_end = row.end_time or row.start_time + timedelta(seconds=max(row.duration_s or 0, 0))
                    row.start_time = min(row.start_time, info.start)
                    row.duration_s = max(row.duration_s or 0, (max(old_end, ts) - row.start_time).total_seconds())
                    row.video_start_s = _video_offset(row.start_time, row.timestamp_mode)
                    if kind == GROUP_DISCUSSION:
                        row.activity_type = GROUP_DISCUSSION
                    # Matched through another participant: this trigger's box, face and identity belong
                    # to a different person than the row's primary track, so they must not replace them.
                    same_person = (
                        kind == STANDING or row.track_id == track_id
                        or (employee_id is not None and row.employee_id == employee_id)
                    )
                    if same_person and employee_id and not row.employee_id:
                        row.employee_id = employee_id
                        row.identity_status = "confirmed"
                    old_quality = row.frame_quality if isinstance(row.frame_quality, dict) else {}
                    old_rank = float(old_quality.get("evidence_rank_score", old_quality.get("score", 0.0)) or 0.0)
                    new_rank = float(evidence_quality.get("evidence_rank_score", evidence_quality.get("score", 0.0)) or 0.0)
                    if same_person and new_rank > old_rank:
                        store_cctv_image(
                            db, image_type="original", filename=f"{row.id}_original.jpg",
                            content=encode_jpeg(orig, 98), captured_at=evidence_time, activity=row,
                        )
                        row.bbox = {"x1": int(box[0]), "y1": int(box[1]), "x2": int(box[2]), "y2": int(box[3]),
                                    "w": W, "h": H}
                        row.frame_quality = {
                            **old_quality, **evidence_quality,
                            "evidence_time": evidence_time.isoformat()
                            if v.timestamp_mode == "verified_camera" else None,
                            "evidence_video_s": _video_offset(evidence_time, v.timestamp_mode),
                            "timestamp_mode": v.timestamp_mode,
                            "detection_confidence": evidence_confidence,
                            "participant_boxes": participants,
                        }
                        self._annotate(db, row, orig, person_label, row.start_time, row.duration_s,
                                       row.activity_type, track_source, evidence_time, participants, ts,
                                       v.timestamp_mode)
                    if same_person and face is not None and (
                        row.face_quality is None or float(face.q.get("score", 0.0)) > row.face_quality
                    ):
                        self._apply_face(db, row, face, face_source)
                    self._apply_participant_faces(db, row, st, row.start_time, ts, info.members)
                    self._apply_remark(row)
                    ev.episode.activity_id = row.id
                    db.commit()
                    log.info("merged duplicate %s event into activity %s", kind, row.id)
            return
        with SessionLocal() as db:
            query = db.query(Activity).filter(
                Activity.job_id == v.job_id,
                Activity.camera_id == v.camera,
                Activity.track_id == track_id,
                Activity.activity_type == kind,
                Activity.timestamp_mode == v.timestamp_mode,
                Activity.status == "open",
            )
            if v.timestamp_mode == "video_relative":
                query = query.filter(Activity.video_start_s == _video_offset(info.start, v.timestamp_mode))
            else:
                query = query.filter(Activity.start_time == info.start)
            row = query.order_by(Activity.id.desc()).first()
            if row is not None:
                row.trigger_time = ts
                row.duration_s = max(row.duration_s or 0, info.duration_s)
                prev_face = float((row.frame_quality or {}).get("face_score", 0.0) or 0.0) \
                    if isinstance(row.frame_quality, dict) else 0.0
                new_face = float((evidence_quality or {}).get("face_score", 0.0) or 0.0)
                has_original = db.query(CCTVImage.id).filter_by(
                    activity_id=row.id, image_type="original"
                ).first() is not None
                # Always refresh the face crop from this track's bank (later frames may be more frontal).
                self._apply_face(db, row, face, face_source)
                if new_face > prev_face + 0.04 or (new_face > 0 and not has_original):
                    store_cctv_image(
                        db, image_type="original", filename=f"{row.id}_original.jpg",
                        content=encode_jpeg(orig, 98), captured_at=evidence_time, activity=row,
                    )
                    row.bbox = {"x1": int(box[0]), "y1": int(box[1]), "x2": int(box[2]), "y2": int(box[3]),
                                "w": W, "h": H} if box else row.bbox
                    row.frame_quality = {**(row.frame_quality or {}), **evidence_quality,
                                        "evidence_time": evidence_time.isoformat()
                                        if v.timestamp_mode == "verified_camera" else None,
                                        "evidence_video_s": _video_offset(evidence_time, v.timestamp_mode),
                                        "timestamp_mode": v.timestamp_mode,
                                        "detection_confidence": evidence_confidence,
                                        "participant_boxes": participants}
                    self._annotate(db, row, orig, person_label, info.start, info.duration_s, kind, track_source,
                                   evidence_time, participants, ts, v.timestamp_mode)
                self._apply_participant_faces(db, row, st, info.start, ts, info.members)
                self._apply_remark(row)
                ev.episode.activity_id = row.id
                db.commit()
                return
            row = Activity(
                job_id=v.job_id, video_path=v.path, camera_id=v.camera, employee_id=employee_id,
                candidate_employee_id=None, identity_status="confirmed" if employee_id else "unknown",
                identity_source=track_source, identity_confidence=s.identity_confidence,
                track_id=track_id, activity_type=kind, department_group=s.group,
                is_violation=VIOLATION[kind],
                status="open", start_time=info.start, trigger_time=ts, duration_s=info.duration_s,
                timestamp_mode=v.timestamp_mode,
                video_start_s=_video_offset(info.start, v.timestamp_mode),
                video_trigger_s=_video_offset(ts, v.timestamp_mode),
                report_date=info.start.date(),
                session=self.sched.session_of(info.start) if v.timestamp_mode == "verified_camera" else None,
                bbox={"x1": int(box[0]), "y1": int(box[1]), "x2": int(box[2]), "y2": int(box[3]), "w": W, "h": H} if box else None,
                frame_quality={**evidence_quality,
                               "evidence_time": evidence_time.isoformat()
                               if v.timestamp_mode == "verified_camera" else None,
                               "evidence_video_s": _video_offset(evidence_time, v.timestamp_mode),
                               "timestamp_mode": v.timestamp_mode,
                               "detection_confidence": evidence_confidence,
                               "participant_boxes": participants}, notes=None)
            db.add(row)
            db.flush()
            store_cctv_image(
                db, image_type="original", filename=f"{row.id}_original.jpg",
                content=encode_jpeg(orig, 98), captured_at=evidence_time, activity=row,
            )
            self._apply_face(db, row, face, face_source)
            self._annotate(db, row, orig, person_label, info.start, info.duration_s, kind, track_source,
                           evidence_time, participants, ts, v.timestamp_mode)
            self._apply_participant_faces(db, row, st, info.start, ts, info.members)
            self._apply_remark(row)
            db.commit()
            ev.episode.activity_id = row.id
        log.info("EVENT %s person=%s start=%s timestamp_mode=%s dur=%.1fs",
                 kind, person_label, _timestamp_label(info.start, v.timestamp_mode), v.timestamp_mode, info.duration_s)

    def _annotate(self, db, row: Activity, orig: np.ndarray, person_label, start, duration_s, kind, src,
                  captured_at: Optional[datetime] = None, participant_boxes: list[dict] | None = None,
                  threshold_time: Optional[datetime] = None, timestamp_mode: str = "verified_camera"):
        start_label = _timestamp_label(start, timestamp_mode)
        lines = evidence_lines(person_label, None, ACTIVITY_LABEL[kind], start_label, duration_s, src or "")
        if row.track_id is not None:
            lines.insert(1, f"Tracking ID: {row.track_id}")
        participants = list(participant_boxes or [])
        if kind in CONVERSATION_ACTIVITY_TYPES and participants:
            interaction_type = "Group Discussion (GD)" if kind == GROUP_DISCUSSION else "One-to-one"
            names = []
            for participant in participants:
                label = participant.get("label") or self._person_label(int(participant["track_id"]))
                names.append(label)
            lines.insert(2, f"Interaction type: {interaction_type}")
            lines.insert(3, f"Participants ({len(participants)}): {' + '.join(names)}")
        confidence = (row.frame_quality or {}).get("detection_confidence") \
            if isinstance(row.frame_quality, dict) else None
        if confidence is not None:
            lines.append(f"Detection confidence: {confidence:.0%}")
        if threshold_time is not None:
            lines.append(f"Detected at {_timestamp_label(threshold_time, timestamp_mode)}")
        capture_label = _timestamp_label(captured_at or start, timestamp_mode)
        if capture_label and capture_label != start_label:
            lines.append(f"Best face/frame at {capture_label}")
        b = row.bbox
        box = (b["x1"], b["y1"], b["x2"], b["y2"]) if b else None
        extra_boxes = []
        labels: dict = {}
        valid_boxes: list = []
        if box is None:
            lines.append("(person not visible - workstation view)")
            view, view_box = orig, None
        elif kind == PERSON_DETECTED:
            # Person Detection keeps the full CCTV frame with the tracked person's red box + ID.
            H, W = orig.shape[:2]
            view, view_box = orig, (
                max(0, min(W, int(box[0]))), max(0, min(H, int(box[1]))),
                max(0, min(W, int(box[2]))), max(0, min(H, int(box[3]))),
            )
            extra_boxes = []
        elif kind in CONVERSATION_ACTIVITY_TYPES and participant_boxes:
            # Keep the evidence at the CCTV source resolution.  Every participant is
            # drawn separately in red instead of replacing the frame with a tight crop.
            H, W = orig.shape[:2]
            view, view_box = orig, (
                max(0, min(W, int(box[0]))), max(0, min(H, int(box[1]))),
                max(0, min(W, int(box[2]))), max(0, min(H, int(box[3]))),
            )
            extra_boxes = []
            for participant in participant_boxes:
                if participant["track_id"] == row.track_id:
                    continue
                px1, py1, px2, py2 = participant["box"]
                px1, px2 = max(0, min(W, int(px1))), max(0, min(W, int(px2)))
                py1, py2 = max(0, min(H, int(py1))), max(0, min(H, int(py2)))
                if px2 > px1 and py2 > py1:
                    extra_boxes.append((
                        (px1, py1, px2, py2),
                        [participant.get("label") or self._person_label(participant["track_id"])],
                    ))
        else:
            H, W = orig.shape[:2]
            boxes = [
                (int(value) for value in box),
                *((int(value) for value in participant["box"])
                  for participant in (participant_boxes or []) if participant["track_id"] != row.track_id),
            ]
            valid_boxes = []
            for values in boxes:
                x1, y1, x2, y2 = values
                x1, x2 = max(0, min(W, x1)), max(0, min(W, x2))
                y1, y2 = max(0, min(H, y1)), max(0, min(H, y2))
                if x2 > x1 and y2 > y1:
                    valid_boxes.append((x1, y1, x2, y2))
            if not valid_boxes:
                view, view_box = orig, box
            else:
                x1, y1 = min(b[0] for b in valid_boxes), min(b[1] for b in valid_boxes)
                x2, y2 = max(b[2] for b in valid_boxes), max(b[3] for b in valid_boxes)
                bw, bh = x2 - x1, y2 - y1
                pad_x, pad_top, pad_bottom = max(48, int(bw * 0.12)), max(80, int(bh * 0.2)), max(60, int(bh * 0.1))
                left, top = max(0, x1 - pad_x), max(0, y1 - pad_top)
                right, bottom = min(W, x2 + pad_x), min(H, y2 + pad_bottom)
                # Keep distant/small people on a readable canvas so labels and the red box stay clear.
                min_w, min_h = min(420, W), min(320, H)
                if right - left < min_w:
                    extra = min_w - (right - left)
                    left = max(0, left - extra // 2)
                    right = min(W, left + min_w)
                    left = max(0, right - min_w)
                if bottom - top < min_h:
                    extra = min_h - (bottom - top)
                    top = max(0, top - extra // 2)
                    bottom = min(H, top + min_h)
                    top = max(0, bottom - min_h)
                view = orig[top:bottom, left:right]
                primary = valid_boxes[0]
                view_box = (primary[0] - left, primary[1] - top, primary[2] - left, primary[3] - top)
                labels = {
                    participant["track_id"]: (
                        (participant["box"][0] - left, participant["box"][1] - top,
                         participant["box"][2] - left, participant["box"][3] - top),
                        [participant.get("label") or self._person_label(participant["track_id"])],
                    )
                    for participant in (participant_boxes or [])
                    if participant["track_id"] != row.track_id
                    and participant["box"][2] > left and participant["box"][0] < right
                    and participant["box"][3] > top and participant["box"][1] < bottom
                }
        captured_at = captured_at or start
        if kind not in CONVERSATION_ACTIVITY_TYPES:
            extra_boxes = list(labels.values()) if box is not None and valid_boxes else []
        img = draw_evidence(view, view_box, lines,
                            caption=f"{row.camera_id}  {_timestamp_label(captured_at, timestamp_mode)}",
                            extra_boxes=extra_boxes)
        store_cctv_image(
            db, image_type="annotated", filename=f"{row.id}_annotated.jpg", content=encode_jpeg(img, 98),
            captured_at=captured_at, activity=row,
        )

    def _on_close(self, ev: EngineEvent, st: ChainState) -> None:
        aid = ev.info.activity_id
        if not aid:
            return
        with SessionLocal() as db:
            row = db.get(Activity, aid)
            if row is None:
                return
            end_time = max(row.end_time or ev.info.end, ev.info.end)
            row.end_time = end_time
            row.duration_s = max(row.duration_s or 0, (end_time - row.start_time).total_seconds())
            row.status = "closed"
            row.video_end_s = _video_offset(end_time, row.timestamp_mode)
            # A one-to-one talk that grew into a standing group is reported as a group discussion.
            if ev.kind == GROUP_DISCUSSION and row.activity_type == INTERACTION:
                row.activity_type = GROUP_DISCUSSION
            # Final face pick uses this ByteTrack subject's bank only — never mix another employee's face.
            bank = None
            if row.employee_id:
                bank = st.emp_banks.get(row.employee_id)
            elif row.track_id is not None and row.track_id in st.tracks:
                bank = st.tracks[row.track_id].bank
            face, face_source = self._pick_face(bank, row.start_time, ev.info.end)
            self._apply_face(db, row, face, face_source)
            if row.activity_type in CONVERSATION_ACTIVITY_TYPES and row.track_id is not None:
                old_quality = row.frame_quality if isinstance(row.frame_quality, dict) else {}
                participant_items = []
                for participant in old_quality.get("participant_boxes", []):
                    track_id = participant.get("track_id")
                    track = st.tracks.get(int(track_id)) if track_id is not None else None
                    if track is None:
                        continue
                    employee_id = participant.get("employee_id") or track.confirmed_emp
                    employee = self.emps.get(employee_id, {}) if employee_id else {}
                    participant_items.append(({
                        **participant,
                        "employee_id": employee_id,
                        "label": (
                            f"{employee_id} | {employee.get('name', '')}" if employee_id
                            else self._person_label(int(track_id))
                        ),
                    }, track))
                joint = self._best_conversation_frame(
                    participant_items, row.start_time, ev.info.end + timedelta(seconds=1), row.track_id
                )
                if joint is not None:
                    candidate, participants, selected = joint
                    old_rank = float(old_quality.get("evidence_rank_score", old_quality.get("score", 0.0)) or 0.0)
                    if candidate.evidence_rank_score > old_rank:
                        decoded = cv2.imdecode(np.frombuffer(candidate.jpeg, np.uint8), cv2.IMREAD_COLOR)
                        if decoded is not None:
                            primary = selected.get(row.track_id)
                            if primary is not None:
                                row.bbox = {
                                    "x1": int(primary.box[0]), "y1": int(primary.box[1]),
                                    "x2": int(primary.box[2]), "y2": int(primary.box[3]),
                                    "w": decoded.shape[1], "h": decoded.shape[0],
                                }
                            row.frame_quality = {
                                **old_quality, **candidate.quality,
                                "face_score": candidate.face_score,
                                "face_frontal": candidate.face_frontal,
                                "evidence_rank_score": candidate.evidence_rank_score,
                                "evidence_time": candidate.ts.isoformat()
                                if row.timestamp_mode == "verified_camera" else None,
                                "evidence_video_s": _video_offset(candidate.ts, row.timestamp_mode),
                                "timestamp_mode": row.timestamp_mode,
                                "detection_confidence": sum(
                                    sample.confidence for sample in selected.values()
                                ) / len(selected),
                                "participant_boxes": participants,
                            }
                            store_cctv_image(
                                db, image_type="original", filename=f"{row.id}_original.jpg",
                                content=encode_jpeg(decoded, 98), captured_at=candidate.ts, activity=row,
                            )
                self._apply_participant_faces(db, row, st, row.start_time, ev.info.end, ev.info.members)
            stored_original = load_cctv_image(db, activity_id=row.id, image_type="original")
            orig = cv2.imdecode(np.frombuffer(stored_original[0], np.uint8), cv2.IMREAD_COLOR) \
                if stored_original else None
            if orig is not None:
                evidence_time = (row.frame_quality or {}).get("evidence_time") if isinstance(row.frame_quality, dict) else None
                evidence_video_s = (row.frame_quality or {}).get("evidence_video_s") \
                    if isinstance(row.frame_quality, dict) else None
                captured_at = datetime.fromisoformat(evidence_time) if evidence_time else (
                    VIDEO_RELATIVE_EPOCH + timedelta(seconds=evidence_video_s) if evidence_video_s is not None else None
                )
                employee = self.emps.get(row.employee_id, {}) if row.employee_id else {}
                person_label = (
                    f"{row.employee_id} | {employee.get('name', '')}" if row.employee_id
                    else self._person_label(row.track_id) if row.track_id is not None
                    else "Unknown"
                )
                participant_boxes = (row.frame_quality or {}).get("participant_boxes", []) \
                    if isinstance(row.frame_quality, dict) else []
                self._annotate(db, row, orig, person_label, row.start_time, row.duration_s, row.activity_type,
                               row.identity_source or "bytetrack", captured_at, participant_boxes, row.trigger_time,
                               row.timestamp_mode)
            self._apply_remark(row)
            db.commit()
