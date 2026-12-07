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
                                IMMEDIATE_ACTIVITY_TYPES, INTERACTION, MOVEMENT, PHONE, STANDING,
                                EngineEvent, Obs, RuleConfig, RuleEngine)
from ..analytics.schedule import WorkSchedule
from ..analytics.seats import SeatModel, anchor_of
from ..config import department_group, settings
from ..db import Activity, CCTVImage, EmployeeRecognition, SessionLocal
from ..vision.enhance import Enhancer
from ..vision.evidence import draw_evidence, evidence_lines, fmt_duration
from ..vision.interaction import ConversationClassifier, is_standing_conversation_participant
from ..vision.faces import FaceDet, FaceEngine, head_roi
from ..vision.posture import TrackPosture
from ..vision.quality import face_quality, frame_quality
from ..video.camera_timestamp import camera_time_at
from ..video.reader import VideoReadError, open_video
from ..video.timeparse import VIDEO_RELATIVE_EPOCH, format_video_time
from ..video.annotated_writer import AnnotatedVideoWriter
from .identity import Identity, IdentityBook, IdentityResolver, TARGET_EMPLOYEE, TrackIdentity
from .store import encode_jpeg, load_cctv_image, store_cctv_image

log = logging.getLogger(__name__)

ACTIVITY_LABEL = {
    STANDING: "STANDING / CONTINUOUSLY STANDING",
    MOVEMENT: "WALKING / ROAMING",
    DEPARTURE: "LEAVING WORKSTATION",
    PHONE: "STANDING PHONE USAGE > 2 MIN",
    INTERACTION: "CONVERSATION (2 PEOPLE)",
    GROUP_DISCUSSION: "GROUP CONVERSATION",
}
VIOLATION = {kind: True for kind in ACTIVITY_LABEL}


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

    @property
    def evidence_rank_score(self) -> float:
        return self.face_score * 4.0 + self.face_frontal * 2.0 + self.score / 100.0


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
        c = [x for x in self.items.values() if t0 <= x.ts <= t1 and x.q["status"] != "unusable"]
        if not c:
            return None
        # Prefer good frontal faces, then overall quality score.
        return max(
            c,
            key=lambda x: (
                1 if x.q.get("status") == "good" else 0,
                float(x.q.get("score", 0.0)) * 2.0 + max(0.0, 1.0 - float(x.q.get("yaw_ratio", 1.0) or 1.0) / 0.55),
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
    last_box: Optional[tuple[float, float, float, float]] = None
    activity_label: str = "Stationary"
    recognition_saved_at: Optional[datetime] = None
    evidence_samples: deque[EvidenceFrame] = field(default_factory=lambda: deque(maxlen=36))
    last_evidence_sample: Optional[datetime] = None

    def best_evidence(self, start: datetime, end: datetime) -> Optional[EvidenceFrame]:
        candidates = [sample for sample in self.evidence_samples if start <= sample.ts <= end]
        if not candidates:
            return None
        # Prefer clear frontal faces first, then overall frame sharpness / detection quality.
        return max(
            candidates,
            key=lambda sample: (
                sample.evidence_rank_score,
                sample.face_score,
                sample.score,
            ),
        )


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
            else CONVERSATION_ACTIVITY_TYPES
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
        eng = RuleEngine(
            RuleConfig.from_settings(), self.sched, sample_s=self.step_s,
            enforce_schedule=(
                timestamp_mode == "verified_camera"
                and self.enabled_activity_types != CONVERSATION_ACTIVITY_TYPES
            ),
            enabled_kinds=self.enabled_activity_types,
        )
        return ChainState(camera, eng, SeatModel(polys), timestamp_mode=timestamp_mode)

    # ------------------------------------------------------------------ one recording
    def run_video(self, v: VideoMeta, st: ChainState, resume_s: float = 0.0) -> dict:
        # Conversation timing depends on regular frame PTS; OpenCV can report multi-second gaps.
        reader_backend = "ffmpeg" if self.enabled_activity_types == CONVERSATION_ACTIVITY_TYPES else None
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
            if (self.enabled_activity_types == CONVERSATION_ACTIVITY_TYPES
                    or self.render_output or v.timestamp_mode == "video_relative"):
                return None
            ts = v.timestamp_at(pos)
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
                if (self.enabled_activity_types != CONVERSATION_ACTIVITY_TYPES
                        and v.timestamp_mode == "verified_camera" and not self.sched.is_active_time(ts)):
                    self._handle(st.engine.close_all(), frame, v, st, ts)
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
            if self.enabled_activity_types == CONVERSATION_ACTIVITY_TYPES:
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
            if not standing:
                tr.evidence_samples.clear()
                tr.last_evidence_sample = None
            # Keep face and body evidence restricted to tracks that pass posture verification.
            sample_gap = 2.0
            if (evaluate_rules and standing and
                    (tr.last_evidence_sample is None
                     or (ts - tr.last_evidence_sample).total_seconds() >= sample_gap)):
                encoded_frame = self._encode_evidence_frame(frame, encoded_frame)
                if encoded_frame is not None:
                    tr.evidence_samples.append(self._build_evidence_frame(
                        encoded_frame, p, ts, fq, W, H
                    ))
                    tr.last_evidence_sample = ts
            center = ((p.box[0] + p.box[2]) / 2, (p.box[1] + p.box[3]) / 2)
            moving = False
            if standing and tr.last_position is not None and 0 < elapsed <= max(5.0, self.step_s * 3):
                dx, dy = center[0] - tr.last_position[0], center[1] - tr.last_position[1]
                # Ignore a small seated sway, but keep a real step across the office.
                moving = (dx * dx + dy * dy) ** 0.5 >= max(12.0, (p.box[3] - p.box[1]) * 0.16)
                if moving and standing:
                    tr.movement_duration_s += elapsed
            if standing and not moving:
                self.stats["stationary_standing_samples"] += 1
            tr.last_position = center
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

            if self.faces is not None and standing:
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
                evaluate_rules and standing and self.phone and self.phone.phone_in_use(work, p)
            )

        self.stats["detections"] += len(cur)

        if evaluate_rules:
            # Standing conversations only: seated work and walking past are not conversations.
            conversation_subjects = [
                (key, person, False)
                for key, (person, _, _, standing, moving) in cur.items()
                if is_standing_conversation_participant(standing, moving)
            ]
            self.stats["conversation_eligible_samples"] += len(conversation_subjects)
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
                if key in conversation_map and is_standing_conversation_participant(standing, moving):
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
            row = db.query(EmployeeRecognition).filter_by(
                job_id=v.job_id, video_path=v.path, employee_id=tr.confirmed_emp,
                tracking_id=track_id,
            ).first()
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

    @staticmethod
    def _encode_evidence_frame(frame, encoded_frame: bytes | None) -> bytes | None:
        if encoded_frame is not None:
            return encoded_frame
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 98])
        return buffer.tobytes() if ok else None

    @staticmethod
    def _build_evidence_frame(encoded_frame: bytes, p, ts: datetime, fq: dict, W: int, H: int,
                              face_score: float = 0.0, face_frontal: float = 0.0) -> EvidenceFrame:
        keypoint_coverage = (
            float(np.mean(p.kpts[:, 2] > 0.3)) if p.kpts is not None else 0.0
        )
        x1, y1, x2, y2 = p.box
        clipped = x1 <= 1 or y1 <= 1 or x2 >= W - 1 or y2 >= H - 1
        quality_score = float(fq.get("score", 0.0)) * (
            0.7 + 0.2 * p.conf + 0.1 * keypoint_coverage
        ) * (0.75 if clipped else 1.0)
        # Face-visible frames win over sharper back-views of the same episode.
        if face_score > 0:
            quality_score += 35.0 * face_score + 20.0 * face_frontal
        return EvidenceFrame(
            encoded_frame, p.box, ts, p.conf, dict(fq), quality_score,
            face_score=face_score, face_frontal=face_frontal,
        )

    # ------------------------------------------------------------------ faces
    def _face_step(self, frame, p, tr: TrackState, ts: datetime) -> None:
        roi = head_roi(p.kpts, p.box, frame.shape)
        dets = [d for d in self.faces.detect(frame, roi)
                if p.box[0] <= d.box[0] + d.box[2] / 2 <= p.box[2] and p.box[1] <= d.box[1] + d.box[3] / 2 <= p.box[3]]
        if not dets:
            return
        d = max(dets, key=lambda f: f.score * f.box[2])
        crop = FaceEngine.aligned_crop(frame, d)
        q = face_quality(crop, d.score, d.box[2], d.lmk)
        self.stats["faces"] += 1
        if q["status"] != "unusable":
            tr.bank.add(FaceCand(crop, q, ts))
            # Capture the exact moment a usable/frontal face appears for later evidence ranking.
            yaw = float(q.get("yaw_ratio", 1.0) or 1.0)
            frontal = max(0.0, 1.0 - yaw / 0.55)
            face_score = float(q.get("score", 0.0) or 0.0)
            best_face = max((s.face_score for s in tr.evidence_samples), default=0.0)
            should_capture = (
                face_score >= 0.35 and (
                    tr.last_evidence_sample is None
                    or face_score >= best_face + 0.05
                    or frontal >= 0.55
                    or (ts - tr.last_evidence_sample).total_seconds() >= 2.0
                )
            )
            if should_capture:
                encoded = self._encode_evidence_frame(frame, None)
                if encoded is not None:
                    H, W = frame.shape[:2]
                    tr.evidence_samples.append(self._build_evidence_frame(
                        encoded, p, ts, {"score": 100.0, "source": "face_visible"}, W, H,
                        face_score=face_score, face_frontal=frontal,
                    ))
                    tr.last_evidence_sample = ts
        if d.box[2] >= settings.face_min_px and q["score"] >= 0.35 and len(self.book):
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
                    if r:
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
        for ev in events:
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
            return None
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
        timestamp = max(
            common_times,
            key=lambda ts: (
                min(sample_maps[track_id][ts].evidence_rank_score for track_id in sample_maps),
                sum(sample_maps[track_id][ts].evidence_rank_score for track_id in sample_maps),
            ),
        )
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

    def _on_trigger(self, ev: EngineEvent, frame, v: VideoMeta, st: ChainState, ts: datetime, cur: dict, fq, W, H):
        s, info, kind = ev.subject, ev.info, ev.kind
        if kind not in IMMEDIATE_ACTIVITY_TYPES or frame is None or v is None:
            return
        member_keys = s.participants if kind in (INTERACTION, GROUP_DISCUSSION) else (s.key,)
        member_items = [(key, self._resolve_trigger_item(key, cur, st)) for key in member_keys]
        if not member_items or any(item is None for _, item in member_items):
            log.warning("skipping %s trigger for %s: no track/box available for evidence", kind, s.key)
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
                    orig, evidence_time = decoded, candidate.ts
                    primary_sample = selected.get(int(track_id))
                    if primary_sample is not None:
                        box = primary_sample.box
                    evidence_confidence = sum(sample.confidence for sample in selected.values()) / len(selected)
                    evidence_quality = dict(candidate.quality)
                    evidence_quality = {
                        **evidence_quality,
                        "face_score": candidate.face_score,
                        "face_frontal": candidate.face_frontal,
                        "evidence_rank_score": min(
                            sample.evidence_rank_score for sample in selected.values()
                        ),
                    }
        elif len(member_keys) == 1:
            candidate = item[1].best_evidence(info.start - timedelta(seconds=30), ts + timedelta(seconds=1))
            if candidate is not None:
                decoded = cv2.imdecode(np.frombuffer(candidate.jpeg, np.uint8), cv2.IMREAD_COLOR)
                if decoded is not None:
                    orig, box, evidence_time = decoded, candidate.box, candidate.ts
                    evidence_confidence, evidence_quality = candidate.confidence, dict(candidate.quality)
                    evidence_quality = {
                        **evidence_quality,
                        "face_score": candidate.face_score,
                        "face_frontal": candidate.face_frontal,
                        "evidence_rank_score": candidate.evidence_rank_score,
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
            if kind in CONVERSATION_ACTIVITY_TYPES else None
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
                    if employee_id and not row.employee_id:
                        row.employee_id = employee_id
                        row.identity_status = "confirmed"
                    old_quality = row.frame_quality if isinstance(row.frame_quality, dict) else {}
                    old_rank = float(old_quality.get("evidence_rank_score", old_quality.get("score", 0.0)) or 0.0)
                    new_rank = float(evidence_quality.get("evidence_rank_score", evidence_quality.get("score", 0.0)) or 0.0)
                    if new_rank > old_rank:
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
                    if face is not None and (
                        row.face_quality is None or float(face.q.get("score", 0.0)) > row.face_quality
                    ):
                        self._apply_face(db, row, face, face_source)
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
            db.commit()
            ev.episode.activity_id = row.id
        log.info("EVENT %s person=%s start=%s timestamp_mode=%s dur=%.0fs",
                 kind, person_label, _timestamp_label(info.start, v.timestamp_mode), v.timestamp_mode, info.duration_s)

    def _annotate(self, db, row: Activity, orig: np.ndarray, person_label, start, duration_s, kind, src,
                  captured_at: Optional[datetime] = None, participant_boxes: list[dict] | None = None,
                  threshold_time: Optional[datetime] = None, timestamp_mode: str = "verified_camera"):
        start_label = _timestamp_label(start, timestamp_mode)
        lines = evidence_lines(person_label, None, ACTIVITY_LABEL[kind], start_label, duration_s, src or "")
        if row.track_id is not None:
            lines.insert(1, f"Tracking ID: {row.track_id}")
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
        if box is None:
            lines.append("(person not visible - workstation view)")
            view, view_box = orig, None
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
                self._annotate(db, row, orig, person_label, row.start_time, ev.info.duration_s, row.activity_type,
                               row.identity_source or "bytetrack", captured_at, participant_boxes, row.trigger_time,
                               row.timestamp_mode)
            db.commit()
