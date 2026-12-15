"""Worker process: runs ONE job (many videos) with progress, checkpoints, cancel, memory watchdog, error recovery."""
from __future__ import annotations

import gc
import logging
import math
import os
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path


from ..analytics.engine import PHONE, STANDING_FOCUS_ACTIVITY_TYPES
from ..config import department_group, settings
from ..db import Employee, JobVideo, SessionLocal, VideoJob, init_schema
from ..logging_setup import setup_logging
from ..video.camera_timestamp import anchors_from_verification, verify_camera_timestamp
from ..video.reader import VideoReadError, validate_video
from ..video.timeparse import VIDEO_RELATIVE_EPOCH, camera_from_path, resolve_start_time
from .identity import IdentityBook
from .processor import ChainState, Hooks, JobCancelled, VideoMeta, VideoProcessor
from .store import purge_video_activities

log = logging.getLogger("worker")
# Contiguous chunks whose verified overlay clocks meet within this are one recording; whole-second
# OCR readings on both sides of the boundary can differ by up to ~2 s.
CHUNK_ALIGNMENT_TOLERANCE_S = 3.0


class MemoryLimitExceeded(Exception):
    pass


def load_employees(db) -> dict[str, dict]:
    out = {}
    for e in db.query(Employee).filter(Employee.active.is_(True)).all():
        out[e.employee_id] = {"name": e.name, "department": e.department, "designation": e.designation,
                              "team_leader": e.team_leader, "group": department_group(e.department),
                              "seat_camera": e.seat_camera, "polygon": e.seat_polygon}
    return out


def build_processor(db, hooks: Hooks, sample_fps: float | None = None) -> VideoProcessor:
    from ..vision.enhance import Enhancer
    from ..vision.faces import FaceEngine
    from ..vision.persons import PersonTracker, PhoneDetector
    from .identity import TARGET_EMPLOYEE, enroll_target_employee

    faces = FaceEngine()
    report = enroll_target_employee(db, faces)
    log.info("target employee references loaded=%d enrolled=%d embeddings=%d errors=%d",
             report["loaded"], report["enrolled"], report["embeddings"], len(report["errors"]))
    expected_references = len(TARGET_EMPLOYEE["image_filenames"])
    if report["loaded"] != expected_references or report["errors"]:
        raise RuntimeError(
            f"could not enroll all {expected_references} InsightFace reference images: {report['errors']}"
        )
    book = IdentityBook.from_db(
        db, embedding_model=faces.embedding_model,
    )
    if len(book) < expected_references:
        raise RuntimeError(
            f"expected at least {expected_references} InsightFace embeddings including "
            f"{TARGET_EMPLOYEE['employee_code']}, found {len(book)}"
        )

    emps = load_employees(db)
    target_info = emps.setdefault(TARGET_EMPLOYEE["employee_code"], {})
    target_info.update({
        "name": TARGET_EMPLOYEE["employee_name"],
        "department": TARGET_EMPLOYEE["department"],
        "designation": TARGET_EMPLOYEE["designation"],
        "group": department_group(TARGET_EMPLOYEE["department"]),
    })
    effective_sample_fps = sample_fps if sample_fps is not None else getattr(hooks, "sample_fps", settings.sample_fps)
    enabled_activity_types = getattr(hooks, "enabled_activity_types", None)
    kinds = tuple(enabled_activity_types) if enabled_activity_types else ()
    phone = PhoneDetector() if PHONE in kinds else None
    return VideoProcessor(
        PersonTracker(sample_fps=effective_sample_fps), faces, phone, Enhancer(), book, emps, hooks,
        render_output=bool(getattr(hooks, "render_output", False)),
        sample_fps=effective_sample_fps,
        enabled_activity_types=enabled_activity_types,
    )


class WorkerHooks(Hooks):
    def __init__(self, job_id: int):
        self.job_id = job_id
        self._t_tick = 0.0
        self._t_ckpt = time.time()
        self.enabled_activity_types = None
        self.jv_id: int | None = None
        self.done = 0
        self.total = 1
        self.sample_fps = settings.sample_fps
        self.limit = settings.worker_ram_limit_mb * 1024 * 1024
        try:
            import psutil
            self.proc = psutil.Process()
        except Exception:
            self.proc = None

    def tick(self, v, pos_s, frames, fps):
        now = time.time()
        if now - self._t_tick < 2.0:
            return
        self._t_tick = now
        self._check_resources()
        with SessionLocal() as db:
            job = db.get(VideoJob, self.job_id)
            if job.cancel_requested:
                raise JobCancelled()
            jv = db.get(JobVideo, self.jv_id)
            dur = jv.duration_s or 0
            jv.progress = min(0.999, 0.1 + 0.9 * pos_s / dur) if dur else min(0.9, jv.progress + 0.001)
            jv.frames_processed = frames
            job.heartbeat_at = datetime.now()
            job.fps_actual = round(fps, 2)
            job.progress = min(0.999, (self.done + jv.progress) / max(self.total, 1))
            db.commit()

    def heartbeat_tick(self, _pos_s: float, _duration_s: float) -> None:
        now = time.time()
        if now - self._t_tick < 2.0:
            return
        self._t_tick = now
        self._check_resources()
        with SessionLocal() as db:
            job = db.get(VideoJob, self.job_id)
            if job.cancel_requested:
                raise JobCancelled()
            job.heartbeat_at = datetime.now()
            db.commit()

    def validation_tick(self, pos_s: float, duration_s: float) -> None:
        now = time.time()
        if now - self._t_tick < 2.0:
            return
        self._t_tick = now
        self._check_resources()
        with SessionLocal() as db:
            job = db.get(VideoJob, self.job_id)
            if job.cancel_requested:
                raise JobCancelled()
            jv = db.get(JobVideo, self.jv_id)
            jv.progress = min(0.1, 0.1 * pos_s / duration_s) if duration_s > 0 else 0.0
            job.heartbeat_at = datetime.now()
            job.progress = min(0.999, (self.done + jv.progress) / max(self.total, 1))
            db.commit()

    def _check_resources(self) -> None:
        if self.proc is not None and self.proc.memory_info().rss > self.limit:
            gc.collect()
            if self.proc.memory_info().rss > self.limit:
                raise MemoryLimitExceeded(f"worker RSS above {settings.worker_ram_limit_mb} MB")

    def checkpoint(self, v, pos_s, state: ChainState):
        if time.time() - self._t_ckpt < settings.checkpoint_every_s:
            return
        self._t_ckpt = time.time()
        with SessionLocal() as db:
            jv = db.get(JobVideo, self.jv_id)
            jv.resume_s = pos_s
            jv.checkpoint = {
                "engine": state.engine.to_dict(),
                "seen_tracks": sorted(state.seen_tracks),
                "track_seats": state.track_seats,
                "implicit_anchors": {str(k): [x, y] for k, (x, y) in state.implicit_anchors.items()},
            }
            db.commit()


def _shift_anchors(anchors, shift_s: float) -> list[dict]:
    return [
        {"video_offset_s": round(position_s, 3),
         "timestamp": (timestamp + timedelta(seconds=shift_s)).isoformat()}
        for position_s, timestamp in anchors
    ]


def _manifest_verification_for_chunk(report: dict, jv: JobVideo) -> tuple[dict, tuple]:
    offset_s = float(jv.source_start_offset_s or 0.0)
    duration_s = float(jv.duration_s or 0.0)
    anchors = anchors_from_verification(report)
    interval_s = float(report.get("sample_interval_s") or 10.0)
    selected = tuple(
        (position_s - offset_s, timestamp)
        for position_s, timestamp in anchors
        if offset_s - interval_s <= position_s <= offset_s + duration_s + interval_s
    )
    chunk_report = dict(report)
    chunk_report["start_time"] = jv.start_time.isoformat() if jv.start_time else None
    chunk_report["anchors"] = _shift_anchors(selected, 0)
    chunk_report["verification_scope"] = "source_video"
    return chunk_report, selected


def _contiguous_offset_gap(last_meta: VideoMeta | None, chain: ChainState | None, jv: JobVideo,
                           sample_fps: float) -> float | None:
    """Source-offset gap when ``jv`` directly continues the previous chunk of the same recording."""
    if chain is None or last_meta is None or chain.camera != (jv.camera_id or camera_from_path(jv.path)):
        return None
    same_source_dir = Path(last_meta.path).resolve().parent == Path(jv.path).resolve().parent
    expected_offset = last_meta.source_start_offset_s + (last_meta.duration_s or 0.0)
    offset_gap = jv.source_start_offset_s - expected_offset
    tolerance = settings.continuity_gap_s + 2 / max(sample_fps, 0.1)
    if (same_source_dir and jv.source_start_offset_s > last_meta.source_start_offset_s
            and last_meta.duration_s and abs(offset_gap) <= tolerance):
        return offset_gap
    return None


def _prepare(db, jv: JobVideo, params: dict, hooks: WorkerHooks, expected_start: datetime | None = None):
    """Decode and validate the video, then verify its camera clock before inference.

    ``expected_start`` is the camera time at this chunk's first frame predicted from the preceding verified
    chunk of the same recording; OCR uses it to settle misread date/hour digits.
    """
    i = validate_video(jv.path, hooks.validation_tick)
    jv.fps, jv.width, jv.height, jv.duration_s, jv.backend = i.fps, i.width, i.height, i.duration_s, i.backend
    ov = datetime.fromisoformat(params["start_time"]) if params.get("start_time") else None
    manifest_report = jv.timestamp_verification or {}
    if jv.time_source == "overlay" and manifest_report.get("status") == "verified" and jv.start_time:
        chunk_report, selected = _manifest_verification_for_chunk(manifest_report, jv)
        interval_s = float(manifest_report.get("sample_interval_s") or 10.0)
        duration_s = float(jv.duration_s or 0.0)
        if (len(selected) >= 2 and selected[0][0] <= interval_s * 1.5
                and duration_s - selected[-1][0] <= interval_s * 1.5):
            # The whole source recording was OCR-verified at upload and its anchors cover this
            # chunk end to end; re-scanning the same pixels would only repeat that work.
            chunk_report["chunk_scan"] = {"status": "skipped", "reason": "covered by source-video verification"}
            jv.timestamp_verification = chunk_report
            db.commit()
            return selected
    scan_error = None
    try:
        overlay_verification = verify_camera_timestamp(
            jv.path, on_progress=hooks.heartbeat_tick, expected_start=expected_start,
        )
    except (RuntimeError, VideoReadError) as exc:
        scan_error = str(exc)
        log.warning("%s; checking embedded recording metadata for %s", exc, jv.path)
        overlay_verification = None
    overlay_time = (
        overlay_verification.start_time
        if overlay_verification and overlay_verification.verified else None
    )
    manifest_time = jv.start_time if jv.time_source in ("overlay", "metadata") else None
    manifest_overlay_verified = (
        jv.time_source == "overlay" and manifest_report.get("status") == "verified"
    )

    if overlay_time is not None:
        start_time, time_source = overlay_time, "overlay"
        timestamp_verification = overlay_verification.as_dict()
        anchors = overlay_verification.anchors
        if manifest_overlay_verified and manifest_time is not None:
            alignment_s = (manifest_time - overlay_time).total_seconds()
            if abs(alignment_s) <= 2.0:
                start_time = manifest_time
                anchors = tuple(
                    (position_s, timestamp + timedelta(seconds=alignment_s))
                    for position_s, timestamp in anchors
                )
                timestamp_verification["start_time"] = manifest_time.isoformat()
                timestamp_verification["anchors"] = _shift_anchors(anchors, 0)
                timestamp_verification["manifest_alignment_delta_s"] = alignment_s
            else:
                timestamp_verification["warning"] = (
                    f"Chunk overlay differs from its source-video timestamp by {alignment_s:.3f}s; "
                    "the verified chunk overlay time is used."
                )
    elif manifest_time is not None and jv.time_source == "metadata":
        start_time, time_source = manifest_time, "metadata"
        timestamp_verification = {
            "status": "verified",
            "source": "metadata",
            "verification_method": "embedded recording metadata",
            "start_time": start_time.isoformat(),
            "anchors": [],
        }
        anchors = ()
    elif manifest_time is not None and manifest_overlay_verified:
        start_time, time_source = manifest_time, "overlay"
        timestamp_verification, anchors = _manifest_verification_for_chunk(
            manifest_report, jv
        )
        timestamp_verification["chunk_scan"] = (
            overlay_verification.as_dict() if overlay_verification else {
                "status": "unavailable",
                "reason": scan_error or "No consistent overlay timestamps were read in this chunk.",
            }
        )
    else:
        start_time, time_source = resolve_start_time(
            jv.path, i.duration_s, ov, i.metadata_time
        )
        timestamp_verification = (
            overlay_verification.as_dict() if overlay_verification else {
                "status": "unavailable",
                "source": "overlay",
                "reason": scan_error or "Overlay OCR verification was not performed.",
                "anchors": [],
            }
        )
        anchors = ()
        if time_source == "metadata" and start_time is not None:
            timestamp_verification.update({
                "status": "verified",
                "source": "metadata",
                "verification_method": "embedded recording metadata",
                "start_time": start_time.isoformat(),
            })
        elif settings.allow_video_relative_time:
            start_time, time_source = None, "video_relative"
            timestamp_verification["status"] = "fallback_video_relative"
            timestamp_verification["fallback_source"] = "video_relative"
            timestamp_verification["fallback_reason"] = (
                timestamp_verification.get("reason")
                or "CCTV overlay OCR and embedded recording metadata were unavailable."
            )
        else:
            jv.timestamp_verification = timestamp_verification
            db.commit()
            raise ValueError(
                "Analysis requires a verified CCTV date/time from the camera overlay or embedded recording "
                "metadata in the footage. Video-relative time fallback is disabled; filename and manual times "
                "are not accepted."
            )
    jv.timestamp_verification = timestamp_verification
    jv.start_time, jv.time_source = start_time, time_source
    db.commit()
    return anchors


def run_job(job_id: int) -> None:
    hooks = WorkerHooks(job_id)
    with SessionLocal() as db:
        job = db.get(VideoJob, job_id)
        job.status, job.pid, job.started_at = "running", os.getpid(), job.started_at or datetime.now()
        job.error = None
        params = dict(job.params or {})
        params.setdefault("sample_fps", float(settings.sample_fps))
        sample_fps = float(params["sample_fps"])
        if not math.isfinite(sample_fps) or not 0.1 <= sample_fps <= 60:
            raise ValueError(f"invalid job sample_fps: {params['sample_fps']!r}")
        # Keep the job's configured rate (0.5 = 2× speed target). Do not raise to 2.0 —
        # that forced ~4× more inference and produced sub-real-time throughput on CPU.
        params["sample_fps"] = sample_fps
        hooks.sample_fps = sample_fps
        hooks.render_output = bool(params.get("render_annotated_video", False))
        # Standing alone >10 min + standing conversations (interaction / group discussion).
        hooks.enabled_activity_types = STANDING_FOCUS_ACTIVITY_TYPES
        params["enabled_activity_types"] = list(STANDING_FOCUS_ACTIVITY_TYPES)
        params["detection_mode"] = "standing_interaction"
        job.params = params
        db.commit()
        proc = build_processor(db, hooks)

    with SessionLocal() as db:
        ids = [r[0] for r in db.query(JobVideo.id).filter(JobVideo.job_id == job_id).order_by(JobVideo.sort_key).all()]
        hooks.total = len(ids)
        hooks.done = db.query(JobVideo).filter(JobVideo.job_id == job_id, JobVideo.status.in_(("done", "failed"))).count()

    chain: ChainState | None = None
    prev_end: datetime | None = None
    last_meta: VideoMeta | None = None
    try:
        for jv_id in ids:
            with SessionLocal() as db:
                jv = db.get(JobVideo, jv_id)
                if jv is None:
                    raise RuntimeError(f"job video record {jv_id} disappeared during processing")
                if jv.status in ("done", "failed", "skipped"):
                    continue
                hooks.jv_id = jv_id
                jv.status, jv.started_at, jv.error = "running", jv.started_at or datetime.now(), None
                job = db.get(VideoJob, job_id)
                job.current_video = jv.path
                db.commit()
                try:
                    offset_gap = _contiguous_offset_gap(last_meta, chain, jv, sample_fps)
                    expected_camera_start = (
                        prev_end + timedelta(seconds=offset_gap)
                        if offset_gap is not None and prev_end is not None
                        and chain.timestamp_mode == "verified_camera" else None
                    )
                    camera_time_anchors = _prepare(db, jv, params, hooks, expected_camera_start)
                    timestamp_mode = "video_relative" if jv.time_source == "video_relative" else "verified_camera"
                    start = (VIDEO_RELATIVE_EPOCH + timedelta(seconds=jv.source_start_offset_s)
                             if timestamp_mode == "video_relative" else jv.start_time)
                    if start is None:
                        raise ValueError(f"verified timestamp unavailable for {jv.path}")
                    source_gap_s = None
                    if offset_gap is not None:
                        source_gap_s = offset_gap
                        expected_start = prev_end + timedelta(seconds=offset_gap) if prev_end else start
                        if chain.timestamp_mode == "verified_camera" and timestamp_mode == "video_relative":
                            start = expected_start
                            timestamp_mode = "verified_camera"
                            jv.start_time = start
                            jv.time_source = "inferred"
                            jv.recording_date = start.date()
                            jv.recording_date_source = "inferred"
                            report = dict(jv.timestamp_verification or {})
                            report.update({
                                "status": "inferred_from_adjacent_verified_chunk",
                                "source": "adjacent_verified_chunk",
                                "start_time": start.isoformat(),
                                "anchors": [],
                                "warning": (
                                    "This chunk's visible camera clock could not be verified; its event "
                                    "timestamps are inferred from the preceding verified contiguous chunk."
                                ),
                            })
                            jv.timestamp_verification = report
                            db.commit()
                        elif chain.timestamp_mode == "video_relative" and timestamp_mode == "verified_camera":
                            start = VIDEO_RELATIVE_EPOCH + timedelta(seconds=jv.source_start_offset_s)
                            timestamp_mode = "video_relative"
                            report = dict(jv.timestamp_verification or {})
                            report["warning"] = (
                                "This chunk's overlay is verified, but events use video-relative time "
                                "because the preceding contiguous chunk has no verified camera timestamp."
                            )
                            report["event_timestamp_mode"] = "video_relative"
                            jv.timestamp_verification = report
                            db.commit()
                        elif chain.timestamp_mode == "verified_camera" and timestamp_mode == "verified_camera":
                            delta_s = (expected_start - start).total_seconds()
                            if abs(delta_s) <= CHUNK_ALIGNMENT_TOLERANCE_S:
                                # Keep one continuous event timeline across the boundary.
                                start = expected_start
                                camera_time_anchors = tuple(
                                    (position_s, timestamp + timedelta(seconds=delta_s))
                                    for position_s, timestamp in camera_time_anchors
                                )
                                report = dict(jv.timestamp_verification or {})
                                report["chain_alignment_delta_s"] = round(delta_s, 3)
                                jv.timestamp_verification = report
                                db.commit()
                    meta = VideoMeta(
                        jv.path, jv.camera_id or camera_from_path(jv.path), start, job_id,
                        timestamp_mode, jv.source_start_offset_s, jv.duration_s,
                        camera_time_anchors,
                    )
                    resume = 0.0 if hooks.render_output else jv.resume_s or 0.0
                    if hooks.render_output and jv.resume_s:
                        jv.resume_s, jv.checkpoint = 0.0, None
                    ckpt = jv.checkpoint if resume > 0 else None
                    if resume == 0:
                        n = purge_video_activities(db, jv.path, job_id)
                        if n:
                            log.info("removed %d earlier events for %s (re-processing)", n, jv.path)
                    contiguous = (chain is not None and chain.camera == meta.camera
                                  and chain.timestamp_mode == meta.timestamp_mode and prev_end is not None
                                  and source_gap_s is not None
                                  and abs((meta.start - (prev_end + timedelta(seconds=source_gap_s))).total_seconds())
                                  <= CHUNK_ALIGNMENT_TOLERANCE_S)
                    if chain is not None and not contiguous:
                        proc.finish_chain(chain, last_meta)
                        chain = None
                    if chain is None:
                        chain = proc.new_chain(meta.camera, meta.timestamp_mode)
                        if not chain.seat.polygons:
                            log.warning("No workstation zones match camera %s; workstation departures and breaks "
                                        "cannot be attributed for this camera", meta.camera)
                    if ckpt:
                        chain.engine.load_dict(ckpt.get("engine", {}))
                        chain.seen_tracks = set(ckpt.get("seen_tracks", []))
                        chain.track_seats = {int(k): v for k, v in ckpt.get("track_seats", {}).items()}
                        chain.implicit_anchors = {
                            int(k): (float(v[0]), float(v[1]))
                            for k, v in (ckpt.get("implicit_anchors") or {}).items()
                        }
                    res = proc.run_video(meta, chain, resume)
                    log.info("video stage diagnostics: %s %s", jv.path, res.get("stage_diagnostics", {}))
                    if res.get("coverage_verified") is not True:
                        raise VideoReadError("video analysis did not verify complete sampled coverage")
                    jv.backend = res["backend"]
                    jv.processed_path = res.get("processed_path")
                    log.info(
                        "video coverage accepted: %s %.3f-%.3fs / %.3fs (%d samples)",
                        jv.path, res["coverage_start_s"], res["coverage_end_s"],
                        res["coverage_duration_s"], res["frames"],
                    )
                    # Camera clock at the chunk's end (OCR anchors), not start + video duration: DVR
                    # footage often runs faster or slower than its displayed clock.
                    prev_end = meta.timestamp_at(jv.duration_s or 0)
                    last_meta = meta
                    jv.status, jv.progress, jv.finished_at, jv.checkpoint = "done", 1.0, datetime.now(), None
                    jv.frames_processed = res["frames"]
                except (JobCancelled, MemoryLimitExceeded):
                    raise
                except Exception as e:           # a bad file must not kill the whole job
                    log.error("video failed: %s\n%s", jv.path, traceback.format_exc())
                    db.rollback()
                    jv = db.get(JobVideo, jv_id)
                    jv.status, jv.error, jv.finished_at = "failed", f"{type(e).__name__}: {e}"[:2000], datetime.now()
                    if chain is not None:
                        try:
                            proc.finish_chain(chain, last_meta)
                        except Exception:
                            log.exception("could not close open events after failure")
                    chain = None
                job = db.get(VideoJob, job_id)
                hooks.done += 1
                job.done_videos = db.query(JobVideo).filter_by(job_id=job_id, status="done").count()
                job.failed_videos = db.query(JobVideo).filter_by(job_id=job_id, status="failed").count()
                job.progress = hooks.done / max(hooks.total, 1)
                db.commit()
        if chain is not None:
            proc.finish_chain(chain, last_meta)
        final = "completed"
    except JobCancelled:
        if chain is not None:
            proc.finish_chain(chain, last_meta)
        final = "cancelled"
    except MemoryLimitExceeded as e:
        # exit non-zero so the manager restarts the job from its last checkpoint
        log.error("%s - aborting for restart", e)
        raise SystemExit(75)

    with SessionLocal() as db:
        job = db.get(VideoJob, job_id)
        video_statuses = [status for (status,) in db.query(JobVideo.status).filter_by(job_id=job_id).all()]
        params = dict(job.params or {})
        tracked_ids = {int(track_id) for track_id in params.get("tracked_track_ids", [])}
        tracked_ids.update(int(track_id) for track_id in getattr(proc, "tracked_person_ids", set()))
        params["tracked_track_ids"] = sorted(tracked_ids)
        params["tracked_people_count"] = len(tracked_ids)
        job.params = params
        if final == "completed" and job.failed_videos:
            final = "completed_with_errors"
        incomplete = len(video_statuses) != job.total_videos or any(status != "done" for status in video_statuses)
        if final == "completed" and incomplete:
            final = "completed_with_errors"
            job.error = (
                f"Job coverage is incomplete: {sum(status == 'done' for status in video_statuses)} of "
                f"{job.total_videos} video chunks completed and verified."
            )
        job.status, job.finished_at, job.current_video = final, datetime.now(), None
        if final.startswith("completed"):
            job.progress = 1.0
        db.commit()
    log.info("job %s finished: %s stats=%s", job_id, final, proc.stats)
    try:
        from .temp_cleanup import cleanup_job_temp_storage
        cleanup_job_temp_storage(job_id, reason=f"job_{final}")
    except Exception:
        log.exception("temp cleanup after job %s (%s) failed", job_id, final)


def worker_main(job_id: int) -> None:
    n = str(settings.worker_threads)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = n
    setup_logging("worker", f"job_{job_id}.log")
    try:
        init_schema()
        import cv2
        cv2.setNumThreads(settings.worker_threads)
        try:
            import torch
            torch.set_num_threads(settings.worker_threads)
        except Exception:
            pass
        run_job(job_id)
    except SystemExit:
        raise
    except Exception as e:
        log.error("job %s crashed: %s", job_id, traceback.format_exc())
        with SessionLocal() as db:
            job = db.get(VideoJob, job_id)
            job.status, job.error, job.finished_at = "failed", f"{type(e).__name__}: {e}"[:2000], datetime.now()
            db.commit()
        try:
            from .temp_cleanup import cleanup_job_temp_storage
            cleanup_job_temp_storage(job_id, reason="job_crashed")
        except Exception:
            log.exception("temp cleanup after crash of job %s failed", job_id)
        raise SystemExit(1)
