"""Background job queue (Phase 4). Jobs live in PostgreSQL; each runs in its own spawned OS process so a crash,
out-of-memory or hung codec can never take the API down. The manager dispatches, monitors, retries and recovers."""
from __future__ import annotations

import logging
import math
import multiprocessing as mp
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path

from ..analytics.engine import STANDING_FOCUS_ACTIVITY_TYPES
from ..config import settings
from ..db import Activity, JobVideo, SessionLocal, VideoJob
from ..video.chunks import chunk_metadata_index, validate_complete_chunk_selection
from ..video.scanner import iter_videos
from ..video.timeparse import camera_from_path, parse_recording_date_from_name, resolve_start_time
from .store import abs_processed

log = logging.getLogger("jobs")
STALE_HEARTBEAT_S = 300


def create_job(paths: list[str], recursive: bool = True, params: dict | None = None) -> int:
    """Register files (no probing, no copying) - instant even for folders with thousands of recordings."""
    params = dict(params or {})
    # Default SAMPLE_FPS (typically 0.5) targets ≥2× real-time processing without UI changes.
    params.setdefault("sample_fps", float(settings.sample_fps))
    # Standing alone >10 min + standing conversations (interaction / group discussion).
    params["enabled_activity_types"] = list(STANDING_FOCUS_ACTIVITY_TYPES)
    params["detection_mode"] = "standing_interaction"
    sample_fps = float(params["sample_fps"])
    if not math.isfinite(sample_fps) or not 0.1 <= sample_fps <= 60:
        raise ValueError("sample_fps must be between 0.1 and 60")
    params["sample_fps"] = sample_fps
    override = datetime.fromisoformat(params["start_time"]) if params.get("start_time") else None
    selected_paths = list(iter_videos(paths, recursive))
    if not selected_paths:
        raise ValueError("no video files found in the selection")
    metadata_by_path, chunks_by_manifest = chunk_metadata_index(selected_paths)
    validate_complete_chunk_selection(selected_paths, metadata_by_path, chunks_by_manifest)
    items = []
    for p in selected_paths:
        try:
            st = p.stat()
        except OSError:
            continue
        chunk = metadata_by_path[p.resolve()]
        timestamp_verification = dict(chunk.get("timestamp_verification") or {}) if chunk else None
        if chunk and timestamp_verification is not None:
            if chunk.get("original_filename"):
                timestamp_verification["original_filename"] = chunk["original_filename"]
            if chunk.get("source_storage_filename"):
                timestamp_verification["source_storage_filename"] = chunk["source_storage_filename"]
        if chunk:
            offset = float(chunk["source_start_offset_s"])
            source_key = chunk["manifest_filename"]
            if chunk["timestamp_mode"] == "video_relative":
                if not settings.allow_video_relative_time:
                    raise ValueError(f"video-relative timestamp mode is disabled: {p}")
                start, src = None, "video_relative"
            else:
                camera_timestamp = chunk.get("camera_timestamp")
                if not camera_timestamp:
                    raise ValueError(f"verified camera timestamp is missing from chunk manifest: {p}")
                start, src = datetime.fromisoformat(camera_timestamp), chunk["timestamp_source"]
        else:
            offset = 0.0
            source_key = str(p)
            start, src = resolve_start_time(p, None, override if len(paths) == 1 and p.is_file() else None)
        if src in ("overlay", "metadata") and start:
            recording_date, recording_date_source = start.date(), src
        elif chunk and chunk.get("recording_date"):
            recording_date = datetime.fromisoformat(chunk["recording_date"]).date()
            recording_date_source = chunk.get("recording_date_source") or "filename"
        elif src == "override" and start:
            recording_date, recording_date_source = start.date(), "manual"
        else:
            recording_date = parse_recording_date_from_name(
                chunk.get("original_filename") if chunk else p.name
            )
            recording_date_source = "filename" if recording_date else None
        items.append((camera_from_path(p, params.get("camera_id")), start, src, str(p), st.st_size,
                      offset, source_key, recording_date, recording_date_source, timestamp_verification))
    if not items:
        raise ValueError("no video files found in the selection")
    rebuilt_roots = (
        (settings.cctv_dir / "chunks_rebuilt").resolve(),
        (settings.upload_staging_dir / "chunks_rebuilt").resolve(),
        (settings.temp_processing_dir / "chunks").resolve(),
    )
    has_rebuilt_chunks = False
    has_originals = False
    for _, _, _, path, _, _, _, _, _, _ in items:
        resolved = Path(path).resolve()
        for root in rebuilt_roots:
            try:
                resolved.relative_to(root)
                has_rebuilt_chunks = True
                break
            except ValueError:
                continue
        else:
            has_originals = True
    if has_rebuilt_chunks and has_originals:
        raise ValueError("select either original recordings or rebuilt chunks, not both; choose files only under "
                         f"{rebuilt_roots[0]} or {rebuilt_roots[1]}")
    items.sort(key=lambda x: (
        x[0], x[2] == "video_relative",
        x[6] if x[2] == "video_relative" else x[1] or datetime.min,
        x[5], x[3],
    ))
    video_date = params.get("video_date")
    if isinstance(video_date, str) and video_date.strip():
        video_date = date.fromisoformat(video_date.strip())
    elif not isinstance(video_date, date):
        video_date = None
    floor = (params.get("floor") or "").strip() or None
    video_remarks = params.get("video_remarks")
    if video_remarks is not None:
        video_remarks = str(video_remarks).strip() or None

    # Large-upload Start Analysis often uses a fresh preparation_id while chunks still live under
    # upload_<session_id>. Record every temp token embedded in chunk paths so cleanup can find them.
    from .temp_cleanup import discover_temp_tokens_from_paths
    temp_tokens = set(discover_temp_tokens_from_paths(item[3] for item in items))
    prep = params.get("preparation_id")
    if isinstance(prep, str) and len(prep) == 32:
        temp_tokens.add(prep)
    if temp_tokens:
        params["temp_storage_tokens"] = sorted(temp_tokens)

    with SessionLocal() as db:
        job = VideoJob(
            status="queued", params=params, total_videos=len(items),
            video_date=video_date, floor=floor, video_remarks=video_remarks,
        )
        db.add(job)
        db.flush()
        db.bulk_save_objects([
            JobVideo(job_id=job.id, sort_key=i, path=p, camera_id=cam, size_bytes=size,
                     start_time=start, time_source=src, source_start_offset_s=offset,
                     recording_date=recording_date, recording_date_source=recording_date_source,
                     timestamp_verification=timestamp_verification)
            for i, (cam, start, src, p, size, offset, _source_key,
                    recording_date, recording_date_source, timestamp_verification) in enumerate(items)
        ])
        db.commit()
        return job.id


def retry_job(job_id: int) -> None:
    with SessionLocal() as db:
        job = db.get(VideoJob, job_id)
        if job is None or job.status in ("running", "queued"):
            raise ValueError("job is already queued or running")
        db.query(JobVideo).filter(JobVideo.job_id == job_id, JobVideo.status.in_(("failed", "running"))) \
            .update({"status": "pending", "error": None}, synchronize_session=False)
        job.status, job.cancel_requested, job.error, job.finished_at = "queued", False, None, None
        db.commit()


def cancel_job(job_id: int) -> None:
    should_cleanup = False
    with SessionLocal() as db:
        job = db.get(VideoJob, job_id)
        if job is None:
            raise ValueError("job not found")
        if job.status == "queued":
            job.status, job.finished_at = "cancelled", datetime.now()
            should_cleanup = True
        elif job.status == "running":
            job.cancel_requested = True
        db.commit()
    if should_cleanup:
        try:
            from .temp_cleanup import cleanup_job_temp_storage
            cleanup_job_temp_storage(job_id, reason="cancelled_queued")
        except Exception:
            log.exception("temp cleanup after cancel failed for job %s", job_id)


def delete_job(job_id: int, worker_stopped: bool = False) -> None:
    """Delete one job and its processed outputs without touching source or evidence files."""
    try:
        from .temp_cleanup import cleanup_job_temp_storage
        # Best-effort: wipe temp chunks/originals before the job row (and path refs) disappear.
        cleanup_job_temp_storage(job_id, reason="job_deleted", force=True)
    except Exception:
        log.exception("temp cleanup before delete failed for job %s", job_id)
    with SessionLocal() as db:
        job = db.get(VideoJob, job_id)
        if job is None:
            raise LookupError("job not found")
        if job.status == "running" and not worker_stopped:
            raise ValueError("cannot safely delete a running job")
        db.query(Activity).filter(Activity.job_id == job_id).delete(synchronize_session=False)
        for video in db.query(JobVideo).filter_by(job_id=job_id).all():
            path = abs_processed(video.processed_path)
            if path:
                path.unlink(missing_ok=True)
        db.delete(job)
        db.commit()


def _entry(job_id: int) -> None:
    from .worker import worker_main
    worker_main(job_id)


class JobManager:
    def __init__(self):
        self.procs: dict[int, mp.Process] = {}
        self.cancel_seen: dict[int, float] = {}
        self._process_lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.ctx = mp.get_context("spawn")

    def start(self) -> None:
        self.recover()
        self._thread = threading.Thread(target=self._loop, name="job-manager", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        for p in self.procs.values():
            if p.is_alive():
                p.terminate()

    def recover(self) -> None:
        """After an API/server restart: jobs marked running have no live worker -> resume from checkpoints."""
        with SessionLocal() as db:
            for job in db.query(VideoJob).filter(VideoJob.status == "running").all():
                log.warning("recovering interrupted job %s", job.id)
                job.status, job.pid = "queued", None
            db.commit()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                with self._process_lock:
                    self._reap()
                    self._dispatch()
            except Exception:
                log.exception("job manager loop error")
            self._stop.wait(2.0)

    def delete_job(self, job_id: int) -> None:
        with self._process_lock:
            with SessionLocal() as db:
                job = db.get(VideoJob, job_id)
                if job is None:
                    raise LookupError("job not found")
                worker_stopped = False
                if job.status == "running":
                    process = self.procs.get(job_id)
                    if process is None:
                        raise ValueError("cannot safely delete a running job")
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=10)
                    if process.is_alive():
                        raise ValueError("job worker did not stop; try deleting the job again")
                    process.join()
                    self.procs.pop(job_id, None)
                    self.cancel_seen.pop(job_id, None)
                    worker_stopped = True
            delete_job(job_id, worker_stopped=worker_stopped)

    def _reap(self) -> None:
        with SessionLocal() as db:
            for jid, p in list(self.procs.items()):
                job = db.get(VideoJob, jid)
                if p.is_alive():
                    if job and job.cancel_requested:
                        first = self.cancel_seen.setdefault(jid, time.time())
                        if time.time() - first > 60:
                            log.warning("job %s ignored cancel for 60s - terminating", jid)
                            p.terminate()
                    hb = job.heartbeat_at if job else None
                    if hb and datetime.now() - hb > timedelta(seconds=STALE_HEARTBEAT_S):
                        log.error("job %s heartbeat stale - terminating hung worker", jid)
                        p.terminate()
                    continue
                p.join(1)
                del self.procs[jid]
                self.cancel_seen.pop(jid, None)
                if job and job.status == "running":      # worker died without finalising
                    job.retries += 1
                    terminal = False
                    if job.retries <= settings.job_max_retries and not job.cancel_requested:
                        log.warning("job %s worker exited (code %s); retry %d/%d", jid, p.exitcode, job.retries, settings.job_max_retries)
                        job.status = "queued"
                    else:
                        job.status, job.finished_at = ("cancelled" if job.cancel_requested else "failed"), datetime.now()
                        job.error = job.error or f"worker exited unexpectedly (exit code {p.exitcode})"
                        terminal = True
                    db.commit()
                    if terminal:
                        try:
                            from .temp_cleanup import cleanup_job_temp_storage
                            cleanup_job_temp_storage(jid, reason="worker_reaped")
                        except Exception:
                            log.exception("temp cleanup after reap failed for job %s", jid)

    def _dispatch(self) -> None:
        free = settings.max_concurrent_jobs - len(self.procs)
        if free <= 0:
            return
        with SessionLocal() as db:
            for job in db.query(VideoJob).filter(VideoJob.status == "queued").order_by(VideoJob.id).limit(free).all():
                job.status, job.heartbeat_at = "running", datetime.now()
                db.commit()
                p = self.ctx.Process(target=_entry, args=(job.id,), name=f"job-{job.id}")
                p.start()
                self.procs[job.id] = p
                job.pid = p.pid
                db.commit()
                log.info("started worker pid=%s for job %s", p.pid, job.id)

    def status(self) -> dict:
        return {"active_workers": len(self.procs), "max_concurrent": settings.max_concurrent_jobs}
