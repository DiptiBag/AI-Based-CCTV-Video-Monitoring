"""Temporary processing storage for CCTV analysis chunks and uploaded originals.

Chunks and upload originals live under ``DATA_DIR/temp_processing`` (and legacy
``upload_staging`` locations) only for analysis. After a job reaches a terminal
status — completed, completed_with_errors, failed, or cancelled — those files are
deleted and absolute temp paths are scrubbed from the DB so only reports/evidence remain.

A periodic safety-net pass removes orphaned temp folders older than 24 hours that
are not linked to any queued/running job (covers crashes and abandoned uploads).
"""
from __future__ import annotations

import logging
import re
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

from ..config import settings
from ..db import Activity, JobVideo, SessionLocal, VideoJob

log = logging.getLogger("temp_cleanup")

_HEX32 = re.compile(r"^[0-9a-f]{32}$")
_ACTIVE_JOB_STATUSES = frozenset({"queued", "running"})
_TERMINAL_JOB_STATUSES = frozenset({
    "completed", "completed_with_errors", "failed", "cancelled",
})
_CLEANED_PREFIX = "(cleaned)"
# Abandoned upload/chunk trees (no active job) are removed after this age so disk does not fill.
ORPHAN_MAX_AGE_S = 2 * 3600
ORPHAN_SCAN_INTERVAL_S = 15 * 60


def temp_processing_dir() -> Path:
    return Path(settings.temp_processing_dir)


def temp_chunks_dir() -> Path:
    return temp_processing_dir() / "chunks"


def temp_sources_dir() -> Path:
    return temp_processing_dir() / "sources"


def legacy_chunks_rebuilt_dir() -> Path:
    return Path(settings.upload_staging_dir) / "chunks_rebuilt"


def ensure_temp_dirs() -> None:
    for path in (temp_processing_dir(), temp_chunks_dir(), temp_sources_dir()):
        path.mkdir(parents=True, exist_ok=True)


def chunk_output_root(kind: str, token: str) -> Path:
    """Return a job-scoped temp folder for rebuilt chunks (``upload_`` / ``auto_`` / ``batch_``)."""
    if not _HEX32.fullmatch(token):
        raise ValueError(f"invalid temp chunk token: {token!r}")
    if kind not in ("upload", "auto", "batch"):
        raise ValueError(f"invalid temp chunk kind: {kind!r}")
    ensure_temp_dirs()
    root = temp_chunks_dir() / f"{kind}_{token}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def temp_roots() -> list[Path]:
    """Resolved roots that hold ephemeral analysis media (never evidence / reports)."""
    roots = [
        temp_processing_dir(),
        Path(settings.upload_staging_dir) / "chunks_rebuilt",
        Path(settings.upload_staging_dir) / ".upload_sessions",
        Path(settings.upload_staging_dir) / "sources",
        Path(settings.upload_staging_dir) / ".upload_batches",
    ]
    # Legacy batch dirs used the pattern ``.upload_<hex>`` directly under staging.
    return list(dict.fromkeys(path.resolve() for path in roots))


def is_temp_processing_path(path: str | Path | None) -> bool:
    if path is None:
        return False
    text = str(path).strip()
    if not text or text.startswith(_CLEANED_PREFIX):
        return False
    try:
        resolved = Path(text).expanduser().resolve()
    except OSError:
        return False
    for root in temp_roots():
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            continue
    # Also treat unresolved paths that clearly sit under known temp folder names.
    normalized = text.replace("\\", "/").lower()
    markers = (
        "/temp_processing/",
        "/upload_staging/chunks_rebuilt/",
        "/upload_staging/.upload_sessions/",
        "/upload_staging/sources/",
        "/upload_staging/.upload_",
    )
    return any(marker in normalized for marker in markers)


def cleaned_path_marker(path: str | Path) -> str:
    name = Path(str(path)).name or "removed"
    return f"{_CLEANED_PREFIX}{name}"


def _rmtree(path: Path) -> bool:
    if not path.exists():
        return False
    shutil.rmtree(path, ignore_errors=True)
    if path.exists():
        # Retry once for Windows file locks shortly after the worker exits.
        time.sleep(0.2)
        shutil.rmtree(path, ignore_errors=True)
    gone = not path.exists()
    if gone:
        log.info("removed temp path %s", path)
    else:
        log.warning("could not fully remove temp path %s", path)
    return gone


def _unlink_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        path.unlink(missing_ok=True)
        log.info("removed temp file %s", path)
        return True
    except OSError as exc:
        log.warning("could not remove temp file %s: %s", path, exc)
        return False


def _unique_paths(paths: Iterable[Path]) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for path in paths:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def _preparation_id(job: VideoJob) -> str | None:
    params = job.params if isinstance(job.params, dict) else {}
    token = params.get("preparation_id") or params.get("upload_session_id")
    if isinstance(token, str) and _HEX32.fullmatch(token):
        return token
    return None


def _tokens_from_job_params(job: VideoJob) -> set[str]:
    params = job.params if isinstance(job.params, dict) else {}
    tokens: set[str] = set()
    prep = _preparation_id(job)
    if prep:
        tokens.add(prep)
    for key in ("temp_storage_tokens", "upload_session_ids"):
        raw = params.get(key) or ()
        if isinstance(raw, str):
            raw = [raw]
        for item in raw:
            if isinstance(item, str) and _HEX32.fullmatch(item):
                tokens.add(item)
    return tokens


def _tokens_from_media_path(path: Path) -> set[str]:
    """Walk every ancestor so upload_<session>/source_*/cam/chunk.mp4 is found."""
    tokens: set[str] = set()
    for candidate in (path, *path.parents):
        token = _token_from_name(candidate.name)
        if token:
            tokens.add(token)
        # Stop once we leave known temp roots.
        if not is_temp_processing_path(candidate):
            break
    return tokens


def _scoped_temp_dirs_for_token(token: str) -> list[Path]:
    return [
        temp_chunks_dir() / f"upload_{token}",
        temp_chunks_dir() / f"auto_{token}",
        temp_chunks_dir() / f"batch_{token}",
        legacy_chunks_rebuilt_dir() / f"upload_{token}",
        legacy_chunks_rebuilt_dir() / f"auto_{token}",
        legacy_chunks_rebuilt_dir() / f"batch_{token}",
        Path(settings.upload_staging_dir) / ".upload_sessions" / token,
        Path(settings.upload_staging_dir) / f".upload_{token}",
        Path(settings.upload_staging_dir) / ".upload_batches" / token,
    ]


def collect_job_temp_targets(job: VideoJob, videos: list[JobVideo] | None = None) -> dict:
    """Disk targets tied to one analysis job (chunk trees, upload session, originals)."""
    videos = list(videos if videos is not None else (job.videos or []))
    prep = _preparation_id(job)
    dirs: list[Path] = []
    files: list[Path] = []

    related_tokens = _tokens_from_job_params(job)

    for video in videos:
        if not is_temp_processing_path(video.path):
            continue
        path = Path(video.path)
        files.append(path)
        if path.suffix.lower() == ".mp4":
            # Chunk manifests sit beside the media.
            files.append(path.with_suffix(path.suffix + ".manifest.json"))
            try:
                for manifest in path.parent.glob("*.manifest.json"):
                    files.append(manifest)
            except OSError:
                pass
        related_tokens.update(_tokens_from_media_path(path))
        # Prefer removing the job-scoped upload_*/auto_*/batch_* tree when identifiable.
        for candidate in (path, *path.parents):
            name = candidate.name.lower()
            if name.startswith(("upload_", "auto_", "batch_")):
                dirs.append(candidate)
                break
            if name.startswith("source_") and is_temp_processing_path(candidate.parent):
                dirs.append(candidate.parent)
                break
            if not is_temp_processing_path(candidate):
                break

    # Originals under temp_processing/sources or legacy upload_staging/sources for related tokens.
    for token in related_tokens:
        dirs.extend(_scoped_temp_dirs_for_token(token))
        for root in (temp_sources_dir(), Path(settings.upload_staging_dir) / "sources"):
            if not root.is_dir():
                continue
            try:
                entries = list(root.iterdir())
            except OSError:
                continue
            for entry in entries:
                if token in entry.name:
                    if entry.is_dir():
                        dirs.append(entry)
                    else:
                        files.append(entry)

    # Upload-session state lists absolute originals/chunks — wipe whole session trees.
    for token in related_tokens:
        try:
            from ..video import upload_sessions
            state = upload_sessions.read_state(token)
            for key in ("originals", "chunks", "manifests"):
                for item in state.get(key) or []:
                    if is_temp_processing_path(item):
                        files.append(Path(item))
            for file_info in state.get("files") or []:
                original = file_info.get("original_path")
                if original and is_temp_processing_path(original):
                    files.append(Path(original))
                for chunk in file_info.get("chunks") or []:
                    if is_temp_processing_path(chunk):
                        files.append(Path(chunk))
        except Exception:
            pass

    return {
        "dirs": _unique_paths(dirs),
        "files": _unique_paths(files),
        "preparation_id": prep,
        "related_tokens": sorted(related_tokens),
    }


def scrub_job_temp_db_refs(db, job: VideoJob, videos: list[JobVideo] | None = None) -> int:
    """Clear absolute temp media paths from job_videos / activities; keep evidence rows intact."""
    videos = list(videos if videos is not None else db.query(JobVideo).filter_by(job_id=job.id).all())
    changed = 0
    temp_paths: set[str] = set()
    for video in videos:
        if is_temp_processing_path(video.path):
            temp_paths.add(str(Path(video.path)))
            try:
                temp_paths.add(str(Path(video.path).resolve()))
            except OSError:
                pass
            video.path = cleaned_path_marker(video.path)
            changed += 1
    if temp_paths:
        activities = db.query(Activity).filter(Activity.job_id == job.id).all()
        for activity in activities:
            if activity.video_path and (
                activity.video_path in temp_paths or is_temp_processing_path(activity.video_path)
            ):
                activity.video_path = None
                changed += 1
    params = dict(job.params or {})
    params["temp_storage_cleaned"] = True
    params["temp_storage_cleaned_at"] = datetime.now().isoformat(timespec="seconds")
    job.params = params
    if job.current_video and is_temp_processing_path(job.current_video):
        job.current_video = None
        changed += 1
    return changed


def cleanup_job_temp_storage(job_id: int, *, reason: str = "terminal", force: bool = False) -> dict:
    """Delete temp chunks/originals for a finished job and scrub their DB path references."""
    removed_dirs: list[str] = []
    removed_files: list[str] = []
    with SessionLocal() as db:
        job = db.get(VideoJob, job_id)
        if job is None:
            return {"job_id": job_id, "skipped": "missing", "reason": reason}
        params = job.params if isinstance(job.params, dict) else {}
        if params.get("temp_storage_cleaned") and not force:
            return {"job_id": job_id, "skipped": "already_cleaned", "reason": reason}
        if not force:
            if job.status in _ACTIVE_JOB_STATUSES:
                return {"job_id": job_id, "skipped": "still_active", "status": job.status, "reason": reason}
            if job.status not in _TERMINAL_JOB_STATUSES:
                return {"job_id": job_id, "skipped": "non_terminal", "status": job.status, "reason": reason}

        videos = db.query(JobVideo).filter_by(job_id=job_id).all()
        targets = collect_job_temp_targets(job, videos)
        prep = targets["preparation_id"]
        related_tokens = list(targets.get("related_tokens") or [])

        # Prefer directory wipes (session + chunk trees) before individual files.
        removed_dir_paths: list[Path] = []
        for directory in targets["dirs"]:
            if _rmtree(directory):
                removed_dirs.append(str(directory))
                try:
                    removed_dir_paths.append(directory.resolve())
                except OSError:
                    removed_dir_paths.append(directory)
        for file_path in targets["files"]:
            try:
                resolved = file_path.resolve()
            except OSError:
                resolved = file_path
            if any(
                resolved == parent or parent in resolved.parents
                for parent in removed_dir_paths
            ):
                continue
            if file_path.exists() and _unlink_file(file_path):
                removed_files.append(str(file_path))

        # Drop empty camera folders left under legacy chunks_rebuilt after batch uploads.
        legacy = legacy_chunks_rebuilt_dir()
        if legacy.is_dir():
            for child in list(legacy.iterdir()):
                if child.is_dir() and not any(child.iterdir()):
                    _rmtree(child)

        scrubbed = scrub_job_temp_db_refs(db, job, videos)
        db.commit()

        # Session state JSON + parts for every token discovered from chunk paths / params.
        from ..video import upload_sessions
        for token in related_tokens:
            try:
                session_dir = Path(settings.upload_staging_dir) / ".upload_sessions" / token
                chunk_dir = temp_chunks_dir() / f"upload_{token}"
                if session_dir.exists() or chunk_dir.exists():
                    upload_sessions.delete_session(token, wait_s=2.0)
            except Exception:
                log.exception("upload session cleanup failed for job %s token %s", job_id, token)

        # Job preparation progress files are ephemeral.
        for token in related_tokens:
            prep_file = settings.data_dir / "job_preparations" / f"{token}.json"
            if prep_file.is_file():
                try:
                    prep_file.unlink(missing_ok=True)
                except OSError:
                    pass

        log.info(
            "job %s temp cleanup (%s): dirs=%d files=%d scrubbed=%d tokens=%s",
            job_id, reason, len(removed_dirs), len(removed_files), scrubbed, related_tokens,
        )
        return {
            "job_id": job_id,
            "reason": reason,
            "status": job.status,
            "removed_dirs": removed_dirs,
            "removed_files": removed_files,
            "db_refs_scrubbed": scrubbed,
            "preparation_id": prep,
            "related_tokens": related_tokens,
        }


def _active_temp_tokens() -> set[str]:
    """preparation / upload tokens still owned by queued or running jobs."""
    tokens: set[str] = set()
    with SessionLocal() as db:
        jobs = db.query(VideoJob).filter(VideoJob.status.in_(tuple(_ACTIVE_JOB_STATUSES))).all()
        for job in jobs:
            prep = _preparation_id(job)
            if prep:
                tokens.add(prep)
            for video in db.query(JobVideo).filter_by(job_id=job.id).all():
                if not is_temp_processing_path(video.path):
                    continue
                for part in Path(video.path).parts:
                    lower = part.lower()
                    for prefix in ("upload_", "auto_", "batch_"):
                        if lower.startswith(prefix):
                            token = lower[len(prefix):]
                            if _HEX32.fullmatch(token):
                                tokens.add(token)
    return tokens


def _dir_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return time.time()


def _token_from_name(name: str) -> str | None:
    lower = name.lower()
    for prefix in ("upload_", "auto_", "batch_", ".upload_"):
        if lower.startswith(prefix):
            token = lower[len(prefix):]
            if _HEX32.fullmatch(token):
                return token
    if _HEX32.fullmatch(lower):
        return lower
    return None


def discover_temp_tokens_from_paths(paths: Iterable[str | Path]) -> list[str]:
    """Public helper: hex tokens embedded in temp chunk / upload paths."""
    tokens: set[str] = set()
    for raw in paths:
        try:
            path = Path(raw)
        except TypeError:
            continue
        tokens.update(_tokens_from_media_path(path) if is_temp_processing_path(path) else ())
        for part in path.parts:
            token = _token_from_name(part)
            if token:
                tokens.add(token)
    return sorted(tokens)


def cleanup_orphaned_temp_storage(max_age_s: float = ORPHAN_MAX_AGE_S) -> dict:
    """Delete temp folders/files older than ``max_age_s`` not linked to an active job."""
    ensure_temp_dirs()
    active = _active_temp_tokens()
    cutoff = time.time() - max_age_s
    removed: list[str] = []

    scan_dirs = [
        temp_chunks_dir(),
        temp_sources_dir(),
        legacy_chunks_rebuilt_dir(),
        Path(settings.upload_staging_dir) / ".upload_sessions",
        Path(settings.upload_staging_dir) / "sources",
        Path(settings.upload_staging_dir) / ".upload_batches",
    ]

    for root in scan_dirs:
        if not root.is_dir():
            continue
        try:
            children = list(root.iterdir())
        except OSError:
            continue
        for child in children:
            token = _token_from_name(child.name)
            # Under legacy chunks_rebuilt, camera folders (CAM-09) may hold batch_* manifests —
            # only purge job-scoped upload_/auto_/batch_ trees and empty leftovers.
            if root.resolve() == legacy_chunks_rebuilt_dir().resolve():
                if token is None:
                    # Camera-named folders: drop files older than cutoff that are not active.
                    if child.is_dir() and _dir_mtime(child) < cutoff:
                        try:
                            stale_files = [
                                p for p in child.rglob("*")
                                if p.is_file() and p.stat().st_mtime < cutoff
                            ]
                        except OSError:
                            continue
                        for stale in stale_files:
                            # Skip if basename embeds an active token.
                            if any(active_token in stale.name for active_token in active):
                                continue
                            if is_temp_processing_path(stale) and _unlink_file(stale):
                                removed.append(str(stale))
                        if child.is_dir() and not any(child.iterdir()):
                            if _rmtree(child):
                                removed.append(str(child))
                    continue
            if token and token in active:
                continue
            if _dir_mtime(child) >= cutoff:
                continue
            if child.is_dir():
                if _rmtree(child):
                    removed.append(str(child))
            elif child.is_file() and token and token not in active:
                if _unlink_file(child):
                    removed.append(str(child))

    # Stray ``.upload_<hex>`` batch directories directly under upload_staging.
    staging = Path(settings.upload_staging_dir)
    if staging.is_dir():
        for child in staging.iterdir():
            if not child.name.startswith(".upload_"):
                continue
            token = _token_from_name(child.name)
            if token and token in active:
                continue
            if _dir_mtime(child) < cutoff and child.is_dir() and _rmtree(child):
                removed.append(str(child))

    # Terminal jobs that somehow retained temp refs (crash between status write and cleanup).
    with SessionLocal() as db:
        stale_jobs = (
            db.query(VideoJob.id)
            .filter(
                VideoJob.status.in_(tuple(_TERMINAL_JOB_STATUSES)),
                VideoJob.finished_at.isnot(None),
                VideoJob.finished_at < datetime.now() - timedelta(seconds=max_age_s),
            )
            .all()
        )
    for (job_id,) in stale_jobs:
        try:
            result = cleanup_job_temp_storage(job_id, reason="orphan_scan")
            if result.get("removed_dirs") or result.get("removed_files"):
                removed.append(f"job:{job_id}")
        except Exception:
            log.exception("orphan scan failed for job %s", job_id)

    log.info("orphan temp cleanup removed %d path(s); active tokens=%d", len(removed), len(active))
    return {"removed": removed, "active_tokens": sorted(active), "max_age_s": max_age_s}


class TempCleanupScheduler:
    """Daemon thread: run orphan cleanup about once per hour."""

    def __init__(self, interval_s: float = ORPHAN_SCAN_INTERVAL_S):
        self.interval_s = max(60.0, float(interval_s))
        self._stop = None
        self._thread = None

    def start(self) -> None:
        import threading
        if self._thread and self._thread.is_alive():
            return
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="temp-cleanup", daemon=True)
        self._thread.start()
        log.info("temp cleanup scheduler started (every %.0fs)", self.interval_s)

    def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()

    def _loop(self) -> None:
        assert self._stop is not None
        # First pass shortly after boot so crash leftovers do not wait a full hour.
        self._stop.wait(15.0)
        while not self._stop.is_set():
            try:
                cleanup_orphaned_temp_storage()
            except Exception:
                log.exception("scheduled orphan temp cleanup failed")
            self._stop.wait(self.interval_s)
