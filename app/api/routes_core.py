"""Auth, system status, video browsing, jobs."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import uuid
from datetime import date, datetime, timedelta
from importlib.util import find_spec
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import func
from starlette.concurrency import run_in_threadpool

from .. import auth
from ..analytics.durations import activity_duration_sql, duration_greater_than_sql
from ..analytics.engine import PERSON_DETECTED, QUALIFYING_ACTIVITY_TYPES, QUALIFYING_LIMIT_S
from ..auth import Auth
from ..config import settings
from ..db import Activity, CCTVImage, EmployeeRecognition, JobVideo, SessionLocal, VideoJob
from ..pipeline import jobs as jobmod
from ..pipeline.store import abs_processed
from ..video.camera_timestamp import anchors_from_verification, camera_time_at
from ..video import scanner
from ..video import upload_sessions
from ..video.timeparse import VIDEO_RELATIVE_EPOCH, format_video_time, parse_recording_date_from_name
from ..video.reader import VideoReadError, ffmpeg_exe
from ..video.chunks import chunk_metadata
from video_chunker import split_video

router = APIRouter(prefix="/api")


def _timestamp_verified(video: JobVideo) -> bool:
    if video.time_source == "metadata":
        return video.start_time is not None
    report = video.timestamp_verification or {}
    return (
        video.time_source == "overlay"
        and video.start_time is not None
        and report.get("status") == "verified"
    )


def _timestamp_warning(video: JobVideo) -> str | None:
    report = video.timestamp_verification or {}
    if video.time_source == "inferred":
        return report.get("warning") or (
            "Event time is inferred from the preceding verified contiguous chunk, not directly OCR-verified here."
        )
    if video.time_source == "video_relative":
        return report.get("fallback_reason") or (
            "Verified CCTV date/time was unavailable; event times use the video-relative timeline."
        )
    if video.time_source in ("filename", "override"):
        return "The timestamp is unverified and is not used as the event clock."
    if video.time_source == "missing":
        return "Camera timestamp unavailable; video-relative processing was not selected."
    if video.time_source == "overlay" and not _timestamp_verified(video):
        return report.get("reason") or (
            "The CCTV overlay timestamp has not been verified throughout this video."
        )
    return report.get("warning")


# ------------------------------------------------------------------ auth
class Login(BaseModel):
    username: str
    password: str


@router.post("/auth/login")
def login(body: Login, request: Request, response: Response):
    ip = request.client.host if request.client else "?"
    if not auth.login_allowed(ip):
        raise HTTPException(429, "too many attempts - wait a minute")
    if not auth.authenticate(body.username, body.password):
        auth.register_failure(ip)
        raise HTTPException(401, "wrong username or password")
    tok = auth.make_token(body.username)
    response.set_cookie(auth.COOKIE, tok, httponly=True, samesite="lax", secure=settings.cookie_secure,
                        max_age=settings.token_ttl_hours * 3600)
    return {"user": body.username, "token": tok}


@router.post("/auth/logout")
def logout(response: Response):
    response.delete_cookie(auth.COOKIE)
    return {"ok": True}


@router.get("/auth/me")
def me(user: str = Auth):
    return {"user": user}


# ------------------------------------------------------------------ system
@router.get("/system/status")
def system_status(request: Request, user: str = Auth):
    from ..vision.enhance import Enhancer
    try:
        import onnxruntime as ort
        prov = ort.get_available_providers()
    except Exception:
        prov = []
    models = {
        "yolo_pose": Path(settings.yolo_pose_model).exists(), "yolo_detect": Path(settings.yolo_det_model).exists(),
        "insightface": find_spec("insightface") is not None,
    }
    du = shutil.disk_usage(settings.upload_staging_dir)
    mgr = getattr(request.app.state, "jobs", None)
    bench = sorted(settings.benchmark_dir.glob("*.json"))[-1:] if settings.benchmark_dir.exists() else []
    return {"models": models, "enhancement": Enhancer().status(), "onnx_providers": prov, "ffmpeg": bool(ffmpeg_exe()),
            "video_roots": [str(r) for r in settings.video_roots], "roots_exist": [r.exists() for r in settings.video_roots],
            "workers": mgr.status() if mgr else None, "sample_fps": settings.sample_fps,
            "disk_free_gb": round(du.free / 1e9, 1), "last_benchmark": bench[0].name if bench else None}


# ------------------------------------------------------------------ videos
@router.get("/videos/roots")
def roots(user: str = Auth):
    visible = list(dict.fromkeys([
        *settings.video_roots, settings.cctv_dir,
        settings.upload_staging_dir / "chunks_rebuilt",
    ]))
    return [{"path": str(r), "exists": r.exists()} for r in visible]


@router.get("/videos/browse")
def browse(path: str, user: str = Auth):
    try:
        return scanner.list_dir(path)
    except scanner.PathNotAllowed as e:
        raise HTTPException(403, str(e))
    except (FileNotFoundError, NotADirectoryError):
        raise HTTPException(404, "folder not found")


@router.get("/videos/probe")
def probe(path: str, user: str = Auth):
    from ..video.reader import open_video
    try:
        p = scanner.resolve_safe(path)
        r = open_video(str(p))
        i = r.info
        r.close()
        return {"fps": i.fps, "width": i.width, "height": i.height, "duration_s": i.duration_s, "codec": i.codec, "backend": i.backend}
    except scanner.PathNotAllowed as e:
        raise HTTPException(403, str(e))
    except Exception as e:
        raise HTTPException(422, str(e))


@router.get("/videos/preview")
def preview_video(path: str, user: str = Auth):
    try:
        p = scanner.resolve_safe(path)
    except scanner.PathNotAllowed as e:
        raise HTTPException(403, str(e)) from e
    if not p.is_file():
        raise HTTPException(404, "video file not found")
    media_types = {".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm"}
    media_type = media_types.get(p.suffix.lower())
    if not media_type:
        raise HTTPException(415, "Browser preview supports MP4, M4V, and WebM files; process other CCTV formats normally.")
    return FileResponse(p, media_type=media_type)


@router.post("/videos/upload")
async def upload_videos(files: list[UploadFile] = File(...), camera_id: str | None = Form(None),
                        user: str = Auth):
    """Stream original recordings to managed staging, rebuild chunks, and leave queuing to the caller."""
    if not files:
        raise HTTPException(422, "select at least one video file")
    if camera_id and len(camera_id.strip()) > 64:
        raise HTTPException(422, "camera id must be 64 characters or fewer")

    upload_id = uuid.uuid4().hex
    from ..pipeline.temp_cleanup import chunk_output_root, ensure_temp_dirs, temp_sources_dir
    ensure_temp_dirs()
    settings.upload_staging_dir.mkdir(parents=True, exist_ok=True)
    batch_dir = settings.upload_staging_dir / ".upload_batches" / upload_id
    batch_dir.mkdir(parents=True, exist_ok=False)
    sources: list[Path] = []
    staged_chunks: list[Path] = []
    staged_manifests: list[Path] = []
    published: list[Path] = []
    destinations: list[Path] = []
    manifest_destinations: list[Path] = []
    uploaded_file_count = 0
    try:
        for index, upload in enumerate(files, 1):
            name = Path((upload.filename or "").replace("\\", "/")).name
            name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
            if not name:
                raise HTTPException(422, "uploaded file must have a filename")
            temp_source = batch_dir / f"{index:04d}_{name}.partial"
            original_root = temp_sources_dir()
            original_root.mkdir(parents=True, exist_ok=True)
            original = original_root / f"{upload_id}_{index:04d}_{name}"
            size = 0
            with temp_source.open("wb") as target:
                while True:
                    chunk = await upload.read(1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
                    size += len(chunk)
            if size == 0:
                raise HTTPException(422, f"uploaded file is empty: {name}")
            upload_sessions.replace_with_retry(temp_source, original)
            sources.append(original)
        for index, source in enumerate(sources, 1):
            chunks = await run_in_threadpool(
                split_video, source, batch_dir / f"chunks_{index:04d}",
                camera_id=camera_id, chunk_duration=settings.chunk_duration_s,
            )
            staged_chunks.extend(chunks)
            manifests = list(Path(chunks[0]).parent.glob("*.manifest.json")) if chunks else []
            if len(manifests) != 1:
                raise RuntimeError(f"chunk manifest missing or ambiguous for {source.name}")
            staged_manifests.extend(manifests)
        if not staged_chunks:
            raise RuntimeError("no valid video chunks were rebuilt")
        uploaded_file_count = len(sources)
        output_root = chunk_output_root("batch", upload_id)
        destinations = [
            output_root / Path(path).parent.name / Path(path).name for path in staged_chunks
        ]
        if len(set(destinations)) != len(destinations):
            raise FileExistsError("rebuilt chunk filenames collide; use a different camera id or recording time")
        existing = next((path for path in destinations if path.exists()), None)
        if existing:
            raise FileExistsError(f"refusing to overwrite an existing rebuilt chunk: {existing}")
        manifest_destinations = []
        for index, manifest in enumerate(staged_manifests, 1):
            camera = manifest.parent.name
            destination = output_root / camera / f"{upload_id}_{index:04d}_{manifest.name}"
            if destination.exists():
                raise FileExistsError(f"refusing to overwrite an existing chunk manifest: {destination}")
            manifest_destinations.append(destination)
        for source, dest in zip(staged_chunks, destinations):
            dest.parent.mkdir(parents=True, exist_ok=True)
            upload_sessions.replace_with_retry(source, dest)
            published.append(dest)
        for source, dest in zip(staged_manifests, manifest_destinations):
            dest.parent.mkdir(parents=True, exist_ok=True)
            upload_sessions.replace_with_retry(source, dest)
            published.append(dest)
        # Form upload is streaming/temp-only: drop staged originals once chunks exist.
        # Chunks remain under temp_processing until the analysis job finishes and cleans them.
        for original in sources:
            try:
                original.unlink(missing_ok=True)
            except OSError:
                pass
        sources = []
    except (VideoReadError, ValueError, RuntimeError, OSError) as e:
        for path in published:
            path.unlink(missing_ok=True)
        for original in sources:
            try:
                original.unlink(missing_ok=True)
            except OSError:
                pass
        raise HTTPException(422, str(e)) from e
    finally:
        try:
            for upload in files:
                await upload.close()
        finally:
            shutil.rmtree(batch_dir, ignore_errors=True)
    return {
        "uploaded_files": uploaded_file_count,
        "total_videos": len(destinations),
        "originals": [],
        "chunks": [str(path) for path in destinations],
        "manifests": [str(path) for path in manifest_destinations],
        "chunks_dir": str(output_root),
        "upload_id": upload_id,
    }


class UploadFileIn(BaseModel):
    name: str
    size: int
    last_modified: int | None = None


class UploadSessionIn(BaseModel):
    files: list[UploadFileIn]
    camera_id: str | None = None


@router.post("/videos/upload-sessions")
def create_upload_session(body: UploadSessionIn, user: str = Auth):
    if not body.files:
        raise HTTPException(422, "select at least one source video")
    if body.camera_id and len(body.camera_id.strip()) > 64:
        raise HTTPException(422, "camera id must be 64 characters or fewer")
    try:
        state = upload_sessions.create_state(
            [{"name": file.name, "size": file.size, "last_modified": file.last_modified}
             for file in body.files], body.camera_id
        )
    except upload_sessions.UploadSessionError as e:
        raise HTTPException(422, str(e)) from e
    except OSError as e:
        detail = e.strerror or str(e)
        raise HTTPException(507, f"Cannot create upload session on storage: {detail}") from e
    return upload_sessions.public_state(state)


@router.get("/videos/upload-sessions/{session_id}")
def get_upload_session(session_id: str, user: str = Auth):
    try:
        lock = upload_sessions.session_lock(session_id)
        if lock.acquire(blocking=False):
            try:
                state = upload_sessions.read_state(session_id)
                if state["phase"] == "uploading":
                    upload_sessions.reconcile_offsets(state)
            finally:
                lock.release()
        else:
            state = upload_sessions.read_state(session_id)
        return upload_sessions.public_state(state)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except upload_sessions.UploadSessionError as e:
        raise HTTPException(422, str(e)) from e
    except OSError as e:
        detail = e.strerror or str(e)
        raise HTTPException(507, f"Upload storage failure; check available disk space and permissions: {detail}") from e


def _cancel_and_delete_upload_session(session_id: str, request: Request) -> dict:
    """Abort related jobs, remove DB job rows when possible, and wipe staged upload files."""
    try:
        upload_sessions.request_cancel(session_id)
    except upload_sessions.UploadSessionError:
        pass
    deleted_jobs: list[int] = []
    manager = getattr(request.app.state, "jobs", None)
    try:
        with SessionLocal() as db:
            jobs = (
                db.query(VideoJob)
                .filter(VideoJob.params["preparation_id"].as_string() == session_id)
                .all()
            )
            job_ids = [job.id for job in jobs]
    except Exception:
        job_ids = []
    for job_id in job_ids:
        try:
            try:
                jobmod.cancel_job(job_id)
            except Exception:
                pass
            if manager:
                manager.delete_job(job_id)
            else:
                jobmod.delete_job(job_id)
            deleted_jobs.append(job_id)
        except LookupError:
            pass
        except ValueError:
            # Worker still stopping; storage cleanup still proceeds.
            pass
    try:
        removed = upload_sessions.delete_session(session_id)
    except upload_sessions.UploadSessionError as e:
        raise HTTPException(422, str(e)) from e
    except OSError as e:
        detail = e.strerror or str(e)
        raise HTTPException(507, f"Cannot delete upload session storage: {detail}") from e
    return {"ok": True, "cancelled": True, "deleted_jobs": deleted_jobs, **removed}


@router.delete("/videos/upload-sessions/{session_id}")
def delete_upload_session(session_id: str, request: Request, user: str = Auth):
    """Cancel/delete an upload session (DELETE)."""
    return _cancel_and_delete_upload_session(session_id, request)


@router.post("/videos/upload-sessions/{session_id}/cancel")
def cancel_upload_session(session_id: str, request: Request, user: str = Auth):
    """Cancel an active or completed upload session and delete staged files (POST)."""
    return _cancel_and_delete_upload_session(session_id, request)


@router.put("/videos/upload-sessions/{session_id}/files/{file_id}/chunk")
async def upload_video_chunk(
        session_id: str, file_id: str, offset: int = Form(...), chunk_bytes: int = Form(...),
        chunk: UploadFile = File(...), user: str = Auth):
    try:
        lock = upload_sessions.session_lock(session_id)
        await run_in_threadpool(lock.acquire)
        try:
            state = upload_sessions.read_state(session_id)
            if state["phase"] != "uploading":
                raise HTTPException(409, f"upload session is {state['phase']}")
            file_info = next((item for item in state["files"] if item["id"] == file_id), None)
            if file_info is None:
                raise HTTPException(404, "upload file not found")
            upload_sessions.reconcile_offsets(state)
            committed = int(file_info["uploaded_bytes"])
            if offset != committed:
                raise HTTPException(409, {"expected_offset": committed})
            max_bytes = max(1, settings.upload_part_size_mb) * 1024 * 1024
            if chunk_bytes <= 0 or chunk_bytes > max_bytes:
                raise HTTPException(413, f"upload parts must be between 1 byte and {max_bytes} bytes")
            if offset + chunk_bytes > int(file_info["size_bytes"]):
                raise HTTPException(422, "upload part extends beyond the declared file size")

            path = upload_sessions.part_path(session_id, file_info)
            received = 0
            committed_part = False
            try:
                with path.open("ab") as target:
                    while True:
                        data = await chunk.read(4 * 1024 * 1024)
                        if not data:
                            break
                        received += len(data)
                        if received > chunk_bytes:
                            raise HTTPException(422, "upload part exceeds its declared size")
                        target.write(data)
                    target.flush()
                    os.fsync(target.fileno())
                if received != chunk_bytes:
                    raise HTTPException(422, "upload part was incomplete; retry from the reported offset")
                file_info["uploaded_bytes"] = committed + received
                if int(file_info["uploaded_bytes"]) >= int(file_info["size_bytes"]):
                    file_info["status"] = "uploaded"
                upload_sessions.write_state(state)
                committed_part = True
            finally:
                if not committed_part and path.exists():
                    with path.open("r+b") as target:
                        target.truncate(committed)
                await chunk.close()
            return upload_sessions.public_state(state)
        finally:
            lock.release()
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except upload_sessions.UploadSessionError as e:
        raise HTTPException(422, str(e)) from e
    except OSError as e:
        detail = e.strerror or str(e)
        raise HTTPException(507, f"Upload storage failure; check available disk space and permissions: {detail}") from e


@router.post("/videos/upload-sessions/{session_id}/complete")
async def complete_upload_session(session_id: str, user: str = Auth):
    try:
        return await run_in_threadpool(
            upload_sessions.finalize_session, session_id, split_video, settings.chunk_duration_s
        )
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except OSError as e:
        detail = e.strerror or str(e)
        raise HTTPException(507, f"Chunking storage failure; check available disk space and permissions: {detail}") from e
    except (upload_sessions.UploadSessionError, VideoReadError, RuntimeError) as e:
        raise HTTPException(422, str(e)) from e


# ------------------------------------------------------------------ jobs
class JobIn(BaseModel):
    paths: list[str]
    recursive: bool = True
    camera_id: str | None = None
    start_time: str | None = None      # ISO local time; only valid for a single file
    preparation_id: str | None = None
    render_annotated_video: bool = False
    sample_fps: float | None = None
    video_date: date | None = None     # manually selected CCTV recording date
    floor: str | None = None           # mandatory floor for new analysis jobs
    video_remarks: str | None = None   # optional remarks for the uploaded footage


def _normalize_job_floor(floor: str | None) -> str:
    value = (floor or "").strip()
    allowed = set(settings.job_floors)
    if value not in allowed:
        raise ValueError(f"floor must be one of: {', '.join(settings.job_floors)}")
    return value


def _normalize_job_video_date(video_date: date | None) -> date:
    if video_date is None:
        raise ValueError("video_date is required")
    return video_date


class RecordingDateUpdate(BaseModel):
    recording_date: date | None


def _prepare_job_inputs(paths: list[str], recursive: bool, camera_id: str | None,
                        start_time: str | None, preparation_id: str,
                        progress_callback=None) -> tuple[list[str], Path | None]:
    selected = list(scanner.iter_videos(paths, recursive))
    if not selected:
        raise ValueError("no video files found in the selection")

    originals = [path for path in selected if chunk_metadata(path) is None]
    if not originals or start_time:
        if progress_callback:
            progress_callback({"phase": "registering", "progress": 1.0, "message": "Registering existing chunks."})
        return [str(path) for path in selected], None

    # Temporary chunks only — removed when the analysis job finishes, fails, or is cancelled.
    from ..pipeline.temp_cleanup import chunk_output_root
    output_root = chunk_output_root("auto", preparation_id)
    chunk_paths: list[str] = []
    for index, path in enumerate(selected, 1):
        if chunk_metadata(path) is not None:
            chunk_paths.append(str(path))
            if progress_callback:
                progress_callback({"phase": "chunking", "progress": index / len(selected),
                                   "message": f"Reusing validated chunk {index}/{len(selected)}."})
            continue
        source_dir = output_root / f"source_{index:04d}"
        cached = upload_sessions.cached_chunks(source_dir, path.name)
        if cached:
            chunks, _manifests = cached
            if all(chunk_metadata(chunk) is not None for chunk in chunks):
                chunk_paths.extend(chunks)
                if progress_callback:
                    progress_callback({"phase": "chunking", "progress": index / len(selected),
                                       "message": f"Reusing completed video {index}/{len(selected)}."})
                continue
        def on_progress(event: dict) -> None:
            if progress_callback:
                progress_callback({
                    "phase": "chunking",
                    "progress": ((index - 1) + float(event["progress"])) / len(selected),
                    "file_index": index,
                    "file_count": len(selected),
                    "file_name": path.name,
                    "chunk_index": event["chunk_number"],
                    "chunk_count": event["total_chunks"],
                })

        chunks = split_video(
            path, source_dir, camera_id=camera_id,
            chunk_duration=settings.chunk_duration_s, progress_callback=on_progress,
        )
        chunk_paths.extend(chunks)
    return chunk_paths, output_root


def _job_preparation_path(preparation_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", preparation_id):
        raise ValueError("invalid preparation id")
    return settings.data_dir / "job_preparations" / f"{preparation_id}.json"


def _write_job_preparation(preparation_id: str, state: dict) -> None:
    path = _job_preparation_path(preparation_id)
    upload_sessions.atomic_write_text(path, json.dumps(state))


@router.get("/jobs/preparations/{preparation_id}")
def get_job_preparation(preparation_id: str, user: str = Auth):
    try:
        path = _job_preparation_path(preparation_id)
        state = json.loads(path.read_text(encoding="utf-8"))
        return {key: value for key, value in state.items() if key != "request"}
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(404, "preparation status not found") from e
    except json.JSONDecodeError as e:
        raise HTTPException(500, "preparation status is corrupt") from e


def _job_dict(j: VideoJob, with_videos: bool = False, db=None) -> dict:
    params = dict(j.params or {})
    sample_fps = params.get("sample_fps")
    current_video = None
    eta_seconds = None
    if j.status == "running" and j.started_at and 0 < (j.progress or 0) < 1:
        elapsed = max(0.0, (datetime.now() - j.started_at).total_seconds())
        eta_seconds = round(elapsed * (1 - j.progress) / j.progress)
    if db is not None and j.current_video:
        current_video = db.query(JobVideo).filter_by(job_id=j.id, path=j.current_video).first()
    # After completion current_video is cleared; still show the last verified CCTV clock.
    if current_video is None and db is not None:
        current_video = (
            db.query(JobVideo)
            .filter(
                JobVideo.job_id == j.id,
                JobVideo.time_source.in_(("overlay", "metadata", "inferred")),
                JobVideo.start_time.isnot(None),
            )
            .order_by(JobVideo.sort_key.desc())
            .first()
        )
    media_position = 0.0
    media_duration = None
    camera_time = None
    video_time = None
    timestamp_verification = current_video.timestamp_verification or {} if current_video else {}
    timestamp_verified = _timestamp_verified(current_video) if current_video else False
    event_timestamp_mode = timestamp_verification.get("event_timestamp_mode")
    if current_video and current_video.duration_s:
        if j.current_video:
            video_progress = current_video.progress or 0.0
            media_fraction = min(1.0, max(0.0, (video_progress - 0.1) / 0.9))
        else:
            # Completed / idle card: show clock at the end of the last verified segment.
            media_fraction = 1.0
        media_position = media_fraction * current_video.duration_s
        media_duration = current_video.duration_s
        if current_video.time_source == "video_relative" or event_timestamp_mode == "video_relative":
            video_time = format_video_time(current_video.source_start_offset_s + media_position)
        elif current_video.start_time:
            camera_time = camera_time_at(
                current_video.start_time, media_position,
                anchors_from_verification(timestamp_verification),
            )
    source_rate = j.fps_actual / sample_fps if j.fps_actual is not None and sample_fps else None
    timestamp_source = current_video.time_source if current_video else None
    timestamp_warning = _timestamp_warning(current_video) if current_video else None
    d = {"id": j.id, "status": j.status, "progress": round(j.progress or 0, 4), "total_videos": j.total_videos,
         "done_videos": j.done_videos, "failed_videos": j.failed_videos, "created_at": j.created_at, "started_at": j.started_at,
         "finished_at": j.finished_at, "heartbeat_at": j.heartbeat_at, "error": j.error, "current_video": j.current_video,
         "fps_actual": j.fps_actual, "sample_fps": sample_fps,
         "source_time_rate": round(source_rate, 3) if source_rate is not None else None,
         "estimated_remaining_s": eta_seconds, "current_camera_time": camera_time,
         "current_video_time": video_time,
         "timestamp_mode": ("video_relative" if timestamp_source == "video_relative"
                            or event_timestamp_mode == "video_relative" else
                            "inferred_camera" if timestamp_source == "inferred" else
                            "verified_camera" if timestamp_verified else "unknown"),
         "timestamp_verified": timestamp_verified,
         "timestamp_verification": timestamp_verification,
         "current_position_s": media_position if media_duration is not None else None,
         "current_duration_s": media_duration,
         "timestamp_source": timestamp_source, "timestamp_warning": timestamp_warning,
         "retries": j.retries, "cancel_requested": j.cancel_requested, "params": j.params,
         "video_date": j.video_date.isoformat() if j.video_date else None,
         "floor": j.floor,
         "video_remarks": j.video_remarks}
    if with_videos and db is not None:
        video_modes = {video.path: video.time_source for video in
                       db.query(JobVideo).filter_by(job_id=j.id).all()}
        d["videos"] = [{"id": v.id, "path": v.path, "camera": v.camera_id, "status": v.status, "progress": round(v.progress or 0, 3),
                        "start_time": v.start_time if v.time_source in ("overlay", "metadata", "inferred") else None,
                        "start_video_time": format_video_time(v.source_start_offset_s)
                        if v.time_source == "video_relative"
                        or (v.timestamp_verification or {}).get("event_timestamp_mode") == "video_relative"
                        else None,
                        "source_start_offset_s": v.source_start_offset_s,
                        "timestamp_mode": ("video_relative" if v.time_source == "video_relative"
                                           or (v.timestamp_verification or {}).get("event_timestamp_mode") == "video_relative" else
                                           "inferred_camera" if v.time_source == "inferred" else
                                           "verified_camera" if _timestamp_verified(v) else "unknown"),
                        "time_source": v.time_source, "duration_s": v.duration_s, "fps": v.fps,
                        "recording_date": v.recording_date.isoformat() if v.recording_date else None,
                        "recording_date_source": v.recording_date_source,
                        "timestamp_verified": _timestamp_verified(v),
                        "timestamp_verification": v.timestamp_verification,
                        "timestamp_warning": _timestamp_warning(v),
                        "size": [v.width, v.height], "backend": v.backend, "error": v.error, "size_bytes": v.size_bytes,
                        "processed_video_url": (
                            f"/api/jobs/{j.id}/videos/{v.id}/processed" if abs_processed(v.processed_path) else None
                        )}
                       for v in db.query(JobVideo).filter_by(job_id=j.id).order_by(JobVideo.sort_key).limit(500).all()]
        qualifying_duration = activity_duration_sql(
            Activity.start_time, Activity.end_time, Activity.trigger_time, Activity.duration_s,
            db.get_bind().dialect.name,
        )
        d["events"] = db.query(func.count(Activity.id)).filter(
            Activity.job_id == j.id, Activity.activity_type.in_(QUALIFYING_ACTIVITY_TYPES),
            Activity.is_violation.is_(True),
            duration_greater_than_sql(
                qualifying_duration, QUALIFYING_LIMIT_S, db.get_bind().dialect.name)).scalar()
        # Unique tracked people from Person Detection (any posture), not only >600s conversations.
        d["person_detections"] = db.query(func.count(func.distinct(Activity.track_id))).filter(
            Activity.job_id == j.id, Activity.track_id.isnot(None),
            Activity.activity_type == PERSON_DETECTED).scalar()
        recognitions = (db.query(EmployeeRecognition).filter_by(job_id=j.id)
                        .order_by(EmployeeRecognition.first_seen, EmployeeRecognition.id).all())
        recognition_ids = {row[0] for row in db.query(CCTVImage.recognition_id).filter(
            CCTVImage.recognition_id.in_([r.id for r in recognitions]),
            CCTVImage.image_type == "recognition",
        ).all()}
        d["employee_recognitions"] = [
            {
                "id": recognition.id,
                "employee_id": recognition.employee_id,
                "employee_name": recognition.employee_name,
                "designation": recognition.designation,
                "department": recognition.department,
                "tracking_id": recognition.tracking_id,
                "first_seen": None if video_modes.get(recognition.video_path) == "video_relative" else recognition.first_seen,
                "recognized_at": None if video_modes.get(recognition.video_path) == "video_relative" else recognition.recognized_at,
                "last_seen": None if video_modes.get(recognition.video_path) == "video_relative" else recognition.last_seen,
                "timestamp_mode": ("video_relative" if video_modes.get(recognition.video_path) == "video_relative"
                                   else "verified_camera"),
                "first_seen_video_time": format_video_time(
                    (recognition.first_seen - VIDEO_RELATIVE_EPOCH).total_seconds()
                ) if video_modes.get(recognition.video_path) == "video_relative" else None,
                "recognized_video_time": format_video_time(
                    (recognition.recognized_at - VIDEO_RELATIVE_EPOCH).total_seconds()
                ) if video_modes.get(recognition.video_path) == "video_relative" else None,
                "last_seen_video_time": format_video_time(
                    (recognition.last_seen - VIDEO_RELATIVE_EPOCH).total_seconds()
                ) if video_modes.get(recognition.video_path) == "video_relative" else None,
                "visible_duration_s": recognition.visible_duration_s,
                "movement_duration_s": recognition.movement_duration_s,
                "recognition_confidence": recognition.recognition_confidence,
                "within_two_minutes": recognition.within_two_minutes,
                "activity": recognition.activity,
                "evidence_url": (
                    f"/api/recognitions/{recognition.id}/evidence"
                    if recognition.id in recognition_ids else None
                ),
            }
            for recognition in recognitions
        ]
    return d


@router.get("/job-floors")
def job_floors(user: str = Auth):
    """Floor options for upload forms. Configured list plus any floors already stored on jobs."""
    configured = list(settings.job_floors)
    with SessionLocal() as db:
        used = [row[0] for row in db.query(VideoJob.floor)
                .filter(VideoJob.floor.isnot(None), VideoJob.floor != "")
                .distinct().order_by(VideoJob.floor).all()]
    # Configured options first (UI dropdown), then any legacy/custom values from DB.
    merged = list(dict.fromkeys([*configured, *[floor for floor in used if floor not in configured]]))
    return {"floors": merged, "required": configured}


@router.post("/jobs")
def create_job(body: JobIn, user: str = Auth):
    preparation_id = body.preparation_id or uuid.uuid4().hex
    try:
        video_date = _normalize_job_video_date(body.video_date)
        floor = _normalize_job_floor(body.floor)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    video_remarks = (body.video_remarks or "").strip() or None
    request_data = {
        "paths": body.paths, "recursive": body.recursive, "camera_id": body.camera_id,
        "start_time": body.start_time, "render_annotated_video": body.render_annotated_video,
        "sample_fps": body.sample_fps,
        "video_date": video_date.isoformat(), "floor": floor, "video_remarks": video_remarks,
    }
    try:
        preparation_path = _job_preparation_path(preparation_id)
        if body.sample_fps is not None and (
                not math.isfinite(body.sample_fps) or not 0.1 <= body.sample_fps <= 60):
            raise ValueError("sample_fps must be between 0.1 and 60")
        with upload_sessions.session_lock(preparation_id):
            if preparation_path.is_file():
                previous = json.loads(preparation_path.read_text(encoding="utf-8"))
                if previous.get("request") != request_data:
                    raise ValueError("preparation id was already used for a different request")
                with SessionLocal() as db:
                    existing_job = (
                        db.get(VideoJob, previous["job_id"])
                        if previous.get("phase") == "queued" and previous.get("job_id")
                        else None
                    )
                    if existing_job is None:
                        existing_job = db.query(VideoJob).filter(
                            VideoJob.params["preparation_id"].as_string() == preparation_id
                        ).first()
                    if existing_job:
                        total_videos = existing_job.total_videos
                        _write_job_preparation(preparation_id, {
                            **previous, "phase": "queued", "progress": 1.0,
                            "job_id": existing_job.id, "total_videos": total_videos,
                            "message": "Video chunks queued for processing.",
                        })
                        return {"id": existing_job.id, "total_videos": total_videos,
                                "preparation_id": preparation_id}

            prep = {
                "preparation_id": preparation_id, "phase": "preparing", "progress": 0.0,
                "message": "Scanning selected recordings.", "request": request_data,
            }
            _write_job_preparation(preparation_id, prep)

            def report_progress(update: dict) -> None:
                prep.update(update)
                _write_job_preparation(preparation_id, prep)

            paths, _generated_root = _prepare_job_inputs(
                body.paths, body.recursive, body.camera_id, body.start_time,
                preparation_id, report_progress,
            )
            params = {
                "camera_id": body.camera_id,
                "start_time": body.start_time,
                "render_annotated_video": body.render_annotated_video,
                "preparation_id": preparation_id,
                "video_date": video_date.isoformat(),
                "floor": floor,
                "video_remarks": video_remarks,
            }
            if body.sample_fps is not None:
                params["sample_fps"] = body.sample_fps
            jid = jobmod.create_job(paths, False, params)
            with SessionLocal() as db:
                total_videos = db.get(VideoJob, jid).total_videos
            report_progress({"phase": "queued", "progress": 1.0, "job_id": jid,
                             "total_videos": total_videos, "message": "Video chunks queued for processing."})
    except scanner.PathNotAllowed as e:
        if preparation_id and re.fullmatch(r"[0-9a-f]{32}", preparation_id):
            _write_job_preparation(preparation_id, {
                "preparation_id": preparation_id, "phase": "failed", "progress": 0.0,
                "error": str(e), "message": "A selected path is outside configured video roots.",
                "request": request_data,
            })
        raise HTTPException(403, str(e))
    except (VideoReadError, ValueError, RuntimeError, OSError) as e:
        if re.fullmatch(r"[0-9a-f]{32}", preparation_id):
            _write_job_preparation(preparation_id, {
                "preparation_id": preparation_id, "phase": "failed", "progress": 0.0,
                "error": f"{type(e).__name__}: {e}", "message": "Video preparation failed.",
                "request": request_data,
            })
        raise HTTPException(422, str(e))
    with SessionLocal() as db:
        total_videos = db.get(VideoJob, jid).total_videos
    return {"id": jid, "total_videos": total_videos, "preparation_id": preparation_id}


@router.get("/jobs")
def list_jobs(limit: int = 30, user: str = Auth):
    with SessionLocal() as db:
        return [_job_dict(j, db=db) for j in db.query(VideoJob).order_by(VideoJob.id.desc()).limit(limit).all()]


@router.get("/jobs/{job_id}")
def get_job(job_id: int, user: str = Auth):
    with SessionLocal() as db:
        j = db.get(VideoJob, job_id)
        if not j:
            raise HTTPException(404, "job not found")
        return _job_dict(j, True, db)


@router.get("/jobs/{job_id}/videos/{video_id}/processed")
def processed_video(job_id: int, video_id: int, user: str = Auth):
    with SessionLocal() as db:
        video = db.query(JobVideo).filter_by(id=video_id, job_id=job_id).first()
        if video is None:
            raise HTTPException(404, "processed video not found")
        path = abs_processed(video.processed_path)
        if path is None:
            raise HTTPException(404, "processed video not found")
        return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "private"})


@router.post("/jobs/{job_id}/cancel")
def cancel(job_id: int, user: str = Auth):
    try:
        jobmod.cancel_job(job_id)
    except ValueError as e:
        raise HTTPException(404, str(e))
    return {"ok": True}


@router.post("/jobs/{job_id}/retry")
def retry(job_id: int, user: str = Auth):
    try:
        jobmod.retry_job(job_id)
    except ValueError as e:
        raise HTTPException(409, str(e))
    return {"ok": True}


@router.patch("/jobs/{job_id}/videos/{video_id}/recording-date")
def update_recording_date(job_id: int, video_id: int, body: RecordingDateUpdate, user: str = Auth):
    with SessionLocal() as db:
        video = db.query(JobVideo).filter_by(id=video_id, job_id=job_id).first()
        if video is None:
            raise HTTPException(404, "video not found")
        if body.recording_date is not None:
            video.recording_date = body.recording_date
            video.recording_date_source = "manual"
        elif video.time_source in ("overlay", "metadata") and video.start_time:
            video.recording_date = video.start_time.date()
            video.recording_date_source = video.time_source
        else:
            video.recording_date = parse_recording_date_from_name(video.path)
            video.recording_date_source = "filename" if video.recording_date else None
        db.commit()
        return {
            "job_id": job_id,
            "video_id": video.id,
            "recording_date": video.recording_date.isoformat() if video.recording_date else None,
            "recording_date_source": video.recording_date_source,
        }


@router.delete("/jobs/{job_id}")
def delete_job(job_id: int, request: Request, user: str = Auth):
    manager = getattr(request.app.state, "jobs", None)
    try:
        if manager:
            manager.delete_job(job_id)
        else:
            jobmod.delete_job(job_id)
    except LookupError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    return {"ok": True}


@router.get("/jobs/{job_id}/log")
def job_log(job_id: int, lines: int = 80, user: str = Auth):
    p = settings.log_dir / f"job_{job_id}.log"
    if not p.exists():
        return {"lines": []}
    with open(p, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 60_000))
        txt = f.read().decode("utf-8", "replace").splitlines()
    return {"lines": txt[-lines:]}
