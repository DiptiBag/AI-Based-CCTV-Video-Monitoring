"""Disk-backed, resumable upload sessions for large CCTV recordings."""
from __future__ import annotations

import json
import errno
import os
import re
import tempfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from ..config import settings

_ID = re.compile(r"^[0-9a-f]{32}$")
_locks: dict[str, "SessionLock"] = {}
_locks_guard = threading.Lock()


class UploadSessionError(ValueError):
    pass


def _session_dir(session_id: str) -> Path:
    if not _ID.fullmatch(session_id):
        raise UploadSessionError("invalid upload session id")
    return settings.upload_staging_dir / ".upload_sessions" / session_id


def _lock_file_path(session_id: str) -> Path:
    if not _ID.fullmatch(session_id):
        raise UploadSessionError("invalid upload session id")
    return settings.upload_staging_dir / ".locks" / f"{session_id}.lock"


def _lock_contention(error: OSError) -> bool:
    if os.name == "nt":
        return error.errno in (errno.EACCES, errno.EDEADLK) or getattr(error, "winerror", None) in (32, 33, 36)
    return error.errno in (errno.EACCES, errno.EAGAIN)


def _acquire_file_lock(handle, blocking: bool) -> bool:
    if os.name == "nt":
        import msvcrt

        while True:
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                return True
            except OSError as error:
                if not _lock_contention(error):
                    raise
                if not blocking:
                    return False
                time.sleep(0.05)

    import fcntl

    while True:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError as error:
            if not _lock_contention(error):
                raise
            if not blocking:
                return False
            time.sleep(0.05)


class SessionLock:
    """Thread and process lock for one resumable upload or job-preparation ID."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self._thread_lock = threading.Lock()
        self._handle = None

    def acquire(self, blocking: bool = True) -> bool:
        if not self._thread_lock.acquire(blocking):
            return False
        handle = None
        try:
            lock_path = _lock_file_path(self.session_id)
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            handle = lock_path.open("a+b")
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            if not _acquire_file_lock(handle, blocking):
                handle.close()
                self._thread_lock.release()
                return False
            self._handle = handle
            return True
        except BaseException:
            try:
                if handle is not None:
                    handle.close()
            finally:
                self._thread_lock.release()
            raise

    def release(self) -> None:
        handle = self._handle
        if handle is None:
            raise RuntimeError("cannot release an unlocked upload session")
        self._handle = None
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            try:
                handle.close()
            finally:
                self._thread_lock.release()

    def __enter__(self) -> "SessionLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()


def session_lock(session_id: str) -> SessionLock:
    with _locks_guard:
        return _locks.setdefault(session_id, SessionLock(session_id))


def read_state(session_id: str) -> dict:
    path = _session_dir(session_id) / "state.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise FileNotFoundError(f"upload session not found: {session_id}") from e
    except json.JSONDecodeError as e:
        raise UploadSessionError(f"upload session state is corrupt: {session_id}") from e


def replace_with_retry(source: str | Path, destination: str | Path) -> None:
    for attempt in range(6):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            transient = isinstance(error, PermissionError) or getattr(error, "winerror", None) in (5, 32, 33)
            if not transient or attempt == 5:
                raise
            time.sleep(0.05 * (2 ** attempt))


def atomic_write_text(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as temporary:
            temporary.write(contents)
            temporary.flush()
            os.fsync(temporary.fileno())
        replace_with_retry(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def write_state(state: dict) -> None:
    root = _session_dir(state["session_id"])
    root.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now().isoformat()
    atomic_write_text(root / "state.json", json.dumps(state, ensure_ascii=True))


def create_state(files: list[dict], camera_id: str | None) -> dict:
    session_id = uuid.uuid4().hex
    entries = []
    for index, item in enumerate(files, 1):
        raw_name = str(item.get("name", "")).replace("\\", "/")
        name = Path(raw_name).name
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
        try:
            size = int(item.get("size", -1))
        except (TypeError, ValueError) as e:
            raise UploadSessionError(f"invalid size for upload file {index}") from e
        if not name or size <= 0:
            raise UploadSessionError(f"upload file {index} must have a filename and nonzero size")
        entries.append({
            "id": uuid.uuid4().hex,
            "order": index,
            "name": name,
            "size_bytes": size,
            "last_modified": item.get("last_modified"),
            "uploaded_bytes": 0,
            "status": "uploading",
            "part_name": f"{index:04d}.part",
            "original_path": None,
            "chunks": [],
            "manifests": [],
            "error": None,
        })
    state = {
        "session_id": session_id,
        "camera_id": camera_id.strip().upper() if camera_id else None,
        "phase": "uploading",
        "files": entries,
        "chunk_progress": None,
        "chunks": [],
        "manifests": [],
        "originals": [],
        "error": None,
    }
    write_state(state)
    return state


def part_path(session_id: str, file_info: dict) -> Path:
    return _session_dir(session_id) / file_info["part_name"]


def source_path(session_id: str, file_info: dict) -> Path:
    suffix = Path(file_info["name"]).suffix
    if not re.fullmatch(r"\.[A-Za-z0-9]{1,12}", suffix):
        suffix = ""
    return _session_dir(session_id) / f"source_{int(file_info['order']):04d}{suffix}"


def _set_manifest_source_name(manifest: str, original_name: str, stored_name: str) -> None:
    path = Path(manifest)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["source_storage_filename"] = stored_name
    data["original_filename"] = original_name
    atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=True))


def reconcile_offsets(state: dict) -> None:
    changed = False
    for file_info in state["files"]:
        if file_info["status"] != "uploading":
            continue
        path = part_path(state["session_id"], file_info)
        actual = path.stat().st_size if path.is_file() else 0
        committed = int(file_info["uploaded_bytes"])
        if actual != committed:
            if actual > committed:
                with path.open("r+b") as target:
                    target.truncate(committed)
            else:
                file_info["uploaded_bytes"] = actual
            changed = True
    if changed:
        write_state(state)


def public_state(state: dict) -> dict:
    total = sum(int(f["size_bytes"]) for f in state["files"])
    uploaded = sum(int(f["uploaded_bytes"]) for f in state["files"])
    return {
        "session_id": state["session_id"],
        "phase": state["phase"],
        "total_bytes": total,
        "uploaded_bytes": uploaded,
        "progress": uploaded / total if total else 0.0,
        "part_size_bytes": max(1, settings.upload_part_size_mb) * 1024 * 1024,
        "files": [{
            "id": f["id"],
            "name": f["name"],
            "size_bytes": f["size_bytes"],
            "last_modified": f.get("last_modified"),
            "uploaded_bytes": f["uploaded_bytes"],
            "status": f["status"],
            "error": f["error"],
        } for f in state["files"]],
        "chunk_progress": state.get("chunk_progress"),
        "chunks": state.get("chunks", []),
        "manifests": state.get("manifests", []),
        "originals": state.get("originals", []),
        "error": state.get("error"),
    }


def cached_chunks(source_dir: Path, original_name: str) -> tuple[list[str], list[str]] | None:
    if not source_dir.is_dir():
        return None
    for manifest in source_dir.rglob("*.manifest.json"):
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (data.get("original_filename") != original_name
                and data.get("source_storage_filename") != original_name):
            continue
        names = [entry.get("chunk_filename") for entry in data.get("chunks", [])]
        if not names or any(not name for name in names):
            continue
        chunks = [str(manifest.parent / name) for name in names]
        if all(Path(path).is_file() for path in chunks):
            return chunks, [str(manifest)]
    return None


def finalize_session(session_id: str, split_video, chunk_duration_s: int) -> dict:
    from .chunks import chunk_metadata

    with session_lock(session_id):
        state = read_state(session_id)
        if state["phase"] == "completed":
            return public_state(state)
        if state["phase"] == "uploading":
            reconcile_offsets(state)
            incomplete = [f["name"] for f in state["files"]
                          if int(f["uploaded_bytes"]) != int(f["size_bytes"])]
            if incomplete:
                raise UploadSessionError("uploads are incomplete: " + ", ".join(incomplete[:5]))

        state["phase"], state["error"] = "chunking", None
        state["chunk_progress"] = None
        write_state(state)
        chunk_root = settings.upload_staging_dir / "chunks_rebuilt" / f"upload_{session_id}"
        chunk_paths: list[str] = []
        manifest_paths: list[str] = []
        originals: list[str] = []

        for index, file_info in enumerate(state["files"], 1):
            source = Path(file_info["original_path"]) if file_info["original_path"] else (
                source_path(session_id, file_info)
            )
            part = part_path(session_id, file_info)
            try:
                if not source.is_file():
                    if not part.is_file() or part.stat().st_size != int(file_info["size_bytes"]):
                        raise UploadSessionError(f"uploaded source is incomplete: {file_info['name']}")
                    replace_with_retry(part, source)
                file_info["original_path"] = str(source)
                originals.append(str(source))
                write_state(state)

                source_dir = chunk_root / f"source_{index:04d}"
                cached = cached_chunks(source_dir, source.name)
                if cached:
                    chunks, manifests = cached
                    if not all(chunk_metadata(path) is not None for path in chunks):
                        cached = None
                if not cached:
                    def on_progress(event: dict) -> None:
                        file_fraction = float(event["progress"])
                        state["chunk_progress"] = {
                            "file_index": index,
                            "file_count": len(state["files"]),
                            "file_name": file_info["name"],
                            "chunk_index": event["chunk_number"],
                            "file_progress": file_fraction,
                            "overall_progress": ((index - 1) + file_fraction) / len(state["files"]),
                            "chunks_completed": len(chunk_paths) + event["chunk_number"],
                            "chunks_estimated_for_file": event["total_chunks"],
                        }
                        write_state(state)

                    chunks = split_video(
                        source, source_dir, camera_id=state.get("camera_id"),
                        chunk_duration=chunk_duration_s, progress_callback=on_progress,
                    )
                    manifests = [str(path) for path in source_dir.rglob("*.manifest.json")]
                    if len(manifests) != 1:
                        raise RuntimeError(f"chunk manifest missing or ambiguous for {file_info['name']}")

                for manifest in manifests:
                    _set_manifest_source_name(manifest, file_info["name"], source.name)
                file_info["chunks"] = chunks
                file_info["manifests"] = manifests
                file_info["status"], file_info["error"] = "chunked", None
                chunk_paths.extend(chunks)
                manifest_paths.extend(manifests)
                write_state(state)
            except (OSError, RuntimeError, ValueError) as e:
                file_info["status"], file_info["error"] = "failed", f"{type(e).__name__}: {e}"[:2000]
                write_state(state)

        state["chunks"], state["manifests"], state["originals"] = chunk_paths, manifest_paths, originals
        state["phase"] = "completed" if chunk_paths and all(f["status"] == "chunked" for f in state["files"]) \
            else "completed_with_errors" if chunk_paths else "failed"
        failures = [f"{file_info['name']}: {file_info['error']}" for file_info in state["files"]
                    if file_info["status"] == "failed"]
        failure_summary = "; ".join(failures[:5])
        if len(failures) > 5:
            failure_summary += f"; and {len(failures) - 5} more file(s)"
        state["error"] = None if chunk_paths else (
            "No readable video chunks were generated. " + failure_summary
        )[:5000]
        state["chunk_progress"] = None
        write_state(state)
        if not chunk_paths:
            if any(file_info["error"] and file_info["error"].startswith(
                    ("OSError:", "PermissionError:")) for file_info in state["files"]):
                raise OSError(state["error"])
            raise UploadSessionError(state["error"])
        return public_state(state)
