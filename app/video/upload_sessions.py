"""Disk-backed, resumable upload sessions for large CCTV recordings."""
from __future__ import annotations

import json
import errno
import os
import re
import shutil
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


def _cancel_flag_path(session_id: str) -> Path:
    return _session_dir(session_id) / "cancel.requested"


def request_cancel(session_id: str) -> None:
    """Mark a session cancelled so an in-flight finalize can stop and release the lock."""
    if not _ID.fullmatch(session_id):
        raise UploadSessionError("invalid upload session id")
    root = _session_dir(session_id)
    try:
        root.mkdir(parents=True, exist_ok=True)
        _cancel_flag_path(session_id).write_text("1", encoding="utf-8")
    except OSError:
        pass


def cancel_requested(session_id: str) -> bool:
    try:
        return _cancel_flag_path(session_id).is_file()
    except OSError:
        return False


def clear_cancel(session_id: str) -> None:
    """Drop a stale cancel flag so an explicit /complete retry can proceed."""
    try:
        _cancel_flag_path(session_id).unlink(missing_ok=True)
    except OSError:
        pass


def _rmtree_session_storage(session_id: str) -> dict:
    removed = {"session_id": session_id, "session_dir": False, "chunks_dir": False}
    chunk_roots = [
        settings.temp_processing_dir / "chunks" / f"upload_{session_id}",
        settings.upload_staging_dir / "chunks_rebuilt" / f"upload_{session_id}",
    ]
    for chunk_root in chunk_roots:
        if chunk_root.exists():
            shutil.rmtree(chunk_root, ignore_errors=True)
            removed["chunks_dir"] = removed["chunks_dir"] or (not chunk_root.exists())
    root = _session_dir(session_id)
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
        removed["session_dir"] = not root.exists()
    return removed


def delete_session(session_id: str, wait_s: float = 8.0) -> dict:
    """Remove one upload session from staging storage (parts, sources, rebuilt chunks)."""
    if not _ID.fullmatch(session_id):
        raise UploadSessionError("invalid upload session id")
    request_cancel(session_id)
    lock = session_lock(session_id)
    deadline = time.time() + max(0.5, wait_s)
    acquired = False
    while time.time() < deadline:
        if lock.acquire(blocking=False):
            acquired = True
            break
        time.sleep(0.1)
    try:
        if acquired:
            try:
                removed = _rmtree_session_storage(session_id)
            finally:
                lock.release()
        else:
            # Finalize still holding the lock; wipe storage best-effort so Cancel always returns.
            removed = _rmtree_session_storage(session_id)
            removed["forced"] = True
    finally:
        lock_path = _lock_file_path(session_id)
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass
    return removed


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
        if file_info["status"] not in ("uploading", "uploaded"):
            continue
        path = part_path(state["session_id"], file_info)
        source = Path(file_info["original_path"]) if file_info.get("original_path") else source_path(
            state["session_id"], file_info
        )
        if source.is_file() and int(file_info["uploaded_bytes"]) == int(file_info["size_bytes"]):
            continue
        actual = path.stat().st_size if path.is_file() else 0
        committed = int(file_info["uploaded_bytes"])
        if actual != committed:
            if actual > committed:
                with path.open("r+b") as target:
                    target.truncate(committed)
            else:
                file_info["uploaded_bytes"] = actual
                if actual < int(file_info["size_bytes"]):
                    file_info["status"] = "uploading"
            changed = True
        elif actual >= int(file_info["size_bytes"]) and file_info["status"] != "uploaded":
            file_info["status"] = "uploaded"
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
    """Return existing full-coverage chunks for a source, or None when prep must (re)run."""
    from .chunks import chunk_metadata, validate_manifest_coverage

    if not source_dir.is_dir():
        return None
    manifests = sorted(source_dir.rglob("*.manifest.json"))
    if len(manifests) != 1:
        return None
    manifest = manifests[0]
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (data.get("original_filename") != original_name
            and data.get("source_storage_filename") != original_name):
        return None
    try:
        validate_manifest_coverage(manifest)
    except ValueError:
        return None
    names = [entry.get("chunk_filename") for entry in data.get("chunks", [])]
    if not names or any(not name for name in names):
        return None
    chunks = [str(manifest.parent / name) for name in names]
    if not all(Path(path).is_file() for path in chunks):
        return None
    if not all(chunk_metadata(path) is not None for path in chunks):
        return None
    return chunks, [str(manifest)]


def _clear_blocking_manifests(source_dir: Path) -> None:
    """Drop manifests/partials so split_video can rebuild while keeping valid .mp4 chunks."""
    if not source_dir.is_dir():
        return
    # Cache misses must not leave a manifest that raises FileExistsError inside split_video.
    for manifest in list(source_dir.rglob("*.manifest.json")):
        manifest.unlink(missing_ok=True)
    for partial in source_dir.rglob("*.partial.mp4"):
        partial.unlink(missing_ok=True)


def finalize_session(session_id: str, split_video, chunk_duration_s: int) -> dict:
    from .chunks import chunk_metadata
    from .reader import VideoReadError

    with session_lock(session_id):
        # Explicit /complete means the user wants prep to run; clear a leftover cancel flag
        # from a prior Cancel that could not fully remove the session directory.
        clear_cancel(session_id)
        state = read_state(session_id)
        if state["phase"] == "completed":
            return public_state(state)
        # Retry failed / partial / interrupted prep once all upload bytes are present.
        if state["phase"] not in ("uploading", "failed", "chunking", "completed_with_errors"):
            raise UploadSessionError(f"upload session cannot be finalized from phase {state['phase']}")
        reconcile_offsets(state)
        incomplete = [f["name"] for f in state["files"]
                      if int(f["uploaded_bytes"]) != int(f["size_bytes"])]
        if incomplete:
            raise UploadSessionError("uploads are incomplete: " + ", ".join(incomplete[:5]))

        if cancel_requested(session_id):
            raise UploadSessionError("upload cancelled")
        state["phase"], state["error"] = "chunking", None
        state["chunk_progress"] = None
        write_state(state)
        # Processing-only chunks under DATA_DIR/temp_processing (deleted when the job ends).
        chunk_root = settings.temp_processing_dir / "chunks" / f"upload_{session_id}"
        chunk_root.mkdir(parents=True, exist_ok=True)
        chunk_paths: list[str] = []
        manifest_paths: list[str] = []
        originals: list[str] = []

        def _persist_partial(error: str | None = None) -> None:
            state["chunks"] = list(chunk_paths)
            state["manifests"] = list(manifest_paths)
            state["originals"] = list(originals)
            state["chunk_progress"] = None
            if error is not None:
                state["phase"] = "failed"
                state["error"] = error[:5000]
            write_state(state)

        try:
            for index, file_info in enumerate(state["files"], 1):
                if cancel_requested(session_id):
                    raise UploadSessionError("upload cancelled")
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
                        # Cache hit: report this file as fully prepared so progress does not stall.
                        state["chunk_progress"] = {
                            "file_index": index,
                            "file_count": len(state["files"]),
                            "file_name": file_info["name"],
                            "chunk_index": len(chunks),
                            "file_progress": 1.0,
                            "overall_progress": index / len(state["files"]),
                            "chunks_completed": len(chunk_paths) + len(chunks),
                            "chunks_estimated_for_file": len(chunks),
                            "phase": "chunking",
                        }
                        write_state(state)
                    else:
                        source_dir.mkdir(parents=True, exist_ok=True)
                        # Keep valid .mp4 chunks for resume; only drop blocking/incomplete manifests.
                        _clear_blocking_manifests(source_dir)

                        def on_progress(event: dict) -> None:
                            if cancel_requested(session_id):
                                raise UploadSessionError("upload cancelled")
                            file_fraction = min(1.0, max(0.0, float(event["progress"])))
                            total_for_file = max(1, int(event.get("total_chunks") or 1))
                            phase = event.get("phase") or "chunking"
                            if phase == "verifying_timestamp":
                                completed = len(chunk_paths)
                            else:
                                # OCR owns 0–0.2; map the remaining band onto finished chunk count.
                                encode_fraction = (
                                    min(1.0, (file_fraction - 0.2) / 0.8) if file_fraction >= 0.2 else 0.0
                                )
                                completed = len(chunk_paths) + min(
                                    total_for_file, int(encode_fraction * total_for_file + 1e-6)
                                )
                            state["chunk_progress"] = {
                                "file_index": index,
                                "file_count": len(state["files"]),
                                "file_name": file_info["name"],
                                "chunk_index": event["chunk_number"],
                                "file_progress": file_fraction,
                                "overall_progress": ((index - 1) + file_fraction) / len(state["files"]),
                                "chunks_completed": completed,
                                "chunks_estimated_for_file": total_for_file,
                                "phase": phase,
                            }
                            write_state(state)

                        # Always verify CCTV overlay/metadata time before chunking. Video-relative
                        # fallback is not used for large-upload analysis clocks.
                        chunks = split_video(
                            source, source_dir, camera_id=state.get("camera_id"),
                            chunk_duration=chunk_duration_s, progress_callback=on_progress,
                            quick_timestamp=False,
                        )
                        manifests = [str(path) for path in source_dir.rglob("*.manifest.json")]
                        if len(manifests) != 1:
                            raise RuntimeError(f"chunk manifest missing or ambiguous for {file_info['name']}")
                        from .chunks import validate_manifest_coverage
                        validate_manifest_coverage(manifests[0])
                        if not all(chunk_metadata(path) is not None for path in chunks):
                            raise RuntimeError(f"chunk metadata missing after prep for {file_info['name']}")

                    for manifest in manifests:
                        _set_manifest_source_name(manifest, file_info["name"], source.name)
                    file_info["chunks"] = chunks
                    file_info["manifests"] = manifests
                    file_info["status"], file_info["error"] = "chunked", None
                    chunk_paths.extend(chunks)
                    manifest_paths.extend(manifests)
                    # Persist after each file so interrupted multi-file prep remains resumable.
                    state["chunks"] = list(chunk_paths)
                    state["manifests"] = list(manifest_paths)
                    state["originals"] = list(originals)
                    write_state(state)
                except UploadSessionError:
                    raise
                except (OSError, RuntimeError, ValueError, VideoReadError) as e:
                    file_info["status"], file_info["error"] = "failed", f"{type(e).__name__}: {e}"[:2000]
                    write_state(state)

            failures = [f"{file_info['name']}: {file_info['error']}" for file_info in state["files"]
                        if file_info["status"] == "failed"]
            failure_summary = "; ".join(failures[:5])
            if len(failures) > 5:
                failure_summary += f"; and {len(failures) - 5} more file(s)"
            all_ready = bool(chunk_paths) and all(f["status"] == "chunked" for f in state["files"])
            state["chunks"], state["manifests"], state["originals"] = chunk_paths, manifest_paths, originals
            state["chunk_progress"] = None
            if all_ready:
                state["phase"], state["error"] = "completed", None
                write_state(state)
                return public_state(state)

            # Partial or empty prep is not analysis-ready; keep successful chunks for resume.
            state["phase"] = "failed"
            state["error"] = (
                failure_summary or "No readable video chunks were generated."
            )[:5000]
            write_state(state)
            if any(file_info["error"] and file_info["error"].startswith(
                    ("OSError:", "PermissionError:")) for file_info in state["files"]):
                raise OSError(state["error"])
            raise UploadSessionError(state["error"])
        except UploadSessionError as exc:
            _persist_partial(str(exc))
            raise

