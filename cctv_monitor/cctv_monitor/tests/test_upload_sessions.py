import multiprocessing
import json
from pathlib import Path

from app.config import settings
from app.video import upload_sessions


def _hold_session_lock(staging_dir, session_id, ready, release):
    settings.upload_staging_dir = Path(staging_dir)
    with upload_sessions.session_lock(session_id):
        ready.set()
        release.wait(15)


def test_state_updates_retry_transient_access_denied_and_use_managed_staging(monkeypatch, tmp_path):
    staging = tmp_path / "managed-upload-storage"
    monkeypatch.setattr(settings, "upload_staging_dir", staging)
    state = upload_sessions.create_state(
        [{"name": r"E:\External Drive\camera capture (1).mp4", "size": 1024}],
        "CAM-USB",
    )
    session_dir = staging / ".upload_sessions" / state["session_id"]
    state_path = session_dir / "state.json"
    assert state_path.is_file()
    assert upload_sessions.part_path(state["session_id"], state["files"][0]).parent == session_dir

    original_replace = upload_sessions.os.replace
    attempts = 0

    def deny_first_attempts(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            error = PermissionError(5, "Access denied")
            error.winerror = 5
            raise error
        return original_replace(source, destination)

    monkeypatch.setattr(upload_sessions.os, "replace", deny_first_attempts)
    state["phase"] = "chunking"
    upload_sessions.write_state(state)

    assert attempts == 3
    assert json.loads(state_path.read_text(encoding="utf-8"))["phase"] == "chunking"
    assert list(session_dir.glob(".state.json.*.tmp")) == []


def test_session_lock_excludes_a_second_process(monkeypatch, tmp_path):
    staging = tmp_path / "managed-upload-storage"
    monkeypatch.setattr(settings, "upload_staging_dir", staging)
    session_id = "b" * 32
    context = multiprocessing.get_context("spawn")
    ready, release = context.Event(), context.Event()
    process = context.Process(target=_hold_session_lock, args=(str(staging), session_id, ready, release))
    process.start()
    try:
        assert ready.wait(15), "the child process did not acquire the upload session lock"
        contender = upload_sessions.SessionLock(session_id)
        acquired = contender.acquire(blocking=False)
        if acquired:
            contender.release()
        assert not acquired
    finally:
        release.set()
        process.join(15)
    assert process.exitcode == 0


def test_interrupted_upload_reconciliation_discards_uncommitted_part_bytes(monkeypatch, tmp_path):
    staging = tmp_path / "managed-upload-storage"
    monkeypatch.setattr(settings, "upload_staging_dir", staging)
    state = upload_sessions.create_state(
        [{"name": "large video with spaces.mp4", "size": 100}],
        None,
    )
    file_info = state["files"][0]
    part = upload_sessions.part_path(state["session_id"], file_info)
    part.write_bytes(b"committed-and-extra")
    file_info["uploaded_bytes"] = len(b"committed")
    upload_sessions.write_state(state)

    with upload_sessions.session_lock(state["session_id"]):
        recovered = upload_sessions.read_state(state["session_id"])
        upload_sessions.reconcile_offsets(recovered)

    assert part.read_bytes() == b"committed"
    assert upload_sessions.read_state(state["session_id"])["files"][0]["uploaded_bytes"] == len(b"committed")


def test_upload_session_ids_are_unique_and_large_sizes_need_no_full_file_allocation(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "upload_staging_dir", tmp_path / "managed-upload-storage")
    files = [{"name": "external recording.mov", "size": 100 * 1024 ** 3}]

    first = upload_sessions.create_state(files, None)
    second = upload_sessions.create_state(files, None)

    assert first["session_id"] != second["session_id"]
    assert upload_sessions.public_state(first)["total_bytes"] == 100 * 1024 ** 3
    assert not upload_sessions.part_path(first["session_id"], first["files"][0]).exists()
