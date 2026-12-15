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


def test_cached_chunks_rejects_manifest_with_coverage_gap(monkeypatch, tmp_path):
    from app.video.chunks import validate_manifest_coverage

    monkeypatch.setattr(settings, "temp_processing_dir", tmp_path / "temp")
    source_dir = tmp_path / "temp" / "chunks" / "upload_test" / "source_0001"
    source_dir.mkdir(parents=True)
    (source_dir / "a.mp4").write_bytes(b"fake")
    (source_dir / "b.mp4").write_bytes(b"fake")
    manifest = source_dir / "cam.manifest.json"
    manifest.write_text(json.dumps({
        "original_filename": "source_0001",
        "selected_start_offset_s": 0.0,
        "selected_end_offset_s": 20.0,
        "source_duration_s": 20.0,
        "chunks": [
            {
                "chunk_filename": "a.mp4",
                "source_start_offset_s": 0.0,
                "source_end_offset_s": 10.0,
                "duration_s": 10.0,
            },
            {
                "chunk_filename": "b.mp4",
                "source_start_offset_s": 15.0,
                "source_end_offset_s": 20.0,
                "duration_s": 5.0,
            },
        ],
    }), encoding="utf-8")

    try:
        validate_manifest_coverage(manifest)
        assert False, "expected gap to be rejected"
    except ValueError as exc:
        assert "gap" in str(exc).lower() or "overlap" in str(exc).lower()
    assert upload_sessions.cached_chunks(source_dir, "source_0001") is None


def test_finalize_requires_all_files_chunked_and_retries_partial(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "upload_staging_dir", tmp_path / "managed-upload-storage")
    monkeypatch.setattr(settings, "temp_processing_dir", tmp_path / "temp")
    state = upload_sessions.create_state(
        [{"name": "one.mp4", "size": 4}, {"name": "two.mp4", "size": 4}],
        "CAM-1",
    )
    session_id = state["session_id"]
    for file_info in state["files"]:
        source = upload_sessions.source_path(session_id, file_info)
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"data")
        file_info["uploaded_bytes"] = 4
        file_info["original_path"] = str(source)
    state["phase"] = "uploading"
    upload_sessions.write_state(state)

    calls = {"n": 0}

    def split_video(source, output_folder, **kwargs):
        calls["n"] += 1
        source = Path(source)
        # Fail the second source on the first finalize pass only.
        if calls["n"] == 2:
            raise RuntimeError("temporary second-file failure")
        out = Path(output_folder)
        camera_dir = out / "CAM-1"
        camera_dir.mkdir(parents=True, exist_ok=True)
        chunk = camera_dir / f"{source.stem}_chunk_001.mp4"
        chunk.write_bytes(b"chunk")
        manifest = camera_dir / "cam.manifest.json"
        manifest.write_text(json.dumps({
            "original_filename": source.name,
            "source_storage_filename": source.name,
            "timestamp_mode": "verified_camera",
            "timestamp_source": "overlay",
            "timestamp_verification": {"status": "verified", "anchors": []},
            "selected_start_offset_s": 0.0,
            "selected_end_offset_s": 10.0,
            "source_duration_s": 10.0,
            "chunks": [{
                "chunk_filename": chunk.name,
                "source_start_offset_s": 0.0,
                "source_end_offset_s": 10.0,
                "duration_s": 10.0,
                "camera_timestamp": "2026-11-30T14:44:15",
                "recording_date": "2026-11-30",
                "recording_date_source": "overlay",
            }],
        }), encoding="utf-8")
        return [str(chunk)]

    try:
        upload_sessions.finalize_session(session_id, split_video, 300)
        assert False, "expected incomplete multi-file prep to fail"
    except upload_sessions.UploadSessionError as exc:
        assert "temporary second-file failure" in str(exc)
    failed = upload_sessions.read_state(session_id)
    assert failed["phase"] == "failed"
    assert len(failed.get("chunks") or []) == 1

    # Second finalize retries and must finish every file before completed.
    result = upload_sessions.finalize_session(session_id, split_video, 300)
    assert result["phase"] == "completed"
    assert len(result["chunks"]) == 2
