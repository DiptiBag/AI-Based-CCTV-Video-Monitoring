"""Back up PostgreSQL, migrate existing evidence to BYTEA storage, and verify it."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import text
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.db import (Activity, CCTVImage, EmployeeRecognition, ImageBlob, ImageStorageMigration,
                    SessionLocal, UnlinkedCCTVImage, get_engine)  # noqa: E402
from app.pipeline.store import (abs_evidence, store_cctv_image,
                                store_unlinked_cctv_image)  # noqa: E402
from app.video.timeparse import VIDEO_RELATIVE_EPOCH  # noqa: E402

ACTIVITY_IMAGE_PATHS = (
    ("original_path", "original"),
    ("annotated_path", "annotated"),
    ("face_path", "face"),
    ("face_enhanced_path", "face_enhanced"),
)
UNLINKED_IMAGE_SUFFIXES = (
    ("_face_enh", "face_enhanced"),
    ("_annotated", "annotated"),
    ("_original", "original"),
    ("_face", "face"),
)


def _tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    if os.name == "nt":
        root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "PostgreSQL"
        candidates = sorted(root.glob(f"*/bin/{name}.exe"), reverse=True)
        if candidates:
            return str(candidates[0])
    raise RuntimeError(f"{name} is required; install PostgreSQL client tools before migration")


def _backup_database() -> Path:
    pg_dump, pg_restore = _tool("pg_dump"), _tool("pg_restore")
    url = make_url(settings.database_url)
    env = os.environ.copy()
    if url.password:
        env["PGPASSWORD"] = url.password
    for query_key, env_key in (
        ("sslmode", "PGSSLMODE"),
        ("sslcert", "PGSSLCERT"),
        ("sslkey", "PGSSLKEY"),
        ("sslrootcert", "PGSSLROOTCERT"),
        ("target_session_attrs", "PGTARGETSESSIONATTRS"),
        ("connect_timeout", "PGCONNECT_TIMEOUT"),
        ("application_name", "PGAPPNAME"),
    ):
        value = url.query.get(query_key)
        if value is not None:
            env[env_key] = str(value)
    backup_dir = settings.data_dir / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = backup_dir / f"cctv_monitor_pre_image_storage_{stamp}.dump"
    partial = target.with_suffix(".dump.partial")
    args = [pg_dump, "--format=custom", "--no-owner", "--no-acl", "--file", str(partial)]
    if url.host:
        args.extend(["--host", url.host])
    if url.port:
        args.extend(["--port", str(url.port)])
    if url.username:
        args.extend(["--username", url.username])
    if url.database:
        args.extend(["--dbname", url.database])
    try:
        result = subprocess.run(args, env=env, capture_output=True, text=True, check=False)
        if result.returncode:
            raise RuntimeError(f"pg_dump failed ({result.returncode}): {result.stderr.strip()[:1200]}")
        if not partial.is_file() or partial.stat().st_size == 0:
            raise RuntimeError("pg_dump returned success but produced an empty backup")
        validation = subprocess.run(
            [pg_restore, "--list", str(partial)], capture_output=True, text=True, check=False,
        )
        if validation.returncode:
            raise RuntimeError(f"pg_restore could not validate the backup: {validation.stderr.strip()[:1200]}")
        if target.exists():
            raise FileExistsError(f"refusing to overwrite existing backup: {target}")
        partial.replace(target)
        return target
    finally:
        if partial.exists():
            partial.unlink()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as backup:
        for chunk in iter(lambda: backup.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_timestamp(row, image_type: str) -> datetime:
    if image_type == "face" and row.face_time:
        return row.face_time
    frame_quality = row.frame_quality if isinstance(row.frame_quality, dict) else {}
    timestamp = frame_quality.get("evidence_time")
    if timestamp:
        try:
            return datetime.fromisoformat(timestamp)
        except (TypeError, ValueError):
            pass
    video_seconds = frame_quality.get("evidence_video_s")
    if video_seconds is not None:
        return VIDEO_RELATIVE_EPOCH + timedelta(seconds=float(video_seconds))
    return row.trigger_time or row.start_time


def _read_image(path: Path) -> bytes:
    content = path.read_bytes()
    if not content or cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_UNCHANGED) is None:
        raise ValueError("file is empty or not a decodable image")
    return content


def _image_type_from_filename(path: Path) -> str:
    stem = path.stem.casefold()
    for suffix, image_type in UNLINKED_IMAGE_SUFFIXES:
        if stem.endswith(suffix):
            return image_type
    return "unknown"


def _local_evidence_files() -> tuple[set[Path], int]:
    files: set[Path] = set()
    total_bytes = 0
    if settings.evidence_dir.is_dir():
        for path in settings.evidence_dir.rglob("*"):
            if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg"}:
                files.add(path.resolve())
                total_bytes += path.stat().st_size
    return files, total_bytes


def _expected_links(
    engine, check_files: bool,
) -> tuple[set[tuple[str, int, str]], int, set[Path], int, dict[tuple[str, int, str], str]]:
    expected: set[tuple[str, int, str]] = set()
    missing_files = 0
    referenced_files: set[Path] = set()
    path_references: Counter[str] = Counter()
    source_hashes: dict[tuple[str, int, str], str] = {}
    with engine.connect() as conn:
        activities = conn.execute(text(
            "SELECT id, original_path, annotated_path, face_path, face_enhanced_path "
            "FROM activities ORDER BY id"
        )).mappings().yield_per(50)
        for row in activities:
            for column, image_type in ACTIVITY_IMAGE_PATHS:
                path = row[column]
                if path:
                    expected.add(("activity", row["id"], image_type))
                    resolved = (settings.evidence_dir / path).resolve()
                    path_references[str(resolved).casefold()] += 1
                    if check_files:
                        file_path = abs_evidence(path)
                        if file_path is None or not file_path.is_file():
                            missing_files += 1
                        else:
                            referenced_files.add(file_path.resolve())
                            source_hashes[("activity", row["id"], image_type)] = _file_sha256(file_path)
        recognitions = conn.execute(text(
            "SELECT id, evidence_path FROM employee_recognitions ORDER BY id"
        )).mappings().yield_per(50)
        for row in recognitions:
            if row["evidence_path"]:
                expected.add(("recognition", row["id"], "recognition"))
                resolved = (settings.evidence_dir / row["evidence_path"]).resolve()
                path_references[str(resolved).casefold()] += 1
                if check_files:
                    file_path = abs_evidence(row["evidence_path"])
                    if file_path is None or not file_path.is_file():
                        missing_files += 1
                    else:
                        referenced_files.add(file_path.resolve())
                        source_hashes[("recognition", row["id"], "recognition")] = _file_sha256(file_path)
    duplicate_references = sum(count - 1 for count in path_references.values() if count > 1)
    return expected, missing_files, referenced_files, duplicate_references, source_hashes


def _verify(engine, check_files: bool = True) -> dict:
    expected, missing_files, referenced_files, duplicate_references, source_hashes = _expected_links(
        engine, check_files
    )
    with engine.connect() as conn:
        image_rows = conn.execute(text(
            "SELECT activity_id, recognition_id, image_type, sha256, job_id, employee_id, captured_at, created_at "
            "FROM cctv_images ORDER BY id"
        )).mappings().all()
        stored = {
            ("activity", row["activity_id"], row["image_type"])
            if row["activity_id"] is not None
            else ("recognition", row["recognition_id"], row["image_type"])
            for row in image_rows
        }
        missing_links = len(expected - stored)
        stored_hashes = {
            (
                "activity", row["activity_id"], row["image_type"]
            ) if row["activity_id"] is not None else (
                "recognition", row["recognition_id"], row["image_type"]
            ): row["sha256"]
            for row in image_rows
        }
        source_hash_mismatches = sum(
            stored_hashes.get(key) != digest for key, digest in source_hashes.items()
        )
        audit = conn.execute(text(
            "SELECT finished_at, migrated_images, unlinked_images, already_present, missing_files, "
            "failed_insertions "
            "FROM image_storage_migrations ORDER BY id DESC LIMIT 1"
        )).first()
        last_finished_at = audit[0] if audit else None
        dangling_links = sum(
            1 for row in image_rows
            if (
                ("activity", row["activity_id"], row["image_type"])
                if row["activity_id"] is not None
                else ("recognition", row["recognition_id"], row["image_type"])
            ) not in expected
            and (last_finished_at is None or row["created_at"] <= last_finished_at)
        )
        db_size = conn.execute(text("SELECT pg_database_size(current_database())")).scalar_one()
        image_data_type = conn.execute(text(
            "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
            "WHERE attrelid = 'image_blobs'::regclass AND attname = 'image_data' AND NOT attisdropped"
        )).scalar_one()
        image_storage_size = conn.execute(text(
            "SELECT pg_total_relation_size('image_blobs') + pg_total_relation_size('cctv_images') + "
            "pg_total_relation_size('unlinked_cctv_images')"
        )).scalar_one()
        blob_count = conn.execute(text("SELECT count(*) FROM image_blobs")).scalar_one()
        linked_count = len(image_rows)
        unlinked_rows = conn.execute(text(
            "SELECT source_path, sha256 FROM unlinked_cctv_images ORDER BY id"
        )).all()
        unlinked_paths = {
            (settings.evidence_dir / row[0]).resolve()
            for row in unlinked_rows
        }
        unlinked_without_timestamp = conn.execute(text(
            "SELECT count(*) FROM unlinked_cctv_images WHERE captured_at IS NULL"
        )).scalar_one()
        unlinked_hash_mismatches = 0
        for source_path, digest in unlinked_rows:
            local_path = settings.evidence_dir / source_path
            if local_path.is_file() and _file_sha256(local_path) != digest:
                unlinked_hash_mismatches += 1
        activity_images_missing_employee = sum(
            row["activity_id"] is not None and row["employee_id"] is None for row in image_rows
        )
        activity_images_missing_job = sum(
            row["activity_id"] is not None and row["job_id"] is None for row in image_rows
        )
        activity_images_missing_timestamp = sum(
            row["activity_id"] is not None and row["captured_at"] is None for row in image_rows
        )
        recognition_images_missing_employee = sum(
            row["recognition_id"] is not None and row["employee_id"] is None for row in image_rows
        )
        recognition_images_missing_job = sum(
            row["recognition_id"] is not None and row["job_id"] is None for row in image_rows
        )
        recognition_images_missing_timestamp = sum(
            row["recognition_id"] is not None and row["captured_at"] is None for row in image_rows
        )
        duplicate_blob_links = conn.execute(text(
            "SELECT count(*) - count(DISTINCT sha256) FROM ("
            "SELECT sha256 FROM cctv_images UNION ALL "
            "SELECT sha256 FROM unlinked_cctv_images) image_links"
        )).scalar_one()
        image_metadata_mismatches = conn.execute(text(
            "SELECT count(*) FROM cctv_images i JOIN activities a ON a.id = i.activity_id "
            "WHERE i.job_id IS DISTINCT FROM a.job_id OR i.employee_id IS DISTINCT FROM a.employee_id"
        )).scalar_one()
        recognition_metadata_mismatches = conn.execute(text(
            "SELECT count(*) FROM cctv_images i JOIN employee_recognitions r ON r.id = i.recognition_id "
            "WHERE i.job_id IS DISTINCT FROM r.job_id OR i.employee_id IS DISTINCT FROM r.employee_id"
        )).scalar_one()
        new_since = conn.execute(text(
            "SELECT (SELECT count(*) FROM cctv_images WHERE created_at > :finished_at) + "
            "(SELECT count(*) FROM unlinked_cctv_images WHERE created_at > :finished_at)"
        ), {"finished_at": audit[0] if audit else datetime.max}).scalar_one()

    corrupt_blobs = 0
    with engine.connect().execution_options(stream_results=True) as conn:
        blobs = conn.execute(text(
            "SELECT sha256, image_data, size_bytes FROM image_blobs ORDER BY sha256"
        )).yield_per(1)
        for digest, image_data, size_bytes in blobs:
            if len(image_data) != size_bytes or hashlib.sha256(image_data).hexdigest() != digest:
                corrupt_blobs += 1
            elif cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_UNCHANGED) is None:
                corrupt_blobs += 1
            del image_data

    evidence_files, evidence_file_bytes = _local_evidence_files() if check_files else (set(), 0)
    unlinked_local_files = evidence_files - referenced_files
    unlinked_files_missing_from_db = len(unlinked_local_files - unlinked_paths)
    unlinked_db_records_without_file = len(unlinked_paths - evidence_files)

    migration_summary = {
        "migrated_images": audit[1] if audit else 0,
        "unlinked_images": audit[2] if audit else 0,
        "already_present": audit[3] if audit else 0,
        "missing_files_reported_by_migration": audit[4] if audit else 0,
        "failed_insertions_reported_by_migration": audit[5] if audit else 0,
    }
    return {
        "expected_legacy_image_links": len(expected),
        "stored_image_links": linked_count,
        "missing_database_links": missing_links,
        "source_file_hash_mismatches": source_hash_mismatches + unlinked_hash_mismatches,
        "legacy_files_missing": missing_files,
        "duplicate_legacy_file_references": duplicate_references,
        "local_evidence_files": len(evidence_files),
        "unlinked_local_evidence_files": len(unlinked_local_files),
        "unlinked_image_records": len(unlinked_paths),
        "unlinked_images_without_capture_timestamp": unlinked_without_timestamp,
        "unlinked_files_missing_from_postgres": unlinked_files_missing_from_db,
        "unlinked_db_records_without_local_file": unlinked_db_records_without_file,
        "activity_images_missing_employee_id": activity_images_missing_employee,
        "activity_images_missing_job_id": activity_images_missing_job,
        "activity_images_missing_capture_timestamp": activity_images_missing_timestamp,
        "recognition_images_missing_employee_id": recognition_images_missing_employee,
        "recognition_images_missing_job_id": recognition_images_missing_job,
        "recognition_images_missing_capture_timestamp": recognition_images_missing_timestamp,
        "local_evidence_size_bytes": evidence_file_bytes,
        "unexpected_image_links": dangling_links,
        "unique_bytea_blobs": blob_count,
        "image_data_postgres_type": image_data_type,
        "duplicate_blob_links": duplicate_blob_links,
        "corrupt_or_unreadable_blobs": corrupt_blobs,
        "metadata_owner_mismatches": image_metadata_mismatches + recognition_metadata_mismatches,
        "new_images_since_last_migration": new_since,
        "database_size_bytes": db_size,
        "image_tables_size_bytes": image_storage_size,
        "last_migration": migration_summary,
    }


def _verification_failed(verification: dict) -> bool:
    return any(verification[key] for key in (
        "missing_database_links",
        "legacy_files_missing",
        "source_file_hash_mismatches",
        "unlinked_files_missing_from_postgres",
        "unlinked_db_records_without_local_file",
        "unexpected_image_links",
        "corrupt_or_unreadable_blobs",
        "metadata_owner_mismatches",
    )) or verification["image_data_postgres_type"].casefold() != "bytea"


def _migrate(engine) -> tuple[int, int, int, int, int]:
    migrated = unlinked_migrated = already_present = missing_files = failed = 0
    referenced_files: set[Path] = set()
    with engine.connect() as conn:
        active_jobs = conn.execute(text(
            "SELECT count(*) FROM video_jobs WHERE status IN ('queued', 'running')"
        )).scalar_one()
        if active_jobs:
            raise RuntimeError(f"refusing image migration while {active_jobs} video job(s) are queued or running")
        rows = conn.execute(text(
            "SELECT id, job_id, employee_id, start_time, trigger_time, face_time, frame_quality, "
            "original_path, annotated_path, face_path, face_enhanced_path "
            "FROM activities ORDER BY id"
        )).mappings().yield_per(25)
        for row in rows:
            activity = Activity(id=row["id"], job_id=row["job_id"], employee_id=row["employee_id"],
                                start_time=row["start_time"], trigger_time=row["trigger_time"],
                                face_time=row["face_time"], frame_quality=row["frame_quality"])
            for column, image_type in ACTIVITY_IMAGE_PATHS:
                relpath = row[column]
                if not relpath:
                    continue
                path = abs_evidence(relpath)
                if path is None or not path.is_file():
                    missing_files += 1
                    continue
                referenced_files.add(path.resolve())
                with SessionLocal() as db:
                    try:
                        content = _read_image(path)
                        digest = hashlib.sha256(content).hexdigest()
                        present = db.query(CCTVImage.sha256).filter_by(
                            activity_id=activity.id, image_type=image_type
                        ).scalar()
                        if present == digest:
                            already_present += 1
                            continue
                        store_cctv_image(
                            db, image_type=image_type, filename=path.name, content=content,
                            captured_at=_image_timestamp(activity, image_type), activity=activity,
                        )
                        db.commit()
                        migrated += 1
                    except Exception as exc:
                        db.rollback()
                        failed += 1
                        print(f"image insert failed: activity={activity.id} type={image_type}: {exc}",
                              file=sys.stderr)

        recognition_rows = conn.execute(text(
            "SELECT id, job_id, employee_id, recognized_at, evidence_path "
            "FROM employee_recognitions ORDER BY id"
        )).mappings().yield_per(25)
        for row in recognition_rows:
            if not row["evidence_path"]:
                continue
            path = abs_evidence(row["evidence_path"])
            if path is None or not path.is_file():
                missing_files += 1
                continue
            referenced_files.add(path.resolve())
            recognition = EmployeeRecognition(
                id=row["id"], job_id=row["job_id"], employee_id=row["employee_id"],
            )
            with SessionLocal() as db:
                try:
                    content = _read_image(path)
                    digest = hashlib.sha256(content).hexdigest()
                    present = db.query(CCTVImage.sha256).filter_by(
                        recognition_id=recognition.id, image_type="recognition"
                    ).scalar()
                    if present == digest:
                        already_present += 1
                        continue
                    store_cctv_image(
                        db, image_type="recognition", filename=path.name, content=content,
                        captured_at=row["recognized_at"], recognition=recognition,
                    )
                    db.commit()
                    migrated += 1
                except Exception as exc:
                    db.rollback()
                    failed += 1
                    print(f"image insert failed: recognition={recognition.id}: {exc}", file=sys.stderr)

    evidence_files, _ = _local_evidence_files()
    for path in evidence_files - referenced_files:
        source_path = path.relative_to(settings.evidence_dir.resolve()).as_posix()
        with SessionLocal() as db:
            try:
                content = _read_image(path)
                digest = hashlib.sha256(content).hexdigest()
                present = db.query(UnlinkedCCTVImage.sha256).filter_by(
                    source_path=source_path
                ).scalar()
                if present == digest:
                    already_present += 1
                    continue
                store_unlinked_cctv_image(
                    db, source_path=source_path, image_type=_image_type_from_filename(path),
                    filename=path.name, content=content,
                )
                db.commit()
                unlinked_migrated += 1
            except Exception as exc:
                db.rollback()
                failed += 1
                print(f"unlinked image insert failed: source={source_path}: {exc}", file=sys.stderr)

    return migrated, unlinked_migrated, already_present, missing_files, failed


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true",
                        help="read-only verification; do not back up or change the database")
    args = parser.parse_args()
    engine = get_engine()
    if engine.dialect.name != "postgresql":
        raise RuntimeError("image migration requires the configured PostgreSQL database")
    if args.verify_only:
        verification = _verify(engine)
        print(json.dumps(verification, indent=2, default=str))
        return 1 if _verification_failed(verification) else 0

    from sqlalchemy import inspect

    inspector = inspect(engine)
    if not inspector.has_table("activities") or not inspector.has_table("employee_recognitions"):
        raise RuntimeError("the existing CCTV schema is incomplete; no migration was attempted")
    with engine.connect() as conn:
        active_jobs = conn.execute(text(
            "SELECT count(*) FROM video_jobs WHERE status IN ('queued', 'running')"
        )).scalar_one()
    if active_jobs:
        raise RuntimeError(
            f"refusing image migration while {active_jobs} video job(s) are queued or running"
        )
    started_at = datetime.now()
    backup_path = _backup_database()
    ImageBlob.__table__.create(engine, checkfirst=True)
    CCTVImage.__table__.create(engine, checkfirst=True)
    UnlinkedCCTVImage.__table__.create(engine, checkfirst=True)
    ImageStorageMigration.__table__.create(engine, checkfirst=True)

    migrated, unlinked_migrated, already_present, missing_files, failed = _migrate(engine)
    verification = _verify(engine)
    finished_at = datetime.now()
    with engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO image_storage_migrations "
            "(started_at, finished_at, migrated_images, unlinked_images, already_present, missing_files, "
            "failed_insertions, verification_failures, storage_bytes) "
            "VALUES (:started_at, :finished_at, :migrated, :unlinked, :already, :missing, :failed, "
            ":verification_failures, :storage_bytes)"
        ), {
            "started_at": started_at, "finished_at": finished_at, "migrated": migrated,
            "unlinked": unlinked_migrated, "already": already_present, "missing": missing_files,
            "failed": failed,
            "verification_failures": (
                verification["missing_database_links"] + verification["corrupt_or_unreadable_blobs"]
                + verification["metadata_owner_mismatches"]
                + verification["unlinked_files_missing_from_postgres"]
                + verification["unlinked_db_records_without_local_file"]
            ),
            "storage_bytes": verification["image_tables_size_bytes"],
        })
    verification = _verify(engine)

    report = {
        "backup_path": str(backup_path),
        "backup_size_bytes": backup_path.stat().st_size,
        "backup_sha256": _file_sha256(backup_path),
        "migrated_images": migrated,
        "unlinked_images_migrated": unlinked_migrated,
        "already_present": already_present,
        "missing_files": missing_files,
        "failed_insertions": failed,
        **verification,
    }
    print(json.dumps(report, indent=2, default=str))
    return 1 if missing_files or failed or _verification_failed(verification) else 0


if __name__ == "__main__":
    raise SystemExit(main())
