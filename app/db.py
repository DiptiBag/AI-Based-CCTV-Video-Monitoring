"""Database engine + ORM models (PostgreSQL primary; SQLite works for tests only)."""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Optional

from sqlalchemy import (JSON, BigInteger, Boolean, CheckConstraint, Date, DateTime, Float, ForeignKey, Index, Integer,
                        LargeBinary, String, Text, UniqueConstraint, create_engine, event, inspect, text)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from .config import settings


class Base(DeclarativeBase):
    pass


def _now() -> datetime:
    return datetime.now()


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    password_hash: Mapped[str] = mapped_column(String(256))
    role: Mapped[str] = mapped_column(String(16), default="admin")


class Employee(Base):
    """Sample employee records. Later replaced by a MySQL sync into this same table."""
    __tablename__ = "employees"
    employee_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    department: Mapped[str] = mapped_column(String(64))
    designation: Mapped[str] = mapped_column(String(64), default="")
    team_leader: Mapped[str] = mapped_column(String(128), default="")
    seat_camera: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    seat_polygon: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)  # normalised [[x,y],...]
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    faces: Mapped[list["EmployeeFace"]] = relationship(back_populates="employee", cascade="all, delete-orphan")


class EmployeeFace(Base):
    __tablename__ = "employee_faces"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    employee_id: Mapped[str] = mapped_column(ForeignKey("employees.employee_id", ondelete="CASCADE"), index=True)
    image_path: Mapped[str] = mapped_column(String(512))
    file_hash: Mapped[str] = mapped_column(String(64))
    embedding: Mapped[bytes] = mapped_column(LargeBinary)          # L2-normalised InsightFace float32 vector
    embedding_model: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    face_px: Mapped[int] = mapped_column(Integer, default=0)
    quality: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    employee: Mapped[Employee] = relationship(back_populates="faces")


class EmployeeRecognition(Base):
    __tablename__ = "employee_recognitions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("video_jobs.id", ondelete="CASCADE"), index=True)
    video_path: Mapped[str] = mapped_column(String(1024), index=True)
    camera_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    employee_id: Mapped[str] = mapped_column(ForeignKey("employees.employee_id", ondelete="CASCADE"))
    employee_name: Mapped[str] = mapped_column(String(128))
    designation: Mapped[str] = mapped_column(String(128))
    department: Mapped[str] = mapped_column(String(64))
    tracking_id: Mapped[int] = mapped_column(Integer)
    first_seen: Mapped[datetime] = mapped_column(DateTime)
    recognized_at: Mapped[datetime] = mapped_column(DateTime)
    last_seen: Mapped[datetime] = mapped_column(DateTime)
    visible_duration_s: Mapped[float] = mapped_column(Float, default=0.0)
    movement_duration_s: Mapped[float] = mapped_column(Float, default=0.0)
    recognition_confidence: Mapped[float] = mapped_column(Float)
    within_two_minutes: Mapped[bool] = mapped_column(Boolean)
    activity: Mapped[str] = mapped_column(String(32), default="Stationary")
    evidence_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)

    __table_args__ = (
        UniqueConstraint("job_id", "video_path", "employee_id", "tracking_id",
                         name="uq_recognition_job_video_employee_track"),
    )


class VideoJob(Base):
    __tablename__ = "video_jobs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    # queued | running | completed | completed_with_errors | failed | cancelled
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    heartbeat_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    total_videos: Mapped[int] = mapped_column(Integer, default=0)
    done_videos: Mapped[int] = mapped_column(Integer, default=0)
    failed_videos: Mapped[int] = mapped_column(Integer, default=0)
    params: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    pid: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    retries: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    current_video: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    fps_actual: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    # Manual metadata from Process Videos / Large Video Upload (not inferred from OCR).
    video_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True, index=True)
    floor: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    video_remarks: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    videos: Mapped[list["JobVideo"]] = relationship(back_populates="job", cascade="all, delete-orphan",
                                                    order_by="JobVideo.sort_key")


class JobVideo(Base):
    __tablename__ = "job_videos"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("video_jobs.id", ondelete="CASCADE"), index=True)
    sort_key: Mapped[int] = mapped_column(Integer, default=0)
    path: Mapped[str] = mapped_column(String(1024))
    camera_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    start_time: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    time_source: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)  # overlay|metadata|video_relative|...
    timestamp_verification: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    recording_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    recording_date_source: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    source_start_offset_s: Mapped[float] = mapped_column(Float, default=0.0)
    duration_s: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    fps: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    backend: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="pending")  # pending|running|done|failed|skipped
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    resume_s: Mapped[float] = mapped_column(Float, default=0.0)
    frames_processed: Mapped[int] = mapped_column(Integer, default=0)
    checkpoint: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    processed_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    job: Mapped[VideoJob] = relationship(back_populates="videos")


class Activity(Base):
    __tablename__ = "activities"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[Optional[int]] = mapped_column(ForeignKey("video_jobs.id", ondelete="SET NULL"), nullable=True, index=True)
    video_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True, index=True)
    camera_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    employee_id: Mapped[Optional[str]] = mapped_column(ForeignKey("employees.employee_id", ondelete="SET NULL"), nullable=True, index=True)
    candidate_employee_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    identity_status: Mapped[str] = mapped_column(String(12), default="unknown")   # tracked|confirmed|uncertain|unknown
    identity_source: Mapped[Optional[str]] = mapped_column(String(12), nullable=True)  # bytetrack|face|seat
    identity_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    track_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    activity_type: Mapped[str] = mapped_column(String(32), index=True)
    # WORKSTATION_DEPARTURE | INTERACTION | GROUP_DISCUSSION | STANDING_PHONE_USAGE
    department_group: Mapped[Optional[str]] = mapped_column(String(8), nullable=True)
    is_violation: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(8), default="open")                # open|closed
    start_time: Mapped[datetime] = mapped_column(DateTime)
    end_time: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    trigger_time: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    timestamp_mode: Mapped[str] = mapped_column(String(20), default="verified_camera")
    video_start_s: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    video_end_s: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    video_trigger_s: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    duration_s: Mapped[float] = mapped_column(Float, default=0.0)
    excess_s: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    report_date: Mapped[date] = mapped_column(Date, index=True)
    session: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)     # morning|afternoon
    bbox: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    original_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    annotated_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    face_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    face_enhanced_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    face_enhancement: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    face_enhancement_ai: Mapped[bool] = mapped_column(Boolean, default=False)
    face_status: Mapped[str] = mapped_column(String(12), default="unavailable")   # available|low_quality|unavailable
    face_quality: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    face_quality_detail: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    face_source: Mapped[Optional[str]] = mapped_column(String(24), nullable=True)  # event_window|recent_track
    face_time: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    frame_quality: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)

    employee: Mapped[Optional[Employee]] = relationship()
    images: Mapped[list["CCTVImage"]] = relationship(back_populates="activity", cascade="all, delete-orphan")

    __table_args__ = (Index("ix_activities_date_emp", "report_date", "employee_id"),)


class ImageBlob(Base):
    __tablename__ = "image_blobs"
    sha256: Mapped[str] = mapped_column(String(64), primary_key=True)
    image_data: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class CCTVImage(Base):
    __tablename__ = "cctv_images"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    activity_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("activities.id", ondelete="CASCADE"), nullable=True
    )
    recognition_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("employee_recognitions.id", ondelete="CASCADE"), nullable=True
    )
    job_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("video_jobs.id", ondelete="SET NULL"), nullable=True, index=True
    )
    employee_id: Mapped[Optional[str]] = mapped_column(
        ForeignKey("employees.employee_id", ondelete="SET NULL"), nullable=True, index=True
    )
    image_type: Mapped[str] = mapped_column(String(24), nullable=False)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(64), nullable=False)
    captured_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    sha256: Mapped[str] = mapped_column(ForeignKey("image_blobs.sha256", ondelete="RESTRICT"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)

    activity: Mapped[Optional[Activity]] = relationship(back_populates="images")
    recognition: Mapped[Optional[EmployeeRecognition]] = relationship()

    __table_args__ = (
        CheckConstraint(
            "(activity_id IS NOT NULL AND recognition_id IS NULL) OR "
            "(activity_id IS NULL AND recognition_id IS NOT NULL)",
            name="ck_cctv_images_single_owner",
        ),
        UniqueConstraint("activity_id", "image_type", name="uq_cctv_images_activity_type"),
        UniqueConstraint("recognition_id", "image_type", name="uq_cctv_images_recognition_type"),
    )


class UnlinkedCCTVImage(Base):
    __tablename__ = "unlinked_cctv_images"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_path: Mapped[str] = mapped_column(String(1024), nullable=False, unique=True)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(64), nullable=False)
    image_type: Mapped[str] = mapped_column(String(24), nullable=False)
    captured_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    sha256: Mapped[str] = mapped_column(ForeignKey("image_blobs.sha256", ondelete="RESTRICT"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class ImageStorageMigration(Base):
    __tablename__ = "image_storage_migrations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    finished_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    migrated_images: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    unlinked_images: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    already_present: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    missing_files: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_insertions: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    verification_failures: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    storage_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)


class BreakSummary(Base):
    __tablename__ = "break_summaries"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    report_date: Mapped[date] = mapped_column(Date)
    employee_id: Mapped[str] = mapped_column(ForeignKey("employees.employee_id", ondelete="CASCADE"))
    session: Mapped[str] = mapped_column(String(10))
    allowed_s: Mapped[float] = mapped_column(Float)
    taken_s: Mapped[float] = mapped_column(Float)
    excess_s: Mapped[float] = mapped_column(Float)
    __table_args__ = (UniqueConstraint("report_date", "employee_id", "session", name="uq_break_day_emp_session"),)


class DailyReport(Base):
    __tablename__ = "daily_reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    report_date: Mapped[date] = mapped_column(Date, unique=True)
    generated_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    summary: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    pdf_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    xlsx_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)


_engine = None
_SessionLocal = None


def get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        url = settings.database_url
        kw: dict[str, Any] = {"pool_pre_ping": True, "future": True}
        if url.startswith("sqlite"):
            kw["connect_args"] = {"check_same_thread": False, "timeout": 30}
        else:
            kw.update(pool_size=5, max_overflow=5)
        _engine = create_engine(url, **kw)
        if url.startswith("sqlite"):
            @event.listens_for(_engine, "connect")
            def _fk(dbapi_con, _):  # pragma: no cover
                dbapi_con.execute("PRAGMA foreign_keys=ON")
        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False, future=True)
    return _engine


def reset_engine() -> None:
    """Used by tests / worker processes after settings change."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None


def SessionLocal():
    get_engine()
    return _SessionLocal()


def init_schema() -> None:
    engine = get_engine()
    if engine.dialect.name == "postgresql" and not inspect(engine).has_table("cctv_images"):
        raise RuntimeError(
            "The existing PostgreSQL database needs a verified backup and image-storage migration. "
            "Run scripts/migrate_cctv_images.py before starting the application."
        )
    Base.metadata.create_all(engine)
    migrations = {
        "job_videos": {
            "processed_path": "VARCHAR(1024)",
            "source_start_offset_s": "FLOAT NOT NULL DEFAULT 0",
            "timestamp_verification": "JSON",
            "recording_date": "DATE",
            "recording_date_source": "VARCHAR(16)",
        },
        "employee_faces": {"embedding_model": "VARCHAR(64)"},
        "activities": {
            "timestamp_mode": "VARCHAR(20) NOT NULL DEFAULT 'verified_camera'",
            "video_start_s": "FLOAT",
            "video_end_s": "FLOAT",
            "video_trigger_s": "FLOAT",
        },
        "video_jobs": {
            "video_date": "DATE",
            "floor": "VARCHAR(32)",
            "video_remarks": "TEXT",
        },
    }
    import logging
    for table, columns in migrations.items():
        existing = {column["name"] for column in inspect(engine).get_columns(table)}
        for column, sql_type in columns.items():
            if column not in existing:
                try:
                    with engine.begin() as connection:
                        if engine.dialect.name == "postgresql":
                            connection.execute(text(
                                f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {sql_type}"
                            ))
                        else:
                            connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}"))
                except Exception as exc:
                    # Production DBs may own tables as a different role (e.g. postgres).
                    logging.getLogger("db").error(
                        "Could not add %s.%s (%s). Run scripts/add_video_job_metadata_columns.sql "
                        "as the table owner if this is video_jobs metadata.",
                        table, column, exc,
                    )
                    if table == "video_jobs" and column in ("video_date", "floor", "video_remarks"):
                        raise RuntimeError(
                            f"Missing column {table}.{column}. Connect as the PostgreSQL owner and run "
                            "scripts/add_video_job_metadata_columns.sql (transfers ownership to cctv "
                            "and adds video_date, floor, video_remarks)."
                        ) from exc
                    raise

    from .video.timeparse import parse_recording_date_from_name

    with SessionLocal() as db:
        videos = db.query(JobVideo).filter(JobVideo.recording_date.is_(None)).all()
        for video in videos:
            if video.time_source in ("overlay", "metadata") and video.start_time:
                video.recording_date = video.start_time.date()
                video.recording_date_source = video.time_source
            elif video.time_source == "override" and video.start_time:
                video.recording_date = video.start_time.date()
                video.recording_date_source = "manual"
            else:
                recording_date = parse_recording_date_from_name(video.path)
                if recording_date:
                    video.recording_date = recording_date
                    video.recording_date_source = "filename"
        db.commit()
