-- PostgreSQL schema for the AI CCTV Employee Activity Monitoring System.
-- Apply with:  python scripts/setup_db.py      (or psql -f db/schema.sql)
-- Kept in sync with app/db.py (SQLAlchemy models).

CREATE TABLE IF NOT EXISTS users (
    id            SERIAL PRIMARY KEY,
    username      VARCHAR(64)  NOT NULL UNIQUE,
    password_hash VARCHAR(256) NOT NULL,
    role          VARCHAR(16)  NOT NULL DEFAULT 'admin'
);

CREATE TABLE IF NOT EXISTS employees (
    employee_id  VARCHAR(32)  PRIMARY KEY,
    name         VARCHAR(128) NOT NULL,
    department   VARCHAR(64)  NOT NULL,
    designation  VARCHAR(64)  NOT NULL DEFAULT '',
    team_leader  VARCHAR(128) NOT NULL DEFAULT '',
    seat_camera  VARCHAR(64),
    seat_polygon JSON,
    active       BOOLEAN      NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS employee_faces (
    id          SERIAL PRIMARY KEY,
    employee_id VARCHAR(32)  NOT NULL REFERENCES employees(employee_id) ON DELETE CASCADE,
    image_path  VARCHAR(512) NOT NULL,
    file_hash   VARCHAR(64)  NOT NULL,
    embedding   BYTEA        NOT NULL,
    embedding_model VARCHAR(64),
    face_px     INTEGER      NOT NULL DEFAULT 0,
    quality     DOUBLE PRECISION NOT NULL DEFAULT 0,
    created_at  TIMESTAMP    NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_employee_faces_emp ON employee_faces(employee_id);
ALTER TABLE employee_faces ADD COLUMN IF NOT EXISTS embedding_model VARCHAR(64);

CREATE TABLE IF NOT EXISTS video_jobs (
    id               SERIAL PRIMARY KEY,
    status           VARCHAR(24) NOT NULL DEFAULT 'queued',
    created_at       TIMESTAMP   NOT NULL DEFAULT NOW(),
    started_at       TIMESTAMP,
    finished_at      TIMESTAMP,
    heartbeat_at     TIMESTAMP,
    progress         DOUBLE PRECISION NOT NULL DEFAULT 0,
    total_videos     INTEGER NOT NULL DEFAULT 0,
    done_videos      INTEGER NOT NULL DEFAULT 0,
    failed_videos    INTEGER NOT NULL DEFAULT 0,
    params           JSON,
    pid              INTEGER,
    cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
    retries          INTEGER NOT NULL DEFAULT 0,
    error            TEXT,
    current_video    VARCHAR(1024),
    fps_actual       DOUBLE PRECISION,
    video_date       DATE,
    floor            VARCHAR(32),
    video_remarks    TEXT
);
CREATE INDEX IF NOT EXISTS ix_video_jobs_status ON video_jobs(status);
CREATE INDEX IF NOT EXISTS ix_video_jobs_video_date ON video_jobs(video_date);
CREATE INDEX IF NOT EXISTS ix_video_jobs_floor ON video_jobs(floor);
ALTER TABLE video_jobs ADD COLUMN IF NOT EXISTS video_date DATE;
ALTER TABLE video_jobs ADD COLUMN IF NOT EXISTS floor VARCHAR(32);
ALTER TABLE video_jobs ADD COLUMN IF NOT EXISTS video_remarks TEXT;

CREATE TABLE IF NOT EXISTS job_videos (
    id               SERIAL PRIMARY KEY,
    job_id           INTEGER NOT NULL REFERENCES video_jobs(id) ON DELETE CASCADE,
    sort_key         INTEGER NOT NULL DEFAULT 0,
    path             VARCHAR(1024) NOT NULL,
    camera_id        VARCHAR(64),
    size_bytes       BIGINT NOT NULL DEFAULT 0,
    start_time       TIMESTAMP,
    time_source      VARCHAR(16),
    timestamp_verification JSON,
    duration_s       DOUBLE PRECISION,
    fps              DOUBLE PRECISION,
    width            INTEGER,
    height           INTEGER,
    backend          VARCHAR(16),
    status           VARCHAR(16) NOT NULL DEFAULT 'pending',
    progress         DOUBLE PRECISION NOT NULL DEFAULT 0,
    resume_s         DOUBLE PRECISION NOT NULL DEFAULT 0,
    frames_processed INTEGER NOT NULL DEFAULT 0,
    checkpoint       JSON,
    processed_path   VARCHAR(1024),
    error            TEXT,
    started_at       TIMESTAMP,
    finished_at      TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ix_job_videos_job ON job_videos(job_id);
ALTER TABLE job_videos ADD COLUMN IF NOT EXISTS processed_path VARCHAR(1024);

CREATE TABLE IF NOT EXISTS employee_recognitions (
    id                    SERIAL PRIMARY KEY,
    job_id                INTEGER NOT NULL REFERENCES video_jobs(id) ON DELETE CASCADE,
    video_path            VARCHAR(1024) NOT NULL,
    camera_id             VARCHAR(64),
    employee_id           VARCHAR(32) NOT NULL REFERENCES employees(employee_id) ON DELETE CASCADE,
    employee_name         VARCHAR(128) NOT NULL,
    designation           VARCHAR(128) NOT NULL,
    department            VARCHAR(64) NOT NULL,
    tracking_id           INTEGER NOT NULL,
    first_seen            TIMESTAMP NOT NULL,
    recognized_at         TIMESTAMP NOT NULL,
    last_seen             TIMESTAMP NOT NULL,
    visible_duration_s    DOUBLE PRECISION NOT NULL DEFAULT 0,
    movement_duration_s   DOUBLE PRECISION NOT NULL DEFAULT 0,
    recognition_confidence DOUBLE PRECISION NOT NULL,
    within_two_minutes    BOOLEAN NOT NULL,
    activity              VARCHAR(32) NOT NULL DEFAULT 'Stationary',
    evidence_path         VARCHAR(512),
    created_at            TIMESTAMP NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_recognition_job_video_employee_track
        UNIQUE (job_id, video_path, employee_id, tracking_id)
);
CREATE INDEX IF NOT EXISTS ix_employee_recognitions_job ON employee_recognitions(job_id);
CREATE INDEX IF NOT EXISTS ix_employee_recognitions_video ON employee_recognitions(video_path);

CREATE TABLE IF NOT EXISTS activities (
    id                    SERIAL PRIMARY KEY,
    job_id                INTEGER REFERENCES video_jobs(id) ON DELETE SET NULL,
    video_path            VARCHAR(1024),
    camera_id             VARCHAR(64),
    employee_id           VARCHAR(32) REFERENCES employees(employee_id) ON DELETE SET NULL,
    candidate_employee_id VARCHAR(32),
    identity_status       VARCHAR(12) NOT NULL DEFAULT 'unknown',
    identity_source       VARCHAR(12),
    identity_confidence   DOUBLE PRECISION,
    track_id              INTEGER,
    activity_type         VARCHAR(32) NOT NULL,
    department_group      VARCHAR(8),
    is_violation          BOOLEAN NOT NULL DEFAULT FALSE,
    status                VARCHAR(8) NOT NULL DEFAULT 'open',
    start_time            TIMESTAMP NOT NULL,
    end_time              TIMESTAMP,
    trigger_time          TIMESTAMP,
    duration_s            DOUBLE PRECISION NOT NULL DEFAULT 0,
    excess_s              DOUBLE PRECISION,
    report_date           DATE NOT NULL,
    session               VARCHAR(10),
    bbox                  JSON,
    original_path         VARCHAR(512),
    annotated_path        VARCHAR(512),
    face_path             VARCHAR(512),
    face_enhanced_path    VARCHAR(512),
    face_enhancement      VARCHAR(128),
    face_enhancement_ai   BOOLEAN NOT NULL DEFAULT FALSE,
    face_status           VARCHAR(12) NOT NULL DEFAULT 'unavailable',
    face_quality          DOUBLE PRECISION,
    face_quality_detail   JSON,
    face_source           VARCHAR(24),
    face_time             TIMESTAMP,
    frame_quality         JSON,
    notes                 TEXT,
    created_at            TIMESTAMP NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_activities_video     ON activities(video_path);
CREATE INDEX IF NOT EXISTS ix_activities_job       ON activities(job_id);
CREATE INDEX IF NOT EXISTS ix_activities_type      ON activities(activity_type);
CREATE INDEX IF NOT EXISTS ix_activities_date      ON activities(report_date);
CREATE INDEX IF NOT EXISTS ix_activities_emp       ON activities(employee_id);
CREATE INDEX IF NOT EXISTS ix_activities_date_emp  ON activities(report_date, employee_id);

CREATE TABLE IF NOT EXISTS image_blobs (
    sha256      VARCHAR(64) PRIMARY KEY,
    image_data  BYTEA NOT NULL,
    size_bytes  BIGINT NOT NULL,
    created_at  TIMESTAMP NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS cctv_images (
    id             SERIAL PRIMARY KEY,
    activity_id    INTEGER REFERENCES activities(id) ON DELETE CASCADE,
    recognition_id INTEGER REFERENCES employee_recognitions(id) ON DELETE CASCADE,
    job_id         INTEGER REFERENCES video_jobs(id) ON DELETE SET NULL,
    employee_id    VARCHAR(32) REFERENCES employees(employee_id) ON DELETE SET NULL,
    image_type     VARCHAR(24) NOT NULL,
    filename       VARCHAR(512) NOT NULL,
    mime_type      VARCHAR(64) NOT NULL,
    captured_at    TIMESTAMP NOT NULL,
    sha256         VARCHAR(64) NOT NULL REFERENCES image_blobs(sha256) ON DELETE RESTRICT,
    created_at     TIMESTAMP NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_cctv_images_single_owner CHECK (
        (activity_id IS NOT NULL AND recognition_id IS NULL) OR
        (activity_id IS NULL AND recognition_id IS NOT NULL)
    ),
    CONSTRAINT uq_cctv_images_activity_type UNIQUE (activity_id, image_type),
    CONSTRAINT uq_cctv_images_recognition_type UNIQUE (recognition_id, image_type)
);
CREATE INDEX IF NOT EXISTS ix_cctv_images_job ON cctv_images(job_id);
CREATE INDEX IF NOT EXISTS ix_cctv_images_employee ON cctv_images(employee_id);
CREATE INDEX IF NOT EXISTS ix_cctv_images_captured_at ON cctv_images(captured_at);

CREATE TABLE IF NOT EXISTS unlinked_cctv_images (
    id          SERIAL PRIMARY KEY,
    source_path VARCHAR(1024) NOT NULL UNIQUE,
    filename    VARCHAR(512) NOT NULL,
    mime_type   VARCHAR(64) NOT NULL,
    image_type  VARCHAR(24) NOT NULL,
    captured_at TIMESTAMP,
    sha256      VARCHAR(64) NOT NULL REFERENCES image_blobs(sha256) ON DELETE RESTRICT,
    created_at  TIMESTAMP NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS image_storage_migrations (
    id                    SERIAL PRIMARY KEY,
    started_at            TIMESTAMP NOT NULL,
    finished_at           TIMESTAMP NOT NULL,
    migrated_images       INTEGER NOT NULL DEFAULT 0,
    unlinked_images       INTEGER NOT NULL DEFAULT 0,
    already_present       INTEGER NOT NULL DEFAULT 0,
    missing_files         INTEGER NOT NULL DEFAULT 0,
    failed_insertions     INTEGER NOT NULL DEFAULT 0,
    verification_failures INTEGER NOT NULL DEFAULT 0,
    storage_bytes         BIGINT NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS break_summaries (
    id          SERIAL PRIMARY KEY,
    report_date DATE NOT NULL,
    employee_id VARCHAR(32) NOT NULL REFERENCES employees(employee_id) ON DELETE CASCADE,
    session     VARCHAR(10) NOT NULL,
    allowed_s   DOUBLE PRECISION NOT NULL,
    taken_s     DOUBLE PRECISION NOT NULL,
    excess_s    DOUBLE PRECISION NOT NULL,
    CONSTRAINT uq_break_day_emp_session UNIQUE (report_date, employee_id, session)
);

CREATE TABLE IF NOT EXISTS daily_reports (
    id           SERIAL PRIMARY KEY,
    report_date  DATE NOT NULL UNIQUE,
    generated_at TIMESTAMP NOT NULL DEFAULT NOW(),
    summary      JSON,
    pdf_path     VARCHAR(512),
    xlsx_path    VARCHAR(512)
);
