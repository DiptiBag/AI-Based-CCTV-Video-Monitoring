-- Run once as the PostgreSQL table owner (usually the postgres superuser):
--   "D:\POSTGRESQL\bin\psql.exe" -U postgres -h 127.0.0.1 -d cctv_monitor -f scripts/add_video_job_metadata_columns.sql
--
-- Why: video_jobs is currently owned by "postgres" while the app connects as "cctv",
-- so the app cannot ALTER the table. After this script, cctv owns video_jobs and the
-- new columns exist.

ALTER TABLE video_jobs OWNER TO cctv;
ALTER TABLE video_jobs ADD COLUMN IF NOT EXISTS video_date DATE;
ALTER TABLE video_jobs ADD COLUMN IF NOT EXISTS floor VARCHAR(32);
ALTER TABLE video_jobs ADD COLUMN IF NOT EXISTS video_remarks TEXT;
CREATE INDEX IF NOT EXISTS ix_video_jobs_video_date ON video_jobs(video_date);
CREATE INDEX IF NOT EXISTS ix_video_jobs_floor ON video_jobs(floor);
