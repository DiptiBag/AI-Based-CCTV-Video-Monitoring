# AI CCTV Employee Activity Monitoring System

Reads CCTV recordings **directly from disk or uploaded chunks**, uses YOLO and ByteTrack, and records only standing
one-to-one and group conversation events. Activity evidence uses the original frame and a red box;
the dashboard and daily PDF/Excel reports are database-backed. Verified camera time is preferred; configurable video-relative
time is available when camera time cannot be verified.

Python · FastAPI · PostgreSQL · OpenCV · YOLO (pose) + ByteTrack · ReportLab · OpenPyXL

---------------------------------------------------------------------------------------------------

## 1. Architecture

```
 hard-disk recordings ──► video/reader.py  (OpenCV, ffmpeg-pipe fallback, sampled, seekable, streaming)
                               │ one frame at a time (RAM independent of file size)
                               ▼
 vision/quality.py   frame quality (brightness, contrast, sharpness, noise, haze)
 vision/enhance.py   enhancement profile ONLY if needed (CLAHE, gamma, denoise, dehaze) -> detector copy only
                               ▼
 vision/persons.py   YOLO-pose + ByteTrack  ─► person boxes, 17 keypoints, stable track ids
 vision/posture.py   standing / sitting (keypoint geometry + per-person height baseline + smoothing)
                               ▼
 analytics/engine.py   duration-aware state machine: STANDING_LONG, MOVEMENT, WORKSTATION_DEPARTURE, STANDING_PHONE_USAGE,
                       INTERACTION, GROUP_DISCUSSION (the latter two need classifier input)
 analytics/schedule.py 09:30-18:30, lunch 13:30-14:00 ignored, morning/afternoon sessions
 pipeline/processor.py evidence: original frame + red-box copy + temporary track ID / employee recognition ─► PostgreSQL
 pipeline/store.py     evidence storage and video reprocessing cleanup
                               ▼
 reports/ (ReportLab + OpenPyXL)   ·   api/ (FastAPI)   ·   frontend/ (dark dashboard)
```

Jobs run in **separate OS processes** (`pipeline/jobs.py` + `pipeline/worker.py`): a crashing codec or an out-of-memory
condition cannot take the API down; jobs are checkpointed, retried and resumed.

### Roadmap -> code map

| Phase | Delivered in |
|---|---|
| 1 Basic service: OpenCV, CLAHE, noise reduction, frame extraction, FastAPI, quality assessment | `video/reader.py`, `vision/enhance.py`, `vision/quality.py`, `api/` |
| 2 Intelligent processing: person detection, ByteTrack, posture, workstation rules, and FI-0901 face recognition | `vision/persons.py`, `vision/faces.py`, `pipeline/identity.py`, `pipeline/processor.py` |
| 3 AI enhancement: ONNX Runtime, DehazeFormer, optional Real-ESRGAN, only when necessary, identity preserved | `vision/onnx_models.py`, `vision/enhance.py` (classical dark-channel dehaze if no ONNX model) |
| 4 Production: job queue, monitoring, auth, resource limits, benchmark, logging, recovery | `pipeline/jobs.py`, `pipeline/worker.py`, `auth.py`, `scripts/benchmark.py`, `logging_setup.py` |

---------------------------------------------------------------------------------------------------

## 2. Installation

Requirements: Python 3.10-3.13, PostgreSQL 14+, (recommended) an NVIDIA GPU. CPU-only works but is slow.

```bash
cd cctv_monitor
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
# GPU machines: install the CUDA build of torch FIRST (https://pytorch.org), and onnxruntime-gpu
pip install -r requirements.txt

cp .env.example .env            # Windows: copy .env.example .env   -> edit it (see §3)

docker compose up -d postgres   # or use your own PostgreSQL; create DB "cctv_monitor" and user "cctv"
python scripts/setup_db.py      # applies db/schema.sql, creates the admin user, loads 12 sample employees
python scripts/download_models.py --yolo --faces
python run.py                   # http://127.0.0.1:8000   (login = ADMIN_USER / ADMIN_PASSWORD from .env)
```

### Minimum `.env` edits
* `DATABASE_URL` - your PostgreSQL URL.
* `VIDEO_ROOTS` - additional folders that hold recordings, separated by `;` (e.g. `D:\CCTV;E:\Archive`). `C:\CCTV` is allowed by default for direct disk browsing; set `CCTV_DIR` to change it.
* `UPLOAD_STAGING_DIR` - writable application-managed storage for upload sessions, source files, and rebuilt chunks. Defaults to `DATA_DIR\upload_staging`; set it to a volume with enough free space for large uploads.
* `ADMIN_PASSWORD`, `SECRET_KEY` - change both.
* `DEVICE=0` for the first CUDA GPU.

---------------------------------------------------------------------------------------------------

## 3. Setting up for real use (important - read this)

### 3.1 Recording start time
Activity timing prefers (1) a visible CCTV timestamp overlay (OCR) or (2) reliable embedded recording metadata.
Filename timestamps, manually supplied times, computer file modification time and upload time are never used as camera
time. Behaviour flags require verified CCTV date/time from the footage. `ALLOW_VIDEO_RELATIVE_TIME` defaults to `false`,
so analysis and chunking refuse videos when overlay OCR and embedded metadata cannot supply a reliable clock. Setting it
to `true` is an emergency diagnostic escape only (events then use labeled `Video Time HH:MM:SS` and are excluded from
calendar-based daily reports). The Process page and evidence labels distinguish verified CCTV time from any relative
timeline.
`CHUNK_DURATION_S` controls automatic chunk duration (default 300 seconds). Browser uploads stream into
`UPLOAD_STAGING_DIR`, independently of the selected source drive or folder. Uploaded originals and directly selected
disk recordings are split through FFmpeg and validated before processing. Chunk manifests preserve source offsets and
timestamp mode. Explicitly selected files are content-probed by FFmpeg, including files with nonstandard extensions.
Disk browsing remains restricted to configured `VIDEO_ROOTS`, `CCTV_DIR`, and generated upload chunks.
Browser uploads use resumable disk-backed parts (`UPLOAD_PART_SIZE_MB`, default 64 MB; 1-512 MB), and reselecting the
same files in the same browser can resume an interrupted transfer. State updates use atomic replacement and per-session
thread/process locking. Select removable-drive files with the browser file picker and keep the drive connected until the
transfer completes; after a disconnect, reconnect it and reselect the same files to resume. There is no application-level
total-size limit; actual capacity depends on available staging storage and any reverse-proxy/server request limits.
Large-file and external-drive scale should be validated on the deployment hardware
before production use.
The camera id comes from `CAMERA_ID_REGEX` (default finds `CAM01`, `Camera 3`, `ch02`) or the parent folder name.
Consecutive files of one camera (gap <= 15 s) are treated as one continuous recording, so a 12-minute stand split over two
files is still one event.

### 3.2 Employee face recognition
The worker loads InsightFace `buffalo_l` embeddings for all active employees registered in `employee_faces`, including
reference images enrolled through the employee registration page. It also retains the configured FI-0901 reference-photo
bootstrap. The model pack is downloaded on first use into `models/insightface/models/buffalo_l`; cached photos and
embeddings are reused. A face match is attached to an activity only after the configured vote, similarity, and margin
checks; otherwise the employee remains Unknown.

Recognition requires visible, usable faces and two consistent face matches; body detection alone never assigns an employee
identity. A confirmed match is annotated in red with employee details, ByteTrack ID, and confidence. The two-minute target
is evaluated against video timestamps from first tracked visibility to first confirmed recognition.

### 3.3 Temporary person IDs and movement
People without a confident face match remain Unknown with a temporary ByteTrack label such as `Person 1`. Continuous
standing and tracked movement are evaluated independently; a workstation departure additionally requires a configured
camera-matched workstation zone.

### 3.4 Workstation zones (needed for departures)
Workstation presence is judged against configured polygons. They are used only as spatial zones, not to identify an
employee. The video camera ID must match the zone's configured camera ID. Draw real zones on a frame of your camera:

```bash
python scripts/seat_calibrator.py "D:\CCTV\CAM-01_20261126_100000.mp4" EMP001 EMP002 EMP003 --t 600
```
Draw each zone around the workstation area (the body anchor used for the test is the box centre, 60% down). Without
a camera-matched zone, person tracking continues, but workstation departures cannot be evaluated.

### 3.5 Departments
C2C = HR, Resale, Operations, Filing, Escalation (`C2C_DEPARTMENTS`). **Everything else (FIC, ...) is Dialer.**
Sample employees (`data/employees_sample.csv`) are fictional; MySQL sync will later write into the same `employees` table.

---------------------------------------------------------------------------------------------------

## 4. Rules as implemented

| Rule | Applies to | Logic |
|---|---|---|
| Continuous standing | tracked person classified as standing rather than sitting | Strictly more than 120 CCTV-clock seconds; seated posture does not satisfy this rule. |
| Walking / movement | tracked person whose standing-person box moves between sampled frames | Strictly more than 120 CCTV-clock seconds, allowing only brief observation gaps. |
| Workstation departure | tracked person with a camera-matched workstation | Person must be observed away for strictly more than 120 CCTV-clock seconds. Evidence is captured at threshold crossing; end time is the observed return time (or last reliable observation when tracking ends). |
| Standing phone usage | tracked standing person | The visual phone detector must continuously confirm phone use for strictly more than 120 CCTV-clock seconds. |
| Interaction / Group Discussion | tracked standing participants | A pose-based classifier requires stationary participants, conversational distance and mutual orientation across sampled frames; qualifying duration is inclusive at 120 CCTV-clock seconds. Conversation evaluation covers the full video, including lunch and off-hours. |
| Lunch 13:30-14:00 | legacy scheduled rules | Activity evaluation is disabled. Active episodes are closed at the boundary and never span lunch. |
| Working hours 09:30-18:30 | legacy scheduled rules | Activity evaluation is disabled outside working hours. |

Interaction and group discussion are the only activity types enabled for new jobs. The pose-based conversation classifier
requires standing, stationary participants, conversational distance and mutual orientation across sampled frames; it is
not proof that people are speaking, and events without pose evidence are rejected. Legacy person-observation, seated,
walking, workstation and break records remain in storage but are excluded from conversation results, activity views
and report event lists. The legacy break-recompute API returns HTTP 410.

### Temporary identity and continuity
* Person observations are internal tracking state, not persisted as activity events. A database event is created only
  when a qualifying rule crosses its threshold.
* Unidentified people are marked Unknown and displayed with their `Person N` tracking ID; when a detector result has no
  ByteTrack ID, short-term box overlap supplies a `Person U<N>` fallback rather than dropping the detected person.
* Tracking state is retained across contiguous chunks of the same camera. Long gaps, tracker resets, and different cameras can produce new IDs; IDs are temporary and can switch after occlusion.
* Workstation polygons establish only whether a tracked person is at or away from a zone. They do not assign an employee name or ID.

### Evidence policy
For each posture-confirmed standing track, the pipeline keeps a bounded window of full-resolution JPEG samples. Seated
tracks do not enter face/evidence capture or recognition-evidence writing. At threshold crossing, it
chooses the highest-scored sample from the event interval using frame quality, pose visibility, detector confidence and
frame-edge clipping, then saves that unannotated frame and an annotated evidence copy. The annotation shows red box(es),
identity when known (otherwise a temporary tracking ID), activity, camera timestamp and duration. The application does not
currently encode a complete processed-video file by default; optional rendering draws alert boxes only during qualifying
episodes.

Legacy evidence JPEGs use `<id>_original.jpg`, `<id>_annotated.jpg`, `<id>_face.jpg`, and (when present)
`<id>_face_enh.jpg` names under `data/evidence/<date>/<camera>/`. New original, annotated, face-crop, and recognition
images are stored as PostgreSQL `BYTEA` in `image_blobs`; `cctv_images` contains their activity/recognition links and metadata.
Dashboard and report retrieval reads these database blobs, not the legacy filesystem paths.

To migrate legacy evidence on an existing database, run `python scripts/migrate_cctv_images.py`. The command first
creates and validates a custom-format `pg_dump` under `DATA_DIR/backups`, then migrates linked images and preserves
unlinked JPEGs in `unlinked_cctv_images` without inventing an activity or capture timestamp. It never removes the
source JPEGs or reprocesses videos. Run `python scripts/migrate_cctv_images.py --verify-only` to recheck links,
blob hashes/readability, unlinked-file records, and PostgreSQL storage sizes. A successful migration requires resolving
any reported missing files or failed insertions.
Uploads are streamed to `UPLOAD_STAGING_DIR`, then split with FFmpeg and validated into configurable chunks (five minutes by
default) in `UPLOAD_STAGING_DIR\chunks_rebuilt`; the upload flow queues them automatically. Directly selected disk recordings
are also split and validated before the job is registered. Existing manifest-backed chunks are reused without
rechunking. Chunking and inference operate on disk/streamed frames rather than loading complete videos into RAM.
If annotated output is requested, red alert boxes are drawn only while a qualifying episode is active; ordinary seated
or unqualified detections are not rendered as red alerts. Retrying a video clears only that video's prior output in the
same job; records, evidence and processed videos belonging to earlier jobs remain intact.

---------------------------------------------------------------------------------------------------

## 5. Using the dashboard
* **Process videos** - browse `VIDEO_ROOTS` or `C:\CCTV`, tick files or add a whole folder (recursive), or upload source recordings. Original files are automatically split into validated five-minute chunks; uploaded chunks are queued automatically, while disk selections are queued after preparation. Jobs sample conversations at no less than 2 FPS; an explicit per-job `sample_fps` can raise, but not lower, that rate. Manifest-backed chunk selections must include every chunk. A job video is marked done only after sampled start-to-end coverage and sampling gaps are verified. Progress, current chunk, processed duration, measured sampled-frame FPS, source-time rate, camera/video time, estimated remaining time, per-file status, log tail, cancel and retry/resume are shown live.
* **Detections** - standing one-to-one/group conversation events only; filters and cards show their evidence, identity or Unknown, temporary IDs, CCTV times
  and durations.
* **Activity log** - conversation-only date, employee/person, and camera filters; displays start/end, duration, detection confidence, identity status,
  threshold timestamp and evidence reference.
* **Daily reports** - date-filtered employee/person conversation summaries across jobs, evidence, and verified-time video/chunk
  status and failure details, with HTML, PDF and Excel downloads. Video-relative events remain excluded from calendar-date reports.
* **Dashboard** - day overview.

REST API docs: `http://127.0.0.1:8000/docs` (log in first; session cookie).

Handling 100-150 GB: recordings are split/validated sequentially by FFmpeg before inference; each chunk is decoded one
frame at a time, and memory use does not scale with source-file size. Jobs default to at least 2 FPS sampling to improve
temporal coverage of brief interactions. Conversation analysis scans lunch and off-hours as well as work hours so a
qualifying discussion anywhere in the uploaded video is included. Memory is capped by a watchdog
(`WORKER_RAM_LIMIT_MB` -> the worker restarts from its last checkpoint). Throughput
depends on hardware; measure it with `python scripts/benchmark.py <video>` (results in `data/benchmarks/`). Activity
durations and timestamps use source-video positions, so sampling frequency does not alter elapsed camera time. A
60-frame ByteTrack buffer is retained.

If an MP4 chunk reports a missing `moov` atom, that file is incomplete and cannot be decoded by a different backend.
Regenerate chunks from the original recording into a separate folder (the script validates chunks before publishing
them and refuses to overwrite existing files), then submit the new folder as a new processing job:

```powershell
python video_chunker.py --source "C:\CCTV\demo_video_30min.mp4" --output "C:\CCTV\chunks_rebuilt" --duration 300
```

Chunk generation requires a timestamp verified from the camera overlay or embedded recording metadata
(`ALLOW_VIDEO_RELATIVE_TIME=false` by default). If neither exists, chunking fails instead of inventing a timeline.
Filename and `--start-time` values are never used as camera time. Computer file modification and upload times are never used.
The dashboard reports the original failed job as failed; reprocessing the regenerated chunks creates a separate job.
To regenerate only the second five-minute segment, add `--start-offset 300 --end-offset 600`.

---------------------------------------------------------------------------------------------------

## 6. Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```
The suite (SQLite, no GPU or model files needed) covers: video reading across AVI/MP4/MKV/MOV + ffmpeg fallback, seeking and
resume, upload and path-security, timestamp parsing, strict 119/120/121-second boundaries, lunch exclusion, phone and
standing gates, observed workstation return, no raw person-event persistence, the REST API and PDF/Excel output.
The neural detector is replaced by a scripted fake in the end-to-end test; the real models are exercised only on your machine
(see §7). Quick manual check with real models:

1. `python scripts/setup_db.py` and draw workstation zones for the camera being tested. The worker enrolls the configured FI-0901 reference photos when it starts.
2. Put a recording with a readable camera overlay or embedded recording timestamp into a `VIDEO_ROOTS` folder.
3. Process it, open *Detections*, and compare the red-box frames with the original video at the reported times.
4. Run `python scripts/benchmark.py <video>`.

---------------------------------------------------------------------------------------------------

## 7. Honest limitations and required configuration

* **Person identity.** Face recognition depends on active employee reference embeddings and can fail when faces are small, occluded, or poorly lit; unconfident matches remain Unknown with a temporary ByteTrack ID. IDs can split or be reused after long gaps, tracker resets, or camera changes.
* **Standing vs sitting is heuristic.** Desks hide legs and cameras look down, so it combines keypoint geometry, each person's own seated height and temporal smoothing (`vision/posture.py`). Thresholds (`raw_posture`) need calibration per camera. Expect false positives/negatives on poor angles - evidence frames exist so a human can verify every flag.
* **Work-time and break totals** are not current qualifying activity types. Legacy summaries may remain in historical database rows but are excluded from current event views.
* **Workstation departures require calibrated, camera-matched zones.** A generic or mismatched camera ID prevents departure evaluation. Departures begin only when the tracked person is visibly outside their zone, reducing false events from missed detections.
* **Activity classification.** Conversation events use standing posture, proximity and mutual orientation from pose landmarks with temporal smoothing. Visual posture cannot establish speech with certainty; review evidence when interpreting results.
* **Current-change footage validation.** No new CCTV clip was available in this task, so the two-minute event behavior, false positives for seated workers, face-to-event matching, and rendered alert boxes still require validation against representative real footage. The existing historical six-minute YOLO + ByteTrack run established person inference and timestamp OCR on that specific segment only; it did not validate event classification. The measured source-time rate in that prior run was 0.73× real time, so 2× processing was **not achieved**.
* **DehazeFormer / Real-ESRGAN** ONNX files are not distributed by their authors - export them yourself (`models/README.md`). Without DehazeFormer a classical dehazing fallback is used. Evidence frames are never enhanced.
* **Licences**: Ultralytics YOLO is AGPL-3.0 (commercial licence available); review InsightFace, DehazeFormer and Real-ESRGAN licences before deployment.
* **Privacy/legal**: employee monitoring is regulated (consent, notice, retention). Restrict access, set retention for `data/evidence`, and treat every flag as a lead for human review, not a verdict.
* **Not included (by request)**: MySQL employee sync. Annotated names are transliterated to ASCII on the image (the dashboard and reports show full names).
* Name text drawn on images uses OpenCV's font (ASCII only).

## 8. Troubleshooting
* *"Missing models"* banner -> run `python scripts/download_models.py --yolo`.
* *Files not opening* -> check the Process page's "Format" column; `READER_BACKEND=ffmpeg` forces the ffmpeg pipe (install ffmpeg for hardware decoding).
* *No workstation events but video processed* -> check the start time source (must put the recording inside 09:30-18:30) and confirm the video camera ID exactly matches a configured workstation zone. Job log tail is on the Process page; full logs in `data/logs/`.
* *Worker keeps restarting* -> raise `WORKER_RAM_LIMIT_MB` or lower `YOLO_IMGSZ`.
