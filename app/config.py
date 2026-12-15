"""Central configuration. Every value can be overridden from the environment / .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _s(name: str, default: str = "") -> str:
    v = os.environ.get(name)
    return default if v is None else v.strip()


def _i(name: str, default: int) -> int:
    try:
        return int(_s(name, str(default)))
    except ValueError:
        return default


def _f(name: str, default: float) -> float:
    try:
        return float(_s(name, str(default)))
    except ValueError:
        return default


def _b(name: str, default: bool) -> bool:
    return _s(name, "true" if default else "false").lower() in ("1", "true", "yes", "on")


def _t(name: str, default: str) -> time:
    h, m = _s(name, default).split(":")[:2]
    return time(int(h), int(m))


def _path(name: str, default: str) -> Path:
    p = Path(_s(name, default)).expanduser()
    return p if p.is_absolute() else (ROOT / p)


@dataclass
class Settings:
    # ---- storage ----
    database_url: str = ""
    data_dir: Path = ROOT / "data"
    cctv_dir: Path = Path(r"C:\CCTV")
    upload_staging_dir: Path = ROOT / "data" / "upload_staging"
    # Ephemeral chunks + uploaded originals for analysis only (auto-deleted after job ends).
    temp_processing_dir: Path = ROOT / "data" / "temp_processing"
    models_dir: Path = ROOT / "models"
    evidence_dir: Path = ROOT / "data" / "evidence"
    reference_faces_dir: Path = ROOT / "data" / "reference_faces"
    log_dir: Path = ROOT / "data" / "logs"
    benchmark_dir: Path = ROOT / "data" / "benchmarks"

    # ---- video ----
    video_roots: list[Path] = field(default_factory=list)
    video_exts: tuple[str, ...] = (
        ".mp4", ".mkv", ".avi", ".mov", ".m4v", ".ts", ".mts", ".m2ts", ".flv", ".wmv",
        ".webm", ".mpg", ".mpeg", ".3gp", ".dav", ".h264", ".h265", ".264", ".265", ".asf",
        ".mxf", ".f4v", ".ogv", ".ogg", ".vob", ".m2v", ".mpe", ".mpv", ".qt", ".rm", ".rmvb",
        ".dv", ".nut", ".y4m", ".amv", ".divx", ".mod", ".tod",
    )
    sample_fps: float = 0.5
    reader_backend: str = "auto"
    chunk_duration_s: int = 300
    upload_part_size_mb: int = 64
    # Behaviour flags use CCTV wall-clock only. Video-relative fallback is off by default.
    allow_video_relative_time: bool = False
    camera_date_order: str = "dmy"       # numeric overlay dates: dmy (05/12/2026 = 5 Dec) | mdy
    video_display_aspect: str = "auto"   # auto (container SAR / known half-width DVR sizes) | off | e.g. 16:9
    camera_id_regex: str = r"(?i)(cam(?:era)?[ _-]?\d+|ch(?:annel)?[ _-]?\d+)"
    continuity_gap_s: float = 15.0   # consecutive files closer than this are treated as one recording

    # ---- auth ----
    admin_user: str = "admin"
    admin_password: str = "change-me-now"
    secret_key: str = "dev-secret-change-me"
    token_ttl_hours: int = 12
    cookie_secure: bool = False

    # ---- workers ----
    max_concurrent_jobs: int = 1
    worker_ram_limit_mb: int = 6000
    worker_threads: int = 4
    job_max_retries: int = 2
    checkpoint_every_s: float = 30.0

    # ---- models ----
    yolo_pose_model: Path = ROOT / "models" / "yolo11m-pose.pt"
    yolo_det_model: Path = ROOT / "models" / "yolo11m.pt"
    # 640 keeps person/pose accuracy on office CCTV while roughly doubling CPU throughput vs 960.
    yolo_imgsz: int = 640
    yolo_conf: float = 0.35
    device: str = ""
    yolo_backend: str = "auto"           # auto (OpenVINO on CPU when installed) | openvino | torch
    tracker_cfg: Path = ROOT / "config" / "bytetrack_cctv.yaml"
    track_link_enabled: bool = True      # re-link a new ByteTrack ID to the same person's recently lost ID
    track_link_window_s: float = 60.0
    # HSV-histogram Bhattacharyya distance; colour only vetoes clearly different clothing because
    # desk/chair occlusion makes it a weak cue on office CCTV.
    track_link_max_appearance_distance: float = 0.75
    yunet_model: Path = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
    sface_model: Path = ROOT / "models" / "face_recognition_sface_2021dec.onnx"
    enable_dehazeformer: bool = False
    dehazeformer_model: Path = ROOT / "models" / "dehazeformer.onnx"
    dehaze_input_range: str = "-1_1"
    enable_realesrgan: bool = False
    realesrgan_model: Path = ROOT / "models" / "realesrgan_x4.onnx"
    onnx_tile: int = 512
    auto_enhance: bool = True

    # ---- faces ----
    face_match_threshold: float = 0.40   # normalized InsightFace cosine similarity
    face_match_margin: float = 0.05
    min_face_votes: int = 2
    face_min_px: int = 40                # below this width a face is never used for recognition
    face_good_px: int = 64
    face_quality_good: float = 0.62
    face_quality_min: float = 0.40
    seat_identity_enabled: bool = True
    seat_identity_min_s: float = 60.0

    # ---- business rules ----
    work_start: time = time(9, 30)
    work_end: time = time(18, 30)
    lunch_start: time = time(13, 30)
    lunch_end: time = time(14, 0)
    break_allowance_min: int = 15
    standing_limit_s: float = 120.0
    standing_gap_s: float = 20.0
    away_min_s: float = 15.0
    away_return_s: float = 10.0
    phone_min_s: float = 120.0
    phone_gap_s: float = 8.0
    departure_limit_s: float = 120.0
    # Standing-conversation proximity, relative to the people's own box heights (camera-relative).
    conversation_max_distance_heights: float = 2.35
    conversation_min_reach_px: float = 210.0
    conversation_max_vertical_heights: float = 1.15
    conversation_min_height_ratio: float = 0.55
    c2c_departments: tuple[str, ...] = ("HR", "Resale", "Operations", "Filing", "Escalation")
    # Floors offered in Process Videos / Large Video Upload (served to the UI via API).
    job_floors: tuple[str, ...] = ("5th Floor", "8th Floor", "12th Floor")

    @classmethod
    def load(cls) -> "Settings":
        s = cls()
        s.database_url = _s("DATABASE_URL", "postgresql+psycopg2://cctv:cctv@localhost:5432/cctv_monitor")
        s.data_dir = _path("DATA_DIR", "data")
        s.cctv_dir = _path("CCTV_DIR", r"C:\CCTV")
        s.upload_staging_dir = _path("UPLOAD_STAGING_DIR", str(s.data_dir / "upload_staging"))
        s.temp_processing_dir = _path("TEMP_PROCESSING_DIR", str(s.data_dir / "temp_processing"))
        s.models_dir = _path("MODELS_DIR", "models")
        s.evidence_dir = _path("EVIDENCE_DIR", str(s.data_dir / "evidence"))
        s.reference_faces_dir = _path("REFERENCE_FACES_DIR", str(s.data_dir / "reference_faces"))
        s.log_dir = s.data_dir / "logs"
        s.benchmark_dir = s.data_dir / "benchmarks"
        roots = [r.strip() for r in _s("VIDEO_ROOTS", "").split(";") if r.strip()]
        s.video_roots = [Path(r).expanduser() for r in roots]
        s.sample_fps = _f("SAMPLE_FPS", s.sample_fps)
        s.reader_backend = _s("READER_BACKEND", "auto").lower()
        s.chunk_duration_s = max(1, _i("CHUNK_DURATION_S", s.chunk_duration_s))
        s.upload_part_size_mb = min(512, max(1, _i("UPLOAD_PART_SIZE_MB", s.upload_part_size_mb)))
        s.allow_video_relative_time = _b("ALLOW_VIDEO_RELATIVE_TIME", s.allow_video_relative_time)
        s.camera_date_order = _s("CAMERA_DATE_ORDER", s.camera_date_order).lower()
        s.video_display_aspect = _s("VIDEO_DISPLAY_ASPECT", s.video_display_aspect).lower()
        s.camera_id_regex = _s("CAMERA_ID_REGEX", s.camera_id_regex)
        s.admin_user = _s("ADMIN_USER", s.admin_user)
        s.admin_password = _s("ADMIN_PASSWORD", s.admin_password)
        s.secret_key = _s("SECRET_KEY", s.secret_key)
        s.token_ttl_hours = _i("TOKEN_TTL_HOURS", s.token_ttl_hours)
        s.cookie_secure = _b("COOKIE_SECURE", False)
        s.max_concurrent_jobs = max(1, _i("MAX_CONCURRENT_JOBS", 1))
        s.worker_ram_limit_mb = _i("WORKER_RAM_LIMIT_MB", s.worker_ram_limit_mb)
        s.worker_threads = max(1, _i("WORKER_THREADS", s.worker_threads))
        s.job_max_retries = _i("JOB_MAX_RETRIES", s.job_max_retries)
        s.yolo_pose_model = _path("YOLO_POSE_MODEL", str(s.yolo_pose_model))
        s.yolo_det_model = _path("YOLO_DET_MODEL", str(s.yolo_det_model))
        s.yolo_imgsz = _i("YOLO_IMGSZ", s.yolo_imgsz)
        s.yolo_conf = _f("YOLO_CONF", s.yolo_conf)
        s.device = _s("DEVICE", "")
        s.yolo_backend = _s("YOLO_BACKEND", s.yolo_backend).lower()
        s.track_link_enabled = _b("TRACK_LINK_ENABLED", s.track_link_enabled)
        s.track_link_window_s = _f("TRACK_LINK_WINDOW_S", s.track_link_window_s)
        s.track_link_max_appearance_distance = _f(
            "TRACK_LINK_MAX_APPEARANCE_DISTANCE", s.track_link_max_appearance_distance
        )
        s.yunet_model = _path("YUNET_MODEL", str(s.yunet_model))
        s.sface_model = _path("SFACE_MODEL", str(s.sface_model))
        s.enable_dehazeformer = _b("ENABLE_DEHAZEFORMER", False)
        s.dehazeformer_model = _path("DEHAZEFORMER_MODEL", str(s.dehazeformer_model))
        s.dehaze_input_range = _s("DEHAZE_INPUT_RANGE", s.dehaze_input_range)
        s.enable_realesrgan = _b("ENABLE_REALESRGAN", False)
        s.realesrgan_model = _path("REALESRGAN_MODEL", str(s.realesrgan_model))
        s.onnx_tile = _i("ONNX_TILE", s.onnx_tile)
        s.auto_enhance = _b("AUTO_ENHANCE", True)
        s.face_match_threshold = _f("FACE_MATCH_THRESHOLD", s.face_match_threshold)
        s.face_match_margin = _f("FACE_MATCH_MARGIN", s.face_match_margin)
        s.min_face_votes = _i("MIN_FACE_VOTES", s.min_face_votes)
        s.face_min_px = _i("FACE_MIN_PX", s.face_min_px)
        s.face_good_px = _i("FACE_GOOD_PX", s.face_good_px)
        s.face_quality_good = _f("FACE_QUALITY_GOOD", s.face_quality_good)
        s.face_quality_min = _f("FACE_QUALITY_MIN", s.face_quality_min)
        s.seat_identity_enabled = _b("SEAT_IDENTITY_ENABLED", True)
        s.seat_identity_min_s = _f("SEAT_IDENTITY_MIN_S", s.seat_identity_min_s)
        s.work_start = _t("WORK_START", "09:30")
        s.work_end = _t("WORK_END", "18:30")
        s.lunch_start = _t("LUNCH_START", "13:30")
        s.lunch_end = _t("LUNCH_END", "14:00")
        s.break_allowance_min = _i("BREAK_ALLOWANCE_MIN", 15)
        s.standing_limit_s = _f("STANDING_LIMIT_S", s.standing_limit_s)
        s.standing_gap_s = _f("STANDING_GAP_S", s.standing_gap_s)
        s.away_min_s = _f("AWAY_MIN_S", s.away_min_s)
        s.away_return_s = _f("AWAY_RETURN_S", s.away_return_s)
        s.phone_min_s = _f("PHONE_MIN_S", s.phone_min_s)
        s.phone_gap_s = _f("PHONE_GAP_S", s.phone_gap_s)
        s.departure_limit_s = _f("DEPARTURE_LIMIT_S", s.departure_limit_s)
        s.conversation_max_distance_heights = _f(
            "CONVERSATION_MAX_DISTANCE_HEIGHTS", s.conversation_max_distance_heights
        )
        s.conversation_min_reach_px = _f("CONVERSATION_MIN_REACH_PX", s.conversation_min_reach_px)
        s.conversation_max_vertical_heights = _f(
            "CONVERSATION_MAX_VERTICAL_HEIGHTS", s.conversation_max_vertical_heights
        )
        s.conversation_min_height_ratio = _f("CONVERSATION_MIN_HEIGHT_RATIO", s.conversation_min_height_ratio)
        dep = _s("C2C_DEPARTMENTS", ",".join(s.c2c_departments))
        s.c2c_departments = tuple(d.strip() for d in dep.split(",") if d.strip())
        return s

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.upload_staging_dir,
                  self.upload_staging_dir / "chunks_rebuilt",
                  self.temp_processing_dir, self.temp_processing_dir / "chunks",
                  self.temp_processing_dir / "sources",
                  self.evidence_dir, self.log_dir,
                  self.benchmark_dir, self.reference_faces_dir, self.models_dir):
            p.mkdir(parents=True, exist_ok=True)


settings = Settings.load()


def department_group(department: str | None) -> str:
    """C2C = HR, Resale, Operations, Filing, Escalation. Everything else (FIC, ...) is Dialer."""
    d = (department or "").strip().lower()
    return "C2C" if d in {x.lower() for x in settings.c2c_departments} else "DIALER"
