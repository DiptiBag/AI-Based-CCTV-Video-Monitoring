"""Work out *when* a CCTV file starts (needed to apply 9:30-18:30 / lunch / break rules) and which camera it is."""
from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path

from ..config import settings

VIDEO_RELATIVE_EPOCH = datetime(1970, 1, 1)


def format_video_time(offset_s: float | None) -> str | None:
    if offset_s is None:
        return None
    seconds = max(0, int(offset_s))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"Video Time {hours:02d}:{minutes:02d}:{seconds:02d}"


# Ordered from most to least specific. Separators between components are optional.
_PATTERNS = [
    re.compile(r"(?P<Y>20\d{2})[-_.]?(?P<m>[01]\d)[-_.]?(?P<d>[0-3]\d)[T _.\-]?(?P<H>[0-2]\d)[-_.:]?(?P<M>[0-5]\d)[-_.:]?(?P<S>[0-5]\d)"),
    re.compile(r"(?P<d>[0-3]\d)[-_.](?P<m>[01]\d)[-_.](?P<Y>20\d{2})[T _.\-]?(?P<H>[0-2]\d)[-_.:]?(?P<M>[0-5]\d)[-_.:]?(?P<S>[0-5]\d)"),
]


def parse_start_from_name(path: str | Path) -> datetime | None:
    p = Path(path)
    for text in (p.stem, p.parent.name + "_" + p.stem, str(p)):
        for pat in _PATTERNS:
            m = pat.search(text)
            if not m:
                continue
            try:
                return datetime(int(m["Y"]), int(m["m"]), int(m["d"]), int(m["H"]), int(m["M"]), int(m["S"]))
            except ValueError:
                continue
    return None


_DATE_PATTERNS = [
    re.compile(r"(?<!\d)(?P<Y>20\d{2})[-_. ](?P<m>0[1-9]|1[0-2])[-_. ](?P<d>0[1-9]|[12]\d|3[01])(?!\d)"),
    re.compile(r"(?<!\d)(?P<Y>20\d{2})(?P<m>0[1-9]|1[0-2])(?P<d>0[1-9]|[12]\d|3[01])(?!\d)"),
]


def parse_recording_date_from_name(filename: str | Path) -> date | None:
    """Extract a date-only fallback from a filename; this is not a verified camera timestamp."""
    name = Path(filename).name
    for pattern in _DATE_PATTERNS:
        match = pattern.search(name)
        if match:
            try:
                return date(int(match["Y"]), int(match["m"]), int(match["d"]))
            except ValueError:
                continue
    return None


def resolve_start_time(path: str | Path, duration_s: float | None, override: datetime | None = None,
                       metadata_time: datetime | None = None,
                       overlay_time: datetime | None = None) -> tuple[datetime | None, str]:
    """Prefer the camera overlay, then embedded metadata, explicit override, and finally filename."""
    if overlay_time:
        return overlay_time, "overlay"
    if metadata_time:
        return metadata_time, "metadata"
    if override:
        return override, "override"
    t = parse_start_from_name(path)
    if t:
        return t, "filename"
    return None, "missing"


def camera_from_path(path: str | Path, override: str | None = None) -> str:
    if override:
        return override.strip().upper()
    p = Path(path)
    uploaded = False
    try:
        p.resolve().relative_to((settings.data_dir / "video_uploads").resolve())
        uploaded = True
    except ValueError:
        pass
    try:
        rx = re.compile(settings.camera_id_regex)
    except re.error:
        rx = None
    if rx:
        texts = (p.stem,) if uploaded else (p.stem, p.parent.name, str(p.parent))
        for text in texts:
            m = rx.search(text)
            if m:
                g = m.group(1) if m.groups() else m.group(0)
                return re.sub(r"[ _]", "-", g).upper()
    if uploaded:
        return "CAM-UNKNOWN"
    if p.parent.resolve() == settings.cctv_dir.resolve():
        return "CAM-UNKNOWN"
    return (p.parent.name or "CAM-UNKNOWN").upper()
