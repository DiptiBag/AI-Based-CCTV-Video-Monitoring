"""Extract and verify the recording clock shown in CCTV frames."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from statistics import median
from typing import Any, Callable

import cv2
import numpy as np

from .reader import FFmpegPipeReader, VideoReadError, open_video

_ENGINE: Any = None
_EPOCH = datetime(1970, 1, 1)
_SAMPLE_INTERVAL_S = 10.0
_CLOCK_TOLERANCE_S = 1.5
# Frames per sample interval that may be OCR'd when the first frame of that interval is unreadable.
_RETRY_FRAMES_PER_INTERVAL = 12
# Longest stretch (in sample intervals) between readable anchors that is interpolated rather than rejected.
_MAX_UNREADABLE_INTERVALS = 5.0
# A longer unreadable stretch (overlay occluded by a passer-by, glare) is bridged only up to this length,
# and only when the clock on both sides shows exactly the elapsed video time (no jump hidden in the gap).
_MAX_BRIDGED_GAP_S = 360.0
# Displayed clocks tick in whole seconds; sub-hour readings within this agree with the clock model.
_CONSENSUS_TOLERANCE_S = 1.8
# A chunk continues the preceding verified chunk when its first minutes:seconds reading lands this close.
_REFERENCE_TOLERANCE_S = 5.0
# Full-detection OCR reads (better at the hour digits than strip reads) gathered for date/hour voting.
_FULL_READS_FOR_VOTE = 8
# Dense OCR windows at the start and end so begin→end coverage succeeds on difficult overlays.
_EDGE_WINDOW_S = 90.0
_EDGE_STEP_S = 2.0
_DATE_ONLY = re.compile(
    r"(?<!\d)(?:\d{1,2}[./-]\d{1,2}[./-]20\d{2}|20\d{2}[./-]\d{1,2}[./-]\d{1,2}"
    r"|\d{1,2}\s+[A-Za-z]{3}[A-Za-z]*\s+20\d{2}|[A-Za-z]{3}[A-Za-z]*\s+\d{1,2},?\s+20\d{2})(?!\d)"
)

_DMY = re.compile(
    r"(?<!\d)(?P<d>\d{1,2})[./-](?P<m>\d{1,2})[./-](?P<y>20\d{2})"
    r"\s*(?:T|[-\s]+)\s*(?P<h>\d{1,2})[:.](?P<mi>\d{2})[:.](?P<s>\d{2})(?!\d)"
)
_YMD = re.compile(
    r"(?<!\d)(?P<y>20\d{2})[./-](?P<m>\d{1,2})[./-](?P<d>\d{1,2})"
    r"\s*(?:T|[-\s]+)\s*(?P<h>\d{1,2})[:.](?P<mi>\d{2})[:.](?P<s>\d{2})(?!\d)"
)
_MONTHS = {name: index for index, name in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), start=1)}
_TIME = r"(?P<h>\d{1,2})[:.](?P<mi>\d{2})(?:[:.](?P<s>\d{2}))?(?:\s*(?P<ampm>[AaPp][Mm]))?(?!\d)"
# "05-Dec-2026 11:00:20" / "Dec 05, 2026 11:00:20" (with optional weekday prefixes ignored by search).
_DMONY = re.compile(
    r"(?<!\d)(?P<d>\d{1,2})[\s./-]*(?P<mon>[A-Za-z]{3})[A-Za-z]*[\s./-]*(?P<y>20\d{2})\s*(?:T|[-\s]+)\s*" + _TIME
)
_MONDY = re.compile(
    r"(?<![A-Za-z])(?P<mon>[A-Za-z]{3})[A-Za-z]*[\s./-]*(?P<d>\d{1,2}),?[\s./-]*(?P<y>20\d{2})\s*(?:T|[-\s]+)\s*"
    + _TIME
)
# Fixed-width "HH:MM:SS" after a date where OCR turned one separator into a digit ("11500:20").
_DMY_LOOSE = re.compile(
    r"(?<!\d)(?P<d>\d{1,2})[./-](?P<m>\d{1,2})[./-](?P<y>20\d{2})\s+"
    r"(?P<h>\d{2})[:.\d-](?P<mi>\d{2})[:.\d-](?P<s>\d{2})(?!\d)"
)
_YMD_LOOSE = re.compile(
    r"(?<!\d)(?P<y>20\d{2})[./-](?P<m>\d{1,2})[./-](?P<d>\d{1,2})\s+"
    r"(?P<h>\d{2})[:.\d-](?P<mi>\d{2})[:.\d-](?P<s>\d{2})(?!\d)"
)
_CLOCK = re.compile(
    r"(?<!\d)(?P<h>\d{1,3})[:.](?P<mi>\d{2})(?:[:.](?P<s>\d{2}))?(?:\s*(?P<ampm>[AaPp][Mm]))?(?!\d)"
)
_TIME_ONLY = re.compile(
    r"(?<!\d)(?P<h>\d{1,2})[:.](?P<mi>\d{2})(?:[:.](?P<s>\d{2}))?(?:\s*(?P<ampm>[AaPp][Mm]))?(?!\d)"
)
# Date and time split across OCR boxes: "05/12/2026" + "11:00:20".
_DMY_DATE = re.compile(r"(?<!\d)(?P<d>\d{1,2})[./-](?P<m>\d{1,2})[./-](?P<y>20\d{2})(?!\d)")
_YMD_DATE = re.compile(r"(?<!\d)(?P<y>20\d{2})[./-](?P<m>\d{1,2})[./-](?P<d>\d{1,2})(?!\d)")
_OCR_DIGIT_FIXES = str.maketrans({
    "O": "0", "o": "0", "Q": "0", "D": "0",
    "I": "1", "l": "1", "|": "1", "!": "1",
    "Z": "2", "z": "2",
    "S": "5", "s": "5", "$": "5",
    "G": "6", "b": "6",
    "B": "8",
    "g": "9", "q": "9",
})


@dataclass(frozen=True)
class CameraTimestampVerification:
    start_time: datetime | None
    duration_s: float
    sample_interval_s: float
    frames_checked: int
    anchors: tuple[tuple[float, datetime], ...]
    reason: str | None = None
    samples_recognized: int = 0
    ocr_corrections: int = 0
    samples_rejected: int = 0
    date_hour_source: str | None = None

    @property
    def verified(self) -> bool:
        return self.start_time is not None

    def as_dict(self) -> dict:
        return {
            "status": "verified" if self.verified else "unavailable",
            "source": "overlay",
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "duration_s": self.duration_s,
            "sample_interval_s": self.sample_interval_s,
            "frames_checked": self.frames_checked,
            "samples_recognized": self.samples_recognized or len(self.anchors),
            "samples_verified": len(self.anchors),
            "ocr_digit_corrections": self.ocr_corrections,
            "samples_rejected": self.samples_rejected,
            "date_hour_source": self.date_hour_source,
            "first_timestamp": self.anchors[0][1].isoformat() if self.anchors else None,
            "last_timestamp": self.anchors[-1][1].isoformat() if self.anchors else None,
            "anchors": [
                {"video_offset_s": round(position_s, 3), "timestamp": timestamp.isoformat()}
                for position_s, timestamp in self.anchors
            ],
            "reason": self.reason,
        }


def _date_order() -> str:
    from ..config import settings

    order = str(getattr(settings, "camera_date_order", "dmy") or "dmy").lower()
    return order if order in ("dmy", "mdy") else "dmy"


def _from_match(match: re.Match, month_first: bool) -> datetime | None:
    groups = match.groupdict()
    try:
        if groups.get("mon") is not None:
            month = _MONTHS.get(groups["mon"][:3].lower())
            if month is None:
                return None
            day = int(groups["d"])
        else:
            first, second = int(groups["d"]), int(groups["m"])
            day, month = (second, first) if month_first and match.re in (_DMY, _DMY_LOOSE, _DMY_DATE) else (first, second)
        hour = int(groups["h"])
        ampm = (groups.get("ampm") or "").lower()
        if ampm:
            if not 1 <= hour <= 12:
                return None
            hour = hour % 12 + (12 if ampm == "pm" else 0)
        second = int(groups["s"]) if groups.get("s") not in (None, "") else 0
        return datetime(int(groups["y"]), month, day, hour, int(groups["mi"]), second)
    except (TypeError, ValueError):
        return None


def parse_camera_timestamp(text: str) -> datetime | None:
    """Parse a burned-in CCTV date/time line.

    Supported: DD/MM/YYYY or MM/DD/YYYY (``CAMERA_DATE_ORDER``; ``/``, ``-`` or ``.``), YYYY-MM-DD,
    month names ("05-Dec-2026", "Dec 05, 2026"), 24-hour or AM/PM clocks, optional seconds.
    A numeric date is read day-first unless configured month-first.
    """
    normalized = re.sub(r"\s+", " ", text.strip())
    # Some DVRs use underscores or commas as separators in OCR output.
    normalized = normalized.replace("_", "-").replace(",", " ")
    corrected = normalized.translate(_OCR_DIGIT_FIXES)
    month_first = _date_order() == "mdy"
    for patterns in ((_DMY, _YMD, _DMONY, _MONDY), (_DMY_LOOSE, _YMD_LOOSE)):
        for candidate in (normalized, corrected):
            for pattern in patterns:
                for match in pattern.finditer(candidate):
                    parsed = _from_match(match, month_first)
                    if parsed is not None:
                        return parsed
    return None


def _candidate_timestamp_strings(texts: list[str]) -> list[str]:
    """Build OCR text candidates, including date+time glued from separate boxes."""
    cleaned = [re.sub(r"\s+", " ", str(text).strip()) for text in texts if text and str(text).strip()]
    if not cleaned:
        return []
    out = list(cleaned)
    out.append(" ".join(cleaned))
    dates: list[str] = []
    times: list[str] = []
    for text in cleaned:
        fixed = text.translate(_OCR_DIGIT_FIXES)
        has_date = bool(_DATE_ONLY.search(fixed) or _DMY_DATE.search(fixed) or _YMD_DATE.search(fixed))
        has_time = bool(_TIME_ONLY.search(fixed))
        if has_date and not has_time:
            dates.append(text)
        elif has_time and not has_date:
            times.append(text)
    for date_text in dates:
        for time_text in times:
            out.append(f"{date_text} {time_text}")
            out.append(f"{date_text.translate(_OCR_DIGIT_FIXES)} {time_text.translate(_OCR_DIGIT_FIXES)}")
    return out


def _engine():
    global _ENGINE
    if _ENGINE is None:
        try:
            from rapidocr import RapidOCR
        except ImportError as exc:
            raise RuntimeError("CCTV overlay timestamp OCR requires rapidocr") from exc
        _ENGINE = RapidOCR()
    return _ENGINE


def _regions(frame: np.ndarray) -> list[np.ndarray]:
    if frame.ndim < 2:
        return []
    height, width = frame.shape[:2]
    if height < 1 or width < 1:
        return []
    # Slightly taller bands catch small fonts and dual-line overlays on mixed NVR brands.
    top_band = max(1, int(height * 0.28))
    bot_y = max(0, int(height * 0.72))
    left_w = max(1, int(width * 0.62))
    right_x = max(0, int(width * 0.38))
    mid_y = max(0, int(height * 0.36))
    # Prefer every common overlay corner/band used by Hikvision, Dahua, CP Plus, etc.
    return [
        frame[bot_y:, :left_w],          # bottom-left
        frame[bot_y:, right_x:],         # bottom-right
        frame[:top_band, :left_w],       # top-left
        frame[:top_band, right_x:],      # top-right
        frame[bot_y:, :],                # full bottom band
        frame[:top_band, :],             # full top band
        frame[mid_y:mid_y + top_band, :],  # mid band (some NVRs)
        frame,
    ]


def _region_offsets(frame: np.ndarray) -> list[tuple[int, int]]:
    height, width = frame.shape[:2]
    top_band = max(1, int(height * 0.28))
    bot_y = max(0, int(height * 0.72))
    right_x = max(0, int(width * 0.38))
    mid_y = max(0, int(height * 0.36))
    return [
        (0, bot_y),
        (right_x, bot_y),
        (0, 0),
        (right_x, 0),
        (0, bot_y),
        (0, 0),
        (0, mid_y),
        (0, 0),
    ]


def _preprocessed(
    region: np.ndarray, prefer_index: int | None = None,
) -> list[tuple[int, np.ndarray]]:
    """Return (variant_index, image) pairs; cached winners are tried first."""
    height, width = region.shape[:2]
    if not height or not width:
        return []
    scale = min(3.5, max(1.0, 1400.0 / width))
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    resized = cv2.resize(region, size, interpolation=cv2.INTER_CUBIC) if scale > 1 else region
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized
    enhanced = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    strong = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4)).apply(gray)
    sharpened = cv2.filter2D(enhanced, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32))
    # Close thin LED/dot-matrix strokes that CCTV overlays often use.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    closed = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7,
    )
    variants = [
        resized, enhanced, strong, sharpened, closed, binary, cv2.bitwise_not(binary),
        adaptive, cv2.bitwise_not(adaptive),
    ]
    order = list(range(len(variants)))
    if prefer_index is not None and 0 <= prefer_index < len(variants):
        order = [prefer_index] + [index for index in order if index != prefer_index]
    return [(index, variants[index]) for index in order]


def _recognized_texts(result: Any) -> list[str]:
    if result is None:
        return []
    texts = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)
    if texts is None and isinstance(result, tuple) and result:
        result = result[0]
        if result:
            texts = [item[1] for item in result if len(item) > 1]
            scores = [item[2] for item in result if len(item) > 2]
    if not texts:
        return []
    if scores is None:
        scores = [1.0] * len(texts)
    return [
        str(text).strip()
        for text, score in zip(texts, scores)
        if text and (score is None or float(score) >= 0.2)
    ]


def _text_rows(crop: np.ndarray) -> np.ndarray | None:
    """Crop to the rows holding the overlay glyphs (bright text, or dark text on a light band).

    The recogniser rescales its input to a fixed height, so loose vertical padding shrinks the
    glyphs and drops digits; a tight line keeps them legible.
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    min_pixels = max(3, gray.shape[1] // 60)
    for mask in (gray > 200, gray < 45):
        rows = np.where(mask.sum(axis=1) > min_pixels)[0]
        if len(rows) and rows.max() - rows.min() >= 6 and rows.max() - rows.min() < 0.9 * gray.shape[0]:
            return crop[max(0, rows.min() - 3):rows.max() + 4]
    return None


@dataclass
class OverlayStrip:
    """Frame-pixel box of the burned-in date/time line, learned from one full OCR detection pass."""
    box: tuple[int, int, int, int] | None = None
    region: int | None = None   # index into _regions() where the overlay was found; searched first later
    preprocess_index: int | None = None  # winning _preprocessed() variant; tried first on later frames

    def learn(self, result: Any, offset: tuple[int, int], scale: float, shape: tuple[int, ...]) -> None:
        texts = list(getattr(result, "txts", None) or ())
        boxes = getattr(result, "boxes", None)
        if not texts or boxes is None or len(boxes) != len(texts):
            return
        rects = []
        for points in boxes:
            pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
            rects.append((
                offset[0] + pts[:, 0].min() / scale, offset[1] + pts[:, 1].min() / scale,
                offset[0] + pts[:, 0].max() / scale, offset[1] + pts[:, 1].max() / scale,
            ))
        anchor = next(
            (index for index, text in enumerate(texts)
             if _DATE_ONLY.search(str(text).translate(_OCR_DIGIT_FIXES))),
            None,
        )
        if anchor is None:
            return
        ax1, ay1, ax2, ay2 = rects[anchor]
        line_h = max(ay2 - ay1, 1.0)
        line = [
            rect for rect, text in zip(rects, texts)
            if any(ch.isdigit() for ch in str(text))
            and min(rect[3], ay2) - max(rect[1], ay1) >= 0.5 * min(line_h, rect[3] - rect[1])
        ]
        char_w = (ax2 - ax1) / max(len(str(texts[anchor]).strip()), 1)
        # "DD-MM-YYYY HH:MM:SS" is 19 characters; OCR detection may only box part of the time.
        x1 = min(min(rect[0] for rect in line), ax1) - char_w
        x2 = max(max(rect[2] for rect in line), ax1 + 19 * char_w) + char_w
        height, width = shape[:2]
        self.box = (
            max(0, int(x1)), max(0, int(ay1 - 0.25 * line_h)),
            min(width, int(np.ceil(x2))), min(height, int(np.ceil(ay2 + 0.25 * line_h))),
        )

    def read(self, frame: np.ndarray) -> datetime | None:
        """Recognition-only OCR of the learned strip: no text detection, so it is cheap per frame."""
        if self.box is None or frame.ndim < 2:
            return None
        x1, y1, x2, y2 = self.box
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        scale = min(6.0, max(1.0, 72.0 / crop.shape[0]))
        tight = _text_rows(crop)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        enhanced = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray)
        up_linear = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        up_cubic = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        up_enhanced = cv2.resize(enhanced, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        variants = (
            *((tight,) if tight is not None else ()),
            crop,
            enhanced,
            up_linear,
            up_cubic,
            up_enhanced,
        )
        engine = _engine()
        # RapidOCR persists per-call options; restore them so later full-frame passes still detect text.
        previous = (getattr(engine, "use_det", None), getattr(engine, "use_cls", None))
        try:
            for image in variants:
                texts = _recognized_texts(engine(image, use_det=False, use_cls=False))
                for candidate in _candidate_timestamp_strings(texts):
                    parsed = parse_camera_timestamp(candidate)
                    if parsed is not None:
                        return parsed
        finally:
            if hasattr(engine, "update_params"):
                engine.update_params(use_det=previous[0], use_cls=previous[1])
        return None


def timestamp_from_frame(frame: np.ndarray, refine_clock: bool = True,
                         overlay: OverlayStrip | None = None) -> datetime | None:
    """OCR likely overlay regions first, retrying contrast and threshold variants."""
    regions = list(enumerate(_regions(frame)))
    if overlay is not None and overlay.region is not None and overlay.region < len(regions):
        regions.insert(0, regions.pop(overlay.region))
    offsets = _region_offsets(frame)
    prefer = overlay.preprocess_index if overlay is not None else None
    for region_index, region in regions:
        scale = min(3.5, max(1.0, 1400.0 / region.shape[1])) if region.ndim >= 2 and region.shape[1] else 1.0
        for variant_index, image in _preprocessed(region, prefer_index=prefer):
            result = _engine()(image)
            texts = _recognized_texts(result)
            for candidate in _candidate_timestamp_strings(texts):
                parsed = parse_camera_timestamp(candidate)
                if parsed is not None:
                    if overlay is not None:
                        if overlay.box is None:
                            overlay.learn(result, offsets[region_index], scale, frame.shape)
                            overlay.region = region_index
                        overlay.preprocess_index = variant_index
                    if refine_clock:
                        clock_time = _clock_from_frame(frame, parsed)
                        if clock_time is not None:
                            return clock_time
                    return parsed
            # Date found but the clock garbled (thin colons read as digits at detection scale):
            # re-read just that line, tightly cropped, with recognition only.
            if any(_DATE_ONLY.search(text.translate(_OCR_DIGIT_FIXES)) for text in texts):
                strip = overlay if overlay is not None and overlay.box is None else OverlayStrip()
                strip.learn(result, offsets[region_index], scale, frame.shape)
                parsed = strip.read(frame)
                if parsed is not None:
                    strip.region = region_index
                    if overlay is not None and overlay.box is None and strip.box is not None:
                        overlay.box = strip.box
                        overlay.region = region_index
                        overlay.preprocess_index = variant_index
                    return parsed
                strip.box = None
    return None


def _clock_from_frame(frame: np.ndarray, reference: datetime) -> datetime | None:
    height, width = frame.shape[:2]
    crops = [
        (int(width * 0.02), int(width * 0.55), int(height * 0.78)),   # bottom-left
        (int(width * 0.45), int(width * 0.98), int(height * 0.78)),   # bottom-right
        (int(width * 0.02), int(width * 0.55), 0),                    # top-left band
        (int(width * 0.45), int(width * 0.98), 0),                    # top-right band
    ]
    band = max(1, int(height * 0.22))
    for left, right, top in crops:
        bottom = height if top > height * 0.5 else min(height, top + band)
        if bottom <= top or right <= left:
            continue
        crop = frame[top:bottom, left:right]
        if crop.size == 0:
            continue
        enlarged = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY) if enlarged.ndim == 3 else enlarged
        for text in _recognized_texts(_engine()(gray)):
            corrected = text.translate(_OCR_DIGIT_FIXES)
            for match in _CLOCK.finditer(corrected):
                hour_text = match.group("h")
                if len(hour_text) == 3 and hour_text[0] == str(reference.year % 10):
                    hour_text = hour_text[1:]
                if len(hour_text) not in (1, 2):
                    continue
                second = int(match.group("s") or 0)
                hour, minute = int(hour_text), int(match.group("mi"))
                ampm = (match.group("ampm") or "").lower()
                if ampm:
                    if not 1 <= hour <= 12:
                        continue
                    hour = hour % 12 + (12 if ampm == "pm" else 0)
                if hour <= 23 and minute <= 59 and second <= 59:
                    return reference.replace(hour=hour, minute=minute, second=second)
    return None


def _verification_from_samples(
    samples: list[tuple[float, datetime]],
    duration_s: float,
    interval_s: float,
    frames_checked: int,
) -> CameraTimestampVerification:
    samples_recognized = len(samples)
    required = 2 if duration_s <= interval_s * 2 else 3
    if len(samples) < required:
        return CameraTimestampVerification(
            None, duration_s, interval_s, frames_checked, (),
            f"Only {len(samples)} readable timestamp sample(s); at least {required} are needed.",
            len(samples),
        )

    verified_samples = list(samples)
    minimum_verified = max(required, math.ceil(samples_recognized * 0.6))
    changed = True
    while changed and len(verified_samples) > minimum_verified:
        changed = False
        for index in range(1, len(verified_samples) - 1):
            previous_pos, previous_time = verified_samples[index - 1]
            position, timestamp = verified_samples[index]
            next_pos, next_time = verified_samples[index + 1]
            span = next_pos - previous_pos
            if span <= 0:
                continue
            expected = previous_time + timedelta(
                seconds=(next_time - previous_time).total_seconds()
                * (position - previous_pos) / span
            )
            if abs((timestamp - expected).total_seconds()) > max(2.0, interval_s * 0.2):
                verified_samples.pop(index)
                changed = True
                break

    if len(verified_samples) < minimum_verified:
        return CameraTimestampVerification(
            None, duration_s, interval_s, frames_checked, (),
            f"Only {len(verified_samples)} of {samples_recognized} OCR samples are temporally consistent.",
            samples_recognized,
        )

    slopes = [
        (current_time - prior_time).total_seconds() / (current_pos - prior_pos)
        for (prior_pos, prior_time), (current_pos, current_time)
        in zip(verified_samples, verified_samples[1:])
        if current_pos > prior_pos
    ]
    if len(slopes) != len(verified_samples) - 1 or any(slope <= 0 for slope in slopes):
        return CameraTimestampVerification(
            None, duration_s, interval_s, frames_checked, (),
            "The displayed camera clock is not increasing with the video timeline.",
            samples_recognized,
        )
    clock_rate = median(slopes)
    if not 0.75 <= clock_rate <= 1.25:
        return CameraTimestampVerification(
            None, duration_s, interval_s, frames_checked, (),
            f"The displayed camera clock advances at an implausible rate ({clock_rate:.3f}x video time).",
            samples_recognized,
        )
    for (prior_pos, _), (current_pos, _), sample_rate in zip(
        verified_samples, verified_samples[1:], slopes
    ):
        position_delta = current_pos - prior_pos
        if not 0.75 <= sample_rate <= 1.25 or abs(sample_rate - clock_rate) > max(
            0.25, _CLOCK_TOLERANCE_S / position_delta
        ):
            return CameraTimestampVerification(
                None, duration_s, interval_s, frames_checked, (),
                "The displayed camera clock is not continuous with its verified video-time rate.",
                samples_recognized,
            )
        bridged = (
            position_delta <= _MAX_BRIDGED_GAP_S
            and abs(sample_rate - clock_rate) * position_delta
            <= max(_CLOCK_TOLERANCE_S, 0.02 * position_delta)
        )
        if position_delta > interval_s * _MAX_UNREADABLE_INTERVALS and not bridged:
            return CameraTimestampVerification(
                None, duration_s, interval_s, frames_checked, (),
                "Timestamp verification has an excessive unreadable interval.",
                samples_recognized,
            )

    # With many consistent anchors, allow a slightly wider edge gap; dense edge OCR below
    # usually fills begin/end before this check runs.
    boundary_tolerance = max(2.0, interval_s * (2.5 if len(verified_samples) >= 5 else 1.5))
    if (
        verified_samples[0][0] > boundary_tolerance
        or duration_s - verified_samples[-1][0] > boundary_tolerance
    ):
        return CameraTimestampVerification(
            None, duration_s, interval_s, frames_checked, (),
            "Readable timestamp samples do not cover both the beginning and end of the video.",
            samples_recognized,
        )

    first_position, first_timestamp = verified_samples[0]
    start_time = first_timestamp - timedelta(seconds=clock_rate * first_position)
    return CameraTimestampVerification(
        start_time, duration_s, interval_s, frames_checked, tuple(verified_samples),
        samples_recognized=samples_recognized,
    )


def _wrap_hour(seconds: float) -> float:
    """Signed difference folded into [-1800, 1800): minutes/seconds compared modulo one hour."""
    return (seconds + 1800.0) % 3600.0 - 1800.0


@dataclass(frozen=True)
class _Consensus:
    samples: tuple[tuple[float, datetime], ...]
    corrections: int
    rejected: int
    reason: str | None = None
    date_hour_source: str | None = None


def _clock_chain(positions: list[float], sub_hour: list[float]) -> list[int]:
    """Longest run of readings whose minutes:seconds advance plausibly between consecutive members.

    DVR footage drops/duplicates frames, so the displayed clock is only piecewise linear in video time;
    each step may run 0.7x-1.3x video time (plus whole-second rounding). Misread minutes break the run.
    """
    n = len(positions)
    best = [(1, 0.0)] * n
    previous = [-1] * n
    for j in range(n):
        for i in range(j):
            span = positions[j] - positions[i]
            if span <= 0:
                continue
            advance = _wrap_hour(sub_hour[j] - sub_hour[i])
            if not 0.7 * span - _CONSENSUS_TOLERANCE_S <= advance <= 1.3 * span + _CONSENSUS_TOLERANCE_S:
                continue
            candidate = (best[i][0] + 1, best[i][1] - abs(advance - span))
            if candidate > best[j]:
                best[j], previous[j] = candidate, i
    end = max(range(n), key=lambda index: best[index])
    chain = []
    while end >= 0:
        chain.append(end)
        end = previous[end]
    return chain[::-1]


def _consensus_samples(
    samples: list[tuple[float, datetime]],
    full_read_positions: frozenset[float] | set[float] = frozenset(),
    expected_start: datetime | None = None,
) -> _Consensus:
    """Repair OCR digit confusions (e.g. 2026->2086, 14->04/11) by consensus across the whole clip.

    Minutes and seconds are the most legible part of the overlay, so a continuous chain of them selects
    the readings that belong to one camera clock. The date/hour is then taken from the preceding verified
    chunk of the same recording when this chunk's minutes:seconds continue it (``expected_start``),
    otherwise from a strict plurality of verbatim readings (full-detection reads preferred). Ambiguity is
    reported as unverified rather than guessed.
    """
    ordered = sorted(samples)
    if len(ordered) < 2:
        return _Consensus(tuple(ordered), 0, 0)
    positions = [position for position, _ in ordered]
    sub_hour = [timestamp.minute * 60.0 + timestamp.second for _, timestamp in ordered]
    chain = _clock_chain(positions, sub_hour)
    if len(chain) < 2:
        return _Consensus((), 0, len(ordered), "Readable timestamps do not form one continuous camera clock.")
    unwrapped = {chain[0]: sub_hour[chain[0]]}
    for prior, current in zip(chain, chain[1:]):
        unwrapped[current] = unwrapped[prior] + _wrap_hour(sub_hour[current] - sub_hour[prior])
    first = chain[0]

    def hour_base(k: int) -> datetime:
        hours_crossed = math.floor(unwrapped[k] / 3600.0) - math.floor(unwrapped[first] / 3600.0)
        return ordered[k][1].replace(minute=0, second=0, microsecond=0) - timedelta(hours=hours_crossed)

    bases = {k: hour_base(k) for k in chain}
    consensus_base = None
    source = None
    if expected_start is not None:
        expected = expected_start + timedelta(seconds=positions[first])
        expected_sub_hour = expected.minute * 60 + expected.second + expected.microsecond / 1e6
        if abs(_wrap_hour(sub_hour[first] - expected_sub_hour)) <= _REFERENCE_TOLERANCE_S:
            consensus_base = (expected - timedelta(seconds=sub_hour[first]) + timedelta(minutes=30)).replace(
                minute=0, second=0, microsecond=0
            )
            source = "preceding_verified_chunk"
    if consensus_base is None:
        voters = [k for k in chain if positions[k] in full_read_positions]
        if len(voters) < 3:
            voters = chain
        counts: dict[datetime, int] = {}
        for k in voters:
            counts[bases[k]] = counts.get(bases[k], 0) + 1
        ranked = sorted(counts.items(), key=lambda item: -item[1])
        top_count = ranked[0][1]
        if (top_count < max(2, math.ceil(len(voters) * 0.3))
                or (len(ranked) > 1 and ranked[1][1] >= top_count)):
            return _Consensus(
                (), 0, len(ordered),
                "The camera date/hour digits are ambiguous across OCR samples "
                f"({', '.join(f'{base:%Y-%m-%d %H}h x{count}' for base, count in ranked[:3])}).",
            )
        consensus_base, source = ranked[0][0], "overlay_vote"
    corrected = []
    corrections = 0
    for k in chain:
        shift = consensus_base - bases[k]
        if shift:
            corrections += 1
        corrected.append((ordered[k][0], ordered[k][1] + shift))
    return _Consensus(tuple(corrected), corrections, len(ordered) - len(chain), date_hour_source=source)


def _spaced_anchors(samples: tuple[tuple[float, datetime], ...],
                    interval_s: float) -> list[tuple[float, datetime]]:
    """At most one anchor per sample interval so whole-second clock rounding cannot distort segment rates."""
    kept: list[tuple[float, datetime]] = []
    for sample in samples:
        if not kept or sample[0] - kept[-1][0] >= interval_s * 0.8:
            kept.append(sample)
    if samples and kept[-1] != samples[-1]:
        if len(kept) >= 2 and samples[-1][0] - kept[-2][0] >= interval_s * 0.8:
            kept[-1] = samples[-1]
        elif samples[-1][0] - kept[-1][0] >= interval_s * 0.5:
            kept.append(samples[-1])
    return kept


def _read_timestamp_sample(
    frame: np.ndarray,
    *,
    overlay: OverlayStrip,
    clock_refined: bool,
    force_full: bool,
) -> tuple[datetime | None, bool]:
    """Return (timestamp, used_full_detection)."""
    timestamp = None
    if overlay.box is not None and not force_full:
        timestamp = overlay.read(frame)
    if timestamp is None:
        timestamp = timestamp_from_frame(frame, refine_clock=not clock_refined, overlay=overlay)
        return timestamp, timestamp is not None
    return timestamp, False


def _edge_windows_needed(
    samples: list[tuple[float, datetime]],
    duration_s: float,
    interval_s: float,
) -> list[tuple[float, float]]:
    """Only re-scan edges that the main pass did not already cover well enough."""
    if duration_s <= 0:
        return []
    boundary = max(2.0, interval_s * 1.5, 15.0)
    ordered = sorted(samples, key=lambda item: item[0])
    need_start = not ordered or ordered[0][0] > boundary
    need_end = not ordered or duration_s - ordered[-1][0] > boundary
    windows: list[tuple[float, float]] = []
    if need_start:
        windows.append((0.0, min(_EDGE_WINDOW_S, duration_s)))
    if need_end:
        end_start = max(0.0, duration_s - _EDGE_WINDOW_S)
        end_window = (end_start, duration_s)
        if not windows or end_start > windows[0][1] + 1.0:
            windows.append(end_window)
    return windows


def _collect_edge_samples(
    reader,
    *,
    duration_s: float,
    interval_s: float,
    samples: list[tuple[float, datetime]],
    full_reads: set[float],
    overlay: OverlayStrip,
    clock_refined: bool,
    frames_checked: int,
    on_progress: Callable[[float, float], None] | None = None,
) -> tuple[int, bool]:
    """Dense OCR near start and end so date/time is anchored across the whole clip."""
    windows = _edge_windows_needed(samples, duration_s, interval_s)
    if not windows:
        if on_progress is not None and duration_s > 0:
            on_progress(duration_s, duration_s)
        return frames_checked, clock_refined
    existing = {round(position, 2) for position, _ in samples}
    # Strip already learned: coarser edge step still anchors begin/end without a dense re-OCR.
    edge_step = _EDGE_STEP_S if overlay.box is None else max(_EDGE_STEP_S, 5.0)
    window_count = max(1, len(windows))
    for window_index, (start_s, end_s) in enumerate(windows):
        # Keep prep UI moving through the last ~5% of the OCR budget (overall ~19→20%).
        if on_progress is not None:
            on_progress(duration_s * (0.95 + 0.05 * window_index / window_count), duration_s)
        try:
            for position, _, frame in reader.frames(edge_step, start_s=start_s, max_bad=80):
                if position > end_s + 1e-6:
                    break
                key = round(position, 2)
                if key in existing:
                    continue
                frames_checked += 1
                timestamp, used_full = _read_timestamp_sample(
                    frame, overlay=overlay, clock_refined=clock_refined, force_full=overlay.box is None,
                )
                if timestamp is None:
                    continue
                samples.append((position, timestamp))
                existing.add(key)
                clock_refined = True
                if used_full:
                    full_reads.add(position)
        except VideoReadError:
            # Edge reinforcement must not abort a successful mid-clip OCR scan.
            continue
    if on_progress is not None:
        on_progress(duration_s, duration_s)
    return frames_checked, clock_refined


def _verify_camera_timestamp_with_reader(
    reader,
    *,
    step_s: float,
    on_progress: Callable[[float, float], None] | None,
    expected_start: datetime | None,
) -> CameraTimestampVerification:
    duration_s = float(reader.info.duration_s or 0.0)
    interval_s = min(step_s, max(0.5, duration_s / 2)) if duration_s > 0 else step_s
    retry_step = interval_s / _RETRY_FRAMES_PER_INTERVAL
    samples: list[tuple[float, datetime]] = []
    full_reads: set[float] = set()
    frames_checked = 0
    last_position = -1.0
    clock_refined = False
    overlay = OverlayStrip()
    next_interval = 0.0
    interval_index = -1
    interval_read = True
    scan_state = {"interval_read": True, "next_interval": 0.0}

    def _report_main(position_s: float) -> None:
        if on_progress is None or duration_s <= 0:
            return
        # Reserve the last 5% of the OCR bar for the edge pass so the UI does not sit at 19%.
        on_progress(min(position_s, duration_s) * 0.95, duration_s)

    def _skip_after_success(position_s: float) -> float | None:
        # After a readable sample, seek to the next interval instead of decoding retries.
        if scan_state["interval_read"] and scan_state["next_interval"] > position_s + max(1.0, retry_step):
            return float(scan_state["next_interval"])
        return None

    # Tolerate brief corrupt packets during OCR sampling (OpenCV path may skip stretches).
    frame_iter = reader.frames(retry_step, max_bad=400, skip_fn=_skip_after_success)
    for position, _, frame in frame_iter:
        if position <= last_position:
            continue
        last_position = position
        first_of_interval = position + 1e-6 >= next_interval
        if first_of_interval:
            while next_interval <= position + 1e-6:
                next_interval += interval_s
            interval_index += 1
            interval_read = False
            scan_state["interval_read"] = False
            scan_state["next_interval"] = next_interval
        if interval_read:
            continue
        frames_checked += 1
        want_vote = (
            expected_start is None and first_of_interval and len(full_reads) < _FULL_READS_FOR_VOTE
            and interval_index % 3 == 0
        )
        # Last retry of an unreadable interval: force a full-detection pass.
        near_interval_end = position + retry_step * 1.5 >= next_interval
        force_full = want_vote or (near_interval_end and overlay.box is not None)
        timestamp, used_full = _read_timestamp_sample(
            frame, overlay=overlay, clock_refined=clock_refined, force_full=force_full,
        )
        if timestamp is not None:
            samples.append((position, timestamp))
            clock_refined = True
            interval_read = True
            scan_state["interval_read"] = True
            scan_state["next_interval"] = next_interval
            if used_full or want_vote:
                full_reads.add(position)
        if first_of_interval:
            _report_main(position)
    frames_checked, clock_refined = _collect_edge_samples(
        reader,
        duration_s=duration_s,
        interval_s=interval_s,
        samples=samples,
        full_reads=full_reads,
        overlay=overlay,
        clock_refined=clock_refined,
        frames_checked=frames_checked,
        on_progress=on_progress,
    )
    samples.sort(key=lambda item: item[0])
    consensus = _consensus_samples(samples, full_reads, expected_start)
    if consensus.reason is not None:
        return CameraTimestampVerification(
            None, duration_s, interval_s, frames_checked, (), consensus.reason,
            len(samples), samples_rejected=consensus.rejected,
        )
    minimum_consistent = max(2, math.ceil(len(samples) * 0.55))
    if len(consensus.samples) < minimum_consistent:
        return CameraTimestampVerification(
            None, duration_s, interval_s, frames_checked, (),
            f"Only {len(consensus.samples)} of {len(samples)} OCR samples are temporally consistent.",
            len(samples), samples_rejected=consensus.rejected,
        )
    result = _verification_from_samples(
        _spaced_anchors(consensus.samples, interval_s), duration_s, interval_s, frames_checked
    )
    return replace(
        result, samples_recognized=len(samples),
        ocr_corrections=consensus.corrections, samples_rejected=consensus.rejected,
        date_hour_source=consensus.date_hour_source,
    )


def verify_camera_timestamp(
    path: str,
    step_s: float = _SAMPLE_INTERVAL_S,
    on_progress: Callable[[float, float], None] | None = None,
    expected_start: datetime | None = None,
) -> CameraTimestampVerification:
    """Stream timestamp samples from beginning to end and reject inconsistent OCR.

    One reading is taken per sample interval; when that frame's overlay is unreadable (occluded, blurred),
    later frames of the same interval are retried. After the overlay line has been located once, frames
    are read with recognition-only OCR on that strip; full detection is kept for locating the strip, for
    the last retry of an unreadable interval, and for a few date/hour votes when no preceding verified
    chunk (``expected_start``: camera time at position 0 predicted from that chunk) is available.
    Dense edge passes then reinforce begin→end date/time coverage on difficult CCTV overlays.
    If OpenCV hits undecodable packets mid-scan, the scan is retried with the FFmpeg pipe reader.
    """
    errors: list[str] = []
    backends: list[str | None] = [None, "ffmpeg"]
    for backend in backends:
        reader = None
        try:
            if backend == "ffmpeg":
                reader = FFmpegPipeReader(path)
            else:
                reader = open_video(path)
            return _verify_camera_timestamp_with_reader(
                reader,
                step_s=step_s,
                on_progress=on_progress,
                expected_start=expected_start,
            )
        except VideoReadError as exc:
            errors.append(f"{backend or getattr(reader, 'backend', 'auto')}: {exc}")
            if backend == "ffmpeg":
                break
        finally:
            if reader is not None:
                reader.close()
    detail = "; ".join(errors) if errors else "no readable frames"
    raise VideoReadError(
        f"CCTV timestamp scan could not decode the video reliably ({detail})"
    )


def anchors_from_verification(report: dict | None) -> tuple[tuple[float, datetime], ...]:
    if not report:
        return ()
    anchors = []
    for item in report.get("anchors") or ():
        try:
            anchors.append((
                float(item["video_offset_s"]),
                datetime.fromisoformat(item["timestamp"]),
            ))
        except (KeyError, TypeError, ValueError):
            continue
    return tuple(sorted(anchors))


def camera_time_at(
    start_time: datetime,
    position_s: float,
    anchors: tuple[tuple[float, datetime], ...] = (),
) -> datetime:
    """Interpolate verified OCR anchors, falling back to the verified start clock."""
    if len(anchors) < 2:
        if anchors:
            anchor_pos, anchor_time = anchors[0]
            return anchor_time + timedelta(seconds=position_s - anchor_pos)
        return start_time + timedelta(seconds=position_s)

    if position_s <= anchors[0][0] or position_s >= anchors[-1][0]:
        # Extrapolate with the whole-clip clock rate; a single 10 s segment of whole-second
        # readings can misstate the rate by ~10%.
        left, right = anchors[0], anchors[-1]
        if position_s >= anchors[-1][0]:
            interval = right[0] - left[0]
            if interval <= 0:
                return start_time + timedelta(seconds=position_s)
            elapsed = (right[1] - left[1]).total_seconds()
            return right[1] + timedelta(seconds=(position_s - right[0]) * elapsed / interval)
    else:
        left, right = next(
            (left, right) for left, right in zip(anchors, anchors[1:])
            if left[0] <= position_s <= right[0]
        )
    interval = right[0] - left[0]
    if interval <= 0:
        return start_time + timedelta(seconds=position_s)
    elapsed = (right[1] - left[1]).total_seconds()
    return left[1] + timedelta(seconds=(position_s - left[0]) * elapsed / interval)


def extract_camera_start(path: str) -> datetime | None:
    """Compatibility wrapper returning a start only after full-video clock verification."""
    result = verify_camera_timestamp(path)
    return result.start_time
