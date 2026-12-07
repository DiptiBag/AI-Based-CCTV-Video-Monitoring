"""Extract and verify the recording clock shown in CCTV frames."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from statistics import median
from typing import Any, Callable

import cv2
import numpy as np

from .reader import open_video

_ENGINE: Any = None
_EPOCH = datetime(1970, 1, 1)
_SAMPLE_INTERVAL_S = 10.0
_CLOCK_TOLERANCE_S = 1.5

_DMY = re.compile(
    r"(?<!\d)(?P<d>\d{1,2})[./-](?P<m>\d{1,2})[./-](?P<y>20\d{2})"
    r"\s*(?:T|[-\s]+)\s*(?P<h>\d{1,2})[:.](?P<mi>\d{2})[:.](?P<s>\d{2})(?!\d)"
)
_YMD = re.compile(
    r"(?<!\d)(?P<y>20\d{2})[./-](?P<m>\d{1,2})[./-](?P<d>\d{1,2})"
    r"\s*(?:T|[-\s]+)\s*(?P<h>\d{1,2})[:.](?P<mi>\d{2})[:.](?P<s>\d{2})(?!\d)"
)
_CLOCK = re.compile(r"(?<!\d)(?P<h>\d{1,3})[:.](?P<mi>\d{2})[:.](?P<s>\d{2})(?!\d)")
_OCR_DIGIT_FIXES = str.maketrans({"O": "0", "o": "0", "Q": "0", "I": "1", "l": "1", "|": "1"})


@dataclass(frozen=True)
class CameraTimestampVerification:
    start_time: datetime | None
    duration_s: float
    sample_interval_s: float
    frames_checked: int
    anchors: tuple[tuple[float, datetime], ...]
    reason: str | None = None
    samples_recognized: int = 0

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
            "first_timestamp": self.anchors[0][1].isoformat() if self.anchors else None,
            "last_timestamp": self.anchors[-1][1].isoformat() if self.anchors else None,
            "anchors": [
                {"video_offset_s": round(position_s, 3), "timestamp": timestamp.isoformat()}
                for position_s, timestamp in self.anchors
            ],
            "reason": self.reason,
        }


def parse_camera_timestamp(text: str) -> datetime | None:
    normalized = re.sub(r"\s+", " ", text.strip())
    corrected = normalized.translate(_OCR_DIGIT_FIXES)
    for candidate in (normalized, corrected):
        for pattern in (_DMY, _YMD):
            for match in pattern.finditer(candidate):
                try:
                    values = {key: int(value) for key, value in match.groupdict().items()}
                    return datetime(
                        values["y"], values["m"], values["d"],
                        values["h"], values["mi"], values["s"],
                    )
                except ValueError:
                    continue
    return None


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
    top = max(0, int(height * 0.70))
    return [
        frame[top:, :max(1, int(width * 0.78))],
        frame[top:, :],
        frame,
    ]


def _preprocessed(region: np.ndarray) -> list[np.ndarray]:
    height, width = region.shape[:2]
    if not height or not width:
        return []
    scale = min(3.0, max(1.0, 1200.0 / width))
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    resized = cv2.resize(region, size, interpolation=cv2.INTER_CUBIC) if scale > 1 else region
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return [resized, enhanced, binary, cv2.bitwise_not(binary)]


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


def timestamp_from_frame(frame: np.ndarray, refine_clock: bool = True) -> datetime | None:
    """OCR likely overlay regions first, retrying contrast and threshold variants."""
    for region_index, region in enumerate(_regions(frame)):
        for image in _preprocessed(region):
            texts = _recognized_texts(_engine()(image))
            for candidate in (*texts, " ".join(texts)):
                parsed = parse_camera_timestamp(candidate)
                if parsed is not None:
                    if region_index == 0 and refine_clock:
                        clock_time = _clock_from_frame(frame, parsed)
                        if clock_time is not None:
                            return clock_time
                    return parsed
    return None


def _clock_from_frame(frame: np.ndarray, reference: datetime) -> datetime | None:
    height, width = frame.shape[:2]
    left, right, top = int(width * 0.13), int(width * 0.37), int(height * 0.88)
    if height <= top or right <= left:
        return None
    crop = frame[top:, left:right]
    enlarged = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY) if enlarged.ndim == 3 else enlarged
    for text in _recognized_texts(_engine()(gray)):
        corrected = text.translate(_OCR_DIGIT_FIXES)
        for match in _CLOCK.finditer(corrected):
            hour_text = match.group("h")
            if len(hour_text) == 3 and hour_text[0] == str(reference.year % 10):
                hour_text = hour_text[1:]
            if len(hour_text) != 2:
                continue
            hour, minute, second = (
                int(hour_text), int(match.group("mi")), int(match.group("s"))
            )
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
        if position_delta > interval_s * 2.5:
            return CameraTimestampVerification(
                None, duration_s, interval_s, frames_checked, (),
                "Timestamp verification has an excessive unreadable interval.",
                samples_recognized,
            )

    boundary_tolerance = max(2.0, interval_s * 1.5)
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


def _correct_hour_confusions(
    samples: list[tuple[float, datetime]],
) -> list[tuple[float, datetime]]:
    if not samples:
        return []
    corrected = [samples[0]]
    for position, timestamp in samples[1:]:
        prior_position, prior_timestamp = corrected[-1]
        position_delta = position - prior_position
        expected = prior_timestamp + timedelta(seconds=position_delta)
        same_month_day = (timestamp.month, timestamp.day) == (expected.month, expected.day)
        expected_in_ocr_year = expected
        if same_month_day and timestamp.year != expected.year:
            expected_in_ocr_year = expected.replace(year=timestamp.year)
        error_s = (timestamp - expected_in_ocr_year).total_seconds()
        if abs(error_s) > 1800:
            hour_shift = round(-error_s / 3600)
            if abs(hour_shift) <= 24:
                candidate = timestamp + timedelta(hours=hour_shift)
                if abs((candidate - expected_in_ocr_year).total_seconds()) <= max(
                    2.0, position_delta * 0.1
                ):
                    timestamp = candidate
        if same_month_day and timestamp.year != expected.year:
            if abs((timestamp - expected_in_ocr_year).total_seconds()) <= max(
                2.0, position_delta * 0.1
            ):
                timestamp = timestamp.replace(year=expected.year)
        corrected.append((position, timestamp))
    return corrected


def verify_camera_timestamp(
    path: str,
    step_s: float = _SAMPLE_INTERVAL_S,
    on_progress: Callable[[float, float], None] | None = None,
) -> CameraTimestampVerification:
    """Stream timestamp samples from beginning to end and reject inconsistent OCR."""
    reader = open_video(path)
    try:
        duration_s = float(reader.info.duration_s or 0.0)
        interval_s = min(step_s, max(0.5, duration_s / 2)) if duration_s > 0 else step_s
        samples: list[tuple[float, datetime]] = []
        frames_checked = 0
        last_position = -1.0
        clock_refined = False
        for position, _, frame in reader.frames(interval_s):
            if position <= last_position:
                continue
            last_position = position
            frames_checked += 1
            timestamp = timestamp_from_frame(frame, refine_clock=not clock_refined)
            if timestamp is not None:
                samples.append((position, timestamp))
                clock_refined = True
            if on_progress is not None:
                on_progress(position, duration_s)
        return _verification_from_samples(
            _correct_hour_confusions(samples), duration_s, interval_s, frames_checked
        )
    finally:
        reader.close()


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

    if position_s <= anchors[0][0]:
        left, right = anchors[0], anchors[1]
    elif position_s >= anchors[-1][0]:
        left, right = anchors[-2], anchors[-1]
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
