"""Image-quality assessment for whole frames (Phase 1/2) and for face crops (Phase 2, 'clear face' requirement)."""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..config import settings


def _small_gray(bgr: np.ndarray, max_w: int = 640):
    h, w = bgr.shape[:2]
    if w > max_w:
        bgr = cv2.resize(bgr, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def noise_sigma(gray: np.ndarray) -> float:
    """Immerkaer fast noise-variance estimate."""
    h, w = gray.shape
    if h < 4 or w < 4:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = cv2.filter2D(gray.astype(np.float32), -1, k)[1:-1, 1:-1]
    return float(math.sqrt(math.pi / 2) / (6.0 * (w - 2) * (h - 2)) * np.abs(conv).sum())


def haze_score(small_bgr: np.ndarray) -> float:
    """Mean of the dark channel (0-255). Clear scenes have dark pixels in every patch; haze lifts them."""
    dc = cv2.erode(small_bgr.min(axis=2), np.ones((15, 15), np.uint8))
    return float(dc.mean())


def frame_quality(bgr: np.ndarray) -> dict:
    small, gray = _small_gray(bgr)
    mean = float(gray.mean())
    std = float(gray.std())
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    noise = noise_sigma(gray)
    haze = haze_score(small)
    flags = []
    if mean < 60:
        flags.append("low_light")
    if mean > 205:
        flags.append("overexposed")
    if std < 32:
        flags.append("low_contrast")
    if sharp < 25:
        flags.append("blurry")
    if noise > 7:
        flags.append("noisy")
    if haze > 110 and std < 55:
        flags.append("hazy")
    score = 100.0
    score -= min(30, max(0, 70 - mean) * 0.6) + min(20, max(0, mean - 190) * 0.8)
    score -= min(20, max(0, 40 - std) * 1.0)
    score -= min(25, max(0, 40 - sharp) * 0.8)
    score -= min(10, max(0, noise - 4) * 1.5)
    score -= min(10, max(0, haze - 100) * 0.3)
    return {"brightness": round(mean, 1), "contrast": round(std, 1), "sharpness": round(sharp, 1),
            "noise": round(noise, 2), "haze": round(haze, 1), "score": round(max(0.0, score), 1), "flags": flags}


# ------------------------------------------------------------------ faces
def _clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


# Allowed face views for recognition / evidence. Backside heads are never used.
ALLOWED_FACE_VIEWS = frozenset({"front", "left_profile", "right_profile"})
# On small, distant heads the face detector can place frontal landmarks on hair or the back of the head
# at low confidence; a crop is only a clear face above this detection score.
_CLEAR_FACE_MIN_DET_SCORE = 0.65


def yaw_roll_from_landmarks(lmk: np.ndarray) -> tuple[float, float]:
    """Cheap frontal-ness estimate from YuNet landmarks (re, le, nose, rm, lm).
    yaw_ratio ~ 0 for frontal, grows as the head turns; roll in degrees."""
    re_, le_, nose = lmk[0], lmk[1], lmk[2]
    eye_dist = float(np.linalg.norm(le_ - re_)) or 1e-6
    mid = (re_ + le_) / 2.0
    yaw_ratio = abs(float(nose[0] - mid[0])) / eye_dist
    roll = math.degrees(math.atan2(float(le_[1] - re_[1]), float(le_[0] - re_[0])))
    return yaw_ratio, roll


def classify_face_view(lmk: np.ndarray | None, yaw_ratio: float = 0.0) -> str:
    """Return front | left_profile | right_profile | backside | unknown.

    Only front and clear left/right profiles are usable. Back-of-head / extreme rear
    angles are rejected so they never enter identity or evidence banks.
    """
    if lmk is None or getattr(lmk, "shape", None) is None or len(lmk) < 3:
        return "unknown"
    re_, le_, nose = np.asarray(lmk[0], dtype=float), np.asarray(lmk[1], dtype=float), np.asarray(lmk[2], dtype=float)
    eye_dist = float(np.linalg.norm(le_ - re_)) or 1e-6
    mid = (re_ + le_) / 2.0
    signed_yaw = float(nose[0] - mid[0]) / eye_dist
    yaw = abs(signed_yaw) if yaw_ratio <= 0 else float(yaw_ratio)
    # Mouth span helps catch collapsed / rear-facing landmark geometries.
    mouth_span = None
    if len(lmk) >= 5:
        rm_, lm_ = np.asarray(lmk[3], dtype=float), np.asarray(lmk[4], dtype=float)
        mouth_span = float(np.linalg.norm(lm_ - rm_))
    if yaw >= 0.85:
        return "backside"
    if mouth_span is not None and mouth_span < eye_dist * 0.35 and yaw >= 0.55:
        return "backside"
    # Eyes nearly stacked or crossed relative to nose → unreliable / rear view.
    if abs(float(le_[0] - re_[0])) < eye_dist * 0.25 and yaw >= 0.50:
        return "backside"
    if yaw <= 0.28:
        return "front"
    # Nose left of eye midpoint → person's right cheek toward camera = right profile.
    if signed_yaw < 0:
        return "right_profile"
    return "left_profile"


def face_view_allowed(view: str) -> bool:
    return view in ALLOWED_FACE_VIEWS


def face_quality(crop: np.ndarray, det_score: float, face_w_px: float, lmk: np.ndarray | None) -> dict:
    """Composite 0..1 quality of a face crop taken from *native* CCTV pixels (never from AI-enhanced images).

    Components: resolution, sharpness (Laplacian + gradient energy at a normalised scale), brightness,
    contrast, frontal-ness, detector confidence. Returns a status of good | low | unusable.
    Backside / unknown views are always unusable; only clear front and L/R profiles can be good.
    """
    if crop is None or crop.size == 0:
        return {"score": 0.0, "status": "unusable", "reasons": ["empty crop"], "view": "unknown"}
    g = cv2.cvtColor(cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
    gx, gy = cv2.Sobel(g, cv2.CV_64F, 1, 0), cv2.Sobel(g, cv2.CV_64F, 0, 1)
    ten = float(np.mean(gx ** 2 + gy ** 2))
    mean, std = float(g.mean()), float(g.std())

    s_size = _clip01((face_w_px - settings.face_min_px * 0.5) / (settings.face_good_px * 1.5 - settings.face_min_px * 0.5))
    s_sharp = _clip01(0.6 * (lap / 220.0) + 0.4 * (ten / 900.0))
    s_bright = _clip01(1.0 - abs(mean - 125.0) / 100.0)
    s_contrast = _clip01(std / 55.0)
    yaw_ratio, roll = (0.0, 0.0)
    if lmk is not None:
        yaw_ratio, roll = yaw_roll_from_landmarks(lmk)
    view = classify_face_view(lmk, yaw_ratio)
    s_front = _clip01(1.0 - yaw_ratio / 0.55) * _clip01(1.0 - abs(roll) / 45.0)
    s_det = _clip01((det_score - 0.5) / 0.45)

    score = 0.24 * s_size + 0.30 * s_sharp + 0.18 * s_front + 0.10 * s_bright + 0.08 * s_contrast + 0.10 * s_det
    reasons = []
    if face_w_px < settings.face_min_px:
        reasons.append(f"face only {face_w_px:.0f}px wide")
    if lap < 40:
        reasons.append("blurred")
    if mean < 45:
        reasons.append("too dark")
    elif mean > 215:
        reasons.append("overexposed")
    if view == "backside":
        reasons.append("backside / rear head view")
    elif view == "unknown":
        reasons.append("face view unknown")
    elif view in ("left_profile", "right_profile") and yaw_ratio > 0.70:
        reasons.append("profile too extreme")
    elif yaw_ratio > 0.45 and view == "front":
        reasons.append("head turned away")
    if std < 18:
        reasons.append("flat contrast")

    status = "unusable"
    if det_score < _CLEAR_FACE_MIN_DET_SCORE:
        reasons.append("face detection not confident (possible side/rear head)")
    clear = (
        face_w_px >= settings.face_min_px
        and det_score >= _CLEAR_FACE_MIN_DET_SCORE
        and lap >= 40
        and mean >= 45
        and mean <= 215
        and std >= 18
    )
    if view == "backside" or view == "unknown" or not face_view_allowed(view):
        status = "unusable"
        score = min(score, settings.face_quality_min - 0.01)
    elif view in ("left_profile", "right_profile") and yaw_ratio > 0.70:
        status = "unusable"
        reasons.append("only clear front/left/right profiles are accepted")
        score = min(score, settings.face_quality_min - 0.01)
    elif clear and score >= settings.face_quality_good:
        status = "good"
    elif score >= settings.face_quality_min and face_view_allowed(view):
        status = "low"
    return {"score": round(score, 3), "status": status, "reasons": reasons, "view": view,
            "size_px": round(float(face_w_px), 1), "sharpness": round(lap, 1), "gradient": round(ten, 1),
            "brightness": round(mean, 1), "contrast": round(std, 1), "yaw_ratio": round(yaw_ratio, 3),
            "roll_deg": round(roll, 1), "det_score": round(float(det_score), 3)}
