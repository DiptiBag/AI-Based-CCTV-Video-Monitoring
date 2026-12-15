"""Automatic enhancement profiles (Phase 2) + optional AI enhancement (Phase 3).

Principles
 * Enhancement is applied ONLY when the quality analysis says it is needed.
 * The ORIGINAL frame / face crop is always what is stored as evidence and what recognition runs on.
   Enhanced images are separate, labelled copies for viewing (or a detector-only working copy).
 * Real-ESRGAN (GAN super-resolution) can hallucinate facial detail, so it is display-only, off by default,
   always flagged `ai=True`, and never feeds recognition or evidence.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..config import settings

log = logging.getLogger(__name__)


def clahe_bgr(bgr: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def gamma_correct(bgr: np.ndarray, gamma: float) -> np.ndarray:
    lut = np.clip(((np.arange(256) / 255.0) ** (1.0 / gamma)) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(bgr, lut)


def denoise_light(bgr: np.ndarray) -> np.ndarray:
    """Fast frame-level denoise (bilateral) - full-frame NLM is too slow for video."""
    return cv2.bilateralFilter(bgr, 5, 28, 5)


def denoise_face(bgr: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoisingColored(bgr, None, 4, 4, 5, 15)


def unsharp(bgr: np.ndarray, amount: float = 0.6, sigma: float = 1.2) -> np.ndarray:
    blur = cv2.GaussianBlur(bgr, (0, 0), sigma)
    return cv2.addWeighted(bgr, 1 + amount, blur, -amount, 0)


def dehaze_dcp(bgr: np.ndarray, omega: float = 0.85, t0: float = 0.2, patch: int = 15) -> np.ndarray:
    """Classical dark-channel-prior dehazing (He et al.). Used when DehazeFormer is not configured."""
    h, w = bgr.shape[:2]
    scale = 640.0 / w if w > 640 else 1.0
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    img = small.astype(np.float32) / 255.0
    dark = cv2.erode(img.min(axis=2), np.ones((patch, patch), np.uint8))
    n = max(1, int(dark.size * 0.001))
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    A = img.reshape(-1, 3)[idx].mean(axis=0)
    t = 1.0 - omega * cv2.erode((img / np.maximum(A, 1e-3)).min(axis=2), np.ones((patch, patch), np.uint8))
    t = cv2.GaussianBlur(t, (0, 0), 8)
    t = cv2.resize(np.clip(t, t0, 1.0), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    full = bgr.astype(np.float32) / 255.0
    out = (full - A) / t + A
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


class Enhancer:
    def __init__(self):
        self.dehaze_model = None
        self.sr_model = None
        self._tried: set[str] = set()

    # ---- lazy ONNX models -------------------------------------------------
    def _dehazeformer(self):
        if self.dehaze_model is None and "dh" not in self._tried:
            self._tried.add("dh")
            if settings.enable_dehazeformer and Path(settings.dehazeformer_model).exists():
                try:
                    from .onnx_models import OnnxImageModel
                    self.dehaze_model = OnnxImageModel(settings.dehazeformer_model, settings.dehaze_input_range,
                                                       1, settings.onnx_tile, settings.worker_threads)
                except Exception as e:
                    log.warning("DehazeFormer unavailable (%s); using classical dehazing", e)
            elif settings.enable_dehazeformer:
                log.warning("ENABLE_DEHAZEFORMER=true but %s not found; using classical dehazing", settings.dehazeformer_model)
        return self.dehaze_model

    def _realesrgan(self):
        if self.sr_model is None and "sr" not in self._tried:
            self._tried.add("sr")
            if settings.enable_realesrgan and Path(settings.realesrgan_model).exists():
                try:
                    from .onnx_models import OnnxImageModel
                    self.sr_model = OnnxImageModel(settings.realesrgan_model, "0_1", 4, 128, settings.worker_threads)
                except Exception as e:
                    log.warning("Real-ESRGAN unavailable: %s", e)
        return self.sr_model

    def status(self) -> dict:
        return {"dehazeformer": bool(settings.enable_dehazeformer and Path(settings.dehazeformer_model).exists()),
                "realesrgan": bool(settings.enable_realesrgan and Path(settings.realesrgan_model).exists()),
                "classical_dehaze": True}

    # ---- profiles ---------------------------------------------------------
    @staticmethod
    def plan_frame(q: dict) -> list[str]:
        f = set(q.get("flags", []))
        steps = []
        if "hazy" in f:
            steps.append("dehaze")
        if "low_light" in f:
            steps.append("gamma")
        if f & {"low_light", "low_contrast", "hazy"}:
            steps.append("clahe")
        if "noisy" in f:
            steps.append("denoise")
        return steps

    def enhance_frame(self, bgr: np.ndarray, q: dict) -> tuple[np.ndarray, list[str]]:
        """Detector-input copy only. Geometry is never changed, so boxes map 1:1 to the original frame."""
        steps = self.plan_frame(q)
        if not steps:
            return bgr, []
        out = bgr
        for s in steps:
            if s == "dehaze":
                m = self._dehazeformer()
                out = m(out) if m is not None else dehaze_dcp(out)
            elif s == "gamma":
                out = gamma_correct(out, 1.0 + min(0.9, (70 - q["brightness"]) / 70.0 * 0.9 + 0.3))
            elif s == "clahe":
                out = clahe_bgr(out, 3.0 if "low_light" in q["flags"] else 2.0)
            elif s == "denoise":
                out = denoise_light(out)
        return out, steps

    def enhance_face(self, crop: np.ndarray, fq: dict) -> tuple[Optional[np.ndarray], str, bool]:
        """Display copy of a face crop. Returns (image | None, description, ai_used).
        Returns None when enhancement would not help (good-quality faces are left untouched)."""
        if fq["status"] == "good" and fq.get("size_px", 0) >= settings.face_good_px:
            return None, "", False
        steps: list[str] = []
        out = crop
        if fq["brightness"] < 70 or fq["brightness"] > 200:
            out = gamma_correct(out, 1.5 if fq["brightness"] < 70 else 0.75)
            steps.append("gamma")
        if fq["contrast"] < 40:
            out = clahe_bgr(out, 2.0, 4)
            steps.append("CLAHE")
        out = denoise_face(out)
        steps.append("denoise")
        if fq["sharpness"] < 120:
            out = unsharp(out)
            steps.append("unsharp")
        ai = False
        sr = self._realesrgan()
        if sr is not None and settings.face_min_px * 0.6 <= fq.get("size_px", 0) < settings.face_good_px * 1.5:
            try:
                out = sr(out)
                steps.append("Real-ESRGAN x4 (AI, display only)")
                ai = True
            except Exception as e:
                log.warning("Real-ESRGAN failed: %s", e)
        return out, " + ".join(steps), ai
