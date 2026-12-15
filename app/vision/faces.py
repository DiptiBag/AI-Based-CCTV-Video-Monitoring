"""Face detection and 512-D identity embeddings from InsightFace buffalo_l.

Recognition always runs on native CCTV pixels (never AI-enhanced images).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from ..config import settings

INSIGHTFACE_EMBEDDING_MODEL = "insightface-buffalo_l-v1"


@dataclass
class FaceDet:
    box: tuple[float, float, float, float]   # x, y, w, h in FRAME coordinates
    score: float
    lmk: np.ndarray                           # (5,2) frame coords
    embedding: np.ndarray | None = None

    def row(self) -> np.ndarray:
        x, y, w, h = self.box
        return np.array([[x, y, w, h, *self.lmk.reshape(-1), self.score]], np.float32)


def safe_crop(img: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Crop with replicate-padding when the window leaves the image."""
    h, w = img.shape[:2]
    px0, py0, px1, py1 = max(0, -x0), max(0, -y0), max(0, x1 - w), max(0, y1 - h)
    c = img[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if px0 or py0 or px1 or py1:
        c = cv2.copyMakeBorder(c, py0, py1, px0, px1, cv2.BORDER_REPLICATE)
    return c


class FaceEngine:
    MODEL_NAME = "buffalo_l"
    EMBEDDING_MODEL = INSIGHTFACE_EMBEDDING_MODEL
    EMBEDDING_DIM = 512

    def __init__(self):
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise RuntimeError("InsightFace is unavailable; install the InsightFace runtime dependency") from exc
        self.embedding_model = self.EMBEDDING_MODEL
        self.analysis = FaceAnalysis(
            name=self.MODEL_NAME,
            root=str(settings.models_dir / "insightface"),
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        self.analysis.prepare(ctx_id=-1, det_size=(640, 640))

    # ------------------------------------------------------------------ detect
    def detect(self, frame: np.ndarray, roi: tuple[int, int, int, int] | None = None,
               min_side: int = 320) -> list[FaceDet]:
        """Detect and embed faces in a frame or ROI; returned coordinates refer to the full frame."""
        ox = oy = 0
        img = frame
        if roi:
            x1, y1, x2, y2 = [int(v) for v in roi]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            if x2 - x1 < 16 or y2 - y1 < 16:
                return []
            img, ox, oy = frame[y1:y2, x1:x2], x1, y1
        s = 1.0
        short = min(img.shape[:2])
        if short < min_side:
            s = min(4.0, min_side / short)
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        out: list[FaceDet] = []
        for face in self.analysis.get(img):
            x1, y1, x2, y2 = np.asarray(face.bbox, np.float32)
            landmarks = np.asarray(face.kps, np.float32).reshape(5, 2) / s + np.array([ox, oy], np.float32)
            embedding = np.asarray(face.normed_embedding, np.float32).reshape(-1)
            embedding /= np.linalg.norm(embedding) + 1e-9
            out.append(FaceDet(
                (float(x1 / s + ox), float(y1 / s + oy), float((x2 - x1) / s), float((y2 - y1) / s)),
                float(face.det_score), landmarks, embedding,
            ))
        return out

    # ------------------------------------------------------------------ recognise
    def embed(self, frame: np.ndarray, face: FaceDet) -> np.ndarray:
        if face.embedding is None or face.embedding.size != self.EMBEDDING_DIM:
            raise ValueError("InsightFace did not return a valid buffalo_l embedding")
        return face.embedding.astype(np.float32, copy=False)

    # ------------------------------------------------------------------ display crop
    @staticmethod
    def aligned_crop(frame: np.ndarray, face: FaceDet, margin: float = 0.7) -> np.ndarray:
        """Rotation-corrected (eyes level) crop at NATIVE resolution - no upscaling, generous full-face padding."""
        x, y, w, h = face.box
        cx, cy = x + w / 2.0, y + h / 2.0
        # Keep hairline / chin / ears; avoid tight cheek-only crops.
        side = max(w, h, 48.0) * (1 + 2 * margin)
        pad = int(side * 0.85) + 4
        x0, y0 = int(round(cx)) - pad, int(round(cy)) - pad
        roi = safe_crop(frame, x0, y0, x0 + 2 * pad, y0 + 2 * pad)
        re_, le_ = face.lmk[0], face.lmk[1]
        angle = math.degrees(math.atan2(le_[1] - re_[1], le_[0] - re_[0]))
        M = cv2.getRotationMatrix2D((cx - x0, cy - y0), angle, 1.0)
        rot = cv2.warpAffine(roi, M, (roi.shape[1], roi.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        half = side / 2.0
        a, b = int(round(cx - x0 - half)), int(round(cy - y0 - half))
        return safe_crop(rot, a, b, a + int(round(side)), b + int(round(side)))


def head_roi(kpts: Optional[np.ndarray], box: tuple[float, float, float, float],
             frame_shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Where to look for the face: around the pose head keypoints (nose/eyes/ears), else the top of the person box."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    H, W = frame_shape[:2]
    if kpts is not None:
        pts = [(kpts[i, 0], kpts[i, 1]) for i in range(5) if kpts[i, 2] > 0.4]
        if len(pts) >= 2:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            span = max(max(xs) - min(xs), max(ys) - min(ys), bw * 0.18)
            r = span * 1.6
            return int(max(0, cx - r)), int(max(0, cy - r * 1.1)), int(min(W, cx + r)), int(min(H, cy + r * 1.1))
    return int(max(0, x1)), int(max(0, y1)), int(min(W, x2)), int(min(H, y1 + max(bh * 0.30, bw * 0.6)))
