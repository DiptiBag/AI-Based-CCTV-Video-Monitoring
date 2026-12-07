"""Person detection + pose + ByteTrack (Ultralytics YOLO), and phone detection for standing Dialer staff."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ..config import settings

log = logging.getLogger(__name__)

# COCO keypoint indices
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SH, R_SH, L_WR, R_WR = 0, 1, 2, 3, 4, 5, 6, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16
COCO_CELL_PHONE = 67


@dataclass
class Person:
    track_id: int
    box: tuple[float, float, float, float]
    conf: float
    kpts: Optional[np.ndarray]   # (17,3) x,y,conf


def _load_yolo(path: Path):
    try:
        from ultralytics import YOLO
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("ultralytics is not installed: pip install ultralytics") from e
    p = Path(path)
    if not p.exists():
        log.warning("%s not found - Ultralytics will try to download '%s' automatically", p, p.name)
        return YOLO(p.name)
    return YOLO(str(p))


class PersonTracker:
    """YOLO-pose gives person boxes + keypoints; ByteTrack ids are backed by short-term IoU ids if absent."""

    def __init__(self, sample_fps: float | None = None):
        self.model = _load_yolo(settings.yolo_pose_model)
        self.dev = settings.device or None
        self._frame_index = 0
        self._next_fallback_id = -1
        self._fallback_tracks: dict[int, tuple[tuple[float, float, float, float], int]] = {}
        self.sample_fps = max(0.1, float(sample_fps if sample_fps is not None else settings.sample_fps))
        # Keep lost tracks for ~90 seconds of source time regardless of sampling rate.
        self._track_buffer_frames = max(30, int(round(90.0 * self.sample_fps)))
        self._fallback_hold_frames = max(5, int(round(3.0 * self.sample_fps)))
        self._tracker_cfg = self._scaled_tracker_cfg(self._track_buffer_frames)

    @staticmethod
    def _scaled_tracker_cfg(track_buffer_frames: int) -> str:
        import tempfile
        from pathlib import Path
        import yaml
        raw = Path(settings.tracker_cfg).read_text(encoding="utf-8")
        data = yaml.safe_load(raw) or {}
        data["track_buffer"] = int(track_buffer_frames)
        path = Path(tempfile.gettempdir()) / f"bytetrack_cctv_buf{track_buffer_frames}.yaml"
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        return str(path)

    def track(self, frame: np.ndarray, first: bool) -> list[Person]:
        if first:
            self._fallback_tracks.clear()
        self._frame_index += 1
        r = self.model.track(
            frame, persist=not first, tracker=self._tracker_cfg, classes=[0],
            conf=settings.yolo_conf, imgsz=settings.yolo_imgsz, device=self.dev, verbose=False,
        )[0]
        self._fallback_tracks = {
            track_id: item for track_id, item in self._fallback_tracks.items()
            if self._frame_index - item[1] <= self._fallback_hold_frames
        }
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        kp = r.keypoints.data.cpu().numpy() if r.keypoints is not None else None
        boxes = [tuple(float(v) for v in box) for box in xyxy]
        raw_ids = r.boxes.id.int().cpu().tolist() if r.boxes.id is not None else [None] * len(boxes)
        ids = self._assign_missing_ids(boxes, raw_ids, first)
        return [Person(ids[i], boxes[i], float(conf[i]),
                       kp[i] if kp is not None and i < len(kp) else None) for i in range(len(ids))]

    def _assign_missing_ids(self, boxes: list[tuple[float, float, float, float]],
                            ids: list[int | None], first: bool) -> list[int]:
        if first:
            self._fallback_tracks.clear()
        current = {track_id: item for track_id, item in self._fallback_tracks.items()
                   if self._frame_index - item[1] <= self._fallback_hold_frames}
        matched: set[int] = set()
        assigned = []
        for box, track_id in zip(boxes, ids):
            if track_id is not None:
                assigned.append(int(track_id))
                continue
            match_id, match_score = None, 0.3
            for candidate, (previous_box, _) in current.items():
                if candidate in matched:
                    continue
                score = self._iou(box, previous_box)
                if score > match_score:
                    match_id, match_score = candidate, score
            if match_id is None:
                match_id = self._next_fallback_id
                self._next_fallback_id -= 1
            current[match_id] = (box, self._frame_index)
            matched.add(match_id)
            assigned.append(match_id)
        self._fallback_tracks = current
        return assigned

    @staticmethod
    def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - intersection
        return intersection / union if union else 0.0


class PhoneDetector:
    """Looks for a 'cell phone' inside a standing person's (padded) crop; run only for Dialer staff who are standing."""

    def __init__(self):
        self.model = _load_yolo(settings.yolo_det_model)
        self.dev = settings.device or None

    def phone_in_use(self, frame: np.ndarray, p: Person) -> bool:
        x1, y1, x2, y2 = p.box
        bw, bh = x2 - x1, y2 - y1
        H, W = frame.shape[:2]
        cx1, cy1 = int(max(0, x1 - 0.15 * bw)), int(max(0, y1 - 0.05 * bh))
        cx2, cy2 = int(min(W, x2 + 0.15 * bw)), int(min(H, y2 + 0.05 * bh))
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return False
        r = self.model.predict(crop, classes=[COCO_CELL_PHONE], conf=0.25, imgsz=640, device=self.dev, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return False
        near = []
        if p.kpts is not None:
            near = [(p.kpts[i, 0], p.kpts[i, 1]) for i in (L_WR, R_WR, NOSE, L_EAR, R_EAR) if p.kpts[i, 2] > 0.3]
        for b in r.boxes.xyxy.cpu().numpy():
            px, py = (b[0] + b[2]) / 2 + cx1, (b[1] + b[3]) / 2 + cy1
            if not (x1 <= px <= x2 and y1 <= py <= y2):
                continue
            if near:
                if min(((px - a) ** 2 + (py - c) ** 2) ** 0.5 for a, c in near) < 0.32 * bh:
                    return True
            elif py < y1 + 0.65 * bh:      # no usable keypoints: phone must be in the upper body
                return True
        return False
