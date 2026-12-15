"""Person detection + pose + ByteTrack (Ultralytics YOLO), and phone detection for standing Dialer staff."""
from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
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


def resolve_inference_device() -> str | None:
    """Prefer an explicit DEVICE setting; otherwise use the first CUDA GPU when present."""
    configured = (settings.device or "").strip()
    if configured:
        return configured
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
    except Exception:
        pass
    return None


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


def _letterbox_shape(height: int, width: int, imgsz: int, stride: int = 32) -> tuple[int, int]:
    """Input shape Ultralytics' rectangular letterbox gives a frame (same scale and padding as PyTorch)."""
    ratio = min(imgsz / height, imgsz / width)
    new_w, new_h = int(round(width * ratio)), int(round(height * ratio))
    return new_h + (imgsz - new_h) % stride, new_w + (imgsz - new_w) % stride


def _openvino_available() -> bool:
    try:
        import openvino  # noqa: F401
    except ImportError:
        return False
    return True


def _prefer_openvino_latency() -> None:
    """Single-frame CCTV inference wants the lowest latency, not a throughput queue."""
    try:
        import openvino as ov
        ov.Core().set_property("CPU", {
            "PERFORMANCE_HINT": "LATENCY",
            "NUM_STREAMS": "1",
            "INFERENCE_NUM_THREADS": str(max(1, settings.worker_threads)),
        })
    except Exception:
        log.debug("OpenVINO latency hint was not applied", exc_info=True)


def _load_openvino_pose(pt_path: Path, shape: tuple[int, int]):
    """Same YOLO weights compiled for OpenVINO at one static letterbox shape (exported once, then cached)."""
    from ultralytics import YOLO
    # Ultralytics recognises OpenVINO exports by the "_openvino_model" directory suffix.
    target = pt_path.with_name(f"{pt_path.stem}_{shape[0]}x{shape[1]}_openvino_model")
    if not (target / f"{pt_path.stem}.xml").is_file():
        log.info("exporting %s to OpenVINO for input %dx%d (one-time)", pt_path.name, shape[1], shape[0])
        with tempfile.TemporaryDirectory(prefix="yolo_ov_") as tmp:
            staged = Path(tmp) / pt_path.name
            shutil.copy2(pt_path, staged)
            exported = Path(YOLO(str(staged)).export(
                format="openvino", imgsz=shape, dynamic=False, half=False, verbose=False,
            ))
            shutil.rmtree(target, ignore_errors=True)
            shutil.move(str(exported), str(target))
    return YOLO(str(target), task="pose")


@dataclass
class _LinkedTrack:
    box: tuple[float, float, float, float]
    frame_index: int
    appearance: Optional[np.ndarray]


class TrackLinker:
    """Keeps one ID per person when ByteTrack opens a new ID for someone it briefly lost.

    Occlusion by desks or passers-by, or a missed detection, makes ByteTrack start a fresh ID for the
    same seated or standing employee at the same spot. A new ID is linked back to a recently lost ID only
    when that ID is not visible in the current frame, the box re-appears at the same place with a similar
    size, and the clothing colours agree. Ambiguous matches stay separate rather than merge two people.
    """

    def __init__(self, sample_fps: float):
        self.sample_s = 1.0 / max(sample_fps, 0.1)
        self.alias: dict[int, int] = {}
        self.tracks: dict[int, _LinkedTrack] = {}
        self._next_id = 100000
        self.links = 0

    def reset(self) -> None:
        self.alias.clear()
        self.tracks.clear()

    @staticmethod
    def appearance(frame: Optional[np.ndarray], box: tuple[float, float, float, float]) -> Optional[np.ndarray]:
        if frame is None or frame.ndim != 3:
            return None
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        H, W = frame.shape[:2]
        cx1, cx2 = int(max(0, x1 + 0.2 * w)), int(min(W, x2 - 0.2 * w))
        cy1, cy2 = int(max(0, y1 + 0.12 * h)), int(min(H, y2 - 0.1 * h))
        if cx2 - cx1 < 4 or cy2 - cy1 < 6:
            return None
        hsv = cv2.cvtColor(frame[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
        return hist

    def _new_id(self, raw_id: int) -> int:
        if raw_id not in self.tracks and raw_id not in self.alias.values():
            return raw_id
        self._next_id += 1
        return self._next_id if raw_id >= 0 else -self._next_id

    def assign(self, frame: Optional[np.ndarray], frame_index: int,
               boxes: list[tuple[float, float, float, float]], raw_ids: list[int]) -> list[int]:
        looks = [self.appearance(frame, box) for box in boxes]
        stable: list[Optional[int]] = [None] * len(boxes)
        visible: set[int] = set()
        for index, raw in enumerate(raw_ids):
            mapped = self.alias.get(raw)
            if mapped is not None and mapped not in visible:
                stable[index] = mapped
                visible.add(mapped)
        pairs = []
        for index, raw in enumerate(raw_ids):
            if stable[index] is not None or raw in self.alias:
                continue
            for track_id, track in self.tracks.items():
                if track_id in visible:
                    continue
                score = self._link_score(track, boxes[index], looks[index], frame_index)
                if score is not None:
                    pairs.append((score, index, track_id))
        pairs.sort(reverse=True)
        taken_tracks: set[int] = set()
        for score, index, track_id in pairs:
            if stable[index] is not None or track_id in taken_tracks or track_id in visible:
                continue
            # Another open pairing for this detection or this lost track that scores about as well.
            rivals = [
                other for other, other_index, other_track in pairs
                if (other_index == index) != (other_track == track_id)
                and stable[other_index] is None and other_track not in taken_tracks
            ]
            if rivals and max(rivals) >= score - 0.05:
                continue
            stable[index] = track_id
            taken_tracks.add(track_id)
            self.alias[raw_ids[index]] = track_id
            self.links += 1
            log.info("track link: new tracker id %s continues person %s (score %.2f, lost %.1fs)",
                     raw_ids[index], track_id, score,
                     (frame_index - self.tracks[track_id].frame_index) * self.sample_s)
        for index, raw in enumerate(raw_ids):
            if stable[index] is None:
                stable[index] = self._new_id(raw)
                self.alias[raw] = stable[index]
            track_id = stable[index]
            previous = self.tracks.get(track_id)
            look = looks[index]
            if previous is not None and previous.appearance is not None and look is not None:
                look = 0.7 * previous.appearance + 0.3 * look
            elif look is None and previous is not None:
                look = previous.appearance
            self.tracks[track_id] = _LinkedTrack(boxes[index], frame_index, look)
            visible.add(track_id)
        horizon = int(round(settings.track_link_window_s / self.sample_s))
        for track_id in [t for t, track in self.tracks.items() if frame_index - track.frame_index > horizon]:
            del self.tracks[track_id]
        if len(self.alias) > 4096:
            live = set(self.tracks)
            self.alias = {raw: track for raw, track in self.alias.items() if track in live}
        return [int(value) for value in stable]

    def _link_score(self, track: _LinkedTrack, box, look, frame_index: int) -> Optional[float]:
        lost_s = (frame_index - track.frame_index) * self.sample_s
        if lost_s <= 0 or lost_s > settings.track_link_window_s:
            return None
        px1, py1, px2, py2 = track.box
        previous_h = max(py2 - py1, 1.0)
        height = max(box[3] - box[1], 1.0)
        brief = lost_s <= 3.0
        if min(previous_h, height) / max(previous_h, height) < (0.6 if brief else 0.75):
            return None
        distance = float(np.hypot((box[0] + box[2] - px1 - px2) / 2, (box[1] + box[3] - py1 - py2) / 2))
        # Briefly lost people may have shifted; long-lost ones must re-appear at the same spot.
        limit = previous_h * (0.8 if brief else 0.35)
        if distance > limit or look is None or track.appearance is None:
            return None
        difference = float(cv2.compareHist(track.appearance, look, cv2.HISTCMP_BHATTACHARYYA))
        if difference > settings.track_link_max_appearance_distance:
            return None
        return 0.6 * (1.0 - difference) + 0.4 * (1.0 - distance / max(limit, 1.0))


class PersonTracker:
    """YOLO-pose gives person boxes + keypoints; ByteTrack ids are backed by short-term IoU ids if absent."""

    def __init__(self, sample_fps: float | None = None):
        self.model = _load_yolo(settings.yolo_pose_model)
        self.dev = resolve_inference_device()
        backend = settings.yolo_backend
        cpu = str(self.dev or "cpu").lower() == "cpu"
        self._ov_enabled = (
            backend == "openvino" or (backend == "auto" and cpu)
        ) and Path(settings.yolo_pose_model).suffix == ".pt" and _openvino_available()
        self._ov_models: dict[tuple[int, int], object] = {}
        self._frame_index = 0
        self._next_fallback_id = -1
        self._fallback_tracks: dict[int, tuple[tuple[float, float, float, float], int]] = {}
        self.sample_fps = max(0.1, float(sample_fps if sample_fps is not None else settings.sample_fps))
        # Keep lost tracks for ~90 seconds of source time regardless of sampling rate.
        self._track_buffer_frames = max(30, int(round(90.0 * self.sample_fps)))
        # Missing ByteTrack IDs are common for distant/stationary people.  Retain
        # fallback associations for the full interaction window, not three seconds.
        self._fallback_hold_frames = max(30, int(round(90.0 * self.sample_fps)))
        self._tracker_cfg = self._scaled_tracker_cfg(self._track_buffer_frames)
        self.linker = TrackLinker(self.sample_fps) if settings.track_link_enabled else None
        if self._ov_enabled:
            _prefer_openvino_latency()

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

    def _inference_model(self, frame: np.ndarray):
        """OpenVINO compile of the same weights at the frame's exact letterbox shape, else PyTorch."""
        if not getattr(self, "_ov_enabled", False):
            return self.model, settings.yolo_imgsz
        shape = _letterbox_shape(frame.shape[0], frame.shape[1], settings.yolo_imgsz)
        model = self._ov_models.get(shape)
        if model is None:
            try:
                model = _load_openvino_pose(Path(settings.yolo_pose_model), shape)
            except Exception:
                log.exception("OpenVINO pose model unavailable; using PyTorch inference")
                self._ov_enabled = False
                return self.model, settings.yolo_imgsz
            self._ov_models[shape] = model
        return model, shape

    def track(self, frame: np.ndarray, first: bool) -> list[Person]:
        if first:
            self._fallback_tracks.clear()
        self._frame_index += 1
        # FP16 on CUDA cuts inference time substantially; CPU/MPS stay on FP32.
        use_half = bool(self.dev is not None and str(self.dev).lower() not in ("cpu", "mps"))
        model, imgsz = self._inference_model(frame)
        # Ultralytics binds `persist` from the first track() call for the model's lifetime; with
        # persist=False it rebuilds ByteTrack on every frame and IDs never carry over. Always persist
        # and reset the tracker explicitly when a new continuous recording starts.
        trackers = getattr(getattr(model, "predictor", None), "trackers", None)
        if first and trackers:
            # BYTETracker.reset() also restarts the global ID counter; a later chunk of the same job
            # would then reuse IDs already reported for different people.
            from ultralytics.trackers.basetrack import BaseTrack
            issued = BaseTrack._count
            for tracker in trackers:
                tracker.reset()
            BaseTrack._count = issued
        r = model.track(
            frame, persist=True, tracker=self._tracker_cfg, classes=[0],
            conf=settings.yolo_conf, imgsz=imgsz, device=self.dev,
            half=use_half, verbose=False,
        )[0]
        linker = getattr(self, "linker", None)
        if first and linker is not None:
            linker.reset()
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
        if linker is not None:
            ids = linker.assign(frame, self._frame_index, boxes, ids)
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
                track_id = int(track_id)
                assigned.append(track_id)
                current[track_id] = (box, self._frame_index)
                continue
            candidates = []
            for candidate, (previous_box, _) in current.items():
                if candidate in matched:
                    continue
                iou = self._iou(box, previous_box)
                px1, py1, px2, py2 = previous_box
                cx1, cy1 = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
                cx2, cy2 = (px1 + px2) * 0.5, (py1 + py2) * 0.5
                center_distance = float(np.hypot(cx1 - cx2, cy1 - cy2))
                previous_height = max(py2 - py1, 1.0)
                box_height = max(box[3] - box[1], 1.0)
                size_ratio = min(previous_height, box_height) / max(previous_height, box_height)
                proximity_limit = max(28.0, previous_height * 0.55)
                if iou >= 0.08 or (center_distance <= proximity_limit and size_ratio >= 0.62):
                    candidates.append((iou + max(0.0, 1.0 - center_distance / proximity_limit) * 0.35
                                       + size_ratio * 0.15, candidate))
            match_id = None
            if candidates:
                candidates.sort(reverse=True)
                match_id = candidates[0][1]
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
        self.dev = resolve_inference_device()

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
