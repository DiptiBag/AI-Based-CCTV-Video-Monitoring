"""Standing vs sitting from pose keypoints, with a per-track size baseline and temporal smoothing.

CCTV reality: desks hide the legs of seated people, cameras look down at an angle, people are small. So we combine
weak cues and smooth over time instead of trusting one frame:
Standing is established by both extended-knee and extended-ankle cues, or by one extension cue plus strong
height evidence. Explicit sitting cues always veto standing; missing or conflicting lower-body evidence otherwise
remains sitting.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .persons import L_ANK, L_HIP, L_KNEE, L_SH, R_ANK, R_HIP, R_KNEE, R_SH

KP_CONF = 0.4


def _mid(k: np.ndarray, a: int, b: int) -> Optional[np.ndarray]:
    pts = [k[i, :2] for i in (a, b) if k[i, 2] >= KP_CONF]
    return np.mean(pts, axis=0) if pts else None


def raw_posture(kpts: Optional[np.ndarray], box: tuple[float, float, float, float],
                baseline_h: Optional[float]) -> tuple[str, float, bool]:
    """-> (label 'standing'|'sitting', margin 0..1, pose_based). pose_based tells whether keypoints decided it."""
    x1, y1, x2, y2 = box
    h, w = max(y2 - y1, 1.0), max(x2 - x1, 1.0)
    standing_cues = 0
    sitting_cues = 0
    pose_sitting = False
    if kpts is not None:
        sh, hip = _mid(kpts, L_SH, R_SH), _mid(kpts, L_HIP, R_HIP)
        kn, an = _mid(kpts, L_KNEE, R_KNEE), _mid(kpts, L_ANK, R_ANK)
        torso = float(np.linalg.norm(sh - hip)) if sh is not None and hip is not None else None
        if torso and torso > 8:
            if hip is not None and kn is not None:
                r = abs(kn[1] - hip[1]) / torso
                if r >= 0.8:
                    standing_cues += 1
                elif r <= 0.5:
                    sitting_cues += 1
                    pose_sitting = True
            if hip is not None and an is not None:
                r2 = (an[1] - hip[1]) / torso
                if r2 >= 1.9:
                    standing_cues += 1
                elif r2 <= 1.3:
                    sitting_cues += 1
                    pose_sitting = True
            if kn is None and an is None:
                sitting_cues += 1
                pose_sitting = True
    if standing_cues == 2 and sitting_cues == 0:
        return "standing", 1.0, True
    if standing_cues == 1 and sitting_cues == 0:
        standing_height = (
            h / baseline_h >= 1.25
            if baseline_h
            else h / w >= 2.4
        )
        if standing_height:
            return "standing", 0.75, True

    if baseline_h:
        ratio = h / baseline_h
        if ratio <= 1.18:
            sitting_cues += 1
    else:
        asp = h / w
        if asp <= 2.05:
            sitting_cues += 1
    return "sitting", min(1.0, sitting_cues / 2.0), pose_sitting


@dataclass
class TrackPosture:
    history: deque = field(default_factory=lambda: deque(maxlen=6))
    sit_heights: deque = field(default_factory=lambda: deque(maxlen=60))
    state: str = "sitting"

    def baseline(self) -> Optional[float]:
        return float(np.median(self.sit_heights)) if len(self.sit_heights) >= 6 else None

    def update(self, kpts, box) -> str:
        label, _, pose_based = raw_posture(kpts, box, self.baseline())
        self.history.append(label)
        # learn the person's seated height only from pose-confirmed sitting frames (never from the box cue itself)
        if label == "sitting" and pose_based:
            self.sit_heights.append(box[3] - box[1])
        if label == "sitting":
            self.state = "sitting"
            return self.state
        recent = list(self.history)[-5:]
        if len(recent) == 5 and all(value == "standing" for value in recent):
            self.state = "standing"
        else:
            self.state = "sitting"
        return self.state
