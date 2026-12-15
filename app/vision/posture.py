"""Standing vs sitting from pose keypoints, with a per-track size baseline and temporal smoothing.

CCTV reality: desks hide the legs of seated people, cameras look down at an angle, people are small. So we combine
weak cues and smooth over time instead of trusting one frame:
Standing is established by both extended-knee and extended-ankle cues, or by one extension cue plus strong
height evidence. For oblique CCTV views, a tall full-body box with visible knees and ankles can also establish
standing when lower-body vertical ratios are ambiguous. Explicit sitting cues always veto standing.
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


def _lowest_leg_fraction(kpts: Optional[np.ndarray], box) -> Optional[float]:
    """How far down the box the lowest confident knee or ankle sits, 0 at the top."""
    if kpts is None:
        return None
    y1 = box[1]
    height = max(box[3] - y1, 1.0)
    lows = [
        (float(kpts[index, 1]) - y1) / height
        for index in (L_KNEE, R_KNEE, L_ANK, R_ANK)
        if kpts[index, 2] >= KP_CONF
    ]
    return max(lows) if lows else None


def _clearly_folded(kpts: Optional[np.ndarray]) -> bool:
    """Bent knee and a short hip-to-ankle span. A tall standing person foreshortened by the camera is not this."""
    if kpts is None:
        return False
    shoulder, hip = _mid(kpts, L_SH, R_SH), _mid(kpts, L_HIP, R_HIP)
    knee, ankle = _mid(kpts, L_KNEE, R_KNEE), _mid(kpts, L_ANK, R_ANK)
    if shoulder is None or hip is None or knee is None:
        return False
    torso = float(np.linalg.norm(shoulder - hip))
    if torso <= 8:
        return False
    knee_folded = abs(float(knee[1] - hip[1])) / torso <= 0.45
    ankle_folded = ankle is None or (float(ankle[1] - hip[1]) / torso) <= 1.05
    return knee_folded and ankle_folded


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
                # Desk occlusion hides a seated person's legs and leaves the hips near the
                # bottom of a short box. A standing person whose leg keypoints failed is
                # still a tall box with the hips in the upper or middle portion.
                if sh is not None and hip is not None and sitting_cues == 0:
                    hip_ratio = (float(hip[1]) - y1) / h
                    if h / w >= 2.15 and 0.28 <= hip_ratio <= 0.62:
                        return "standing", 0.65, True
                sitting_cues += 1
                pose_sitting = True
            if h / w >= 2.4 and kn is not None and an is not None and sitting_cues == 0:
                return "standing", 0.7, True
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
    # Overhead CCTV compresses hip-to-ankle against the torso, so a standing person
    # can fail the ratio tests. Legs that still reach the bottom of a tall box are
    # standing. Clearly folded legs stay sitting even when the box is tall.
    leg = _lowest_leg_fraction(kpts, box)
    if h / w >= 2.2 and leg is not None and leg >= 0.72 and not _clearly_folded(kpts):
        return "standing", 0.72, True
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
        self.history.append((label, pose_based))
        # learn the person's seated height only from pose-confirmed sitting frames (never from the box cue itself)
        if label == "sitting" and pose_based:
            self.sit_heights.append(box[3] - box[1])
        recent = list(self.history)[-5:]
        standing_samples = sum(value == "standing" for value, _ in recent)
        explicit_sitting_samples = sum(
            value == "sitting" and pose_evidence for value, pose_evidence in recent
        )
        if self.state == "standing":
            if explicit_sitting_samples >= 3:
                self.state = "sitting"
        elif standing_samples >= 3:
            self.state = "standing"
        return self.state
