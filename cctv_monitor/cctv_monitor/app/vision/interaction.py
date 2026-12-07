"""Visual conversation / group-discussion cues from pose geometry (no audio).

A conversation is inferred when two or more standing, stationary tracked people
stay at conversational distance and at least one has a repeated pose cue toward the
other across sampled frames. This cue is not proof of speech; missing pose evidence is rejected.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

from ..analytics.engine import GROUP_DISCUSSION, INTERACTION
from .persons import L_EAR, L_EYE, L_SH, L_WR, NOSE, Person, R_EAR, R_EYE, R_SH, R_WR

KP_CONF = 0.35


def _center(box: tuple[float, float, float, float]) -> np.ndarray:
    return np.array([(box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5], dtype=np.float64)


def _height(box: tuple[float, float, float, float]) -> float:
    return max(float(box[3] - box[1]), 1.0)


def _facing_dir(kpts: Optional[np.ndarray], box: tuple[float, float, float, float]) -> Optional[np.ndarray]:
    """Approximate facing in the image plane (unit vector), biased to horizontal talk cues."""
    if kpts is None:
        return None
    pts = []
    for idx in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR):
        if kpts[idx, 2] >= KP_CONF:
            pts.append(kpts[idx, :2])
    sh = []
    for idx in (L_SH, R_SH):
        if kpts[idx, 2] >= KP_CONF:
            sh.append(kpts[idx, :2])
    if pts and len(sh) == 2:
        head = np.mean(np.asarray(pts, dtype=np.float64), axis=0)
        mid = (np.asarray(sh[0], dtype=np.float64) + np.asarray(sh[1], dtype=np.float64)) * 0.5
        vec = head - mid
        vec[1] *= 0.35  # CCTV is top-down-ish; horizontal facing matters more for talk circles
        norm = float(np.linalg.norm(vec))
        if norm >= 1e-3:
            return vec / norm
    if pts:
        head = np.mean(np.asarray(pts, dtype=np.float64), axis=0)
        body = _center(box)
        vec = head - body
        vec[1] *= 0.35
        norm = float(np.linalg.norm(vec))
        if norm >= 1e-3:
            return vec / norm
    return None


def _oriented_toward(src_box, src_kpts, dst_box, min_alignment: float = 0.12) -> bool:
    facing = _facing_dir(src_kpts, src_box)
    if facing is None:
        return False
    toward = _center(dst_box) - _center(src_box)
    norm = float(np.linalg.norm(toward))
    if norm < 1e-6:
        return False
    toward = toward / norm
    return float(np.dot(facing, toward)) >= min_alignment


def _pose_signature(person: Person) -> np.ndarray | None:
    if person.kpts is None:
        return None
    x1, y1, _, _ = person.box
    height = _height(person.box)
    signature = person.kpts.copy()
    signature[:, :2] = (signature[:, :2] - np.array([x1, y1])) / height
    return signature


def _gesture_motion(previous: np.ndarray | None, person: Person) -> bool:
    current = _pose_signature(person)
    if previous is None or current is None:
        return False
    for index, threshold in ((NOSE, 0.06), (L_WR, 0.12), (R_WR, 0.12)):
        before, now = previous[index], current[index]
        if before[2] < KP_CONF or now[2] < KP_CONF:
            continue
        if float(np.linalg.norm(now[:2] - before[:2])) >= threshold:
            return True
    return False


def is_standing_conversation_participant(standing: bool, moving: bool) -> bool:
    """A qualifying conversation participant is standing still, not seated and not walking."""
    return bool(standing) and not bool(moving)


def _pair_talking(a: Person, b: Person, interaction_motion: bool = False) -> bool:
    ca, cb = _center(a.box), _center(b.box)
    dist = float(np.linalg.norm(ca - cb))
    scale = 0.5 * (_height(a.box) + _height(b.box))
    # Conversational distance: near enough to talk, not the same detection.
    if dist > max(210.0, 2.35 * scale) or dist < max(18.0, 0.18 * scale):
        return False
    # Vertical misalignment / different rows of desks: still allow moderate offset.
    if abs(float(ca[1] - cb[1])) > max(160.0, 1.15 * scale):
        return False
    if a.kpts is None or b.kpts is None:
        return False
    # Clear orientation is sufficient; a gesture can support weaker orientation evidence.
    alignment = 0.35 if not interaction_motion else 0.12
    return (
        _oriented_toward(a.box, a.kpts, b.box, alignment)
        or _oriented_toward(b.box, b.kpts, a.box, alignment)
    )


@dataclass
class ConversationClassifier:
    """Temporal smoother over facing pairs with recent head/hand interaction cues."""
    history: dict[frozenset[str], deque] = field(default_factory=dict)
    pose_history: dict[str, np.ndarray] = field(default_factory=dict)
    gesture_hold: dict[str, int] = field(default_factory=dict)
    maxlen: int = 6
    min_true: int = 3
    gesture_memory_samples: int = 6

    def _bucket(self, keys: Iterable[str]) -> frozenset[str]:
        return frozenset(keys)

    def update(self, subjects: list[tuple[str, Person, bool]]) -> dict[str, tuple[str, tuple[str, ...]]]:
        """subjects: (subject_key, person, moving). -> subject_key -> (kind, participants)."""
        active_pairs: set[frozenset[str]] = set()
        by_key = {key: (person, moving) for key, person, moving in subjects}
        keys = list(by_key)
        present = set(keys)
        for key in list(self.pose_history):
            if key not in present:
                self.pose_history.pop(key, None)
                self.gesture_hold.pop(key, None)
        for key, (person, _) in by_key.items():
            previous = self.pose_history.get(key)
            if _gesture_motion(previous, person):
                self.gesture_hold[key] = self.gesture_memory_samples
            else:
                self.gesture_hold[key] = max(0, self.gesture_hold.get(key, 0) - 1)
            signature = _pose_signature(person)
            if signature is not None:
                self.pose_history[key] = signature
        for i, ka in enumerate(keys):
            pa, moving_a = by_key[ka]
            for kb in keys[i + 1:]:
                pb, moving_b = by_key[kb]
                if moving_a or moving_b:
                    continue
                if _pair_talking(pa, pb, self.gesture_hold[ka] > 0 or self.gesture_hold[kb] > 0):
                    active_pairs.add(self._bucket((ka, kb)))

        watched = set(self.history) | active_pairs
        confirmed_pairs: list[frozenset[str]] = []
        for pair in watched:
            hist = self.history.setdefault(pair, deque(maxlen=self.maxlen))
            hist.append(pair in active_pairs)
            if pair in active_pairs and sum(1 for value in hist if value) >= self.min_true:
                confirmed_pairs.append(pair)
            elif not any(hist):
                del self.history[pair]

        if not confirmed_pairs:
            return {}

        # Union-find clusters from confirmed talking pairs.
        parent = {key: key for key in keys}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for pair in confirmed_pairs:
            members = list(pair)
            if len(members) == 2 and members[0] in parent and members[1] in parent:
                union(members[0], members[1])

        clusters: dict[str, list[str]] = defaultdict(list)
        for key in keys:
            if any(key in pair for pair in confirmed_pairs):
                clusters[find(key)].append(key)

        out: dict[str, tuple[str, tuple[str, ...]]] = {}
        for members in clusters.values():
            members = tuple(sorted(members))
            if len(members) >= 3:
                kind = GROUP_DISCUSSION
            elif len(members) == 2:
                kind = INTERACTION
            else:
                continue
            for key in members:
                out[key] = (kind, members)
        return out
