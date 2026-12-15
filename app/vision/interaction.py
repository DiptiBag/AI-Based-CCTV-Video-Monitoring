"""Visual conversation / group-discussion cues from pose geometry (no audio).

A conversation is inferred when stationary tracked people stay at conversational
distance and at least one has a repeated pose cue toward the other across sampled
frames. Standing↔standing and standing↔sitting pairs both qualify; sitting↔sitting
never does. This cue is not proof of speech; missing pose evidence is rejected.
Proximity alone never starts an interaction.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

from ..analytics.engine import GROUP_DISCUSSION, INTERACTION
from ..config import settings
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
    """A primary (standing) conversation participant is standing still, not walking."""
    return bool(standing) and not bool(moving)


def is_conversation_participant(standing: bool, moving: bool) -> bool:
    """Standing or sitting may join a conversation; walkers never do.

    Sitting people are only kept in a confirmed pair when a standing partner is
    present (enforced in ConversationClassifier); seated-only clusters never form.
    """
    return not bool(moving)


def _within_conversation_distance(a: Person, b: Person, *, mixed_posture: bool = False) -> bool:
    """Same depth band and close enough to talk. Distance never starts an interaction by itself."""
    ca, cb = _center(a.box), _center(b.box)
    dist = float(np.linalg.norm(ca - cb))
    ha, hb = _height(a.box), _height(b.box)
    scale = 0.5 * (ha + hb)
    # Standing+sitting boxes differ in height at the same desk; allow a looser ratio then.
    min_ratio = 0.35 if mixed_posture else settings.conversation_min_height_ratio
    if min(ha, hb) / max(ha, hb) < min_ratio:
        return False
    if (dist > max(settings.conversation_min_reach_px, settings.conversation_max_distance_heights * scale)
            or dist < max(18.0, 0.18 * scale)):
        return False
    vert_scale = 1.35 if mixed_posture else 1.0
    if abs(float(ca[1] - cb[1])) > max(160.0, settings.conversation_max_vertical_heights * scale * vert_scale):
        return False
    return True


def _neither_oriented(a: Person, b: Person) -> bool:
    """Both facing directions are visible and neither points toward the other."""
    facing_a = _facing_dir(a.kpts, a.box)
    facing_b = _facing_dir(b.kpts, b.box)
    if facing_a is None or facing_b is None:
        return False
    toward = _center(b.box) - _center(a.box)
    norm = float(np.linalg.norm(toward))
    if norm < 1e-6:
        return False
    toward = toward / norm
    return float(np.dot(facing_a, toward)) < 0.10 and float(np.dot(facing_b, -toward)) < 0.10


def _mutually_facing_away(a: Person, b: Person) -> bool:
    """Both people have a facing direction and each points away from the other."""
    facing_a = _facing_dir(a.kpts, a.box)
    facing_b = _facing_dir(b.kpts, b.box)
    if facing_a is None or facing_b is None:
        return False
    toward = _center(b.box) - _center(a.box)
    norm = float(np.linalg.norm(toward))
    if norm < 1e-6:
        return False
    toward = toward / norm
    return float(np.dot(facing_a, toward)) < -0.05 and float(np.dot(facing_b, -toward)) < -0.05


def _pair_talking(a: Person, b: Person, interaction_motion: bool = False,
                  *, mixed_posture: bool = False) -> bool:
    # Box height stands in for depth: a near and a far person can overlap in the image without
    # standing together, so pixel distance alone is not proximity.
    if not _within_conversation_distance(a, b, mixed_posture=mixed_posture):
        return False
    if a.kpts is None or b.kpts is None:
        return False
    # Clear orientation is sufficient; a gesture can support weaker orientation evidence.
    # 0.20 still rejects people who are merely beside each other and looking at the camera.
    alignment = 0.20 if not interaction_motion else 0.10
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
    # Pairs that already showed a real facing cue. Kept while both remain standing
    # together so a lost nose keypoint does not wipe a multi-minute conversation.
    engaged: dict[frozenset[str], int] = field(default_factory=dict)
    maxlen: int = 6
    min_true: int = 3
    gesture_memory_samples: int = 6
    # Samples one participant may disappear (occlusion, brief step) before the pair ends.
    hold_absent: int = 16
    # Samples both may be visible but not aimed at each other before an established pair ends.
    # Missing keypoints do not count: CCTV often loses the nose while people are still talking.
    hold_unaimed: int = 20

    def _bucket(self, keys: Iterable[str]) -> frozenset[str]:
        return frozenset(keys)

    def update(self, subjects: list[tuple]) -> dict[str, tuple[str, tuple[str, ...]]]:
        """subjects: (subject_key, person, moving[, standing=True]).

        Returns subject_key -> (kind, participants). Sitting↔sitting never confirms;
        a pair needs at least one standing member plus a facing/gesture cue (not proximity alone).
        """
        active_pairs: set[frozenset[str]] = set()
        by_key: dict[str, tuple[Person, bool, bool]] = {}
        for entry in subjects:
            if len(entry) >= 4:
                key, person, moving, standing = entry[0], entry[1], entry[2], entry[3]
            else:
                key, person, moving = entry[0], entry[1], entry[2]
                standing = True
            by_key[key] = (person, bool(moving), bool(standing))
        keys = list(by_key)
        present = set(keys)
        for key in list(self.pose_history):
            if key not in present:
                self.pose_history.pop(key, None)
                self.gesture_hold.pop(key, None)
        for key, (person, _, _) in by_key.items():
            previous = self.pose_history.get(key)
            if _gesture_motion(previous, person):
                self.gesture_hold[key] = self.gesture_memory_samples
            else:
                self.gesture_hold[key] = max(0, self.gesture_hold.get(key, 0) - 1)
            signature = _pose_signature(person)
            if signature is not None:
                self.pose_history[key] = signature
        for i, ka in enumerate(keys):
            pa, moving_a, standing_a = by_key[ka]
            for kb in keys[i + 1:]:
                pb, moving_b, standing_b = by_key[kb]
                if moving_a or moving_b:
                    continue
                # Sitting employees never form a conversation with only other sitting people.
                if not (standing_a or standing_b):
                    continue
                mixed = standing_a != standing_b
                if _pair_talking(
                    pa, pb, self.gesture_hold[ka] > 0 or self.gesture_hold[kb] > 0,
                    mixed_posture=mixed,
                ):
                    active_pairs.add(self._bucket((ka, kb)))

        watched = set(self.history) | active_pairs | set(self.engaged)
        confirmed_pairs: list[frozenset[str]] = []
        for pair in watched:
            hist = self.history.setdefault(pair, deque(maxlen=self.maxlen))
            oriented = pair in active_pairs
            hist.append(oriented)
            if oriented and sum(1 for value in hist if value) >= self.min_true:
                self.engaged[pair] = 0
                confirmed_pairs.append(pair)
                continue
            if pair not in self.engaged:
                if not any(hist):
                    del self.history[pair]
                continue
            members = [member for member in pair if member in present]
            if len(members) != 2:
                self.engaged[pair] += 1
                if self.engaged[pair] > self.hold_absent:
                    self.engaged.pop(pair, None)
                    self.history.pop(pair, None)
                continue
            person_a, _, standing_a = by_key[members[0]]
            person_b, _, standing_b = by_key[members[1]]
            if not (standing_a or standing_b):
                self.engaged.pop(pair, None)
                continue
            mixed = standing_a != standing_b
            # Established facing still counts while both stay together. A clear mutual
            # turn-away, or leaving conversational distance, ends it on this frame.
            # Visible-but-unaimed posture can continue briefly; lost keypoints do not end it.
            if (not _within_conversation_distance(person_a, person_b, mixed_posture=mixed)
                    or _mutually_facing_away(person_a, person_b)):
                self.engaged.pop(pair, None)
                continue
            if _neither_oriented(person_a, person_b):
                self.engaged[pair] += 1
                if self.engaged[pair] > self.hold_unaimed:
                    self.engaged.pop(pair, None)
                    continue
            else:
                self.engaged[pair] = 0
            confirmed_pairs.append(pair)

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
