"""Activity rule engine.

Pure state machine (no I/O, no OpenCV) so the business rules can be unit-tested with synthetic timelines.

Rules implemented
  STANDING_LONG         continuously standing (not sitting at a desk)
  MOVEMENT              continuously walking or moving around
  WORKSTATION_DEPARTURE continuous absence from a mapped workstation
  STANDING_PHONE_USAGE  phone use confirmed for a standing person
  INTERACTION           temporal visual classifier explicitly identifies a two-person interaction
  GROUP_DISCUSSION      temporal visual classifier explicitly identifies a group discussion

Each qualifying rule is an `Episode`: a condition that must stay true, tolerating short gaps (flicker or occlusion).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from ..config import settings
from .schedule import WorkSchedule

STANDING = "STANDING_LONG"
MOVEMENT = "MOVEMENT"
PHONE = "STANDING_PHONE_USAGE"
LEFT = "LEFT_SEAT"  # legacy database label; no longer emitted by this engine
DEPARTURE = "WORKSTATION_DEPARTURE"
INTERACTION = "INTERACTION"
GROUP_DISCUSSION = "GROUP_DISCUSSION"
KINDS = (STANDING, MOVEMENT, DEPARTURE, PHONE, INTERACTION, GROUP_DISCUSSION)
# Standing/walking/departure and conversation types fire as soon as confirmed.
# Phone usage keeps the historical two-minute gate.
IMMEDIATE_ACTIVITY_TYPES = (STANDING, MOVEMENT, DEPARTURE, INTERACTION, GROUP_DISCUSSION)
CONVERSATION_ACTIVITY_TYPES = (INTERACTION, GROUP_DISCUSSION)
QUALIFYING_ACTIVITY_TYPES = CONVERSATION_ACTIVITY_TYPES
QUALIFYING_LIMIT_S = 120.0
MIN_CONVERSATION_SAMPLE_FPS = 2.0


def activity_qualifies(kind: str, duration_s: float | None) -> bool:
    if kind not in QUALIFYING_ACTIVITY_TYPES or duration_s is None:
        return False
    return duration_s > QUALIFYING_LIMIT_S


@dataclass
class RuleConfig:
    standing_limit_s: float = settings.standing_limit_s
    standing_gap_s: float = settings.standing_gap_s
    phone_min_s: float = settings.phone_min_s
    phone_gap_s: float = settings.phone_gap_s
    departure_limit_s: float = settings.departure_limit_s
    away_min_s: float = settings.away_min_s
    away_return_s: float = settings.away_return_s

    @classmethod
    def from_settings(cls) -> "RuleConfig":
        return cls(settings.standing_limit_s, settings.standing_gap_s, settings.phone_min_s,
                   settings.phone_gap_s, settings.departure_limit_s, settings.away_min_s,
                   settings.away_return_s)

    def threshold(self, kind: str) -> float:
        if kind not in KINDS:
            raise ValueError(f"unsupported qualifying activity type: {kind}")
        # Duration is 0 on the first confirming sample and grows on the next,
        # so 0 captures the activity as soon as it is identified.
        if kind == MOVEMENT:
            return 3.0
        if kind in CONVERSATION_ACTIVITY_TYPES:
            return QUALIFYING_LIMIT_S
        if kind in IMMEDIATE_ACTIVITY_TYPES:
            return 0.0
        return QUALIFYING_LIMIT_S

    def gap(self, kind: str) -> float:
        return {
            STANDING: self.standing_gap_s,
            MOVEMENT: self.standing_gap_s,
            DEPARTURE: self.away_return_s,
            PHONE: self.phone_gap_s,
            INTERACTION: self.standing_gap_s,
            GROUP_DISCUSSION: self.standing_gap_s,
        }[kind]


@dataclass
class Episode:
    start: Optional[datetime] = None
    last_true: Optional[datetime] = None
    triggered: bool = False
    activity_id: Optional[int] = None

    @property
    def active(self) -> bool:
        return self.start is not None

    @property
    def duration_s(self) -> float:
        return (self.last_true - self.start).total_seconds() if self.active else 0.0

    def update(self, ts: datetime, cond: bool, gap_s: float) -> bool:
        """Feed one sample. Returns True when the episode has just ended (condition false for > gap_s)."""
        if cond:
            if self.start is None:
                self.start = ts
            self.last_true = ts
            return False
        return self.start is not None and (ts - self.last_true).total_seconds() > gap_s

    def reset(self) -> None:
        self.start = self.last_true = self.activity_id = None
        self.triggered = False

    def to_dict(self) -> dict:
        return {"start": self.start.isoformat() if self.start else None,
                "last_true": self.last_true.isoformat() if self.last_true else None,
                "triggered": self.triggered, "activity_id": self.activity_id}

    @classmethod
    def from_dict(cls, d: dict) -> "Episode":
        return cls(datetime.fromisoformat(d["start"]) if d.get("start") else None,
                   datetime.fromisoformat(d["last_true"]) if d.get("last_true") else None,
                   bool(d.get("triggered")), d.get("activity_id"))


@dataclass
class Obs:
    """What the vision layer saw for one subject in one sampled frame."""
    key: str                       # employee id when identity is confirmed, else "T<track_id>"
    employee_id: Optional[str]
    group: Optional[str]           # "C2C" | "DIALER" | None (unknown)
    standing: bool
    phone: bool = False
    interaction: Optional[str] = None
    participants: tuple[str, ...] = ()
    moving: bool = False
    identity_source: Optional[str] = None
    identity_confidence: Optional[float] = None


@dataclass
class Subject:
    key: str
    employee_id: Optional[str] = None
    group: Optional[str] = None
    participants: tuple[str, ...] = ()
    identity_source: Optional[str] = None
    identity_confidence: Optional[float] = None
    eps: dict = field(default_factory=lambda: {k: Episode() for k in KINDS})
    last_obs: Optional[datetime] = None


@dataclass
class EpisodeInfo:
    start: datetime
    end: datetime
    duration_s: float
    activity_id: Optional[int]


@dataclass
class EngineEvent:
    phase: str                      # "trigger" | "close"
    kind: str
    subject: Subject
    info: EpisodeInfo
    episode: Episode                # live episode (trigger) so the caller can store activity_id


class RuleEngine:
    def __init__(self, cfg: RuleConfig | None = None, schedule: WorkSchedule | None = None,
                 sample_s: float | None = None, enforce_schedule: bool = True,
                 enabled_kinds: tuple[str, ...] | list[str] | None = None):
        self.sample_s = sample_s if sample_s is not None else 1.0 / max(settings.sample_fps, 0.1)
        self.cfg = cfg or RuleConfig.from_settings()
        self.sched = schedule or WorkSchedule.from_settings()
        self.enforce_schedule = enforce_schedule
        kinds = tuple(enabled_kinds) if enabled_kinds else KINDS
        unknown = [kind for kind in kinds if kind not in KINDS]
        if unknown:
            raise ValueError(f"unsupported activity kinds: {unknown}")
        self.enabled_kinds = kinds
        self.subjects: dict[str, Subject] = {}
        self.last_ts: Optional[datetime] = None
        self.max_sample_gap_s = max(3.0, self.sample_s * 3.0)

    # ------------------------------------------------------------------ main step
    def step(self, ts: datetime, obs: list[Obs], expected: dict[str, str | None] | None = None,
             in_seat: set[str] | frozenset = frozenset()) -> list[EngineEvent]:
        """expected: subject key -> optional department group for workstation occupants.
        in_seat contains subjects positively observed inside their workstation zone."""
        events: list[EngineEvent] = []
        if self.last_ts is not None:
            gap = (ts - self.last_ts).total_seconds()
            if gap < 0 or gap > self.max_sample_gap_s:
                events.extend(self.close_all())
        self.last_ts = ts
        if self.enforce_schedule and not self.sched.is_active_time(ts):
            events.extend(self.close_all())
            return events
        expected = expected or {}
        by_key = {o.key: o for o in obs}
        for o in obs:
            s = self.subjects.setdefault(o.key, Subject(o.key))
            s.employee_id, s.group, s.last_obs = o.employee_id, o.group, ts
            s.participants = o.participants or (o.key,)
            s.identity_source = o.identity_source
            s.identity_confidence = o.identity_confidence
        for key, grp in expected.items():
            o = by_key.get(key)
            employee_id = o.employee_id if o else (None if key.startswith("T") else key)
            s = self.subjects.setdefault(key, Subject(key, employee_id, grp))
            s.employee_id, s.group = employee_id, grp or s.group

        for key in list(self.subjects):
            s = self.subjects[key]
            o = by_key.get(key)
            away = key in expected and o is not None and key not in in_seat
            conds = {
                STANDING: bool(o and o.standing and not o.moving and not o.phone and not o.interaction),
                MOVEMENT: bool(o and o.moving),
                DEPARTURE: away,
                PHONE: bool(o and o.standing and o.phone),
                INTERACTION: bool(o and o.standing and not o.moving and o.interaction == INTERACTION),
                GROUP_DISCUSSION: bool(o and o.standing and not o.moving
                                       and o.interaction == GROUP_DISCUSSION),
            }
            for kind in self.enabled_kinds:
                ep = s.eps[kind]
                if kind == DEPARTURE and key in in_seat:
                    if ep.active and ep.triggered:
                        events.append(EngineEvent("close", kind, s, self._info(ep, ts), ep))
                    ep.reset()
                    continue
                if ep.update(ts, conds[kind], self.cfg.gap(kind)):
                    if ep.triggered:
                        events.append(EngineEvent("close", kind, s, self._info(ep), ep))
                    ep.reset()
                elif ep.active and not ep.triggered and ep.duration_s > self.cfg.threshold(kind):
                    ep.triggered = True
                    events.append(EngineEvent("trigger", kind, s, self._info(ep), ep))
            # forget idle anonymous tracks
            if key.startswith("T") and not any(e.active for e in s.eps.values()) \
                    and s.last_obs and (ts - s.last_obs).total_seconds() > 600:
                del self.subjects[key]
        return events

    def _info(self, ep: Episode, end: datetime | None = None) -> EpisodeInfo:
        actual_end = end or ep.last_true
        return EpisodeInfo(ep.start, actual_end, (actual_end - ep.start).total_seconds(), ep.activity_id)

    def close_all(self) -> list[EngineEvent]:
        """End of working window / lunch / end of recording: close every open triggered episode."""
        events = []
        for s in self.subjects.values():
            for kind in self.enabled_kinds:
                ep = s.eps[kind]
                if ep.active and ep.triggered:
                    events.append(EngineEvent("close", kind, s, self._info(ep), ep))
                    ep.reset()
        self.subjects.clear()
        return events

    # ------------------------------------------------------------------ identity changes
    def rekey(self, old: str, new: str, employee_id: str, group: str) -> tuple[list[tuple[str, Optional[int]]], list[int]]:
        """A track (key 'T12') just got a confirmed identity. Merge its state into the employee's subject.
        Returns (relabelled [(kind, activity_id)], orphan activity ids that should be deleted)."""
        src = self.subjects.pop(old, None)
        if not src:
            return [], []
        dst = self.subjects.setdefault(new, Subject(new))
        dst.employee_id, dst.group = employee_id, group
        dst.last_obs = max([t for t in (dst.last_obs, src.last_obs) if t], default=None)
        relabelled, orphans = [], []
        for kind, ep in src.eps.items():
            if not ep.active:
                continue
            te = dst.eps[kind]
            if te.active:
                te.start = min(te.start, ep.start)
                te.last_true = max(te.last_true, ep.last_true)
                if ep.activity_id and te.activity_id and ep.activity_id != te.activity_id:
                    orphans.append(ep.activity_id)
                te.activity_id = te.activity_id or ep.activity_id
                te.triggered = te.triggered or ep.triggered
            else:
                dst.eps[kind] = ep
            relabelled.append((kind, dst.eps[kind].activity_id))
        return relabelled, orphans

    # ------------------------------------------------------------------ persistence (checkpoint / carry-over)
    def to_dict(self) -> dict:
        return {
            "last_ts": self.last_ts.isoformat() if self.last_ts else None,
            "subjects": {
                k: {"employee_id": s.employee_id, "group": s.group, "participants": list(s.participants),
                    "identity_source": s.identity_source, "identity_confidence": s.identity_confidence,
                    "eps": {kind: ep.to_dict() for kind, ep in s.eps.items() if ep.active}}
                for k, s in self.subjects.items() if any(ep.active for ep in s.eps.values())
            },
        }

    def load_dict(self, d: dict) -> None:
        self.subjects.clear()
        raw = d or {}
        if "subjects" in raw:
            self.last_ts = datetime.fromisoformat(raw["last_ts"]) if raw.get("last_ts") else None
            raw = raw.get("subjects") or {}
        else:
            self.last_ts = None
        for k, v in raw.items():
            s = Subject(k, v.get("employee_id"), v.get("group"),
                        tuple(v.get("participants") or (k,)))
            s.identity_source = v.get("identity_source")
            s.identity_confidence = v.get("identity_confidence")
            for kind, e in (v.get("eps") or {}).items():
                if kind in s.eps:
                    s.eps[kind] = Episode.from_dict(e)
            self.subjects[k] = s
