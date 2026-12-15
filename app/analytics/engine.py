"""Activity rule engine.

Pure state machine (no I/O, no OpenCV) so the business rules can be unit-tested with synthetic timelines.

Rules implemented
  STANDING_LONG         continuously standing alone for more than 10 minutes
  MOVEMENT              continuously walking or moving around
  WORKSTATION_DEPARTURE continuous absence from a mapped workstation
  STANDING_PHONE_USAGE  phone use confirmed for a standing person
  INTERACTION           temporal visual classifier explicitly identifies a two-person interaction (>10 min)
  GROUP_DISCUSSION      temporal visual classifier explicitly identifies a group discussion (>10 min)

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
# Standing person observation helper label. Not a qualifying standing-interaction activity.
# Seated people must never be persisted under this type.
PERSON_DETECTED = "PERSON_DETECTED"
KINDS = (STANDING, MOVEMENT, DEPARTURE, PHONE, INTERACTION, GROUP_DISCUSSION)
# Evidence is written on trigger for these kinds. Standing / conversations still use the
# >600s duration gate below; only movement/departure remain immediate.
IMMEDIATE_ACTIVITY_TYPES = (STANDING, MOVEMENT, DEPARTURE, INTERACTION, GROUP_DISCUSSION)
CONVERSATION_ACTIVITY_TYPES = (INTERACTION, GROUP_DISCUSSION)
# Production standing-activity mode: alone standing + one-to-one + group discussions.
STANDING_FOCUS_ACTIVITY_TYPES = (STANDING, INTERACTION, GROUP_DISCUSSION)
QUALIFYING_ACTIVITY_TYPES = STANDING_FOCUS_ACTIVITY_TYPES
QUALIFYING_LIMIT_S = 600.0
# Optional high-coverage rate for brief interactions. Jobs default to settings.sample_fps
# (typically 0.5) so analysis targets ≥2× real-time; callers may still request 2.0 explicitly.
MIN_CONVERSATION_SAMPLE_FPS = 2.0
# Someone joining an existing standing conversation must stay this long (continuously, in CCTV time)
# before counting as a participant; people walking past and pausing briefly never do.
CONVERSATION_MEMBER_MIN_S = 30.0


def activity_qualifies(kind: str, duration_s: float | None) -> bool:
    if kind not in QUALIFYING_ACTIVITY_TYPES or duration_s is None:
        return False
    return duration_s > QUALIFYING_LIMIT_S


def is_standing_focus_mode(enabled_kinds: tuple[str, ...] | list[str] | None) -> bool:
    """Jobs that only run standing / standing-interaction detection (full coverage, no schedule skip)."""
    kinds = tuple(enabled_kinds or ())
    return bool(kinds) and set(kinds) <= set(STANDING_FOCUS_ACTIVITY_TYPES)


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
        # Duration is 0 on the first confirming sample and grows on the next.
        # Standing alone and standing conversations require strictly more than 10 minutes.
        if kind == MOVEMENT:
            return 3.0
        if kind == STANDING or kind in CONVERSATION_ACTIVITY_TYPES:
            return QUALIFYING_LIMIT_S
        if kind in IMMEDIATE_ACTIVITY_TYPES:
            return 0.0
        return self.phone_min_s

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
    # One continuous standing-conversation timer per subject: members joining or leaving
    # (one-to-one <-> group) never restart it. Kind follows the largest simultaneous group.
    conv_members: set = field(default_factory=set)
    conv_max_size: int = 0
    conv_kind: Optional[str] = None
    # Member key -> [first, last] continuous CCTV time seen in this conversation.
    conv_seen: dict = field(default_factory=dict)


@dataclass
class EpisodeInfo:
    start: datetime
    end: datetime
    duration_s: float
    activity_id: Optional[int]
    # Conversation episodes: every subject key that took part while the timer ran.
    members: tuple[str, ...] = ()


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
        # Standing-interaction jobs exclude lunch only; legacy full-kind jobs keep full hours.
        self.lunch_only = is_standing_focus_mode(kinds)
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
            if gap < 0:
                events.extend(self.close_all())
            elif gap > self.max_sample_gap_s:
                # Verified CCTV lunch seeks must not close open episodes: the activity
                # continues with lunch excluded from duration (see _episode_duration).
                bridged = (
                    self.enforce_schedule
                    and self.sched.gap_is_inactive(
                        self.last_ts, ts, lunch_only=self.lunch_only
                    )
                )
                if not bridged:
                    events.extend(self.close_all())
        self.last_ts = ts
        if self.enforce_schedule and self._excluded_now(ts):
            # Pause only: no new triggers, remarks, or duration growth during lunch.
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

        conv_store = self._conversation_store()
        for key in list(self.subjects):
            s = self.subjects[key]
            o = by_key.get(key)
            away = key in expected and o is not None and key not in in_seat
            # Stationary, classified as talking with ≥1 other person, and the cluster still
            # includes a standing partner this sample. Sitting↔sitting never qualifies;
            # sitting is only counted while interacting with a standing employee.
            talking = self._conversation_talking(o, by_key)
            conds = {
                STANDING: bool(o and o.standing and not o.moving and not o.phone and not o.interaction),
                MOVEMENT: bool(o and o.moving),
                DEPARTURE: away,
                PHONE: bool(o and o.standing and o.phone),
                INTERACTION: talking,
                GROUP_DISCUSSION: talking,
            }
            for kind in self.enabled_kinds:
                if kind in CONVERSATION_ACTIVITY_TYPES:
                    if kind == conv_store:
                        self._step_conversation(s, o, ts, talking, events)
                    continue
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
                elif ep.active and not ep.triggered and self._episode_duration(ep) > self.cfg.threshold(kind):
                    ep.triggered = True
                    events.append(EngineEvent("trigger", kind, s, self._info(ep), ep))
            # forget idle anonymous tracks
            if key.startswith("T") and not any(e.active for e in s.eps.values()) \
                    and s.last_obs and (ts - s.last_obs).total_seconds() > 600:
                del self.subjects[key]
        return events

    @staticmethod
    def _conversation_talking(o: Optional[Obs], by_key: dict[str, Obs]) -> bool:
        """True when this subject is in a verified conversation that still has a standing member."""
        if o is None or o.moving:
            return False
        if o.interaction not in CONVERSATION_ACTIVITY_TYPES or len(o.participants or ()) < 2:
            return False
        return any(
            (partner := by_key.get(member)) is not None
            and partner.standing and not partner.moving
            for member in o.participants
        )

    def _conversation_store(self) -> Optional[str]:
        """Episode slot that holds the single conversation timer."""
        if INTERACTION in self.enabled_kinds:
            return INTERACTION
        if GROUP_DISCUSSION in self.enabled_kinds:
            return GROUP_DISCUSSION
        return None

    def _conversation_kind(self, s: Subject) -> Optional[str]:
        kind = GROUP_DISCUSSION if s.conv_max_size >= 3 else INTERACTION
        return kind if kind in self.enabled_kinds else None

    @staticmethod
    def _reset_conversation(s: Subject, ep: Episode) -> None:
        ep.reset()
        s.conv_members = set()
        s.conv_max_size = 0
        s.conv_kind = None
        s.conv_seen = {}

    @staticmethod
    def _settled_members(s: Subject, members: tuple[str, ...], ts: datetime,
                         gap_s: float) -> tuple[str, ...]:
        """Members of a 3+ person cluster who stayed at least CONVERSATION_MEMBER_MIN_S.

        Pairs count immediately (unchanged). Returns () while fewer than two members of a
        larger cluster have settled, so a passer-by never turns a talk into a group discussion.
        """
        for key in members:
            span = s.conv_seen.get(key)
            if span is None or (ts - span[1]).total_seconds() > gap_s:
                span = [ts, ts]
            span[1] = ts
            s.conv_seen[key] = span
        if len(members) <= 2:
            return members
        settled = tuple(
            key for key in members
            if (s.conv_seen[key][1] - s.conv_seen[key][0]).total_seconds() >= CONVERSATION_MEMBER_MIN_S
        )
        return settled if len(settled) >= 2 else ()

    def _step_conversation(self, s: Subject, o: Optional[Obs], ts: datetime, talking: bool,
                           events: list[EngineEvent]) -> None:
        store = self._conversation_store()
        ep = s.eps[store]
        if talking:
            members = self._settled_members(s, tuple(o.participants), ts, self.cfg.gap(store))
            if members:
                s.participants = members
                s.conv_members.update(members)
                s.conv_max_size = max(s.conv_max_size, len(members))
        if ep.update(ts, talking, self.cfg.gap(store)):
            if ep.triggered:
                kind = self._conversation_kind(s) or s.conv_kind or store
                events.append(EngineEvent("close", kind, s, self._info(ep, members=s.conv_members), ep))
            self._reset_conversation(s, ep)
            return
        if ep.active and not ep.triggered and self._episode_duration(ep) > self.cfg.threshold(store):
            kind = self._conversation_kind(s)
            if kind is None:
                return
            ep.triggered = True
            s.conv_kind = kind
            events.append(EngineEvent("trigger", kind, s, self._info(ep, members=s.conv_members), ep))

    def _excluded_now(self, ts: datetime) -> bool:
        if not self.enforce_schedule:
            return False
        if self.lunch_only:
            return self.sched.is_lunch(ts)
        return not self.sched.is_active_time(ts)

    def _episode_duration(self, ep: Episode, end: datetime | None = None) -> float:
        """Eligible CCTV seconds for thresholds/remarks. Lunch is excluded when schedule is enforced."""
        actual_end = end or ep.last_true
        if not ep.active or actual_end is None:
            return 0.0
        if self.enforce_schedule:
            return self.sched.eligible_seconds(ep.start, actual_end, lunch_only=self.lunch_only)
        return (actual_end - ep.start).total_seconds()

    def _info(self, ep: Episode, end: datetime | None = None, members=()) -> EpisodeInfo:
        actual_end = end or ep.last_true
        return EpisodeInfo(ep.start, actual_end, self._episode_duration(ep, actual_end), ep.activity_id,
                           tuple(sorted(members)))

    def close_all(self) -> list[EngineEvent]:
        """End of recording / unverified gap: close every open triggered episode."""
        events = []
        conv_store = self._conversation_store()
        for s in self.subjects.values():
            for kind in self.enabled_kinds:
                if kind in CONVERSATION_ACTIVITY_TYPES and kind != conv_store:
                    continue
                ep = s.eps[kind]
                if ep.active and ep.triggered:
                    if kind in CONVERSATION_ACTIVITY_TYPES:
                        out_kind = self._conversation_kind(s) or s.conv_kind or kind
                        events.append(EngineEvent("close", out_kind, s,
                                                  self._info(ep, members=s.conv_members), ep))
                        self._reset_conversation(s, ep)
                    else:
                        events.append(EngineEvent("close", kind, s, self._info(ep), ep))
                        ep.reset()
        self.subjects.clear()
        return events

    # ------------------------------------------------------------------ identity changes
    def rekey(self, old: str, new: str, employee_id: str, group: str) -> tuple[list[tuple[str, Optional[int]]], list[int]]:
        """A track (key 'T12') just got a confirmed identity. Merge its state into the employee's subject.
        Returns (relabelled [(kind, activity_id)], orphan activity ids that should be deleted)."""
        src = self.subjects.pop(old, None)
        # Other subjects' conversation members refer to the old track key; relabel so a
        # newly identified participant is not counted twice.
        for other in self.subjects.values():
            if old in other.conv_members:
                other.conv_members.discard(old)
                other.conv_members.add(new)
            if old in other.conv_seen:
                span = other.conv_seen.pop(old)
                kept = other.conv_seen.get(new)
                other.conv_seen[new] = [min(span[0], kept[0]), max(span[1], kept[1])] if kept else span
        if not src:
            return [], []
        dst = self.subjects.setdefault(new, Subject(new))
        dst.employee_id, dst.group = employee_id, group
        dst.last_obs = max([t for t in (dst.last_obs, src.last_obs) if t], default=None)
        dst.conv_members |= {new if m == old else m for m in src.conv_members}
        for member, span in src.conv_seen.items():
            member = new if member == old else member
            kept = dst.conv_seen.get(member)
            dst.conv_seen[member] = [min(span[0], kept[0]), max(span[1], kept[1])] if kept else list(span)
        dst.conv_max_size = max(dst.conv_max_size, src.conv_max_size)
        dst.conv_kind = dst.conv_kind or src.conv_kind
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
                    "conv_members": sorted(s.conv_members), "conv_max_size": s.conv_max_size,
                    "conv_kind": s.conv_kind,
                    "conv_seen": {m: [a.isoformat(), b.isoformat()] for m, (a, b) in s.conv_seen.items()},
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
            s.conv_members = set(v.get("conv_members") or ())
            s.conv_max_size = int(v.get("conv_max_size") or 0)
            s.conv_kind = v.get("conv_kind")
            s.conv_seen = {
                m: [datetime.fromisoformat(a), datetime.fromisoformat(b)]
                for m, (a, b) in (v.get("conv_seen") or {}).items()
            }
            for kind, e in (v.get("eps") or {}).items():
                if kind in s.eps:
                    s.eps[kind] = Episode.from_dict(e)
            self.subjects[k] = s
