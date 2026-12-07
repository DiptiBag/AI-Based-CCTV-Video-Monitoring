"""Break accounting: time away from seat, per session, minus the 15-minute allowance."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from .schedule import WorkSchedule


def merge_intervals(iv: list[tuple[datetime, datetime]]) -> list[tuple[datetime, datetime]]:
    out: list[tuple[datetime, datetime]] = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


@dataclass
class SessionBreak:
    session: str
    allowed_s: float
    taken_s: float
    excess_s: float
    exceeded_at: datetime | None      # moment the cumulative break passed the allowance
    last_end: datetime | None         # end of the last away interval in the session


def session_breaks(intervals: list[tuple[datetime, datetime]], sched: WorkSchedule) -> dict[str, SessionBreak]:
    """intervals = away-from-seat periods of ONE employee on ONE day. Lunch is never counted."""
    per: dict[str, list[tuple[datetime, datetime]]] = {"morning": [], "afternoon": []}
    for s, e in merge_intervals(intervals):
        for name, cs, ce in sched.clip(s, e):
            per[name].append((cs, ce))
    result: dict[str, SessionBreak] = {}
    for name, ivs in per.items():
        ivs = merge_intervals(ivs)
        total = sum((e - s).total_seconds() for s, e in ivs)
        excess = max(0.0, total - sched.allowance_s)
        crossed = None
        if excess > 0:
            acc = 0.0
            for s, e in ivs:
                d = (e - s).total_seconds()
                if acc + d > sched.allowance_s:
                    crossed = s + timedelta(seconds=sched.allowance_s - acc)
                    break
                acc += d
        result[name] = SessionBreak(name, sched.allowance_s, total, excess, crossed, ivs[-1][1] if ivs else None)
    return result
