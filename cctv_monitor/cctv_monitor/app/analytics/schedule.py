"""Working-hours / lunch / break-session logic (pure functions, no I/O)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Optional

from ..config import settings


@dataclass
class WorkSchedule:
    work_start: time = settings.work_start
    work_end: time = settings.work_end
    lunch_start: time = settings.lunch_start
    lunch_end: time = settings.lunch_end
    allowance_s: float = settings.break_allowance_min * 60.0

    @classmethod
    def from_settings(cls) -> "WorkSchedule":
        return cls(settings.work_start, settings.work_end, settings.lunch_start, settings.lunch_end,
                   settings.break_allowance_min * 60.0)

    def _at(self, d: date, t: time) -> datetime:
        return datetime.combine(d, t)

    def sessions(self, d: date) -> dict[str, tuple[datetime, datetime]]:
        return {
            "morning": (self._at(d, self.work_start), self._at(d, self.lunch_start)),
            "afternoon": (self._at(d, self.lunch_end), self._at(d, self.work_end)),
        }

    def session_of(self, ts: datetime) -> Optional[str]:
        """'morning' 09:30-13:30, 'afternoon' 14:00-18:30, None for lunch / outside working hours."""
        for name, (a, b) in self.sessions(ts.date()).items():
            if a <= ts < b:
                return name
        return None

    def is_active_time(self, ts: datetime) -> bool:
        return self.session_of(ts) is not None

    def next_active_after(self, ts: datetime) -> Optional[datetime]:
        """If ts is inside lunch / before work, the next moment monitoring resumes; None if after work."""
        if self.is_active_time(ts):
            return ts
        s = self.sessions(ts.date())
        for name in ("morning", "afternoon"):
            if ts < s[name][0]:
                return s[name][0]
        return None

    def clip(self, start: datetime, end: datetime) -> list[tuple[str, datetime, datetime]]:
        """Split [start,end] into per-session pieces, dropping lunch and non-working time."""
        out = []
        d = start.date()
        while d <= end.date():
            for name, (a, b) in self.sessions(d).items():
                s, e = max(start, a), min(end, b)
                if e > s:
                    out.append((name, s, e))
            d += timedelta(days=1)
        return out
