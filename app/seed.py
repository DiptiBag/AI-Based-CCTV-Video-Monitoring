"""Load the sample employee records (MySQL integration comes later and will write to the same table)."""
from __future__ import annotations

import csv
import json

from .config import ROOT, settings
from .db import Employee, SessionLocal, init_schema


def seed_sample_employees() -> int:
    init_schema()
    seats = json.loads((ROOT / "data" / "seats_sample.json").read_text(encoding="utf-8"))
    n = 0
    with SessionLocal() as db:
        with open(ROOT / "data" / "employees_sample.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                e = db.get(Employee, r["employee_id"]) or Employee(employee_id=r["employee_id"], name=r["name"], department=r["department"])
                e.name, e.department, e.designation = r["name"], r["department"], r["designation"]
                e.team_leader, e.seat_camera = r["team_leader"], r["seat_camera"]
                e.seat_polygon = seats.get(r["employee_id"])
                db.add(e)
                n += 1
        db.commit()
    return n
