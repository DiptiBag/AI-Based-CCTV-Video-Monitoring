from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from ..pipeline.store import fetch_cctv_image
from .builder import hms

HEAD = PatternFill("solid", fgColor="1F2A37")
HFONT = Font(bold=True, color="FFFFFF")
RED = PatternFill("solid", fgColor="FDE2E2")


def _sheet(wb, title, headers, widths):
    ws = wb.create_sheet(title)
    ws.append(headers)
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
        c = ws.cell(1, i)
        c.fill, c.font, c.alignment = HEAD, HFONT, Alignment(vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"
    return ws


def _thumb(activity_id: int, image_type: str, tmp: Path, name: str, h=240, max_w=420):
    stored = fetch_cctv_image(activity_id=activity_id, image_type=image_type)
    if not stored:
        return None
    img = cv2.imdecode(np.frombuffer(stored[0], np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    s = min(h / img.shape[0], max_w / img.shape[1], 1.0)
    size = (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s)))
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    out = tmp / name
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return XLImage(str(out))


def build_excel(rep: dict, path: Path) -> Path:
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    s = rep["summary"]
    rows = [("Daily CCTV activity report", s["date"]), ("Generated", rep["generated_at"].strftime("%Y-%m-%d %H:%M")),
            *([("Job ID", s["job_id"])] if s.get("job_id") is not None else []),
            *([("Video date", s["video_date"])] if s.get("video_date") else []),
            *([("Floor", s["floor"])] if s.get("floor") else []),
            *([("Video remarks", s["video_remarks"])] if s.get("video_remarks") else []),
    *([("Sampling rate (samples per second)", s["sample_fps"])] if s.get("sample_fps") is not None else []),
            ("Timestamp policy", s.get("timestamp_warning", "Only verified CCTV timestamps are included.")),
            ("Employees monitored", s["employees_monitored"]),
            ("People with qualifying activity", s.get("persons_with_activities", 0)),
            ("Employees with violations", s["employees_with_violations"]),
            ("Total violations", s["total_violations"]),
            *[(f"  {k}", v) for k, v in s["violations_by_type"].items()],
            ("Estimated working time (covered footage)", hms(s["total_working_s"])),
            ("Footage coverage (scheduled hours)", hms(s["total_coverage_s"])),
            ("Total standing time (flagged)", hms(s["total_standing_s"])),
            ("Total movement time (flagged)", hms(s.get("total_movement_s", 0))),
            ("Total excess break time", hms(s["total_excess_break_s"])),
            ("People in conversations (temporary IDs)", s.get("persons_detected", 0)),
            ("Conversation event records", s.get("detection_records", 0)),
            ("Unidentified events (need review)", s["unidentified_events"]),
            ("Legacy seat-attributed employee events", s["seat_assigned_identity_events"]),
            ("Temporary-ID activity events", s.get("tracked_person_events", 0)),
            ("Videos processed", s["videos_processed"]),
            ("Videos total", s.get("videos_total", s["videos_processed"])),
            ("Failed video chunks", s.get("videos_failed", 0)),
            ("Pending video chunks", s.get("videos_pending", 0)),
            ("Running video chunks", s.get("videos_running", 0)),
            ("Skipped video chunks", s.get("videos_skipped", 0)),
            ("Cameras", ", ".join(s["cameras"]))]
    for r in rows:
        ws.append(r)
    ws["A1"].font = Font(bold=True, size=14)
    ws.column_dimensions["A"].width = 52
    ws.column_dimensions["B"].width = 30

    videos = _sheet(wb, "Video processing",
                    ["Job ID", "Video / chunk", "Camera", "Chunk status", "Job status",
                 "Timestamp source", "Recording date", "Recording-date source", "Start time", "Duration (s)",
                 "Progress", "Frames processed", "Error"],
                [12, 45, 16, 16, 24, 18, 16, 20, 22, 14, 12, 18, 60])
    for video in rep.get("videos", []):
        videos.append([
            video["job_id"], video["chunk"], video["camera"], video["status"], video["job_status"],
            video["timestamp_source"], video.get("recording_date"), video.get("recording_date_source"),
            video["start_time"], video["duration_s"], video["progress"], video["frames_processed"],
            video["error"],
        ])
        for cell in videos[videos.max_row]:
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    w = _sheet(wb, "Employee-wise", ["Employee ID", "Name", "Department", "Group", "Designation", "Team leader",
                                     "Est. working time", "Footage coverage", "Coverage %", "Violations",
                                     "Total activities", "Group discussions", "Interactions", "Phone usage",
                                     "Workstation departures", "Standing / wandering", "Standing duration",
                                     "Movement events", "Movement duration",
                                     "Left-seat events", "Away time",
                                     "Morning break (taken/allowed)", "Morning excess", "Afternoon break (taken/allowed)",
                                     "Afternoon excess", "Total excess break"],
               [12, 22, 14, 9, 18, 20, 16, 16, 12, 10, 14, 14, 12, 12, 16, 16, 16, 14, 16, 16, 12, 12, 18, 12, 18, 12, 14])
    for p in rep["people"]:
        b, t, c = p["breaks"], p["totals"], p["activity_counts"]
        m, a = b.get("morning", {}), b.get("afternoon", {})
        w.append([p["employee_id"], p["name"], p["department"], p["group"], p["designation"], p["team_leader"],
                  hms(t["working_s"]), hms(t["coverage_s"]), round(t["coverage_pct"], 1), t["violations"],
                  c["total_activities"], c["group_discussions"], c["interactions"], c["phone_usage"],
                  c["workstation_departures"], c["standing_wandering"], hms(t["standing_s"]),
                  c["movement_events"], hms(t["movement_s"]),
                  t["left_seat_events"], hms(t["away_s"]),
                  f'{hms(m.get("taken_s", 0))} / {hms(m.get("allowed_s", 900))}', hms(m.get("excess_s", 0)),
                  f'{hms(a.get("taken_s", 0))} / {hms(a.get("allowed_s", 900))}', hms(a.get("excess_s", 0)),
                  hms(t["excess_break_s"])])
        if t["violations"]:
            for c in w[w.max_row]:
                c.fill = RED

    w = _sheet(wb, "Person-wise", ["Temporary ID", "Camera", "Job", "Est. working time",
                                   "Footage coverage", "Violations", "Total activities", "Group discussions",
                                   "Interactions", "Phone usage", "Workstation departures", "Standing / wandering",
                                   "Standing duration", "Movement events", "Movement duration", "Left-seat events", "Away time",
                                   "Morning breaks (taken/allowed)", "Morning excess",
                                   "Afternoon breaks (taken/allowed)", "Afternoon excess", "Total excess break"],
               [16, 14, 10, 18, 18, 12, 14, 14, 12, 12, 16, 16, 16, 14, 16, 16, 14, 12, 24, 16, 24, 16, 18])
    for p in rep.get("tracked_people", []):
        b, t, c = p["breaks"], p["totals"], p["activity_counts"]
        m, a = b.get("morning", {}), b.get("afternoon", {})
        w.append([p["person_id"], p["camera"], p["job_id"], hms(t["working_s"]), hms(t["coverage_s"]),
                  t["violations"], c["total_activities"], c["group_discussions"], c["interactions"],
                  c["phone_usage"], c["workstation_departures"], c["standing_wandering"],
                  hms(t["standing_s"]), c["movement_events"], hms(t["movement_s"]),
                  t["left_seat_events"], hms(t["away_s"]),
                  f'{hms(m.get("taken_s", 0))} / {hms(m.get("allowed_s", 900))}', hms(m.get("excess_s", 0)),
                  f'{hms(a.get("taken_s", 0))} / {hms(a.get("allowed_s", 900))}', hms(a.get("excess_s", 0)),
                  hms(t["excess_break_s"])])
        if t["violations"]:
            for c in w[w.max_row]:
                c.fill = RED

    w = _sheet(wb, "Break periods", ["Employee ID", "Name", "Session", "Break #", "Start", "End", "Duration",
                                     "Session total", "Allowed", "Excess"],
               [14, 24, 14, 10, 22, 22, 14, 14, 14, 14])
    for p in rep["people"]:
        for session, summary in p["breaks"].items():
            for i, period in enumerate(summary.get("periods", []), 1):
                w.append([p["employee_id"], p["name"], session, i, period["start"], period["end"],
                          hms(period["duration_s"]), hms(summary.get("taken_s", 0)),
                          hms(summary.get("allowed_s", 900)), hms(summary.get("excess_s", 0))])

    w = _sheet(wb, "Team-leader-wise", ["Team leader", "Employees", "Violations", "Flagged standing",
                                        "Movement duration", "Excess break"], [24, 12, 12, 18, 18, 16])
    for tl in rep["team_leaders"]:
        t = tl["totals"]
        w.append([tl["team_leader"], t["employees"], t["violations"], hms(t["standing_s"]),
                  hms(t["movement_s"]), hms(t["excess_break_s"])])

    w = _sheet(wb, "Activities", ["Original frame", "Red-box evidence", "Ref", "Temporary ID", "Employee ID",
                                  "Name", "Department", "Team leader", "Activity", "Violation", "Session",
                                  "Recording date", "Recording-date source", "Timestamp mode", "Start", "End",
                                  "Duration", "Detection timestamp", "Identity status", "Identity source",
                                  "Detection confidence", "Camera", "Notes", "Annotated in PostgreSQL",
                                  "Original in PostgreSQL", "Job ID", "Video / chunk"],
               [16, 22, 11, 14, 11, 20, 12, 18, 22, 9, 10, 16, 20, 16, 22, 22, 11, 22, 14, 14, 20, 10, 40, 18, 18, 12, 45])
    tmp = path.parent / f".xl_{path.stem}"
    tmp.mkdir(exist_ok=True)
    items = ([(p, a) for p in rep["people"] for a in p["activities"]]
             + [({"employee_id": "", "name": "", "department": "", "team_leader": ""}, a)
                for p in rep.get("tracked_people", []) for a in p["activities"]]
             + [({"employee_id": "", "name": "UNIDENTIFIED", "department": "", "team_leader": ""}, a)
                for a in rep["unidentified"]])
    for p, a in items:
        w.append([None, None, a["evidence_ref"], a.get("person_id"), p["employee_id"], p["name"], p["department"],
              p["team_leader"], a["label"], "YES" if a["is_violation"] else "no", a["session"],
              a.get("recording_date"), a.get("recording_date_source"), a.get("timestamp_mode"),
              a.get("start_video_time") if a.get("timestamp_mode") == "video_relative" else a["start"],
              a.get("end_video_time") if a.get("timestamp_mode") == "video_relative" else a["end"],
              f'{a["duration_s"]:.2f} s ({hms(a["duration_s"])})',
              a.get("detection_video_time") if a.get("timestamp_mode") == "video_relative" else a["detection_time"],
              a["identity_status"],
                  a["identity_source"], a["confidence"],
                  a["camera"], a["notes"], "yes" if "annotated" in a.get("image_types", set()) else "no",
                  "yes" if "original" in a.get("image_types", set()) else "no",
                  a.get("job_id"), a.get("video_reference")])
        r = w.max_row
        w.row_dimensions[r].height = 180
        original = _thumb(a["id"], "original", tmp, f"o{a['id']}.jpg")
        evidence = _thumb(a["id"], "annotated", tmp, f"e{a['id']}.jpg")
        if original:
            w.add_image(original, f"A{r}")
        if evidence:
            w.add_image(evidence, f"B{r}")
        if a["is_violation"]:
            for c in w[r]:
                c.fill = RED

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    shutil.rmtree(tmp, ignore_errors=True)   # thumbnails are embedded in the workbook now
    return path
