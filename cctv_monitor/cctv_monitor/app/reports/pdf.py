from __future__ import annotations

from html import escape
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

from ..pipeline.store import fetch_cctv_image
from .builder import hms

DARK, RED, GREY = colors.HexColor("#1f2a37"), colors.HexColor("#c62828"), colors.HexColor("#6b7785")


def _img(activity_id: int, image_type: str, h_mm: float, max_w_mm: float):
    stored = fetch_cctv_image(activity_id=activity_id, image_type=image_type)
    if not stored:
        return None
    content, _mime_type, _filename = stored
    im = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return None
    ar = im.shape[1] / im.shape[0]
    h = h_mm * mm
    w = min(h * ar, max_w_mm * mm)
    h = w / ar
    return Image(BytesIO(content), width=w, height=h)


def _time(value):
    return value.strftime("%H:%M:%S") if value else "N/A"


def _activity_time(activity: dict, key: str) -> str:
    if activity.get("timestamp_mode") == "video_relative":
        return activity.get(f"{key}_video_time") or "Video time unavailable"
    return _time(activity.get(key))


def _event_duration(seconds: float) -> str:
    return f"{seconds:.2f} s ({hms(seconds)})"


def _evidence_block(activity: dict, body_h_mm: float, body_w_mm: float, face_h_mm: float,
                    face_w_mm: float, small_style: ParagraphStyle):
    activity_id = activity["id"]
    body = _img(activity_id, "annotated", body_h_mm, body_w_mm) or _img(
        activity_id, "original", body_h_mm, body_w_mm
    )
    face = _img(activity_id, "face", face_h_mm, face_w_mm)
    if not body and not face:
        return None
    face_note = activity.get("face_status") or "unavailable"
    caption = Paragraph(
        f"{activity['evidence_ref']} {activity['label']}<br/>"
        f"{escape(_activity_time(activity, 'start'))}<br/>"
        f"Track {activity.get('track_id') or activity.get('person_id') or '-'}",
        small_style,
    )
    block = Table(
        [[body or Paragraph("Full-body unavailable", small_style),
          face or Paragraph(f"Face {face_note}", small_style)],
         [Paragraph("Full-body (red box)", small_style),
          Paragraph(f"Face crop ({face_note})", small_style)],
         [caption, ""]],
        colWidths=[body_w_mm * mm, face_w_mm * mm],
    )
    block.setStyle(TableStyle([("SPAN", (0, 2), (1, 2)), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return block


def build_pdf(rep: dict, path: Path) -> Path:
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], textColor=DARK, fontSize=18)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], textColor=DARK, fontSize=13, spaceBefore=8)
    H3 = ParagraphStyle("H3", parent=ss["Heading3"], textColor=DARK, fontSize=10.5, spaceBefore=6, spaceAfter=2)
    B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=8.5, leading=10.5)
    SM = ParagraphStyle("SM", parent=B, fontSize=7.5, leading=9, textColor=GREY)
    s = rep["summary"]
    doc = SimpleDocTemplate(str(path), pagesize=landscape(A4), leftMargin=12 * mm, rightMargin=12 * mm,
                            topMargin=12 * mm, bottomMargin=12 * mm,
                            title=f"Daily CCTV report {s['date']}"
                            + (f" job {s['job_id']}" if s.get("job_id") is not None else ""))
    job_scope = f" | Job #{s['job_id']}" if s.get("job_id") is not None else ""
    if s.get("sample_fps") is not None:
        job_scope += f" | sampled at {s['sample_fps']:g} fps"
    st = [Paragraph(f"Daily CCTV Activity Report - {s['date']}", H1),
          Paragraph(f"Generated {rep['generated_at']:%Y-%m-%d %H:%M}{job_scope} | cameras: {', '.join(s['cameras']) or 'n/a'} | "
                    f"videos processed: {s['videos_processed']}", SM),
          Paragraph(s.get("timestamp_warning", "Calendar-date report timestamps are verified CCTV timestamps."), SM),
          Spacer(1, 4 * mm)]
    kv = [["Employees monitored", s["employees_monitored"], "People with qualifying activity", s.get("persons_with_activities", 0)],
          ["Total violations", s["total_violations"], "Employees with violations", s["employees_with_violations"]],
          ["Estimated working time", hms(s["total_working_s"]), "Footage coverage", hms(s["total_coverage_s"])],
          ["Flagged standing time", hms(s["total_standing_s"]), "Flagged movement time", hms(s.get("total_movement_s", 0))],
          ["Excess break time", hms(s["total_excess_break_s"]), "", ""],
          ["People in conversations (temporary IDs)", s.get("persons_detected", 0),
           "Conversation event records", s.get("detection_records", 0)],
          ["Events without tracking ID", s["unidentified_events"],
           "Temporary-ID activity events", s.get("tracked_person_events", 0)]]
    kv.append(["Videos processed / total", f'{s["videos_processed"]} / {s.get("videos_total", s["videos_processed"])}',
               "Failed / pending chunks", f'{s.get("videos_failed", 0)} / {s.get("videos_pending", 0)}'])
    t = Table(kv, colWidths=[55 * mm, 35 * mm, 60 * mm, 35 * mm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("GRID", (0, 0), (-1, -1), .3, colors.lightgrey),
                           ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke), ("BACKGROUND", (2, 0), (2, -1), colors.whitesmoke)]))
    st += [t, Spacer(1, 3 * mm)]
    if s["violations_by_type"]:
        st.append(Paragraph("Violations by type: " + ", ".join(f"{k.replace('_', ' ').title()}: {v}" for k, v in s["violations_by_type"].items()), B))
    st += [Spacer(1, 3 * mm), Paragraph("Team-leader summary", H2)]
    rows = [["Team leader", "Employees", "Violations", "Flagged standing", "Movement", "Excess break"]]
    for tl in rep["team_leaders"]:
        x = tl["totals"]
        rows.append([tl["team_leader"], x["employees"], x["violations"], hms(x["standing_s"]),
                     hms(x["movement_s"]), hms(x["excess_break_s"])])
    t = Table(rows, colWidths=[58 * mm, 24 * mm, 24 * mm, 38 * mm, 35 * mm, 38 * mm], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), DARK), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), .3, colors.lightgrey)]))
    st.append(t)
    if rep.get("videos"):
        st += [Spacer(1, 3 * mm), Paragraph("Video/chunk processing", H2)]
        rows = [["Job", "Chunk", "Camera", "Chunk status", "Job status", "Recording date",
                 "Timestamp / date source", "Frames", "Error"]]
        for video in rep["videos"]:
            error = (video.get("error") or "-")[:240]
            rows.append([
                video["job_id"], Paragraph(escape(video["chunk"]), SM), video.get("camera") or "-",
                video.get("status") or "-", video.get("job_status") or "-",
                str(video.get("recording_date") or "N/A"),
                Paragraph(escape(f'{video.get("timestamp_source") or "unknown"} / '
                                 f'{video.get("recording_date_source") or "unavailable"}'), SM),
                video.get("frames_processed", 0), Paragraph(escape(error), SM),
            ])
        t = Table(rows, colWidths=[15 * mm, 45 * mm, 20 * mm, 22 * mm, 25 * mm, 24 * mm,
                                   36 * mm, 15 * mm, 70 * mm],
                  repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), DARK),
                               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                               ("GRID", (0, 0), (-1, -1), .3, colors.lightgrey),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        st.append(t)

    for tl in rep["team_leaders"]:
        st += [PageBreak(), Paragraph(f"Team leader: {tl['team_leader']}", H2)]
        for p in tl["employees"]:
            tt = p["totals"]
            head = Paragraph(f"<b>{p['employee_id']} - {p['name']}</b> &nbsp; {p['department']} ({p['group']}) | {p['designation']} | "
                             f"estimated work: {hms(tt['working_s'])} ({tt['coverage_pct']:.0f}% footage coverage) | "
                             f"violations: <font color='#c62828'><b>{tt['violations']}</b></font>", H3)
            b = p["breaks"]
            bl = " | ".join(
                f"{k.title()}: {hms(v['taken_s'])} of {hms(v['allowed_s'])} (excess {hms(v['excess_s'])})"
                + (", periods " + "; ".join(
                    f"{x['start']:%H:%M:%S}-{x['end']:%H:%M:%S} ({hms(x['duration_s'])})"
                    for x in v.get("periods", [])) if v.get("periods") else "")
                for k, v in b.items()
            ) or "no breaks detected"
            counts = p["activity_counts"]
            blk = [head, Paragraph(f"Activities: {counts['total_activities']} | GD: {counts['group_discussions']} | "
                                   f"Interactions: {counts['interactions']} | Phone: {counts['phone_usage']} | "
                                   f"Workstation departures: {counts['workstation_departures']} | "
                                   f"Standing / wandering: {counts['standing_wandering']} | Movement: "
                                   f"{counts['movement_events']} ({hms(tt['movement_s'])}) | "
                                   f"Standing duration: {hms(tt['standing_s'])} | Left-seat break intervals: "
                                   f"{tt['left_seat_events']} (away {hms(tt['away_s'])}) | Breaks - {bl}", SM)]
            if p["activities"]:
                rows = [["Ref", "Temporary ID", "Job", "Video/chunk", "Activity", "Start", "End",
                         "Duration", "Detected", "Confidence", "Identity", "Identity source", "Session"]]
                for a in p["activities"]:
                    rows.append([a["evidence_ref"], a.get("person_id") or "-", a.get("job_id") or "-",
                                 Paragraph(escape(a.get("video_reference") or "-"), SM),
                                 a["label"] + (" *" if a["is_violation"] else ""),
                                 _activity_time(a, "start"), _activity_time(a, "end"), _event_duration(a["duration_s"]),
                                 _activity_time(a, "detection"),
                                 f'{a["confidence"]:.0%}' if a.get("confidence") is not None else "N/A",
                                 a["identity_status"] or "unknown",
                                 a["identity_source"] or a["identity_status"] or "-", a["session"] or "-"])
                t = Table(rows, colWidths=[15 * mm, 20 * mm, 13 * mm, 32 * mm, 38 * mm, 17 * mm, 17 * mm,
                                           20 * mm, 18 * mm, 16 * mm, 20 * mm, 25 * mm, 16 * mm], repeatRows=1)
                t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), GREY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                                       ("FONTSIZE", (0, 0), (-1, -1), 7.5), ("GRID", (0, 0), (-1, -1), .25, colors.lightgrey)]))
                blk.append(t)
            evidence_blocks = [
                block for a in p["activities"]
                if (block := _evidence_block(a, 48, 58, 48, 36, SM)) is not None
            ]
            if p["activities"] and evidence_blocks:
                st.append(KeepTogether(blk + [Spacer(1, 1.5 * mm), evidence_blocks[0]]))
                st.extend(evidence_blocks[1:])
            elif p["activities"]:
                st.append(KeepTogether(blk))
            else:
                blk.append(Paragraph("No activities detected.", SM))
                st.append(KeepTogether(blk))
            st.append(Spacer(1, 3 * mm))

    if rep.get("tracked_people"):
        st += [PageBreak(), Paragraph("Temporary person-wise activity (ByteTrack IDs)", H2),
               Paragraph("IDs are temporary tracking labels, not employee identities. Break periods are clipped to work sessions; "
                         "the 13:30-14:00 lunch interval is excluded.", B)]
        for p in rep["tracked_people"]:
            tt, breaks = p["totals"], p["breaks"]
            head = Paragraph(f"<b>{p['person_id']}</b> &nbsp; Camera {p['camera'] or 'n/a'} | Job #{p['job_id']} | "
                             f"estimated work {hms(tt['working_s'])} ({hms(tt['coverage_s'])} covered) | "
                             f"violations {tt['violations']}", H3)
            break_text = " | ".join(
                f"{name.title()}: {hms(b['taken_s'])} / {hms(b['allowed_s'])} allowed "
                f"(excess {hms(b['excess_s'])})"
                + (", " + "; ".join(f"{x['start']:%H:%M:%S}-{x['end']:%H:%M:%S} ({hms(x['duration_s'])})"
                                    for x in b["periods"]) if b["periods"] else "")
                for name, b in breaks.items()
            ) or "No workstation departures recorded."
            counts = p["activity_counts"]
            rows = [["Ref", "Video/chunk", "Activity", "Start", "End", "Duration", "Detected",
                     "Confidence", "Identity", "Session"]]
            for a in p["activities"]:
                rows.append([a["evidence_ref"], Paragraph(escape(a.get("video_reference") or "-", SM)),
                             a["label"] + (" *" if a["is_violation"] else ""),
                             _activity_time(a, "start"), _activity_time(a, "end"), _event_duration(a["duration_s"]),
                             _activity_time(a, "detection"),
                             f'{a["confidence"]:.0%}' if a.get("confidence") is not None else "N/A",
                             a["identity_status"] or "unknown", a["session"] or "-"])
            t = Table(rows, colWidths=[18 * mm, 38 * mm, 42 * mm, 18 * mm, 18 * mm, 22 * mm,
                                       20 * mm, 17 * mm, 22 * mm, 18 * mm], repeatRows=1)
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), GREY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                                   ("FONTSIZE", (0, 0), (-1, -1), 7.5), ("GRID", (0, 0), (-1, -1), .25, colors.lightgrey)]))
            images = [
                block for a in p["activities"]
                if (block := _evidence_block(a, 46, 58, 46, 36, SM)) is not None
            ]
            summary = Paragraph(f"Activities: {counts['total_activities']} | GD: {counts['group_discussions']} | "
                                f"Interactions: {counts['interactions']} | Phone: {counts['phone_usage']} | "
                                f"Workstation departures: {counts['workstation_departures']} | "
                                f"Standing / wandering: {counts['standing_wandering']} | "
                                f"Movement: {counts['movement_events']} ({hms(tt['movement_s'])}) | "
                                f"Standing: {hms(tt['standing_s'])} | Left-seat events: {tt['left_seat_events']} "
                                f"(away {hms(tt['away_s'])}) | Breaks: {break_text}", SM)
            if images:
                st.append(KeepTogether([head, summary, t, images[0]]))
                st.extend(images[1:])
            else:
                st += [head, summary, t]
            st.append(Spacer(1, 4 * mm))

    if rep["unidentified"]:
        st += [PageBreak(), Paragraph("Unidentified / uncertain subjects (need manual review)", H2),
               Paragraph("These events could not be attributed to an employee with enough confidence and are NOT counted against anyone.", B)]
        rows = [["Ref", "Job", "Video/chunk", "Activity", "Start", "Duration", "Camera", "Candidate"]]
        for a in rep["unidentified"]:
            rows.append([a["evidence_ref"], a.get("job_id") or "-",
                         Paragraph(escape(a.get("video_reference") or "-", SM)), a["label"],
                         _activity_time(a, "start"), _event_duration(a["duration_s"]),
                         a["camera"] or "-", a["candidate"] or "-"])
        t = Table(rows, colWidths=[20 * mm, 14 * mm, 38 * mm, 50 * mm, 25 * mm, 28 * mm,
                                   30 * mm, 28 * mm], repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), GREY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("FONTSIZE", (0, 0), (-1, -1), 7.5), ("GRID", (0, 0), (-1, -1), .25, colors.lightgrey)]))
        st.append(t)
    st += [Spacer(1, 5 * mm), Paragraph("* = counted as a violation. Red-box evidence uses the captured CCTV frame; "
                                       "posture detection is probabilistic - verify against the original frame.", SM)]

    def footer(c, d):
        c.saveState(); c.setFont("Helvetica", 7); c.setFillColor(GREY)
        c.drawString(12 * mm, 6 * mm, f"CCTV Activity Report {s['date']}"); c.drawRightString(landscape(A4)[0] - 12 * mm, 6 * mm, f"Page {d.page}")
        c.restoreState()
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.build(st, onFirstPage=footer, onLaterPages=footer)
    return path
