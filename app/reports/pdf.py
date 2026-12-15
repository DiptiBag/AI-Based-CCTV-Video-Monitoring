from __future__ import annotations

from datetime import datetime
from html import escape
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ..pipeline.store import fetch_cctv_image
from .builder import TYPE_LABEL, hms

DARK, GREY = colors.HexColor("#1f2a37"), colors.HexColor("#6b7785")

# Same scope as the sidebar Detections page.
DETECTION_PAGE_TYPES = ("PERSON_DETECTED", "STANDING_LONG", "INTERACTION", "GROUP_DISCUSSION")
QUALIFYING_TYPES = {"STANDING_LONG", "INTERACTION", "GROUP_DISCUSSION"}
_PRINT_DPI = 200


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
    # Embed at print resolution (200 DPI) instead of the full stored frame; full-HD evidence for every
    # detection otherwise makes a day's PDF hundreds of megabytes.
    target_w = max(1, int(round(w / mm / 25.4 * _PRINT_DPI)))
    if im.shape[1] > target_w:
        im = cv2.resize(im, (target_w, max(1, int(round(target_w / ar)))), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return Image(BytesIO(encoded.tobytes() if ok else content), width=w, height=h)


def _time(value):
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return str(value) if value else "N/A"


def _activity_time(activity: dict, key: str) -> str:
    if activity.get("timestamp_mode") == "video_relative":
        return activity.get(f"{key}_video_time") or "Video time unavailable"
    if key == "detection":
        return _time(activity.get("detection_time") or activity.get("detection"))
    return _time(activity.get(key) or activity.get(f"{key}_time"))


def _event_duration(seconds: float) -> str:
    return f"{seconds:.2f} s ({hms(seconds)})"


def _remarks(activity: dict) -> str:
    notes = (activity.get("notes") or "").strip()
    return notes or "No remarks"


def _label(activity: dict) -> str:
    if activity.get("label"):
        return str(activity["label"])
    return TYPE_LABEL.get(activity.get("type"), activity.get("type") or "Detection")


def _who(activity: dict) -> str:
    employee_id = activity.get("employee_id")
    if employee_id:
        name = activity.get("employee_name") or activity.get("name") or ""
        return f"{employee_id} · {name}".strip(" ·")
    person = activity.get("person_id")
    if person:
        return f"Unknown · {person}"
    track = activity.get("track_id")
    if track is not None:
        return f"Unknown · Person {track}"
    return "Unknown"


def _video_ref(activity: dict) -> str:
    parts = []
    if activity.get("job_id") is not None:
        parts.append(f"Job #{activity['job_id']}")
    if activity.get("video_id") is not None:
        parts.append(f"Video #{activity['video_id']}")
    ref = (
        activity.get("footage_name")
        or activity.get("video_reference")
        or (Path(activity["video_path"]).name if activity.get("video_path") else "")
    )
    if ref:
        parts.append(ref)
    return " · ".join(parts) or "-"


def _footage_meta_line(activity: dict) -> str:
    """Manual job labels entered at upload (date / floor / remarks)."""
    parts = []
    if activity.get("video_date"):
        parts.append(f"Video date: {activity['video_date']}")
    if activity.get("floor"):
        parts.append(f"Floor: {activity['floor']}")
    if activity.get("video_remarks"):
        parts.append(f"Remarks: {activity['video_remarks']}")
    return " · ".join(parts)


def _group_detections_by_footage(detections: list[dict]) -> list[tuple[str, dict, list[dict]]]:
    """Group evidence by source footage for footage-wise PDF sections."""
    groups: dict[tuple, list[dict]] = {}
    order: list[tuple] = []
    for activity in detections:
        footage = (
            activity.get("footage_name")
            or activity.get("video_reference")
            or (Path(activity["video_path"]).name if activity.get("video_path") else "Footage")
        )
        key = (
            activity.get("job_id"),
            footage,
            activity.get("video_date"),
            activity.get("floor"),
            activity.get("video_remarks"),
        )
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(activity)
    out = []
    for key in order:
        job_id, footage, video_date, floor, remarks = key
        meta = {
            "job_id": job_id,
            "footage_name": footage,
            "video_date": video_date,
            "floor": floor,
            "video_remarks": remarks,
        }
        out.append((footage, meta, groups[key]))
    return out


_TIMESTAMP_SOURCE_LABEL = {
    "overlay": "CCTV overlay OCR", "metadata": "embedded metadata", "inferred": "adjacent verified CCTV chunk",
    "video_relative": "video-relative time", "filename": "filename (unverified)",
    "override": "manual override (unverified)", "missing": "unavailable",
}


def _timestamp_line(activity: dict) -> str:
    """Same camera-time wording as the Detections card."""
    source = activity.get("timestamp_source")
    label = _TIMESTAMP_SOURCE_LABEL.get(source, "source not recorded")
    if activity.get("timestamp_mode") == "video_relative":
        return activity.get("timestamp_warning") or "Camera date/time unavailable; this event uses video-relative time."
    if source not in ("overlay", "metadata"):
        return f"Camera time source: {label}. Verify before using activity times."
    return f"Camera timestamp: {label}"


def _recording_date_line(activity: dict) -> str:
    if not activity.get("recording_date"):
        return ""
    source = activity.get("recording_date_source") or "source unavailable"
    if activity.get("timestamp_mode") == "verified_camera" and source in ("overlay", "metadata"):
        label = "CCTV overlay" if source == "overlay" else "recorder metadata"
        return f"CCTV recording date {activity['recording_date']} (read from {label})."
    return (
        f"Recording date {activity['recording_date']} ({source}); "
        "this is a grouping date, not verified camera time."
    )


def _cell(content, style: ParagraphStyle, missing: str):
    return content if content is not None else Paragraph(missing, style)


def _sort_key(activity: dict):
    start = activity.get("start") or activity.get("start_time") or datetime.min
    return (start, activity.get("id") or 0)


def flatten_detection_activities(rep: dict) -> list[dict]:
    """Flatten report rows into the same detection set shown on the Detections page."""
    items: list[dict] = []
    for team in rep.get("team_leaders") or []:
        for person in team.get("employees") or []:
            for activity in person.get("activities") or []:
                if activity.get("type") in DETECTION_PAGE_TYPES:
                    items.append({
                        **activity,
                        "employee_id": activity.get("employee_id") or person.get("employee_id"),
                        "employee_name": activity.get("employee_name") or person.get("name"),
                        "department": activity.get("department") or person.get("department"),
                        "team_leader": activity.get("team_leader") or person.get("team_leader"),
                        "name": person.get("name"),
                    })
    for person in rep.get("tracked_people") or []:
        for activity in person.get("activities") or []:
            if activity.get("type") in DETECTION_PAGE_TYPES:
                items.append({
                    **activity,
                    "person_id": activity.get("person_id") or person.get("person_id"),
                    "camera": activity.get("camera") or person.get("camera"),
                    "job_id": activity.get("job_id") if activity.get("job_id") is not None else person.get("job_id"),
                })
    for activity in rep.get("unidentified") or []:
        if activity.get("type") in DETECTION_PAGE_TYPES:
            items.append(activity)
    items.extend(rep.get("person_detections") or [])
    # Newest first, matching /api/activities order used by Detections.
    return sorted(items, key=_sort_key, reverse=True)


def _participant_label(participant: dict) -> str:
    if participant.get("label"):
        return str(participant["label"]).replace(" | ", " · ")
    if participant.get("employee_id"):
        return str(participant["employee_id"])
    track = participant.get("track_id")
    return f"Unknown · Person {track}" if track is not None else "Unknown"


def _participant_faces(activity: dict, small_style: ParagraphStyle):
    """Row of per-participant face crops (one per tracking ID) for standing conversations."""
    participants = activity.get("participants") or []
    if activity.get("type") not in ("INTERACTION", "GROUP_DISCUSSION") or not participants:
        return None
    cells, captions = [], []
    for participant in participants[:6]:
        image_type = participant.get("face_image_type")
        face = _img(activity["id"], image_type, 30, 28) if image_type else None
        view = (participant.get("face_view") or "").replace("_", " ")
        cells.append(face if face is not None else Paragraph("Face image unavailable", small_style))
        captions.append(Paragraph(
            f"{escape(_participant_label(participant))}<br/>"
            f"Track {escape(str(participant.get('track_id', '-')))}"
            + (f" · {escape(view)}" if face is not None and view else ""),
            small_style,
        ))
    table = Table([cells, captions], colWidths=[31 * mm] * len(cells))
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOX", (0, 0), (-1, -1), 0.3, colors.lightgrey),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.lightgrey),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
    ]))
    return table


def _detection_card(activity: dict, small_style: ParagraphStyle, body_style: ParagraphStyle):
    activity_id = activity["id"]
    participants = activity.get("participants") or []
    conversation = activity.get("type") in ("INTERACTION", "GROUP_DISCUSSION")
    participant_line = ""
    if conversation and participants:
        count = max(int(activity.get("participant_count") or 0), len(participants))
        names = ", ".join(_participant_label(p) for p in participants)
        participant_line = (
            f"<b>Participants ({count}):</b> {escape(names)}<br/>"
        )
    original = _img(activity_id, "original", 46, 70)
    annotated = _img(activity_id, "annotated", 46, 70)
    face = _img(activity_id, "face", 46, 42)
    face_note = (activity.get("face_status") or "unavailable").replace("_", " ")
    body = annotated or original
    body_caption = "Full-body (red box)" if annotated else "Original CCTV frame"
    confidence = activity.get("confidence")
    confidence_text = (
        f"{float(confidence) * 100:.0f}%" if isinstance(confidence, (int, float)) else "unavailable"
    )
    violation = "" if activity.get("is_violation") else " (not a violation)"
    recording_date = _recording_date_line(activity)
    footage_meta = _footage_meta_line(activity)
    details = Paragraph(
        f"<b>{escape(_who(activity))}</b><br/>"
        f"<b>{escape(_label(activity))}{escape(violation)}</b><br/>"
        f"Start {escape(_activity_time(activity, 'start'))} – End {escape(_activity_time(activity, 'end'))} · "
        f"{escape(_event_duration(activity.get('duration_s') or 0))} · "
        f"{escape(str(activity.get('evidence_ref') or ''))}<br/>"
        f"{participant_line}"
        f"Camera {escape(str(activity.get('camera') or 'N/A'))} · "
        f"Track {escape(str(activity.get('track_id') if activity.get('track_id') is not None else activity.get('person_id') or '-'))} · "
        f"Identity {escape(str(activity.get('identity_status') or 'unknown'))}<br/>"
        f"{escape(_video_ref(activity))}<br/>"
        + (f"{escape(footage_meta)}<br/>" if footage_meta else "")
        + (f"{escape(recording_date)}<br/>" if recording_date else "")
        + f"Detection confidence {escape(confidence_text)}<br/>"
        f"{escape(_timestamp_line(activity))}<br/>"
        f"<b>Remarks:</b> {escape(_remarks(activity))}",
        body_style,
    )
    images = Table(
        [[
            _cell(body, small_style, "Full-body evidence unavailable"),
            _cell(face, small_style, f"Face {face_note}"),
            _cell(original if annotated and original else None, small_style,
                  "Original frame unavailable" if annotated else ""),
        ], [
            Paragraph(body_caption, small_style),
            Paragraph(f"Face crop ({escape(face_note)})", small_style),
            Paragraph("Original frame" if annotated else "", small_style),
        ]],
        colWidths=[70 * mm, 42 * mm, 70 * mm],
    )
    images.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
    ]))
    faces_row = _participant_faces(activity, small_style)
    rows = [[images]]
    if faces_row is not None:
        rows.append([Paragraph("<b>Participant face images (per tracking ID)</b>", small_style)])
        rows.append([faces_row])
    rows.append([details])
    card = Table(rows, colWidths=[190 * mm])
    card.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.4, colors.lightgrey),
        ("BACKGROUND", (0, len(rows) - 1), (-1, len(rows) - 1), colors.Color(0.97, 0.97, 0.97)),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return card


def build_pdf(rep: dict, path: Path) -> Path:
    """Build a Detections-page PDF: person detections + standing conversations with evidence."""
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], textColor=DARK, fontSize=18)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], textColor=DARK, fontSize=13, spaceBefore=8)
    B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=8.5, leading=11)
    SM = ParagraphStyle("SM", parent=B, fontSize=7.5, leading=9, textColor=GREY)
    s = rep["summary"]
    # Prefer the exact Detections-page record set when the caller supplies it.
    detections = rep["detections"] if "detections" in rep else flatten_detection_activities(rep)
    filters = rep.get("detection_filters") or {}
    filter_labels = {
        "timestamp_mode": {"verified_camera": "Verified CCTV time only", "video_relative": "Video-relative only"}
        .get(filters.get("timestamp_mode"), filters.get("timestamp_mode")),
        "employee_id": filters.get("employee_id"),
        "camera_id": filters.get("camera_id"),
        "type": TYPE_LABEL.get(filters.get("type"), filters.get("type")),
    }
    filter_text = " | ".join(
        f"{name}: {filter_labels[key]}"
        for key, name in (("timestamp_mode", "Time mode"), ("employee_id", "Employee"),
                          ("camera_id", "Camera"), ("type", "Activity type"))
        if filter_labels[key]
    )
    person_rows = [a for a in detections if a.get("type") == "PERSON_DETECTED"]
    conversation_rows = [
        a for a in detections
        if a.get("type") in QUALIFYING_TYPES and a.get("is_violation")
    ]
    unique_tracks = {
        (a.get("camera") or "", a.get("track_id"))
        for a in person_rows if a.get("track_id") is not None
    }
    people_detected = len(unique_tracks) or len(person_rows)

    doc = SimpleDocTemplate(
        str(path), pagesize=landscape(A4),
        leftMargin=12 * mm, rightMargin=12 * mm, topMargin=12 * mm, bottomMargin=12 * mm,
        title=f"Detections report {s['date']}"
        + (f" job {s['job_id']}" if s.get("job_id") is not None else ""),
    )
    job_scope = f" | Job #{s['job_id']}" if s.get("job_id") is not None else ""
    floor_scope = f" | Floor: {escape(str(s['floor']))}" if s.get("floor") else ""
    date_scope = f" | Video date: {escape(str(s['video_date']))}" if s.get("video_date") else ""
    remarks_line = (
        f"Video remarks: {escape(str(s['video_remarks']))}" if s.get("video_remarks") else ""
    )
    st = [
        Paragraph(f"Detections Report - {s['date']}", H1),
        Paragraph(
            f"Generated {rep['generated_at']:%Y-%m-%d %H:%M}{job_scope}{floor_scope}{date_scope} | "
            f"cameras: {', '.join(s.get('cameras') or []) or 'n/a'} | "
            f"{len(detections)} saved evidence records"
            + (f" | Filters: {escape(filter_text)}" if filter_text else ""),
            SM,
        ),
    ]
    if remarks_line:
        st.append(Paragraph(remarks_line, SM))
    st += [
        Paragraph(
            "Detected people (any posture) and standing conversations with saved CCTV evidence. "
            "Person Detection shows every tracked person with a bounding box and Tracking ID. "
            "Standing Interaction records still require stationary standing participants and more than "
            "600 continuous seconds (10 minutes) of CCTV time.",
            B,
        ),
        Spacer(1, 3 * mm),
    ]
    kpi = Table(
        [[
            Paragraph(f"<b>{people_detected}</b><br/>People detected", B),
            Paragraph(f"<b>{len(person_rows)}</b><br/>Person detection records", B),
            Paragraph(f"<font color='#c62828'><b>{len(conversation_rows)}</b></font><br/>Qualifying conversations", B),
        ]],
        colWidths=[60 * mm, 65 * mm, 65 * mm],
    )
    kpi.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.3, colors.lightgrey),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.lightgrey),
        ("BACKGROUND", (0, 0), (-1, -1), colors.whitesmoke),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    st += [kpi, Spacer(1, 4 * mm), Paragraph("Detection evidence (footage-wise)", H2)]

    if not detections:
        st.append(Paragraph("No saved evidence records match this selection.", SM))
    else:
        for section_index, (footage, meta, items) in enumerate(_group_detections_by_footage(detections)):
            if section_index:
                st.append(Spacer(1, 4 * mm))
            header = f"Footage: {escape(str(footage))}"
            if meta.get("job_id") is not None:
                header += f" · Job #{meta['job_id']}"
            st.append(Paragraph(header, H2))
            meta_line = _footage_meta_line(meta)
            if meta_line:
                st.append(Paragraph(escape(meta_line), SM))
            st.append(Paragraph(
                "Event times below are taken from the CCTV footage clock (overlay/metadata).",
                SM,
            ))
            for i, activity in enumerate(items):
                st.append(Spacer(1, 3 * mm if i else 2 * mm))
                st.append(_detection_card(activity, SM, B))

    st += [
        Spacer(1, 5 * mm),
        Paragraph(
            "Full-body evidence prefers the annotated red-box frame and also shows the original CCTV frame when both "
            "are stored. Face crops and remarks are included when available. Temporary tracking IDs are not employee "
            "identities.",
            SM,
        ),
    ]

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(GREY)
        canvas.drawString(12 * mm, 6 * mm, f"Detections Report {s['date']}")
        canvas.drawRightString(landscape(A4)[0] - 12 * mm, 6 * mm, f"Page {doc_.page}")
        canvas.restoreState()

    path.parent.mkdir(parents=True, exist_ok=True)
    doc.build(st, onFirstPage=footer, onLaterPages=footer)
    return path
