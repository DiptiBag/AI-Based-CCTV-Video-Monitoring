from __future__ import annotations

import base64
from datetime import datetime
from html import escape
from pathlib import Path

from ..pipeline.store import fetch_cctv_image
from .builder import hms

CONVERSATION_TYPES = {"INTERACTION", "GROUP_DISCUSSION"}


def _image_data(activity_id: int, image_type: str) -> str | None:
    stored = fetch_cctv_image(activity_id=activity_id, image_type=image_type)
    if stored is None:
        return None
    image, mime, _filename = stored
    if not mime.startswith("image/"):
        return None
    if not image:
        return None
    return f"data:{mime};base64,{base64.b64encode(image).decode('ascii')}"


def _time(activity: dict, key: str) -> str:
    if activity.get("timestamp_mode") == "video_relative":
        return activity.get(f"{key}_video_time") or "Video time unavailable"
    field = "detection_time" if key == "detection" else key
    value = activity.get(field)
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return str(value) if value else "N/A"


def _event_card(activity: dict) -> str:
    activity_id = activity["id"]
    evidence = _image_data(activity_id, "annotated") or _image_data(activity_id, "original")
    face = _image_data(activity_id, "face")
    confidence = activity.get("confidence")
    confidence_text = f"{float(confidence):.1%}" if isinstance(confidence, (int, float)) else "N/A"
    duration = float(activity.get("duration_s") or 0)
    track_id = activity.get("track_id")
    person = activity.get("person_id") or (f"Track {track_id}" if track_id is not None else "Unknown")
    face_status = activity.get("face_status") or "unavailable"
    if not face:
        face_status = "unavailable"
    if face:
        face_markup = (
            f'<figure><img src="{face}" alt="Face crop for {escape(str(person))}" loading="lazy">'
            f'<figcaption>Face crop · {escape(str(face_status).replace("_", " "))}</figcaption></figure>'
        )
    else:
        face_markup = (
            f'<div class="missing">Face image unavailable'
            f'<span>{escape(str(face_status).replace("_", " "))}</span></div>'
        )
    if evidence:
        evidence_markup = (
            f'<figure><img src="{evidence}" alt="Interaction evidence for {escape(str(person))}" loading="lazy">'
            '<figcaption>Interaction evidence</figcaption></figure>'
        )
    else:
        evidence_markup = '<div class="missing">Evidence image unavailable</div>'
    return f"""
    <article class="event">
      <div class="event-heading">
        <h3>{escape(str(activity.get("label") or "Standing and Talking"))}</h3>
        <span class="confidence">Confidence {confidence_text}</span>
      </div>
      <dl>
        <div><dt>Tracking ID</dt><dd>{escape(str(track_id if track_id is not None else "Unavailable"))}</dd></div>
        <div><dt>Start</dt><dd>{escape(_time(activity, "start"))}</dd></div>
        <div><dt>End</dt><dd>{escape(_time(activity, "end"))}</dd></div>
        <div><dt>Detected</dt><dd>{escape(_time(activity, "detection"))}</dd></div>
        <div><dt>Duration</dt><dd>{escape(hms(duration))}</dd></div>
      </dl>
      <div class="evidence-grid">{evidence_markup}{face_markup}</div>
    </article>"""


def _qualifying_activities(person: dict) -> list[dict]:
    return [
        activity for activity in person.get("activities", [])
        if activity.get("type") in CONVERSATION_TYPES and activity.get("is_violation")
    ]


def build_html(rep: dict, path: Path) -> Path:
    """Write a standalone HTML report with evidence embedded as data URLs."""
    groups: list[tuple[str, str, list[dict]]] = []
    for person in rep.get("people", []):
        activities = _qualifying_activities(person)
        if activities:
            title = f"{person.get('employee_id', 'Employee')} · {person.get('name', 'Unknown')}"
            details = " · ".join(filter(None, [
                person.get("department"),
                person.get("designation"),
                f"Team lead: {person.get('team_leader')}" if person.get("team_leader") else "",
            ]))
            groups.append((title, details, activities))
    for person in rep.get("tracked_people", []):
        activities = _qualifying_activities(person)
        if activities:
            title = str(person.get("person_id") or f"Track {person.get('track_id', 'Unknown')}")
            details = " · ".join(filter(None, [
                f"Camera: {person.get('camera')}" if person.get("camera") else "",
                f"Job #{person.get('job_id')}" if person.get("job_id") is not None else "",
                "Temporary tracker ID; not an employee identity",
            ]))
            groups.append((title, details, activities))
    for activity in rep.get("unidentified", []):
        if activity.get("type") in CONVERSATION_TYPES and activity.get("is_violation"):
            groups.append(("Unidentified person", "Tracking identity unavailable", [activity]))

    events = [activity for _, _, activities in groups for activity in activities]
    unique_tracks = {
        (activity.get("job_id"), activity.get("camera"), activity.get("track_id"))
        for activity in events if activity.get("track_id") is not None
    }
    summary = rep.get("summary", {})
    persons_count = summary.get("persons_detected", len(unique_tracks))
    face_count = sum("face" in activity.get("image_types", set()) and activity.get("face_status") == "available"
                     for activity in events)
    sections = []
    for title, details, activities in groups:
        sections.append(
            f'<section class="person"><header><h2>{escape(str(title))}</h2>'
            f'<p>{escape(str(details))}</p></header>'
            + "".join(_event_card(activity) for activity in activities)
            + "</section>"
        )
    content = "".join(sections) or '<p class="empty">No confirmed standing interaction events in this report.</p>'
    day = escape(str(rep.get("date") or summary.get("date") or ""))
    job_id = summary.get("job_id")
    job_label = f" · Job #{escape(str(job_id))}" if job_id is not None else ""
    floor_label = f" · Floor {escape(str(summary['floor']))}" if summary.get("floor") else ""
    remarks_html = (
        f"<p class=\"muted\">Video remarks: {escape(str(summary['video_remarks']))}</p>"
        if summary.get("video_remarks") else ""
    )
    generated = rep.get("generated_at")
    generated_text = generated.strftime("%Y-%m-%d %H:%M") if isinstance(generated, datetime) else ""
    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CCTV Standing Interaction Report · {day}</title>
  <style>
    :root {{ color-scheme: light; --ink:#192434; --muted:#64748b; --line:#dbe3ec; --accent:#176b87; --paper:#f3f6fa; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:var(--paper); color:var(--ink); font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }}
    main {{ max-width:1100px; margin:auto; padding:32px 20px 56px; }}
    .hero {{ background:#102a43; color:#fff; border-radius:18px; padding:28px; }}
    .hero h1 {{ margin:0 0 4px; font-size:clamp(1.5rem,4vw,2.2rem); }}
    .hero p {{ margin:4px 0 0; color:#d5e5f2; }}
    .metrics {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin:18px 0 28px; }}
    .metric,.person {{ background:#fff; border:1px solid var(--line); border-radius:14px; }}
    .metric {{ padding:16px; }} .metric span {{ display:block; color:var(--muted); font-size:.88rem; }}
    .metric strong {{ font-size:1.55rem; }}
    .person {{ overflow:hidden; margin:18px 0; }}
    .person>header {{ padding:18px 20px; border-bottom:1px solid var(--line); background:#fbfdff; }}
    .person h2 {{ margin:0; font-size:1.2rem; }} .person header p {{ margin:3px 0 0; color:var(--muted); }}
    .event {{ padding:18px 20px 22px; border-bottom:1px solid var(--line); }}
    .event:last-child {{ border-bottom:0; }}
    .event-heading {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; }}
    .event h3 {{ margin:0; font-size:1.05rem; }} .confidence {{ color:var(--accent); font-weight:650; }}
    dl {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px 18px; margin:14px 0; }}
    dl div {{ min-width:0; }} dt {{ color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.04em; }}
    dd {{ margin:2px 0 0; overflow-wrap:anywhere; font-variant-numeric:tabular-nums; }}
    .evidence-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr)); gap:14px; }}
    figure {{ margin:0; }} img {{ display:block; max-width:100%; max-height:430px; object-fit:contain; background:#e9eef4; border-radius:10px; }}
    figcaption {{ margin-top:5px; color:var(--muted); font-size:.85rem; }}
    .missing {{ min-height:72px; display:flex; flex-direction:column; justify-content:center; padding:12px; border:1px dashed #b9c5d3; border-radius:10px; color:var(--muted); }}
    .missing span {{ font-size:.85rem; }} .empty {{ padding:24px; background:white; border-radius:12px; }}
    footer {{ color:var(--muted); font-size:.82rem; padding-top:8px; }}
    @media(max-width:520px) {{ main {{ padding:16px 10px 32px; }} .hero {{ padding:20px; }} .event,.person>header {{ padding:15px; }} }}
    @media print {{ body {{ background:#fff; }} main {{ max-width:none; padding:0; }} .person,.metric {{ break-inside:avoid; }} }}
  </style>
</head>
<body><main>
  <header class="hero"><h1>Standing Activity Report</h1>
    <p>{day}{job_label}{floor_label} · Generated {escape(generated_text)}</p>
    {remarks_html}
    <p>Visual standing detections are estimates; verify important events against the source footage.</p>
  </header>
  <section class="metrics" aria-label="Report summary">
    <div class="metric"><span>Standing activity events</span><strong>{len(events)}</strong></div>
    <div class="metric"><span>Unique tracked persons</span><strong>{persons_count}</strong></div>
    <div class="metric"><span>Usable face crops</span><strong>{face_count}</strong></div>
    <div class="metric"><span>Faces unavailable / low quality</span><strong>{max(0, len(events) - face_count)}</strong></div>
  </section>
  <h2>Employees and interactions</h2>
  {content}
  <footer>Evidence images are embedded in this HTML file. No external image files or services are required.</footer>
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
    return path
