from datetime import date
from pathlib import Path

import cv2
import requests

from app.db import Activity, SessionLocal
from app.pipeline.store import abs_evidence
from app.reports.builder import build_daily_report
from app.reports.pdf import build_pdf

OUT = Path(r"C:\Users\USER\Downloads\cctv_monitor\cctv_monitor\data\tmp_job7_verify")
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    with SessionLocal() as db:
        acts = db.query(Activity).filter_by(job_id=7).order_by(Activity.id).all()
        for a in acts:
            for kind, rel in (("orig", a.original_path), ("ann", a.annotated_path), ("face", a.face_path)):
                if not rel:
                    continue
                path = abs_evidence(rel)
                img = cv2.imread(str(path)) if path else None
                print(f"id={a.id} track={a.track_id} {kind} shape={None if img is None else img.shape} path={path}")
                if img is not None and kind == "ann":
                    dest = OUT / f"{a.id}_track{a.track_id}_ann.jpg"
                    cv2.imwrite(str(dest), img)
            fq = a.frame_quality if isinstance(a.frame_quality, dict) else {}
            print(
                f"  meta face_status={a.face_status} face_score={fq.get('face_score')} "
                f"frontal={fq.get('face_frontal')} evidence_video_s={fq.get('evidence_video_s')}"
            )

        report = build_daily_report(db, date(2026, 11, 30), job_id=7)
        people = report.get("tracked_people") or report.get("employees") or []
        print("report_top_keys", sorted(report.keys()))
        print("report_people", len(people))
        for person in people:
            acts7 = person.get("activities") or []
            print(
                " person",
                person.get("person_id") or person.get("employee_id") or person.get("name"),
                "activities",
                len(acts7),
                [a.get("type") for a in acts7],
            )
        pdf_path = build_pdf(report, OUT / "job7_daily.pdf")
        print("pdf", pdf_path, "bytes", Path(pdf_path).stat().st_size)

    # Live API checks (same host the UI uses)
    for url in (
        "http://127.0.0.1:8000/api/reports/2026-11-30?job_id=7",
        "http://127.0.0.1:8000/api/reports/2026-11-30/pdf?job_id=7",
    ):
        try:
            r = requests.get(url, timeout=60)
            print("API", url, r.status_code, r.headers.get("content-type"), "len", len(r.content))
        except Exception as exc:
            print("API fail", url, exc)


if __name__ == "__main__":
    main()
