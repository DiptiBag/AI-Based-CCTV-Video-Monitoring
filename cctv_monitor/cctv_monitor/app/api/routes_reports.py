from __future__ import annotations

import shutil
import tempfile
from datetime import date, datetime, time, timedelta
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from sqlalchemy import and_, exists, or_

from ..auth import Auth
from ..config import settings
from ..db import Activity, DailyReport, JobVideo, SessionLocal, VideoJob
from ..reports.builder import build_daily_report
from ..reports.dates import recording_dates
from ..reports.excel import build_excel
from ..reports.html import build_html
from ..reports.pdf import build_pdf
from ..video.chunks import chunk_metadata

router = APIRouter(prefix="/api/reports")


def _generate(day: date, job_id: int | None = None) -> dict:
    with SessionLocal() as db:
        rep = build_daily_report(db, day, job_id)
        out = settings.data_dir / "reports" / day.isoformat()
        if job_id is not None:
            out = out / f"job_{job_id}"
        out.mkdir(parents=True, exist_ok=True)
        suffix = f"_{job_id}" if job_id is not None else ""
        pdf = build_pdf(rep, out / f"cctv_report_{day}{suffix}.pdf")
        xlsx = build_excel(rep, out / f"cctv_report_{day}{suffix}.xlsx")
        build_html(rep, out / f"cctv_report_{day}{suffix}.html")
        if job_id is None:
            row = db.query(DailyReport).filter_by(report_date=day).first() or DailyReport(report_date=day)
            row.generated_at, row.summary = datetime.now(), rep["summary"]
            row.pdf_path, row.xlsx_path = str(pdf), str(xlsx)
            db.add(row)
            db.commit()
    return rep


@router.get("/dates")
def dates(user: str = Auth):
    with SessionLocal() as db:
        days = {row[0] for row in db.query(Activity.report_date)
                .filter(
                    Activity.timestamp_mode == "verified_camera",
                    exists().where(
                        JobVideo.job_id == Activity.job_id,
                        JobVideo.path == Activity.video_path,
                        JobVideo.time_source.in_(("overlay", "metadata")),
                    ),
                ).distinct().all()}
        days.update(
            recording_date for (recording_date,) in db.query(JobVideo.recording_date)
            .filter(JobVideo.recording_date.isnot(None)).distinct().all()
        )
        recordings = db.query(JobVideo.start_time, JobVideo.duration_s).filter(
            JobVideo.time_source.in_(("overlay", "metadata")),
            JobVideo.start_time.isnot(None),
        ).all()
        for start, duration_s in recordings:
            days.update(recording_dates(start, duration_s))
        return [day.isoformat() for day in sorted(days, reverse=True)]


@router.post("/{day}/generate")
def generate(day: date, job_id: int | None = None, user: str = Auth):
    return _generate(day, job_id)


@router.post("/{day}/recompute-breaks")
def breaks(day: date, user: str = Auth):
    raise HTTPException(410, "Break event generation is disabled; only qualifying activity types are reported.")


@router.get("/{day}/sources")
def sources(day: date, user: str = Auth):
    hi = datetime.combine(day, time.min) + timedelta(days=1)
    with SessionLocal() as db:
        rows = (db.query(JobVideo, VideoJob.status)
                .join(VideoJob, VideoJob.id == JobVideo.job_id)
                .filter(or_(
                    JobVideo.recording_date == day,
                    and_(JobVideo.time_source.in_(("overlay", "metadata")),
                         JobVideo.start_time.isnot(None), JobVideo.start_time < hi),
                )).order_by(JobVideo.job_id.desc(), JobVideo.sort_key).all())
        grouped = {}
        for video, job_status in rows:
            belongs = (
                video.recording_date == day if video.recording_date_source == "manual"
                else day in recording_dates(video.start_time, video.duration_s)
                if video.time_source in ("overlay", "metadata") and video.start_time
                else video.recording_date == day
            )
            if not belongs:
                continue
            details = chunk_metadata(video.path)
            source_name = details.get("original_filename") if details else Path(video.path).name
            item = grouped.setdefault(video.job_id, {
                "job_id": video.job_id,
                "job_status": job_status,
                "source_names": set(),
                "chunk_count": 0,
                "chunks_done": 0,
                "chunks_failed": 0,
                "chunks_pending": 0,
                "chunks_running": 0,
                "timestamp_mode": (
                    "video_relative" if video.time_source == "video_relative"
                    else "verified_camera" if video.time_source in ("overlay", "metadata")
                    else "unknown"
                ),
                "timestamp_verified": video.time_source in ("overlay", "metadata"),
                "recording_date_source": video.recording_date_source,
            })
            item["source_names"].add(source_name)
            item["chunk_count"] += 1
            if video.status == "done":
                item["chunks_done"] += 1
            elif video.status == "failed":
                item["chunks_failed"] += 1
            elif video.status in ("pending", "queued"):
                item["chunks_pending"] += 1
            elif video.status == "running":
                item["chunks_running"] += 1
        return [
            {**item, "source_names": sorted(item["source_names"]),
             "label": " · ".join(sorted(item["source_names"]))}
            for item in grouped.values()
        ]


@router.get("/{day}")
def get_report(day: date, job_id: int | None = None, user: str = Auth):
    with SessionLocal() as db:
        return build_daily_report(db, day, job_id)


def _download(day: date, kind: str, job_id: int | None = None) -> Response:
    temp_dir = Path(tempfile.mkdtemp(prefix="cctv-report-download-"))
    try:
        with SessionLocal() as db:
            report = build_daily_report(db, day, job_id)
        suffix = f"_{job_id}" if job_id is not None else ""
        if kind == "pdf":
            path = build_pdf(report, temp_dir / f"cctv_report_{day}{suffix}.pdf")
            media_type = "application/pdf"
        elif kind == "html":
            path = build_html(report, temp_dir / f"cctv_report_{day}{suffix}.html")
            media_type = "text/html; charset=utf-8"
        else:
            path = build_excel(report, temp_dir / f"cctv_report_{day}{suffix}.xlsx")
            media_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        content = path.read_bytes()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    suffix = f"_{job_id}" if job_id is not None else ""
    return Response(content, media_type=media_type,
                    headers={"Content-Disposition": f'attachment; filename="cctv_report_{day}{suffix}.{kind}"'})


@router.get("/{day}/pdf")
def pdf(day: date, job_id: int | None = None, user: str = Auth):
    return _download(day, "pdf", job_id)


@router.get("/{day}/xlsx")
def xlsx(day: date, job_id: int | None = None, user: str = Auth):
    return _download(day, "xlsx", job_id)


@router.get("/{day}/html")
def html(day: date, job_id: int | None = None, user: str = Auth):
    return _download(day, "html", job_id)
