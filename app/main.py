from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api import routes_core, routes_data, routes_reports
from .auth import ensure_admin
from .config import ROOT, settings
from .db import init_schema
from .logging_setup import setup_logging
from .pipeline.jobs import JobManager
from .pipeline.temp_cleanup import TempCleanupScheduler, ensure_temp_dirs

FRONTEND = ROOT / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_dirs()
    ensure_temp_dirs()
    setup_logging("api")
    init_schema()                       # no-op when db/schema.sql was already applied
    ensure_admin()
    mgr = None
    temp_cleaner = None
    if os.environ.get("DISABLE_JOB_MANAGER") != "1":
        mgr = JobManager()
        mgr.start()
    if os.environ.get("DISABLE_TEMP_CLEANUP") != "1":
        temp_cleaner = TempCleanupScheduler()
        temp_cleaner.start()
    app.state.jobs = mgr
    app.state.temp_cleanup = temp_cleaner
    logging.getLogger("api").info("started; video roots: %s", [str(r) for r in settings.video_roots])
    yield
    if temp_cleaner:
        temp_cleaner.stop()
    if mgr:
        mgr.stop()


app = FastAPI(title="AI CCTV Employee Activity Monitoring", version="1.0.0", lifespan=lifespan)
app.include_router(routes_core.router)
app.include_router(routes_data.router)
app.include_router(routes_reports.router)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
