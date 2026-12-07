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

FRONTEND = ROOT / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_dirs()
    setup_logging("api")
    init_schema()                       # no-op when db/schema.sql was already applied
    ensure_admin()
    mgr = None
    if os.environ.get("DISABLE_JOB_MANAGER") != "1":
        mgr = JobManager()
        mgr.start()
    app.state.jobs = mgr
    logging.getLogger("api").info("started; video roots: %s", [str(r) for r in settings.video_roots])
    yield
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
