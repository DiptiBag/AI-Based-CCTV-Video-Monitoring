"""Create the PostgreSQL schema (db/schema.sql), the admin user and the sample employees.
Usage: python scripts/setup_db.py [--no-seed]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sqlalchemy import inspect, text  # noqa: E402

from app.auth import ensure_admin  # noqa: E402
from app.config import ROOT, settings  # noqa: E402
from app.db import get_engine, init_schema  # noqa: E402
from app.seed import seed_sample_employees  # noqa: E402

if __name__ == "__main__":
    eng = get_engine()
    if settings.database_url.startswith("postgresql"):
        inspector = inspect(eng)
        if inspector.has_table("activities") and not inspector.has_table("cctv_images"):
            raise SystemExit(
                "Existing database detected without cctv_images. Run "
                "python scripts/migrate_cctv_images.py first; it creates and verifies a backup."
            )
        sql = (ROOT / "db" / "schema.sql").read_text(encoding="utf-8")
        with eng.begin() as c:
            c.exec_driver_sql(sql)
        print("PostgreSQL schema applied (db/schema.sql)")
    else:
        init_schema()
        print("Non-PostgreSQL URL: created tables from the ORM (testing only)")
    ensure_admin()
    print(f"admin user ready: {settings.admin_user}")
    if "--no-seed" not in sys.argv:
        print(f"sample employees loaded: {seed_sample_employees()}")
