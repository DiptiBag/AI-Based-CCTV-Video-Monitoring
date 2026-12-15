"""Login and verify Job #7 activities / report / PDF endpoints without printing secrets."""
import requests
from app.config import settings

base = "http://127.0.0.1:8000"
s = requests.Session()
r = s.post(f"{base}/api/auth/login", json={"username": settings.admin_user, "password": settings.admin_password}, timeout=30)
print("login", r.status_code)
checks = [
    f"{base}/api/activities?job_id=7&limit=50",
    f"{base}/api/activities?job_id=7&qualifying_only=true&limit=50",
    f"{base}/api/reports/2026-11-30?job_id=7",
    f"{base}/api/reports/2026-11-30/pdf?job_id=7",
]
for url in checks:
    resp = s.get(url, timeout=60)
    ctype = resp.headers.get("content-type", "")
    if "json" in ctype:
        data = resp.json()
        if isinstance(data, dict) and "items" in data:
            print(url, resp.status_code, "items", len(data["items"]))
        elif isinstance(data, dict) and "tracked_people" in data:
            print(url, resp.status_code, "people", len(data["tracked_people"]), "summary", data.get("summary"))
        else:
            print(url, resp.status_code, "keys", list(data)[:8] if isinstance(data, dict) else type(data))
    else:
        print(url, resp.status_code, ctype, "bytes", len(resp.content))
