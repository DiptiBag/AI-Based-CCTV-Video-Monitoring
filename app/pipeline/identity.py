"""Employee identification: face embeddings (+ optional seat prior), with safe handling of unknown/uncertain matches."""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

import cv2
import numpy as np
from sqlalchemy.orm import Session

from ..config import settings
from ..db import Employee, EmployeeFace
from ..vision.faces import INSIGHTFACE_EMBEDDING_MODEL

log = logging.getLogger(__name__)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
S3_FACE_IMAGE_BASE_PATH = (
    "https://mainfastforwebsites.s3.ap-south-1.amazonaws.com/"
    "ATTENDANCE_USERS_IMAGES/FACE_IMAGES/"
)
S3_DOWNLOAD_TIMEOUT_S = 120
S3_DOWNLOAD_RETRIES = 4
S3_DOWNLOAD_MAX_BYTES = 10 * 1024 * 1024
TARGET_EMPLOYEE = {
    "employee_code": "FI-0901",
    "employee_name": "Akash Tiwari",
    "designation": "Escalation Manager",
    "department": "Operations OLI",
    "image_filenames": [
        "FI-0901_1_2641.jpg",
        "FI-0901_2_2208.jpg",
        "FI-0901_3_7462.jpg",
    ],
}


class IdentityBook:
    """All reference embeddings in one matrix for a single vectorised comparison."""

    def __init__(self):
        self.ids: list[str] = []
        self.mat = np.zeros((0, 512), np.float32)

    @classmethod
    def from_db(cls, db: Session, employee_ids: set[str] | None = None,
                file_hashes: set[str] | None = None,
                embedding_model: str = INSIGHTFACE_EMBEDDING_MODEL) -> "IdentityBook":
        b = cls()
        query = db.query(EmployeeFace).join(Employee).filter(Employee.active.is_(True))
        if employee_ids is not None:
            query = query.filter(EmployeeFace.employee_id.in_(employee_ids))
        if file_hashes is not None:
            query = query.filter(EmployeeFace.file_hash.in_(file_hashes))
        if embedding_model is not None:
            query = query.filter(EmployeeFace.embedding_model == embedding_model)
        rows = query.all()
        if rows:
            valid_rows = [(row, np.frombuffer(row.embedding, np.float32)) for row in rows]
            invalid = [row.id for row, vector in valid_rows if vector.size != 512]
            if invalid:
                raise ValueError(f"employee face embeddings have invalid InsightFace dimensions: {invalid}")
            b.ids = [row.employee_id for row, _ in valid_rows]
            b.mat = np.stack([vector for _, vector in valid_rows])
        return b

    def __len__(self) -> int:
        return len(self.ids)

    def match(self, emb: np.ndarray) -> tuple[Optional[str], float, float]:
        """-> (best employee, best similarity, runner-up similarity of a *different* employee)."""
        if not len(self.ids):
            return None, 0.0, 0.0
        if emb.size != self.mat.shape[1]:
            raise ValueError(f"expected a {self.mat.shape[1]}-D InsightFace embedding, got {emb.size}")
        sims = self.mat @ emb
        per: dict[str, float] = {}
        for i, s in zip(self.ids, sims):
            if s > per.get(i, -1.0):
                per[i] = float(s)
        ranked = sorted(per.items(), key=lambda kv: -kv[1])
        best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        return best[0], best[1], second


@dataclass
class Identity:
    status: str = "unknown"             # confirmed | uncertain | unknown
    employee_id: Optional[str] = None
    candidate: Optional[str] = None
    confidence: float = 0.0
    source: Optional[str] = None        # face | seat


@dataclass
class TrackIdentity:
    face_votes: dict = field(default_factory=dict)      # emp -> [similarities]
    weak_votes: dict = field(default_factory=dict)      # emp -> count of near-threshold matches
    n_faces: int = 0
    seat_seconds: dict = field(default_factory=dict)    # emp -> seconds seated inside their polygon
    resolved: Identity = field(default_factory=Identity)


class IdentityResolver:
    def __init__(self, book: IdentityBook):
        self.book = book

    def add_face(self, t: TrackIdentity, emb: np.ndarray) -> None:
        t.n_faces += 1
        emp, s1, s2 = self.book.match(emb)
        if emp is None:
            return
        if s1 >= settings.face_match_threshold and (s1 - s2) >= settings.face_match_margin:
            t.face_votes.setdefault(emp, []).append(s1)
        elif s1 >= settings.face_match_threshold * 0.8:
            t.weak_votes[emp] = t.weak_votes.get(emp, 0) + 1

    def add_seat_time(self, t: TrackIdentity, emp: str, seconds: float) -> None:
        t.seat_seconds[emp] = t.seat_seconds.get(emp, 0.0) + seconds

    def resolve(self, t: TrackIdentity) -> Identity:
        total_votes = sum(len(v) for v in t.face_votes.values())
        if t.face_votes:
            emp, sims = max(t.face_votes.items(), key=lambda kv: (len(kv[1]), np.mean(kv[1])))
            share = len(sims) / max(1, total_votes + sum(t.weak_votes.values()))
            if len(sims) >= settings.min_face_votes and share >= 0.7:
                t.resolved = Identity("confirmed", emp, emp, float(np.mean(sims)), "face")
                return t.resolved
        # seat prior: only when faces do not contradict it
        if settings.seat_identity_enabled and t.seat_seconds:
            emp, secs = max(t.seat_seconds.items(), key=lambda kv: kv[1])
            contradicts = t.face_votes and emp not in t.face_votes
            if secs >= settings.seat_identity_min_s and not contradicts:
                t.resolved = Identity("confirmed", emp, emp, 0.6, "seat")
                return t.resolved
        cand = None
        if t.face_votes:
            cand = max(t.face_votes.items(), key=lambda kv: len(kv[1]))[0]
        elif t.weak_votes:
            cand = max(t.weak_votes.items(), key=lambda kv: kv[1])[0]
        elif t.seat_seconds:
            cand = max(t.seat_seconds.items(), key=lambda kv: kv[1])[0]
        if cand:
            t.resolved = Identity("uncertain", None, cand, 0.0, None)
        else:
            t.resolved = Identity("unknown")
        return t.resolved


# ---------------------------------------------------------------- enrollment
def _file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def enroll_image_bytes(
    db: Session, faces, employee_id: str, data: bytes, *, label: str = "upload.jpg",
) -> tuple[bool, str]:
    """Embed the largest face from in-memory image bytes (no persistent photo file)."""
    if not data:
        return False, "empty image"
    h = hashlib.sha256(data).hexdigest()
    embedding_model = getattr(faces, "embedding_model", INSIGHTFACE_EMBEDDING_MODEL)
    if db.query(EmployeeFace).filter_by(
        employee_id=employee_id, file_hash=h, embedding_model=embedding_model
    ).first():
        return True, "already enrolled"
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return False, "unreadable image"
    scale = min(1.0, 2048.0 / max(img.shape[:2]))
    recognition_img = (
        cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if scale < 1.0 else img
    )
    dets = faces.detect(recognition_img, min_side=480)
    if not dets:
        return False, "no face detected"
    d = max(dets, key=lambda f: f.box[2] * f.box[3])
    if d.box[2] < 60:
        return False, f"face too small ({d.box[2]:.0f}px) - use a clearer reference photo"
    emb = faces.embed(recognition_img, d)
    if emb.size != 512:
        raise ValueError(f"InsightFace must return a 512-D embedding, got {emb.size}")
    safe_label = Path(label).name or "upload.jpg"
    db.add(EmployeeFace(
        employee_id=employee_id,
        image_path=f"(in-memory)/{safe_label}",
        file_hash=h,
        embedding=emb.astype(np.float32).tobytes(),
        embedding_model=embedding_model,
        face_px=int(d.box[2]),
        quality=float(d.score),
    ))
    return True, "enrolled"


def enroll_image(db: Session, faces, employee_id: str, path: Path) -> tuple[bool, str]:
    """Embed the largest face found in a reference photo. Reference photos should be clear, frontal and >=112px."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return False, "unreadable image"
    return enroll_image_bytes(db, faces, employee_id, data, label=Path(path).name)


def enroll_directory(db: Session, faces, root: Path | None = None) -> dict:
    """data/reference_faces/<EMPLOYEE_ID>/*.jpg  ->  embeddings in employee_faces."""
    root = Path(root or settings.reference_faces_dir)
    report: dict = {"enrolled": 0, "skipped": 0, "errors": [], "employees_without_faces": []}
    known = {e.employee_id for e in db.query(Employee).all()}
    seen: set[str] = set()
    for d in sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []:
        if d.name not in known:
            report["errors"].append(f"{d.name}: folder name is not a known employee id")
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() not in IMG_EXT:
                continue
            ok, msg = enroll_image(db, faces, d.name, f)
            if ok and msg == "enrolled":
                report["enrolled"] += 1
                seen.add(d.name)
            elif ok:
                report["skipped"] += 1
                seen.add(d.name)
            else:
                report["errors"].append(f"{d.name}/{f.name}: {msg}")
    db.commit()
    have = {r[0] for r in db.query(EmployeeFace.employee_id).distinct().all()}
    report["employees_without_faces"] = sorted(known - have)
    return report


def enroll_target_employee(db: Session, faces) -> dict:
    """Cache and enroll the configured employee's S3 photos once, reusing stored embeddings."""
    employee_id = TARGET_EMPLOYEE["employee_code"]
    employee = db.get(Employee, employee_id)
    if employee is None:
        employee = Employee(
            employee_id=employee_id,
            name=TARGET_EMPLOYEE["employee_name"],
            designation=TARGET_EMPLOYEE["designation"],
            department=TARGET_EMPLOYEE["department"],
        )
        db.add(employee)
    else:
        employee.name = TARGET_EMPLOYEE["employee_name"]
        employee.designation = TARGET_EMPLOYEE["designation"]
        employee.department = TARGET_EMPLOYEE["department"]
        employee.active = True
    db.flush()

    cache_dir = settings.reference_faces_dir / employee_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    report = {"loaded": 0, "enrolled": 0, "errors": [], "reference_hashes": set()}
    for filename in TARGET_EMPLOYEE["image_filenames"]:
        path = cache_dir / filename
        if not path.is_file():
            url = S3_FACE_IMAGE_BASE_PATH + filename
            try:
                _download_reference_image(url, path)
            except (OSError, URLError, ValueError) as exc:
                report["errors"].append(f"{filename}: {exc}")
                log.warning("could not load target employee reference %s: %s", url, exc)
                continue

        try:
            ok, message = enroll_image(db, faces, employee_id, path)
        except (OSError, cv2.error, ValueError) as exc:
            report["errors"].append(f"{filename}: {exc}")
            log.warning("could not enroll target employee reference %s: %s", path, exc)
            continue
        if ok:
            report["loaded"] += 1
            report["reference_hashes"].add(_file_hash(path))
            if message == "enrolled":
                report["enrolled"] += 1
            elif message != "already enrolled":
                log.info("target employee reference %s: %s", filename, message)
        else:
            report["errors"].append(f"{filename}: {message}")
            log.warning("target employee reference %s skipped: %s", filename, message)
            if message == "unreadable image":
                path.unlink(missing_ok=True)

    db.commit()
    report["embeddings"] = db.query(EmployeeFace).filter_by(employee_id=employee_id).count()
    return report


def _download_reference_image(url: str, path: Path) -> None:
    """Fetch an S3 reference photo with retries; ~3 MiB images can exceed a short socket timeout."""
    last_error: Exception | None = None
    partial = path.with_suffix(path.suffix + ".partial")
    for attempt in range(1, S3_DOWNLOAD_RETRIES + 1):
        try:
            request = Request(url, headers={
                "User-Agent": "CCTV-Monitor/1.0",
                **_aws_s3_headers(url),
            })
            with urlopen(request, timeout=S3_DOWNLOAD_TIMEOUT_S) as response:
                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = response.read(64 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > S3_DOWNLOAD_MAX_BYTES:
                        raise ValueError("image exceeds 10 MiB limit")
                    chunks.append(chunk)
            content = b"".join(chunks)
            image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("download is not a decodable image")
            partial.write_bytes(content)
            partial.replace(path)
            return
        except (OSError, URLError, HTTPError, ValueError, TimeoutError) as exc:
            last_error = exc
            partial.unlink(missing_ok=True)
            if attempt >= S3_DOWNLOAD_RETRIES:
                break
            delay = min(2 ** (attempt - 1), 8)
            log.warning(
                "reference image download attempt %d/%d failed for %s: %s; retrying in %ss",
                attempt, S3_DOWNLOAD_RETRIES, url, exc, delay,
            )
            time.sleep(delay)
    raise last_error or URLError(f"failed to download {url}")


def _aws_s3_headers(url: str) -> dict[str, str]:
    """Sign the fixed S3 GET when standard AWS credentials are configured."""
    access_key = os.environ.get("AWS_ACCESS_KEY_ID")
    secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY")
    if not access_key or not secret_key:
        return {}

    parsed = urlsplit(url)
    region = parsed.hostname.split(".")[2]
    now = datetime.now(timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")
    headers = {
        "host": parsed.hostname,
        "x-amz-content-sha256": "UNSIGNED-PAYLOAD",
        "x-amz-date": amz_date,
    }
    token = os.environ.get("AWS_SESSION_TOKEN")
    if token:
        headers["x-amz-security-token"] = token
    canonical_headers = "".join(f"{key}:{headers[key].strip()}\n" for key in sorted(headers))
    signed_headers = ";".join(sorted(headers))
    canonical_request = "\n".join((
        "GET", quote(parsed.path, safe="/-_.~"), parsed.query, canonical_headers,
        signed_headers, "UNSIGNED-PAYLOAD",
    ))
    scope = f"{date_stamp}/{region}/s3/aws4_request"
    string_to_sign = "\n".join((
        "AWS4-HMAC-SHA256", amz_date, scope,
        hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
    ))

    def sign(key: bytes, message: str) -> bytes:
        return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()

    signing_key = sign(
        sign(sign(sign(("AWS4" + secret_key).encode("utf-8"), date_stamp), region), "s3"),
        "aws4_request",
    )
    signature = hmac.new(signing_key, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    headers["Authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    return {key.title(): value for key, value in headers.items() if key != "host"}
