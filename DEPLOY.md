# Deploy AI CCTV Monitor on Linux Server

Target shell prompt example:

```text
sysadmin@apps:~/Desktop/pyApps$
```

App stack: **Python 3.10–3.13 · FastAPI · PostgreSQL 14+ · YOLO / InsightFace · FFmpeg**

Replace values in `<angle-brackets>` with your own. Run every command on the server unless noted.

---

## 0. Prerequisites checklist

- SSH access as `sysadmin` (or another user with `sudo`)
- Project files available under `~/Desktop/pyApps` (copy/rsync/git clone)
- Enough disk for models, uploads, and evidence (plan for tens–hundreds of GB if processing large CCTV archives)
- Optional but recommended: NVIDIA GPU + CUDA drivers for faster inference

---

## 1. Copy the project onto the server

If the code is already on the machine:

```bash
cd ~/Desktop/pyApps
ls
```

You should see `app/`, `requirements.txt`, `docker-compose.yml`, `run.py`, `.env.example`, etc.

If you are copying from another machine (example from your Windows PC):

```bash
# run on your PC (adjust paths / user / host)
scp -r /path/to/cctv_project_dipti sysadmin@apps:~/Desktop/pyApps
```

Or with git (if the repo is remote):

```bash
cd ~/Desktop
mkdir -p pyApps
cd pyApps
git clone <your-repo-url> .
```

---

## 2. Install system packages

```bash
sudo apt update
sudo apt install -y \
  python3 \
  python3-venv \
  python3-pip \
  git \
  curl \
  ffmpeg \
  libgl1 \
  libglib2.0-0 \
  docker.io \
  docker-compose-v2
```

Add your user to the Docker group (log out/in after this):

```bash
sudo usermod -aG docker "$USER"
newgrp docker
docker --version
docker compose version
```

Optional GPU runtime check:

```bash
nvidia-smi
```

---

## 3. Create Python virtualenv and install dependencies

```bash
cd ~/Desktop/pyApps
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### CPU-only (simpler)

```bash
pip install -r requirements.txt
```

### NVIDIA GPU (recommended)

Install a CUDA build of PyTorch **first** (pick the index URL that matches your CUDA from https://pytorch.org), then app deps:

```bash
# Example for CUDA 12.1 — change if your driver/CUDA differs
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Prefer GPU ONNX runtime instead of the CPU package pulled by requirements.txt
pip install onnxruntime-gpu

pip install -r requirements.txt
```

If `pip` still installs CPU `onnxruntime` and conflicts, uninstall it and keep GPU:

```bash
pip uninstall -y onnxruntime
pip install onnxruntime-gpu
```

---

## 4. Configure environment (`.env`)

```bash
cd ~/Desktop/pyApps
cp .env.example .env
nano .env
```

Minimum edits for Linux:

```env
# Database (matches docker-compose.yml defaults)
DATABASE_URL=postgresql+psycopg2://cctv:cctv@localhost:5432/cctv_monitor

# Video folders the app is allowed to read (use real Linux paths; separate with ;)
VIDEO_ROOTS=/data/cctv;/home/sysadmin/CCTV
CCTV_DIR=/data/cctv

# Large uploads / chunk staging — put on a big disk
DATA_DIR=/home/sysadmin/Desktop/pyApps/data
UPLOAD_STAGING_DIR=/data/cctv_upload_staging

# Auth — CHANGE THESE before production
ADMIN_USER=admin
ADMIN_PASSWORD=<strong-password>
SECRET_KEY=<long-random-string>

# Bind for LAN / remote access (also used by run.py)
HOST=0.0.0.0
PORT=8000

# Cookie over plain HTTP: false. Set true only behind HTTPS.
COOKIE_SECURE=false

# GPU: first CUDA device. Leave empty for auto, or use cpu
DEVICE=0

# Optional worker limits
MAX_CONCURRENT_JOBS=1
WORKER_RAM_LIMIT_MB=6000
```

Generate a strong `SECRET_KEY`:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Create video / staging directories:

```bash
sudo mkdir -p /data/cctv /data/cctv_upload_staging
sudo chown -R "$USER:$USER" /data/cctv /data/cctv_upload_staging
mkdir -p ~/Desktop/pyApps/data
```

---

## 5. Start PostgreSQL (Docker)

```bash
cd ~/Desktop/pyApps
docker compose up -d postgres
docker compose ps
docker compose logs -f postgres
# Ctrl+C to stop following logs once healthy
```

Quick DB check:

```bash
docker exec -it $(docker compose ps -q postgres) psql -U cctv -d cctv_monitor -c '\dt'
```

> Prefer your own Postgres? Create DB/user `cctv_monitor` / `cctv` and set `DATABASE_URL` accordingly. Skip this Docker step.

---

## 6. Initialize database and download models

```bash
cd ~/Desktop/pyApps
source .venv/bin/activate

# Schema + admin user + sample employees
python scripts/setup_db.py

# Production without sample employees:
# python scripts/setup_db.py --no-seed

# YOLO pose/det + face models
python scripts/download_models.py --yolo --faces
```

Confirm models exist:

```bash
ls -lh models/
```

---

## 7. First run (foreground test)

```bash
cd ~/Desktop/pyApps
source .venv/bin/activate
export $(grep -v '^#' .env | xargs)   # optional; run.py also loads via python-dotenv in app
HOST=0.0.0.0 PORT=8000 python run.py
```

Open in a browser:

- App: `http://<server-ip>:8000`
- API docs: `http://<server-ip>:8000/docs`
- Health: `http://<server-ip>:8000/api/health`

Login with `ADMIN_USER` / `ADMIN_PASSWORD` from `.env`.

Stop with `Ctrl+C` when the smoke test looks good.

Open firewall if needed:

```bash
sudo ufw allow 8000/tcp
sudo ufw status
```

---

## 8. Production: run as a systemd service

Create the unit file:

```bash
sudo nano /etc/systemd/system/cctv-monitor.service
```

Paste (adjust user/paths if different):

```ini
[Unit]
Description=AI CCTV Employee Activity Monitoring
After=network.target docker.service
Requires=docker.service

[Service]
Type=simple
User=sysadmin
Group=sysadmin
WorkingDirectory=/home/sysadmin/Desktop/pyApps
EnvironmentFile=/home/sysadmin/Desktop/pyApps/.env
Environment=HOST=0.0.0.0
Environment=PORT=8000
ExecStart=/home/sysadmin/Desktop/pyApps/.venv/bin/python /home/sysadmin/Desktop/pyApps/run.py
Restart=always
RestartSec=5
# Raise if large uploads / long jobs need it
LimitNOFILE=65535

[Install]
WantedBy=multi-user.target
```

Enable and start:

```bash
sudo systemctl daemon-reload
sudo systemctl enable cctv-monitor
sudo systemctl start cctv-monitor
sudo systemctl status cctv-monitor
journalctl -u cctv-monitor -f
```

Useful controls:

```bash
sudo systemctl stop cctv-monitor
sudo systemctl restart cctv-monitor
sudo systemctl disable cctv-monitor
```

---

## 9. Optional: Nginx reverse proxy + HTTPS

Install Nginx:

```bash
sudo apt install -y nginx
sudo nano /etc/nginx/sites-available/cctv-monitor
```

Example config:

```nginx
server {
    listen 80;
    server_name <your-domain-or-ip>;

    client_max_body_size 0;   # no artificial upload cap in Nginx

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 3600s;
        proxy_send_timeout 3600s;
    }
}
```

Enable site:

```bash
sudo ln -s /etc/nginx/sites-available/cctv-monitor /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl reload nginx
```

If you terminate TLS at Nginx, set in `.env`:

```env
COOKIE_SECURE=true
```

Then restart the app:

```bash
sudo systemctl restart cctv-monitor
```

---

## 10. Post-deploy application setup

1. Log in to the dashboard.
2. Register real employees / enroll faces (or use `python scripts/enroll_faces.py` if you use that workflow).
3. Point `VIDEO_ROOTS` at real recordings and confirm they appear on the **Process** page.
4. Calibrate workstation zones for each camera (example):

```bash
cd ~/Desktop/pyApps
source .venv/bin/activate
python scripts/seat_calibrator.py "/data/cctv/CAM-01_example.mp4" EMP001 EMP002 EMP003 --t 600
```

5. Optional throughput check:

```bash
python scripts/benchmark.py /data/cctv/sample.mp4
```

---

## 11. Update / redeploy later

```bash
cd ~/Desktop/pyApps
sudo systemctl stop cctv-monitor
source .venv/bin/activate

# pull or copy new code, then:
pip install -r requirements.txt
python scripts/setup_db.py --no-seed   # safe re-apply schema if needed
# python scripts/migrate_cctv_images.py   # only when migrating legacy evidence

sudo systemctl start cctv-monitor
sudo systemctl status cctv-monitor
```

Postgres data persists in the Docker volume `pgdata`. Do **not** run `docker compose down -v` unless you intend to wipe the DB.

---

## 12. Quick troubleshooting

| Symptom | Commands / checks |
|---|---|
| App won’t start | `journalctl -u cctv-monitor -n 100 --no-pager` |
| DB connection refused | `docker compose -f ~/Desktop/pyApps/docker-compose.yml ps` |
| Missing models banner | `source .venv/bin/activate && python scripts/download_models.py --yolo --faces` |
| Videos not listed | Check `VIDEO_ROOTS` / `CCTV_DIR` paths and permissions |
| Worker OOM / restarts | Raise `WORKER_RAM_LIMIT_MB` or lower `YOLO_IMGSZ` in `.env` |
| Port blocked | `sudo ufw allow 8000/tcp` or use Nginx on 80/443 |
| Reset admin password | `source .venv/bin/activate && python reset_admin.py` (if present) |

Health check:

```bash
curl -s http://127.0.0.1:8000/api/health
```

---

## One-shot command summary (after system packages exist)

```bash
cd ~/Desktop/pyApps
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
# edit .env: DATABASE_URL, VIDEO_ROOTS, CCTV_DIR, ADMIN_PASSWORD, SECRET_KEY, HOST=0.0.0.0
docker compose up -d postgres
python scripts/setup_db.py
python scripts/download_models.py --yolo --faces
HOST=0.0.0.0 PORT=8000 python run.py
```

Then open `http://<server-ip>:8000` and log in.
