# LitterWatch V3

**Edge-portable, privacy-preserving littering detection, human-in-the-loop JMB review, and built-in database platform** built for the **Desa Mentari Community Service Project** (Sunway University MPU — FET Tutorial 6 Group 2).

LitterWatch V3 runs on a single zero-build FastAPI backend serving synchronized web views alongside a lightweight **person-originated hold-to-drop** vision pipeline engineered to run on standard laptops (`Windows` / `macOS` / `Linux`) and edge hardware (`Raspberry Pi 4 / 5`).

![LitterWatch V3 Camera Studio running live YOLO11n-Pose hold-to-drop detection](docs/screenshots/camera-studio-live.png)
*Camera Studio (`/camera`) running live YOLO11n-Pose wrist tracking, calibrated floor sensing polygon (excluding the wall-mounted fire hydrant), real-time `LITTERED: handbag` alert, and live calibration controls.*

---

## Core Capabilities

- **Person-Originated Hold-to-Drop Vision (`yolo11n-pose` + `yolo11n` + Footprint Patch Tracker):**
  - Requires dropped items to originate near a tracked person's wrists/body or land inside a person's recent floor footprint, then stay stationary inside the calibrated floor zone.
  - Helps filter out permanent background fixtures (e.g., wall-mounted fire extinguishers) and minor lighting shifts; because real-world corridors still produce occasional false alerts under varying lighting and crowd traffic, every flagged event goes through **human-in-the-loop JMB verification** (no automatic fines).
- **Unified Web Platform (Zero Node.js Build Step):**
  - **Review Queue (`/`):** 10-second H.264 clip / Annotated / Raw evidence switcher, RM200 JMB verification workflow, notes, quick delete, and search/filtering.
  - **Live Monitor (`/#live`) & Camera Studio (`/camera`):** Real-time MJPEG stream, **direct-on-video polygon sensing frame editor** (`E`), live tuning sliders & debug footprint overlay (`D`), Session Events ticker, and distraction-free **Clean Presentation Mode** (`P`).
  - **Web Database Manager (`/#database`):** Inspect `incidents` and `alert_outbox` tables, edit fields inline (`Enter` or `Save`), delete individual/bulk/filtered rows with automatic `.mp4`/`.jpg` disk cleanup, download hot `.db` SQLite backups, and export CSV/JSON.
  - **Weekly Analytics & PDPA 2010 Governance (`/#stats`):** ISO-week breakdown, RAM-only pre/post-roll buffering, and 14-day automatic media expiry purge.
- **Ready Out-of-the-Box After `git clone`:** Includes core lightweight YOLO weights (`models/yolo11n.pt` + `models/yolo11n-pose.pt`, ~11.3 MB total) and 12 test clips (5 real CCTV + 7 generated scenarios) so you can run the system even without a physical webcam plugged in.

---

## Quick Start (Clone & Run)

### 1. Prerequisites

| Requirement | Version / Notes |
| --- | --- |
| **Python** | **3.11+** (3.11 or 3.12 recommended) |
| **Git** | Any recent version (to clone the repository) |
| **FFmpeg** *(strongly recommended)* | Required for inline browser H.264 `.mp4` clip playback and Windows DirectShow device listing. Without `ffmpeg`, evidence falls back to `.jpg` snapshots + OpenCV `mp4v` clips.<br>• Windows: `winget install Gyan.FFmpeg`<br>• macOS: `brew install ffmpeg`<br>• Debian/Ubuntu/Raspberry Pi OS: `sudo apt install ffmpeg` |

---

### 2. Clone & Install

Choose the commands for your operating system (use **Command Prompt / PowerShell** on Windows, or **Terminal** on macOS / Linux / Raspberry Pi OS):

<details open>
<summary><b>Windows (PowerShell)</b></summary>

> PowerShell often blocks `.ps1` virtualenv activation scripts via `ExecutionPolicy`. Calling `.\.venv\Scripts\python.exe` directly avoids that completely.

```powershell
git clone https://github.com/howseet/litterwatch-v3.git litterwatch-v3
cd litterwatch-v3

python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip

# Optional (recommended on CPU-only laptops to save ~2 GB disk): install CPU PyTorch first
& ".\.venv\Scripts\python.exe" -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

& ".\.venv\Scripts\python.exe" -m pip install --no-cache-dir -r requirements.txt
& ".\.venv\Scripts\python.exe" -m pip install --no-deps -e .
```

</details>

<details>
<summary><b>macOS / Linux / Raspberry Pi OS (64-bit)</b></summary>

```bash
git clone https://github.com/howseet/litterwatch-v3.git litterwatch-v3
cd litterwatch-v3

python3 -m venv .venv
./.venv/bin/pip install --upgrade pip

# Optional (Linux x86_64 only, to avoid downloading ~2 GB CUDA wheels):
# On macOS and Raspberry Pi (ARM64), skip this line — `-r requirements.txt` installs the right PyTorch wheels from PyPI.
./.venv/bin/pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

./.venv/bin/pip install --no-cache-dir -r requirements.txt
./.venv/bin/pip install --no-deps -e .
```

</details>

---

### 3. Verify Your Setup (Preflight Check)

Run the built-in preflight diagnostic to verify Python dependencies, YOLO model weights, `ffmpeg`, test clips, database writability, and connected cameras:

```powershell
# Windows:
& ".\.venv\Scripts\python.exe" scripts\run_v3.py --check

# macOS / Linux / Raspberry Pi:
./.venv/bin/python scripts/run_v3.py --check
```

---

## How to Start & Run the Application

### Option A: Web Platform (Recommended — Dashboard, Database UI & Camera Studio)

```powershell
# Windows:
& ".\.venv\Scripts\python.exe" scripts\run_v3.py --serve

# macOS / Linux:
./.venv/bin/python scripts/run_v3.py --serve
```

Add `--autostart` to begin detection automatically when the server boots, or `--port 8080` to change the port. Once running, open:

| Interface | URL | Purpose |
| --- | --- | --- |
| **JMB Review Queue** | `http://127.0.0.1:8000/` | Verify incidents, play 10 s clips, Confirm (`RM200`) / False alarm / Delete |
| **Web Database Manager** | `http://127.0.0.1:8000/#database` | View all tables, edit fields inline, bulk delete, backup `.db` |
| **Camera Studio** | `http://127.0.0.1:8000/camera` | Full-bleed live viewport, direct polygon editor, vision sliders & demo mode |
| **Weekly Stats & PDPA** | `http://127.0.0.1:8000/#stats` | ISO-week metrics, outbox log, and manual 14-day media purge |

Stop the server anytime with `Ctrl + C`.

---

### Option B: Standalone OpenCV CLI Mode (Headless / No Browser)

```powershell
# 1. Check detected camera indices
& ".\.venv\Scripts\python.exe" scripts\run_v3.py --list-cameras

# 2. Monitor a live webcam (press 'q' to quit)
& ".\.venv\Scripts\python.exe" scripts\run_v3.py --source 0 --show

# 3. Process a local video clip directly into the database
& ".\.venv\Scripts\python.exe" scripts\run_v3.py --source data\test_clips\generated\gen_pos_cloth_drop.mp4 --show
```

*(On macOS/Linux, replace `& ".\.venv\Scripts\python.exe"` with `./.venv/bin/python`.)*

---

## Using the Whole System (Step-by-Step)

### 1. Select Source & Calibrate the Floor Sensing Frame
1. Open **Camera Studio** (`http://127.0.0.1:8000/camera`) or the **Live monitor** tab (`/#live`).
2. Under **Source & transport**, select your webcam, choose one of the **12 built-in test clips** (or click a quick-launch button right on the **Camera standby** card if no webcam is attached), or click **Upload test video** (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`).
3. Click **Start**. Wait ~2 seconds with the floor clear for background calibration (click **Recalibrate** anytime lighting or camera framing shifts).
4. Press **`E`** (or click **Edit frame**) to adjust the green floor sensing polygon directly on top of the live feed:
   - **Drag corners:** Reposition any numbered circle handle.
   - **Add corner:** Click or drag any white `+` midpoint chip along an edge.
   - **Remove corner:** Right-click (or `Shift + Click`) a handle (minimum 3 corners).
   - **Draw from scratch:** Click **Redraw**, click floor corners directly on video, then click **Apply frame** to save to `config.yaml` and sync across tabs.

![Direct-on-video floor sensing polygon editor in Camera Studio](docs/screenshots/camera-studio-zone-editor.png)
*Pressing `E` (`Edit frame`) overlays draggable numbered vertices and `+` edge midpoints directly on the live feed so you can trace the exact corridor floor and exclude nearby fixtures.*

### 2. Tune Vision Settings & Run Live Demos (`/camera`)
- Press **`D`** to toggle the right **Inspector Drawer**.
- Under **Calibration**:
  - Choose **Edge Lite (`yolo11n` + Pose)** for fast CPU/Pi performance, or **Open Vocab (`YOLOE-11s + Pose`)** (auto-downloads `yoloe-11s-seg.pt` ~27 MB into `models/` on first use and uses cached prompt embeddings in `models/yoloe_text_pe_default.pt` so it does not download the 572 MB MobileCLIP encoder unless you customize `open_vocab_litter_classes` in `config.yaml`).
  - Note: on CPU, the very first frame after clicking **Start** takes ~3–10 seconds for PyTorch warm-up (`Loading...` appears in the status bar and viewport before frames start streaming).
  - Adjust **Item confidence**, **Stationary timer** (`3.0 s` default), and **Advanced reach & release geometry**, or enable **Show footprint & reach debug** to visualize person footprints and confirming patches in real time.
- Press **`P`** (or click **Presentation**) to hide all toolbars and drawers for clean demos; press **`Esc`** to exit.
- Check the **Events** tab to monitor real-time alert thumbnails during a session.

### 3. Review & Enforce Alerts (`/`)
1. Open `http://127.0.0.1:8000/` (alerts update automatically in real time via SSE).
2. Switch between **10s clip**, **Annotated**, and **Raw** views on any card.
3. Add an optional JMB note (e.g., unit number or action taken) and click **Confirm (RM200)** or **False alarm**, or click **Delete -> Confirm** right on the card.

![JMB Incident Review Queue in Swiss Daylight mode](docs/screenshots/jmb-review-queue.png)
*JMB Incident Review Queue (`/`) showing live status telemetry, summary counters, annotated detection snapshot (`#14`), inline 10-second H.264 video playback (`#13`), and one-click `Confirm (RM200)` / `False alarm` verification.*

### 4. Track Weekly Analytics & PDPA 2010 Maintenance (`/#stats`)
1. Open **`http://127.0.0.1:8000/#stats`** (or click the **Weekly stats** tab) to inspect ISO-week incident counts across the pilot period and download CSV reports.
2. Verify PDPA 2010 retention status (**RAM-only ring buffer** for `6 s` pre + `4 s` post clips, **14-day automatic media expiry**), trigger a manual purge via **Run purge now**, and inspect the SMTP/dry-run **Alert outbox log**.

![Weekly analytics and PDPA 2010 media retention panel](docs/screenshots/weekly-stats-pdpa.png)
*Weekly Analytics & PDPA Maintenance (`/#stats`) tracking ISO-week distributions alongside the 14-day automatic media expiry controls and alert outbox log.*

---

## Database Access, Editing & Deletion

### Where Database & Media Files Live
LitterWatch V3 uses a zero-setup local **SQLite** database (`WAL` journal mode, created automatically on first run):

| Asset | Default Path | Contents |
| --- | --- | --- |
| **SQLite Database** | `data/litterwatch_v3.db` | `incidents` and `alert_outbox` tables (`-wal` / `-shm` sidecar files appear while active) |
| **10s Video Clips** | `data/clips/` | H.264 `.mp4` pre-roll (6 s) + post-roll (4 s) evidence clips |
| **Snapshots** | `data/snapshots/` | Annotated (`*_annotated.jpg`) and raw (`*_raw.jpg`) alert frames |
| **Dry-Run Alerts** | `data/outbox/` | Saved HTML & JSON alert previews when `alerts.dry_run: true` |

---

### Method 1 (Recommended): Built-In Web Database Manager (`/#database`)

Open **`http://127.0.0.1:8000/#database`** (or click the **Database** tab):

![Built-in Web Database Manager showing live SQLite incident records](docs/screenshots/database-manager.png)
*Web Database Manager (`/#database`) displaying the live SQLite WAL path and storage usage, inline editable incident fields, `Clip + Snap` media badges, optional disk cleanup toggle, and hot `.db` / CSV / JSON exports.*

- **Locate File:** Top strip displays the exact resolved `.db` path on your machine with a **Copy path** button, live database size, and media file count.
- **View & Filter:** Switch between **`Incidents`** and **`Alert outbox`**, search by `#ID`, item, location, or note, or filter by status.
- **Edit Any Row Inline:** Click directly inside **Item label**, **Location**, **Status**, or **Reviewer note** on any row—edited rows highlight in amber. Click **Save** or press **`Enter`** to commit via `PATCH /api/incidents/{id}`.
- **Delete Individual, Bulk, or All Records:**
  - **Single Row:** Click **Delete -> Confirm** (on either Database Manager rows or Review Queue cards).
  - **Batch Actions:** Select checkboxes across multiple rows to open the **Batch Action Bar** (`Set Pending`, `Set Confirmed`, `Set False alarm`, or `Delete selected`).
  - **Clear Records:** Click **Clear records...** to purge `All incidents`, `False alarms only`, `Pending only`, `Confirmed only`, or `Alert outbox log only`.
  - **Disk File Cleanup:** Leave **Delete media files** toggled **ON** to automatically remove matching `.mp4` clips, `.jpg` snapshots, and outbox previews from disk when records are deleted.
- **Backup & Export:** Click **Download `.db` backup** (hot SQLite snapshot safe while live), **Export CSV**, or **Export JSON**.

---

### Method 2: CLI Database Tool (`scripts/manage_db.py`)

Useful for headless servers, scripts, or SSH administration:

```powershell
# Show database path, file size, and row counts
& ".\.venv\Scripts\python.exe" scripts\manage_db.py info

# List rows (filter with --status pending | confirmed | false_alarm)
& ".\.venv\Scripts\python.exe" scripts\manage_db.py list --status all --limit 50

# Edit an incident by ID
& ".\.venv\Scripts\python.exe" scripts\manage_db.py edit 1 --status confirmed --label "plastic bottle" --note "Verified by JMB"

# Delete specific incident ID(s) + their clip/snapshot files (pass --keep-media to keep files)
& ".\.venv\Scripts\python.exe" scripts\manage_db.py delete 1 2 3

# Clear false alarms (or pass --status all to wipe all incidents)
& ".\.venv\Scripts\python.exe" scripts\manage_db.py clear --target incidents --status false_alarm --yes

# Create a hot SQLite .db backup or export CSV / JSON
& ".\.venv\Scripts\python.exe" scripts\manage_db.py backup --out backups\litterwatch_backup.db
& ".\.venv\Scripts\python.exe" scripts\manage_db.py export --out backups\incidents.csv
```

---

### Method 3: External GUI Tools (DB Browser for SQLite / VS Code)

Open `data/litterwatch_v3.db` directly in **[DB Browser for SQLite](https://sqlitebrowser.org/)** or the **SQLite Viewer** VS Code extension.
- **Note:** When using WAL mode while the web server is running, commit edits cleanly or export a snapshot first with **Download `.db` backup**. Deleting rows via an external SQL tool removes database rows only and leaves orphaned files in `data/clips/` and `data/snapshots/`—prefer Method 1 or Method 2 when removing test data.

---

## Configuration & Live Email Alerts

- **General settings (`config.yaml`):** Camera index (`camera.source: '0'` default), inference stride (`2`), resolution (`1280x720`), hold-to-drop geometry thresholds, `rules.hotspot_polygon`, and PDPA `evidence.retention_days` (`14`).
- **Environment & SMTP overrides (`.env`):** Copy `.env.example` to `.env` (gitignored) to enable live email notifications or use PostgreSQL:

```ini
# Leave ALERT_DRY_RUN=true for offline/classroom demos (writes previews to data/outbox/)
ALERT_DRY_RUN=false
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=your.jmb.alerts@gmail.com
SMTP_PASSWORD=your-16-char-google-app-password
SMTP_FROM=your.jmb.alerts@gmail.com
SMTP_TO=desa.mentari.jmb@example.com
DASHBOARD_BASE_URL=http://192.168.1.50:8000
```

---

## Deployment Guides

### 1. Local Network (LAN) Office PC / Laptop

Share the dashboard with JMB tablets and laptops on the same Wi-Fi/LAN:

1. Check your host LAN IP (`ipconfig` on Windows -> e.g. `192.168.1.50`) and set `DASHBOARD_BASE_URL=http://192.168.1.50:8000` in `.env`.
2. Open TCP port `8000` on Private networks in Windows Firewall (Administrator PowerShell):
   ```powershell
   New-NetFirewallRule -DisplayName "LitterWatch V3" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow -Profile Private
   ```
3. Launch bound to all interfaces with auto-monitoring:
   ```powershell
   & ".\.venv\Scripts\python.exe" scripts\run_v3.py --serve --autostart --host 0.0.0.0 --port 8000
   ```
   Open `http://192.168.1.50:8000/` from any browser on the LAN.

---

### 2. Raspberry Pi 4 / 5 Edge Appliance (24/7 Headless Service)

Zero Node.js runtime + NCNN export lets LitterWatch V3 run standalone on **Raspberry Pi OS (64-bit, Bookworm)**:

1. Install OS libraries (`sudo apt update && sudo apt install -y python3-venv python3-dev ffmpeg libgl1 libglib2.0-0`) and create `.venv` as shown in [Setup](#2-clone--install).
2. Export the YOLO weights to **NCNN** for 2–3× faster ARM CPU inference:
   ```bash
   ./.venv/bin/python scripts/export_edge.py --format ncnn --imgsz 480
   ```
   Update `config.yaml`:
   ```yaml
   camera:
     source: '0'
     target_fps: 12.0
     inference_stride: 3
   detection:
     pose_model_path: models/yolo11n-pose_ncnn_model
     object_model_path: models/yolo11n_ncnn_model
     imgsz: 480
   ```
3. Install a `systemd` auto-start service at `/etc/systemd/system/litterwatch.service`:
   ```ini
   [Unit]
   Description=LitterWatch V3 Edge Monitor & Web Dashboard
   After=network-online.target
   Wants=network-online.target

   [Service]
   Type=simple
   User=pi
   WorkingDirectory=/home/pi/litterwatch-v3
   ExecStart=/home/pi/litterwatch-v3/.venv/bin/python scripts/run_v3.py --serve --autostart --host 0.0.0.0 --port 8000
   Restart=on-failure
   RestartSec=5

   [Install]
   WantedBy=multi-user.target
   ```
   Enable and monitor:
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable --now litterwatch.service
   sudo systemctl status litterwatch.service
   ```

---

### 3. Production HTTPS Reverse Proxy + PostgreSQL

For multi-staff deployments with TLS encryption:

1. *(Optional)* Switch from SQLite to PostgreSQL by installing `psycopg2-binary` in `.venv` and setting `DATABASE_URL` in `.env`:
   ```ini
   DATABASE_URL=postgresql+psycopg2://litterwatch:STRONG_PASSWORD@127.0.0.1:5432/litterwatch_v3
   ```
   Schema tables initialize automatically at startup.
2. Keep `run_v3.py --serve` bound to `127.0.0.1:8000` behind **Caddy** (streaming flush enabled so MJPEG & SSE events never buffer):
   ```caddyfile
   litterwatch.local {
       tls internal
       reverse_proxy 127.0.0.1:8000 {
           flush_interval -1
       }
   }
   ```

---

## Project Layout & Developer Scripts

```text
├── config.yaml                  # Runtime config (camera, floor zone, vision rules, retention)
├── .env.example                 # Template for DB & SMTP secrets (.env is gitignored)
├── pyproject.toml & requirements.txt
├── models/
│   ├── yolo11n-pose.pt          # Tracked pose & wrist keypoint weights (5.97 MB)
│   ├── yolo11n.pt               # Tracked object & person fallback weights (5.35 MB)
│   └── yoloe_text_pe_default.pt # Cached default Open Vocab text prompt embeddings (28 KB)
├── data/
│   └── test_clips/              # 12 benchmark clips (7 generated + 5 real CCTV) & manifest
├── docs/
│   └── screenshots/             # Real LitterWatch V3 UI screenshots embedded in README.md
├── scripts/
│   ├── run_v3.py                # Server, CLI monitor, --check preflight, & --list-cameras
│   ├── manage_db.py             # CLI DB inspector, editor, deleter, backup, & exporter
│   ├── evaluate.py              # Multi-clip Recall / FPR / Latency evaluator
│   ├── diagnose_clip.py         # Per-second state machine diagnostic trace
│   ├── export_edge.py           # Export YOLO models to NCNN / ONNX
│   └── generate_test_clips.py   # Regenerate photorealistic synthetic test clips
├── src/litterwatch_v3/          # FastAPI app, SQLAlchemy models, YOLO + drop-patch vision, UI
└── tests/                       # Pytest suite (unit, rules, API CRUD/backup, E2E)
```

### Run Tests & Vision Evaluation

```powershell
# Run automated unit, API, database, and end-to-end tests
& ".\.venv\Scripts\python.exe" -m pytest tests -v

# Evaluate the vision pipeline across the 12-clip test suite (real CCTV + generated clips)
& ".\.venv\Scripts\python.exe" scripts\evaluate.py --manifest data\test_clips\manifest.csv --stride 4 --no-evidence

# Inspect frame-by-frame detection decisions on a single clip
& ".\.venv\Scripts\python.exe" scripts\diagnose_clip.py data\test_clips\generated\gen_pos_cloth_drop.mp4 --stride 2
```

---

## Troubleshooting

- **I cloned on a desktop/VM without a webcam:** Open `http://127.0.0.1:8000/camera` — LitterWatch automatically falls back to the built-in test clips in the dropdown and quick-launch Standby buttons so you can test the full pipeline without hardware.
- **Wrong camera selected on Windows (virtual driver at index `0`):** Click **Rescan** in Camera Studio or run `scripts\run_v3.py --list-cameras`, then choose your physical camera from the dropdown.
- **Video clips don't play inline in browser:** Install `ffmpeg` so `evidence.py` encodes H.264 (`libx264` + `yuv420p`) instead of OpenCV's `mp4v` fallback. Verify with `scripts\run_v3.py --check`.
- **PowerShell `Activate.ps1` execution policy error:** You never need to activate the venv—run `& ".\.venv\Scripts\python.exe" ...` directly.
- **First frame pauses on "Loading..." for ~5–10 seconds:** Normal on CPU during PyTorch's initial model warm-up or when switching to **Open Vocab (YOLOE)** for the first time; use **Edge Lite (`yolo11n` + Pose)** for faster CPU/Raspberry Pi throughput.
- **Live dropped item did not trigger:** Open `/camera`, toggle **Show footprint & reach debug** ON, ensure the drop area lies inside the green floor polygon (`Edit frame`), keep your legs/torso visible as you approach so your footprint trail is recorded, and wait at least `Stationary timer` seconds (`3.0 s` default).
