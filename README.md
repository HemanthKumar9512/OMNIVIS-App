# 🔮 OMNIVIS — Omniscient Vision Intelligence System

[![CI](https://github.com/HemanthKumar9512/OMNIVIS-App/actions/workflows/ci.yml/badge.svg)](https://github.com/HemanthKumar9512/OMNIVIS-App/actions/workflows/ci.yml)
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/HemanthKumar9512/OMNIVIS-App)

Real-time, multi-module computer-vision platform. A FastAPI backend runs a shared
model registry and a per-stream pipeline; a React dashboard streams webcam / video /
image / RTSP / YouTube input and visualises every module live.

| Module | Implementation |
|---|---|
| Object detection | YOLOv8 (n/s/m/l/x, hot-swappable at runtime) |
| Instance segmentation | YOLOv8-seg polygons |
| Multi-object tracking | ByteTrack-style two-stage association + Kalman filter, class-gated |
| Trajectory forecasting | Weighted polynomial fit with damped extrapolation + uncertainty |
| Monocular depth | MiDaS (MiDaS_small on CPU, DPT_Hybrid on GPU) |
| 3D reconstruction | Depth back-projection point cloud (WebGL viewer) · sparse ORB SfM fallback |
| Optical flow | DIS dense flow (RAFT-small on CUDA, Farneback fallback) |
| Face detection | YuNet CNN (Haar fallback) with 5-point landmarks, optional privacy blur |
| Pose & gait | YOLOv8-pose → joint angles, posture (standing/sitting/walking/running/fallen), cadence, knee symmetry |
| Scene graph | Directed spatial/semantic relations (riding, holding, inside, in front of, …) |
| Anomaly detection | Time-based rules (crowd, loitering, abandoned object, fall, wrong way, stopped vehicle, pedestrian risk, sudden motion, lighting change) + z-score / IsolationForest / One-Class SVM ensemble |
| Scan image analysis *(experimental)* | Image-statistics analyzer for X-ray / MRI / CT / ultrasound images — reports measured features only, **not a diagnosis** |

Platform: session recording to SQL (SQLite or PostgreSQL), PDF session reports, JWT /
API-key / OAuth auth, Prometheus metrics, camera calibration, Celery batch jobs,
English / தமிழ் / हिंदी UI, dark & light themes, panel video recording and screenshots.

---

## 🚀 Quick start (development)

Requirements: Python 3.9–3.11, Node 18+. A GPU is optional. On CPU the default
configuration runs at roughly 1–3 FPS with every module on; turn modules off for more speed.

```bash
# 1 — backend
cd backend
python -m venv .venv && .venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt                          # CUDA: install the matching torch build first
uvicorn main:app --port 8000

# 2 — frontend (new terminal)
cd frontend
npm install
npm run dev                                              # http://localhost:5173 (proxies /api and /ws to :8000)
```

**Single-port mode:** run `npm run build` once in `frontend/`. The backend then serves
the built UI itself at **http://localhost:8000**.

Model weights (YOLOv8, YuNet, MiDaS) download automatically on first use into
`backend/models` and the torch hub cache. The server warms the default models up in the
background at startup.

### Using it
1. Pick an **input source**: webcam, an image/video file, or a stream URL
   (`rtsp://…`, an `http://…` video, or a YouTube link; these are decoded server-side).
2. Press **Start analysis**.
3. Choose what each of the four panels shows (detection, segmentation, tracking, depth,
   flow, faces, pose, 3D point cloud, scene graph). You can also toggle labels, take a
   screenshot, or go fullscreen (Esc exits).
4. Toggle modules and tune the confidence and NMS thresholds or the model. Changes apply
   immediately; a still image is re-processed automatically.
5. Use the header to download the **PDF session report** or record a panel to WebM.

## ⚡ Performance (measured)

Sample image (bus.jpg), one CPU thread, ONNX runtime at 320 px:

| Modules | Time per frame | Notes |
|---|---|---|
| Default (detection, tracking, faces, flow, scene graph, anomaly) | 60–95 ms | ≈ 1 FPS on Render's 0.1 CPU |
| All modules (+ segmentation, depth, 3D, pose) | 120–310 ms | depth runs every 6th frame |

Peak memory with every module on: **326 MB** (Render free limit: 512 MB).

## 🩻 Scan image analysis (experimental)

Pick **Scan Image Analysis** as a panel view (or `POST /api/medical/analyze`) and upload
a scan image. The analyzer (`modules/medical.py`) measures intensity, edge density,
texture, symmetry and bright/dark regions with fixed thresholds.
`modules/scan_analysis.py` reports those as neutral, numbered observations on an
annotated image. It is **not a medical device**, has not been clinically validated, and
never states or rules out a condition.

## 🧠 Training scripts

`backend/train_face_model.py`, `train_medical_model.py`, `evaluate_models.py` and
`download_datasets.py` train and evaluate custom models
(`pip install -r requirements.txt -r requirements-training.txt`).
`backend/datasets/synthetic` holds procedurally generated images that only exercise
the training pipeline. Models trained on them, such as `models/emotion_model.pth`, are not
accurate on real photos, so the live app does not show their predictions. Train on a real
dataset (e.g. FER2013 via `download_datasets.py`) before wiring a model in.

## 🌍 Free cloud deployment (Render)

The repository includes a Render Blueprint (`render.yaml`) and a lightweight image,
`Dockerfile.lite`, that fits Render's free plan (512 MB RAM, 0.1 CPU):

- **Build time.** Models are exported to ONNX in a build-only stage. The runtime uses
  `onnxruntime` instead of PyTorch, which matches PyTorch's output (same detections,
  depth correlation 0.99) and is about 2× faster on CPU.
- **Defaults.** Streams start with segmentation, depth, 3D and pose switched off (they
  can still be turned on in the UI). Depth runs every 6th frame and faces every 3rd.
  Only `yolov8n` is offered.
- **Hardening.** Stream URLs that point at private or internal addresses are refused,
  and uploads are capped at 50 MB.

Deploy: click the **Deploy to Render** button at the top (or Render dashboard → **New →
Blueprint** → pick this repository) and click **Apply**. The first build takes about
10–15 minutes. Free services sleep after 15 minutes without traffic, and the first visit
afterwards takes about a minute to wake. The SQLite database is reset whenever the
service restarts.

Test the free-tier limits locally:
```bash
docker build -f Dockerfile.lite -t omnivis-lite .
docker run --rm -p 10000:10000 --memory=512m --cpus=0.1 omnivis-lite
```

An alternative free setup, with the backend on Google Colab (GPU, via ngrok) and the
frontend on Vercel, is described in [DEPLOYMENT.md](DEPLOYMENT.md). The frontend reads
`VITE_BACKEND_URL` for this split layout.

The full PyTorch image (`Dockerfile`, port 7860) is for machines with at least 2 GB RAM
(a VM, Hugging Face Spaces, or Oracle Cloud's free ARM instance).

## 🐳 Docker

```bash
docker compose up -d --build      # frontend :3000 (nginx proxies /api and /ws), backend :8000
```
The compose file requests an NVIDIA GPU. For CPU-only hosts, remove the backend's
`deploy.resources` block.

## 🧪 Tests

CI (`.github/workflows/ci.yml`) type-checks and builds the frontend and runs the backend
tests. It also builds `Dockerfile.lite` and smoke-tests it under Render's free-tier limits
(512 MB, 0.1 CPU) with `deploy/smoke_test.py`.

```bash
cd backend && python -m pytest -q
```
The tests cover tracking, anomaly rules, the scene graph and trajectory. They also run
real inference end to end: `/api/infer`, uploads, the auth flow, a WebSocket stream, the
session summary and the PDF report.

## 🏗 Architecture

```
Browser ── one WebSocket (/ws/stream) ──► StreamConnection
  capture → JPEG (≤640 px)                  ├─ reader task  (latest-frame slot → backpressure)
  one frame in flight (adaptive FPS)        └─ processor task → StreamPipeline (thread pool)
  results drawn on the exact frame sent          detection/seg → tracking → trajectory
                                                 depth (every 3rd frame on CPU) → point cloud
                                                 flow · faces (every 2nd) · pose/gait
                                                 scene graph → anomaly ensemble
                                             ModelRegistry (shared, lazy, thread-safe)
                                             SessionRecorder → SQL (metrics, detections, anomalies)
```

Backend layout: `main.py` (app, WebSocket protocol, URL sources), `pipeline.py`
(registry + per-stream pipeline), `modules/` (one file per CV module), `api/` (REST, auth,
schemas), `db/` (models, recorder), `utils/` (PDF reporter, calibration),
`workers/celery_app.py`.

Frontend layout: `lib/stream.ts` (WebSocket client), `lib/draw.ts` (canvas overlays),
`store/omnivis.store.ts` (Zustand), `components/` (panels, sidebars, 3D and graph views),
`hooks/` (camera, frame pump, metrics), `i18n/`.

## 📡 API

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Status, GPU, loaded modules |
| GET | `/api/modules` | Per-module load state |
| POST | `/api/infer` | Single image inference (`file`, `modules`, `confidence`, `variant`) |
| POST | `/api/upload` · GET `/api/upload/{id}` | Video/image upload |
| POST | `/api/model/switch` | Preload/switch detector |
| GET | `/api/sessions` · `/api/session/{id}/summary` · `/api/session/{id}/report` | Session history, summary, PDF |
| POST | `/api/auth/register` · `login` · `refresh` · `oauth` · GET `me` · POST `api-key` | Auth |
| POST | `/api/calibrate` | Chessboard camera calibration |
| GET | `/api/metrics/live` | Prometheus metrics |
| POST | `/api/medical/analyze` · `/api/medical/analyze-base64` | Scan image analysis (experimental, non-diagnostic) |
| GET/POST | `/stream/video` · `/stream/create` · `/stream/managed/{id}` · `/stream/list` | MJPEG streams with server-side overlay |
| WS | `/ws/stream` | Frames in, results out (`frame`, `config`, `start`, `source`, `reset`, `ping`) |
| WS | `/ws/metrics` | System metrics every second |

Interactive docs: http://localhost:8000/docs

## ⚙️ Configuration (`backend/.env`, all optional)

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | SQLite `backend/omnivis_dev.db` | `postgresql+asyncpg://…` for production |
| `JWT_SECRET_KEY` | random per process | **Set in production** (otherwise tokens reset on restart) |
| `OMNIVIS_MODEL` | `yolov8n` | Default detector |
| `OMNIVIS_IMGSZ` | 512 CPU / 640 GPU | YOLO input size |
| `OMNIVIS_DEPTH_MODEL` | `MiDaS_small` CPU / `DPT_Hybrid` GPU | Depth model |
| `OMNIVIS_MAX_UPLOAD_MB` | 200 | Upload limit |
| `OMNIVIS_SKIP_WARMUP` | — | `1` skips model warm-up at startup |
| `OMNIVIS_SERVE_FRONTEND` | `1` | Serve `frontend/dist` from the backend |
| `OMNIVIS_DISABLE_RAFT` | — | `1` forces DIS flow even on CUDA |
| `OMNIVIS_RUNTIME` | `auto` | `torch`, `onnx`, or `auto` (torch if installed) |
| `OMNIVIS_ORT_THREADS` | onnxruntime default | ONNX Runtime threads |
| `OMNIVIS_DEFAULT_MODULES` | all except pose | Comma-separated modules a new stream starts with |
| `OMNIVIS_DEPTH_INTERVAL` / `OMNIVIS_FACE_INTERVAL` | 3 / 2 on CPU | Run depth / faces every N frames |
| `OMNIVIS_ALLOW_PRIVATE_URLS` | `1` | `0` refuses private/internal stream URLs (public servers) |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins |
| `REDIS_URL` | — | Celery broker for batch jobs |
| `GOOGLE_CLIENT_ID/SECRET`, `GOOGLE_REDIRECT_URI`, `GITHUB_CLIENT_ID/SECRET` | — | OAuth login |

## 🔧 Troubleshooting

- **Camera denied or unavailable:** browsers allow the camera only on `localhost` or HTTPS.
- **First frame is slow:** models load lazily the first time they are used. The module
  dots in the sidebar turn green when a model is ready.
- **Low FPS on CPU:** keep `yolov8n` and switch off depth, pose and segmentation, or set
  `OMNIVIS_IMGSZ=416`.
- **GPU not used:** `python -c "import torch; print(torch.cuda.is_available())"`. If this
  prints False, install the CUDA build of PyTorch.
