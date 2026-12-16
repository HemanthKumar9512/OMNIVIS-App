# OMNIVIS — Real-Time Computer Vision Service

Streams live camera frames over WebSockets to a FastAPI backend that runs object detection, multi-object tracking and pose estimation, and shows the results on a live React dashboard.

![Demo](docs/demo.gif) <!-- add a short screen recording -->

## Features
<!-- Keep ONLY the modules that actually run. Move the rest to "Roadmap". -->
| Module | Model | Status |
|---|---|---|
| Object detection | YOLOv8 | ✅ working |
| Multi-object tracking | ByteTrack | [✅ working] |
| Pose estimation | MediaPipe | [✅ working] |
| Depth estimation | MiDaS | [✅ working] |

## Architecture
```
Browser camera ──WebSocket──▶ FastAPI
                               ├── frame decode (OpenCV)
                               ├── YOLOv8 → tracker → pose
                               └── results ──WebSocket──▶ React dashboard
Prometheus ◀── /metrics (FPS, latency, detections)
```

## Performance <!-- measure and fill in -->
| Setup | FPS | Latency per frame |
|---|---|---|
| CPU ([your CPU]) | [x] | [x] ms |
| GPU ([if any]) | [x] | [x] ms |

## Run locally
```bash
cd backend
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --port 8000

cd ../frontend
npm install && npm run dev
```

## Docker
```bash
docker compose up --build   # API, frontend, NGINX, Prometheus
```

## Roadmap
Instance segmentation · optical flow · action recognition · 3D reconstruction

## Tech
Python · FastAPI · WebSockets · OpenCV · YOLOv8 · MediaPipe · React · Docker Compose · Prometheus
