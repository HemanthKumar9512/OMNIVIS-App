"""
OMNIVIS — Celery background workers (optional; requires Redis)
Run:  celery -A workers.celery_app worker --loglevel=info --pool=solo
"""
import logging
import os
from collections import Counter

from celery import Celery

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
celery_app = Celery("omnivis", broker=REDIS_URL, backend=REDIS_URL)
celery_app.conf.update(
    task_serializer="json", accept_content=["json"], result_serializer="json",
    timezone="UTC", enable_utc=True, task_track_started=True,
    task_time_limit=3600, task_soft_time_limit=3000,
    worker_max_tasks_per_child=50, worker_prefetch_multiplier=1,
)

_registry = None


def get_registry():
    """Models are loaded once per worker process, not once per frame."""
    global _registry
    if _registry is None:
        from pipeline import ModelRegistry
        _registry = ModelRegistry()
        _registry.warmup()
    return _registry


@celery_app.task(bind=True, name="omnivis.process_video")
def process_video_task(self, file_path: str, sample_fps: float = 5.0, modules: dict = None):
    """Run the perception pipeline over a video file and return a summary."""
    import cv2
    from pipeline import StreamPipeline

    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        return {"status": "error", "message": "Could not open video file"}
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps / sample_fps)))

    pipe = StreamPipeline(get_registry())
    pipe.apply_config({"modules": modules or {"reconstruction": False, "gait": False}})
    classes, events, processed, idx = Counter(), [], 0, 0
    max_tracks = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            r = pipe.process(frame)
            processed += 1
            classes.update(d["class_name"] for d in r.get("detection", {}).get("detections", []))
            max_tracks = max(max_tracks, r.get("tracking", {}).get("track_count", 0))
            for e in r.get("anomaly", {}).get("events", []):
                events.append({"time_s": round(idx / fps, 2), "type": e["type"],
                               "severity": e["severity"], "description": e["description"]})
            if total:
                self.update_state(state="PROCESSING", meta={"progress": int(idx / total * 100)})
        idx += 1
    cap.release()
    return {"status": "complete", "frames": idx, "processed_frames": processed, "fps": fps,
            "detections_by_class": dict(classes.most_common()), "max_simultaneous_tracks": max_tracks,
            "anomaly_events": events}


@celery_app.task(name="omnivis.generate_report")
def generate_report_task(session_id: str, output_dir: str = "reports"):
    """Render a session's PDF report to disk."""
    os.environ.setdefault("OMNIVIS_SKIP_WARMUP", "1")  # reports need no ML models
    from fastapi.testclient import TestClient  # reuse the API's report logic
    import main

    with TestClient(main.app) as client:
        r = client.get(f"/api/session/{session_id}/report")
    if r.status_code != 200:
        return {"status": "error", "message": r.text}
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"report_{session_id[:8]}.pdf")
    with open(path, "wb") as f:
        f.write(r.content)
    return {"status": "complete", "path": path, "size": len(r.content)}
