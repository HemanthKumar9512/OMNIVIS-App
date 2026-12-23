"""Integration tests: REST API + WebSocket stream with the real models (CPU)."""
import base64
import os
import time
from pathlib import Path

import cv2
import pytest

os.environ["OMNIVIS_SKIP_WARMUP"] = "1"
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///" + str(Path(__file__).parent / "test.db"))

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="module")
def client():
    db = Path(__file__).parent / "test.db"
    if db.exists():
        db.unlink()
    import main
    main.registry.warmup()
    with TestClient(main.app) as c:
        yield c
    db.unlink(missing_ok=True) if hasattr(Path, "unlink") else None


@pytest.fixture(scope="module")
def bus_jpeg():
    import ultralytics
    path = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    img = cv2.resize(cv2.imread(str(path)), (480, 640))
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_health_and_modules(client):
    h = client.get("/api/health").json()
    assert h["status"] == "healthy" and "detection" in h["modules_loaded"]
    m = client.get("/api/modules").json()
    assert m["modules"]["detection"]["state"] == "ready"


def test_unknown_api_path_is_404(client):
    assert client.get("/api/does-not-exist").status_code == 404


def test_infer_endpoint(client, bus_jpeg):
    r = client.post("/api/infer", files={"file": ("bus.jpg", bus_jpeg, "image/jpeg")},
                    data={"modules": "detection,segmentation,depth,scene_graph"})
    assert r.status_code == 200, r.text
    body = r.json()
    classes = [d["class_name"] for d in body["detection"]["detections"]]
    assert classes.count("person") >= 3 and "bus" in classes
    assert any("polygon" in d for d in body["detection"]["detections"])
    assert "depth" in body, client.get("/api/modules").json()["modules"]["depth"]
    assert body["depth"]["image"]


def test_upload_rejects_bad_type(client):
    r = client.post("/api/upload", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 400


def test_auth_flow(client):
    email = f"user{int(time.time() * 1000)}@example.com"
    r = client.post("/api/auth/register", json={"email": email, "password": "supersecret1"})
    assert r.status_code == 200
    tokens = r.json()
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {tokens['access_token']}"}).json()
    assert me["email"] == email
    assert client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]}).status_code == 200
    assert client.post("/api/auth/login", json={"email": email, "password": "wrong"}).status_code == 401


def test_websocket_stream_and_report(client, bus_jpeg):
    b64 = base64.b64encode(bus_jpeg).decode()
    with client.websocket_connect("/ws/stream") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello" and hello["data"]["modules"]["detection"]["state"] == "ready"
        ws.send_json({"type": "config", "data": {"module": "detection", "confidence_threshold": 0.3}})
        assert ws.receive_json()["type"] == "config_ack"
        ws.send_json({"type": "start", "data": {"source_type": "file_image"}})
        session = ws.receive_json()
        assert session["type"] == "session" and session["data"]["session_id"]
        sid = session["data"]["session_id"]

        results = []
        for i in range(4):
            ws.send_json({"type": "frame", "data": {"frame": b64, "frame_id": i}})
            while True:
                msg = ws.receive_json()
                if msg["type"] == "result":
                    results.append(msg["data"])
                    break
        last = results[-1]
        assert last["frame_id"] == 3 and last["session_id"] == sid
        assert last["detection"]["count"] >= 4
        assert last["tracking"]["track_count"] >= 3
        assert "optical_flow" in last and last["anomaly"]["alert_level"] in ("green", "yellow", "red")
        assert last["fps"] > 0
        ws.send_json({"type": "frame", "data": {"frame": "not-base64!", "frame_id": 99}})
        assert ws.receive_json()["type"] == "error"

    time.sleep(0.3)
    summary = client.get(f"/api/session/{sid}/summary").json()
    assert summary["frame_count"] >= 1
    pdf = client.get(f"/api/session/{sid}/report")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"


# ── Scan image analysis (ported from the medical-scan feature) ──
def _synthetic_xray() -> bytes:
    import numpy as np
    rng = np.random.default_rng(0)
    img = np.full((256, 256), 40, np.uint8)
    cv2.ellipse(img, (85, 128), (45, 90), 0, 0, 360, 170, -1)   # "lungs"
    cv2.ellipse(img, (171, 128), (45, 90), 0, 0, 360, 170, -1)
    cv2.circle(img, (95, 100), 14, 250, -1)                      # bright blob
    img = cv2.add(img, rng.integers(0, 25, img.shape, dtype=np.uint8))
    return cv2.imencode(".png", img)[1].tobytes()


BANNED = ("urgent", "tumor", "cancer", "pneumonia", "normal limits", "diagnos", "lesion", "mass")


def test_medical_analyze_is_neutral(client):
    r = client.post("/api/medical/analyze", files={"file": ("scan.png", _synthetic_xray(), "image/png")},
                    data={"scan_type": "x-ray"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["estimated_modality"] == "x-ray" and d["modality_source"] == "selected"
    assert "not a medical device" in d["disclaimer"]
    assert d["annotated_image"] and 0.0 <= d["feature_score"] <= 1.0
    text = " ".join([d["summary"]] + [o["label"] + " " + o["measurement"] for o in d["observations"] + d["quality"]]).lower()
    assert not any(word in text for word in BANNED), text


def test_medical_analyze_base64_and_validation(client):
    b64 = base64.b64encode(_synthetic_xray()).decode()
    r = client.post("/api/medical/analyze-base64", json={"image": "data:image/png;base64," + b64})
    assert r.status_code == 200 and r.json()["modality_source"].startswith("estimated")
    assert client.post("/api/medical/analyze-base64", json={"image": b64, "scan_type": "pet"}).status_code == 400
    bad = client.post("/api/medical/analyze", files={"file": ("x.png", b"not an image", "image/png")})
    assert bad.status_code == 400


# ── MJPEG streaming endpoints ──
def test_stream_endpoints_guard_and_list(client, monkeypatch):
    monkeypatch.setenv("OMNIVIS_ALLOW_PRIVATE_URLS", "0")
    r = client.get("/stream/video", params={"source": "0", "source_type": "webcam"})
    assert r.status_code == 403
    r = client.post("/stream/create", params={"source": "rtsp://127.0.0.1/cam", "source_type": "rtsp"})
    assert r.status_code == 400
    assert client.get("/stream/list").json() == {"streams": []}
    assert client.get("/stream/nope/info").status_code == 404


def test_stream_manager_list_does_not_deadlock():
    import threading
    from modules.streaming import StreamConfig, StreamSource, stream_manager
    sid = stream_manager.create_stream(StreamConfig(source_type=StreamSource.VIDEO_FILE, source="missing.mp4"))
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("streams", stream_manager.list_streams()), daemon=True)
    t.start()
    t.join(timeout=5)
    assert not t.is_alive(), "list_streams() deadlocked"
    assert out["streams"][0]["stream_id"] == sid
    assert stream_manager.stop_stream(sid) and stream_manager.list_streams() == []
