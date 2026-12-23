"""Unit tests for the stateful perception modules (no ML models required)."""
import numpy as np
import pytest

from modules.anomaly import AnomalyDetector
from modules.scene_graph import SceneGraphBuilder
from modules.tracking import ByteTracker, iou_matrix
from modules.trajectory import TrajectoryPredictor


def det(x1, y1, x2, y2, cls="person", conf=0.9):
    return {"class_name": cls, "class_id": 0, "confidence": conf,
            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}}


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    b = np.array([[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]], dtype=np.float32)
    iou = iou_matrix(a, b)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(25 / 175)
    assert iou[0, 2] == 0


def test_tracker_keeps_ids_and_assigns_them_to_detections():
    tr = ByteTracker(min_hits=1)
    for step in range(10):
        dets = [det(10 + 5 * step, 10, 60 + 5 * step, 110), det(300, 50, 350, 150, "car")]
        tracks = tr.update(dets)
    assert {t["track_id"] for t in tracks} == {1, 2}
    assert dets[0]["track_id"] == 1 and dets[1]["track_id"] == 2
    assert tr.trackers[0].velocity()[0] > 2  # moving right ≈ 5 px/frame


def test_tracker_ages_out_without_detections():
    tr = ByteTracker(max_age=3, min_hits=1)
    tr.update([det(0, 0, 50, 100)])
    for _ in range(5):
        assert tr.update([]) == []
    assert tr.trackers == [] and tr.get_trails() == {}


def test_anomaly_severity_ranking_red_beats_yellow():
    """Regression: severities used to be compared as strings ('yellow' > 'red')."""
    ad = AnomalyDetector()
    now = 1000.0
    people = [det(i * 50, 100, i * 50 + 40, 200) for i in range(9)]  # crowd -> yellow
    tracks = [{"track_id": i + 1, "class_name": "person", "center": [i * 50 + 20, 150],
               "bbox": p["bbox"], "velocity": [0, 0]} for i, p in enumerate(people)]
    fallen = [{"posture": "fallen", "track_id": 1}]  # -> red
    r = ad.detect(people, tracks, (640, 480), persons=fallen, now=now)
    types = {a["type"] for a in r["anomalies"]}
    assert {"crowd", "person_fallen"} <= types
    assert r["alert_level"] == "red"


def test_anomaly_quiet_scene_stays_green_and_events_have_cooldown():
    ad = AnomalyDetector()
    still = [det(100, 100, 160, 260)]
    tracks = [{"track_id": 1, "class_name": "person", "center": [130, 180], "bbox": still[0]["bbox"],
               "velocity": [0, 0]}]
    levels = [ad.detect(still, tracks, (640, 480), brightness=(120, 40), now=1000 + i * 0.2)["alert_level"]
              for i in range(80)]
    assert set(levels) == {"green"}
    # Lighting change fires once, then respects the cooldown.
    r1 = ad.detect(still, tracks, (640, 480), brightness=(10, 5), now=1020.0)
    r2 = ad.detect(still, tracks, (640, 480), brightness=(120, 40), now=1020.2)
    r3 = ad.detect(still, tracks, (640, 480), brightness=(10, 5), now=1020.4)
    assert "lighting_change" in [e["type"] for e in r1["events"]]
    assert not any(e["type"] == "lighting_change" for e in r3["events"])
    assert r2["alert_level"] in ("yellow", "red")  # held briefly after the event


def test_loitering_and_abandoned_object():
    ad = AnomalyDetector(loiter_seconds=5, abandoned_seconds=5)
    bag = det(400, 300, 440, 340, "backpack")
    bag_track = {"track_id": 7, "class_name": "backpack", "center": [420, 320], "bbox": bag["bbox"],
                 "velocity": [0, 0]}
    r = None
    for i in range(30):
        r = ad.detect([bag], [bag_track], (640, 480), now=2000 + i * 0.25)
    assert any(a["type"] == "abandoned_object" for a in r["anomalies"])
    assert r["alert_level"] == "red"


def test_scene_graph_relations():
    sg = SceneGraphBuilder()
    dets = [det(100, 50, 200, 400, "person"), det(150, 200, 180, 240, "cell phone"),
            det(90, 250, 220, 420, "chair")]
    g = sg.build(dets, (640, 480))
    triplets = {(t["subject"], t["predicate"], t["object"]) for t in g["triplets"]}
    assert ("person", "holding", "cell phone") in triplets
    assert ("person", "sitting on", "chair") in triplets


def test_trajectory_extrapolates_linear_motion():
    tp = TrajectoryPredictor()
    for i in range(10):
        out = tp.update([{"track_id": 3, "center": [100 + 10 * i, 200]}], (640, 480))
    pred = out["predictions"][3]
    assert pred["path"][0][0] == pytest.approx(200, abs=3)  # next step ≈ +10 px
    assert pred["velocity"][0] == pytest.approx(10, abs=1)
    tp.update([], (640, 480))
    for _ in range(6):
        tp.update([], (640, 480))
    assert tp.histories == {}


def test_public_url_guard(monkeypatch):
    from main import check_public_url
    monkeypatch.setenv("OMNIVIS_ALLOW_PRIVATE_URLS", "0")
    assert check_public_url("http://127.0.0.1:8000/video.mp4")
    assert check_public_url("http://169.254.169.254/latest/meta-data")
    assert check_public_url("http://10.0.0.5/cam")
    assert check_public_url("file:///etc/passwd")
    assert check_public_url("rtsp://8.8.8.8/stream") is None
    monkeypatch.setenv("OMNIVIS_ALLOW_PRIVATE_URLS", "1")
    assert check_public_url("rtsp://192.168.1.10/stream") is None
