"""
OMNIVIS — Multi-Object Tracking
ByteTrack-style two-stage association (high- then low-confidence detections)
on top of per-object constant-velocity Kalman filters.
"""
import logging
from collections import defaultdict, deque
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class KalmanTracker:
    """Single-object Kalman filter over [cx, cy, area, aspect, vx, vy, va]."""

    def __init__(self, track_id: int, bbox: np.ndarray, class_name: str, confidence: float):
        self.id = track_id
        self.class_name = class_name
        self.confidence = confidence
        self.hits = 1
        self.age = 0
        self.time_since_update = 0

        self.kf = cv2.KalmanFilter(7, 4)
        self.kf.measurementMatrix = np.eye(4, 7, dtype=np.float32)
        tm = np.eye(7, dtype=np.float32)
        tm[0, 4] = tm[1, 5] = tm[2, 6] = 1.0
        self.kf.transitionMatrix = tm
        self.kf.measurementNoiseCov = np.diag([1, 1, 10, 0.01]).astype(np.float32)
        self.kf.processNoiseCov = np.diag([1, 1, 1, 0.001, 0.05, 0.05, 0.0001]).astype(np.float32)
        p = np.diag([10, 10, 10, 10, 1000, 1000, 1000]).astype(np.float32)
        self.kf.errorCovPost = p
        state = np.zeros((7, 1), dtype=np.float32)
        state[:4, 0] = self._bbox_to_z(bbox)
        self.kf.statePost = state
        self.kf.statePre = state.copy()

    @staticmethod
    def _bbox_to_z(b: np.ndarray) -> np.ndarray:
        w, h = max(b[2] - b[0], 1.0), max(b[3] - b[1], 1.0)
        return np.array([b[0] + w / 2, b[1] + h / 2, w * h, w / h], dtype=np.float32)

    @staticmethod
    def _z_to_bbox(z: np.ndarray) -> np.ndarray:
        area, aspect = max(float(z[2]), 1.0), max(float(z[3]), 1e-3)
        w = np.sqrt(area * aspect)
        h = area / w
        return np.array([z[0] - w / 2, z[1] - h / 2, z[0] + w / 2, z[1] + h / 2], dtype=np.float32)

    def predict(self) -> np.ndarray:
        # Prevent the area from going negative.
        if self.kf.statePost[2, 0] + self.kf.statePost[6, 0] <= 0:
            self.kf.statePost[6, 0] = 0.0
        self.age += 1
        self.time_since_update += 1
        return self._z_to_bbox(self.kf.predict()[:4, 0])

    def update(self, bbox: np.ndarray, confidence: float, class_name: str) -> None:
        self.hits += 1
        self.time_since_update = 0
        self.confidence = confidence
        self.class_name = class_name
        self.kf.correct(self._bbox_to_z(bbox).reshape(4, 1))

    def bbox(self) -> np.ndarray:
        return self._z_to_bbox(self.kf.statePost[:4, 0])

    def center(self) -> Tuple[float, float]:
        s = self.kf.statePost
        return float(s[0, 0]), float(s[1, 0])

    def velocity(self) -> Tuple[float, float]:
        s = self.kf.statePost
        return float(s[4, 0]), float(s[5, 0])


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorised IoU between (N,4) and (M,4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)


def greedy_match(cost_iou: np.ndarray, threshold: float):
    """Greedy highest-IoU-first assignment. Returns (matches, unmatched_rows, unmatched_cols)."""
    matches = []
    if cost_iou.size == 0:
        return matches, list(range(cost_iou.shape[0])), list(range(cost_iou.shape[1]))
    iou = cost_iou.copy()
    while True:
        idx = np.unravel_index(np.argmax(iou), iou.shape)
        if iou[idx] < threshold:
            break
        matches.append((int(idx[0]), int(idx[1])))
        iou[idx[0], :] = -1
        iou[:, idx[1]] = -1
    rows = {m[0] for m in matches}
    cols = {m[1] for m in matches}
    return (matches, [r for r in range(cost_iou.shape[0]) if r not in rows],
            [c for c in range(cost_iou.shape[1]) if c not in cols])


class ByteTracker:
    """Multi-object tracker. One instance per video stream."""

    def __init__(self, max_age: int = 20, min_hits: int = 2, iou_threshold: float = 0.25,
                 high_threshold: float = 0.5, trail_length: int = 40):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.high_threshold = high_threshold
        self.trail_length = trail_length
        self.trackers: List[KalmanTracker] = []
        self.trails: Dict[int, Deque[Tuple[float, float]]] = defaultdict(lambda: deque(maxlen=trail_length))
        self._next_id = 1
        self.frame_count = 0

    def _class_gated_iou(self, trks: List[KalmanTracker], preds: np.ndarray,
                         dets: List[Dict], boxes: np.ndarray) -> np.ndarray:
        iou = iou_matrix(preds, boxes)
        for i, t in enumerate(trks):
            for j, d in enumerate(dets):
                if d.get("class_name") != t.class_name:
                    iou[i, j] *= 0.5  # allow class flips only for strong overlaps
        return iou

    def update(self, detections: List[Dict]) -> List[Dict]:
        """Update with this frame's detections. Sets ``track_id`` on matched detections in place."""
        self.frame_count += 1
        preds = np.array([t.predict() for t in self.trackers]).reshape(-1, 4)

        boxes = np.array([[d["bbox"]["x1"], d["bbox"]["y1"], d["bbox"]["x2"], d["bbox"]["y2"]]
                          for d in detections], dtype=np.float32).reshape(-1, 4)
        high = [i for i, d in enumerate(detections) if d.get("confidence", 0) >= self.high_threshold]
        low = [i for i, d in enumerate(detections) if d.get("confidence", 0) < self.high_threshold]

        # Stage 1: all tracks vs high-confidence detections.
        trk_idx = list(range(len(self.trackers)))
        iou1 = self._class_gated_iou([self.trackers[i] for i in trk_idx], preds[trk_idx],
                                     [detections[j] for j in high], boxes[high])
        m1, um_trk1, um_det1 = greedy_match(iou1, self.iou_threshold)
        matches = [(trk_idx[r], high[c]) for r, c in m1]
        remaining_trk = [trk_idx[r] for r in um_trk1]
        unmatched_high = [high[c] for c in um_det1]

        # Stage 2: leftover tracks vs low-confidence detections (recovers occluded objects).
        if remaining_trk and low:
            iou2 = self._class_gated_iou([self.trackers[i] for i in remaining_trk], preds[remaining_trk],
                                         [detections[j] for j in low], boxes[low])
            m2, _, _ = greedy_match(iou2, 0.5)
            matches += [(remaining_trk[r], low[c]) for r, c in m2]

        for t_i, d_i in matches:
            d = detections[d_i]
            self.trackers[t_i].update(boxes[d_i], d.get("confidence", 0.0), d.get("class_name", "object"))

        # New tracks only from unmatched high-confidence detections.
        for d_i in unmatched_high:
            d = detections[d_i]
            self.trackers.append(KalmanTracker(self._next_id, boxes[d_i], d.get("class_name", "object"),
                                               d.get("confidence", 0.0)))
            matches.append((len(self.trackers) - 1, d_i))
            self._next_id += 1

        det_for_track = {self.trackers[t_i].id: d_i for t_i, d_i in matches}

        # Drop stale tracks.
        alive = []
        for t in self.trackers:
            if t.time_since_update <= self.max_age:
                alive.append(t)
            else:
                self.trails.pop(t.id, None)
        self.trackers = alive

        out = []
        for t in self.trackers:
            if t.time_since_update > 0:
                continue
            if t.hits < self.min_hits and self.frame_count > self.min_hits:
                continue
            b = t.bbox()
            c = t.center()
            self.trails[t.id].append((round(c[0], 1), round(c[1], 1)))
            d_i = det_for_track.get(t.id)
            if d_i is not None:
                detections[d_i]["track_id"] = t.id
            vx, vy = t.velocity()
            out.append({
                "track_id": t.id,
                "class_name": t.class_name,
                "confidence": round(t.confidence, 3),
                "bbox": {"x1": round(float(b[0]), 1), "y1": round(float(b[1]), 1),
                         "x2": round(float(b[2]), 1), "y2": round(float(b[3]), 1)},
                "center": [round(c[0], 1), round(c[1], 1)],
                "velocity": [round(vx, 2), round(vy, 2)],
                "age": t.age,
                "hits": t.hits,
            })
        return out

    def get_trails(self) -> Dict[int, List[Tuple[float, float]]]:
        active = {t.id for t in self.trackers if t.time_since_update == 0}
        return {tid: list(pts) for tid, pts in self.trails.items() if tid in active and len(pts) > 1}

    def reset(self) -> None:
        self.trackers.clear()
        self.trails.clear()
        self._next_id = 1
        self.frame_count = 0
