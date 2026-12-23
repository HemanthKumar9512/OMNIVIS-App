"""
OMNIVIS — Trajectory Prediction
Short-horizon motion forecasting per track using a least-squares
constant-acceleration fit over the recent observed path, with
uncertainty that grows with the horizon.
"""
import time
from collections import deque
from typing import Any, Deque, Dict, List, Tuple

import numpy as np


class TrajectoryPredictor:
    """One instance per stream."""

    def __init__(self, obs_len: int = 10, pred_len: int = 12, min_speed_px: float = 1.5,
                 max_missing: int = 5):
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.min_speed_px = min_speed_px
        self.max_missing = max_missing
        self.histories: Dict[int, Deque[Tuple[float, float]]] = {}
        self.missing: Dict[int, int] = {}

    def update(self, tracks: List[Dict], frame_size: Tuple[int, int]) -> Dict[str, Any]:
        start = time.perf_counter()
        w, h = frame_size
        active = set()
        for t in tracks:
            tid = t["track_id"]
            active.add(tid)
            self.histories.setdefault(tid, deque(maxlen=self.obs_len)).append(tuple(t["center"]))
            self.missing[tid] = 0
        for tid in list(self.histories):
            if tid not in active:
                self.missing[tid] = self.missing.get(tid, 0) + 1
                if self.missing[tid] > self.max_missing:
                    self.histories.pop(tid, None)
                    self.missing.pop(tid, None)

        predictions: Dict[int, Dict[str, Any]] = {}
        for tid in active:
            hist = self.histories[tid]
            if len(hist) < 4:
                continue
            pred = self._predict(np.array(hist, dtype=np.float64), w, h)
            if pred is not None:
                predictions[tid] = pred
        return {"predictions": predictions, "inference_ms": round((time.perf_counter() - start) * 1000, 2)}

    def _predict(self, pts: np.ndarray, w: int, h: int):
        n = len(pts)
        t = np.arange(n, dtype=np.float64) - (n - 1)  # last observation at t = 0
        weights = np.linspace(0.3, 1.0, n)            # trust recent points more
        degree = 2 if n >= 6 else 1
        A = np.vander(t, degree + 1)
        W = np.sqrt(weights)[:, None]
        coef_x = np.linalg.lstsq(A * W, pts[:, 0] * W[:, 0], rcond=None)[0]
        coef_y = np.linalg.lstsq(A * W, pts[:, 1] * W[:, 0], rcond=None)[0]
        vel = np.array([np.polyval(np.polyder(coef_x), 0), np.polyval(np.polyder(coef_y), 0)])
        speed = float(np.hypot(*vel))
        if speed < self.min_speed_px:
            return None

        # Dampen curvature so long horizons do not explode.
        acc = np.array([coef_x[0] * 2, coef_y[0] * 2]) if degree == 2 else np.zeros(2)
        acc = np.clip(acc, -abs(speed) * 0.2, abs(speed) * 0.2)
        resid = pts - np.stack([np.polyval(coef_x, t), np.polyval(coef_y, t)], axis=1)
        sigma = float(np.sqrt(np.mean(resid ** 2)) + 1.0)

        pos = np.array([np.polyval(coef_x, 0), np.polyval(coef_y, 0)])
        v = vel.copy()
        path, radius = [], []
        for k in range(1, self.pred_len + 1):
            v = (v + acc * 0.5) * 0.97
            pos = pos + v
            if not (-0.1 * w <= pos[0] <= 1.1 * w and -0.1 * h <= pos[1] <= 1.1 * h):
                break
            path.append([round(float(pos[0]), 1), round(float(pos[1]), 1)])
            radius.append(round(sigma * np.sqrt(k), 1))
        if not path:
            return None
        return {
            "path": path,
            "uncertainty": radius,
            "velocity": [round(float(vel[0]), 2), round(float(vel[1]), 2)],
            "speed_px_per_frame": round(speed, 2),
        }

    def reset(self) -> None:
        self.histories.clear()
        self.missing.clear()
