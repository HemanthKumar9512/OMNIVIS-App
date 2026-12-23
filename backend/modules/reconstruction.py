"""
OMNIVIS — 3D Reconstruction
  * DepthPointCloud: dense coloured point cloud by back-projecting the MiDaS
    depth map through a pinhole camera model (default 60° horizontal FOV).
  * SfMReconstructor: sparse two-view Structure-from-Motion (ORB + essential
    matrix + triangulation) used when depth estimation is disabled.
"""
import time
from collections import deque
from typing import Any, Deque, Dict, Optional

import cv2
import numpy as np


def _pack_colors(bgr: np.ndarray) -> list:
    """(N,3) uint8 BGR -> list of 0xRRGGBB integers (compact JSON)."""
    bgr = bgr.astype(np.int64)
    return ((bgr[:, 2] << 16) | (bgr[:, 1] << 8) | bgr[:, 0]).tolist()


class DepthPointCloud:
    def __init__(self, max_points: int = 3200, hfov_deg: float = 60.0, depth_range: float = 6.0):
        self.max_points = max_points
        self.hfov = np.radians(hfov_deg)
        self.depth_range = depth_range

    def build(self, frame: np.ndarray, nearness: np.ndarray) -> Dict[str, Any]:
        start = time.perf_counter()
        h, w = frame.shape[:2]
        gw = max(2, int(np.sqrt(self.max_points * w / h)))
        gh = max(2, int(self.max_points / gw))
        near = cv2.resize(nearness, (gw, gh), interpolation=cv2.INTER_AREA)
        cols = cv2.resize(frame, (gw, gh), interpolation=cv2.INTER_AREA).reshape(-1, 3)

        # MiDaS gives relative inverse depth (affine-ambiguous), so metric depth is not
        # recoverable; a smooth monotonic mapping to [1, depth_range] keeps scene layout
        # readable instead of flattening the background onto one far plane.
        z = 1.0 + (self.depth_range - 1.0) * np.power(1.0 - np.clip(near, 0.0, 1.0), 1.4)
        fx = (gw / 2.0) / np.tan(self.hfov / 2.0)
        u, v = np.meshgrid(np.arange(gw) - (gw - 1) / 2.0, np.arange(gh) - (gh - 1) / 2.0)
        x = u * z / fx
        y = -v * z / fx

        # Drop points on strong depth discontinuities ("flying pixels").
        gy, gx = np.gradient(z)
        keep = (np.hypot(gx, gy) < 0.35 * z).reshape(-1)
        pts = np.stack([x, y, -z], axis=-1).reshape(-1, 3)[keep]
        cols = cols[keep]
        return {
            "points": np.round(pts, 3).reshape(-1).tolist(),
            "colors": _pack_colors(cols),
            "count": int(len(pts)),
            "method": "depth back-projection",
            "inference_ms": round((time.perf_counter() - start) * 1000, 1),
        }


class SfMReconstructor:
    """Sparse incremental two-view SfM with bounded memory. One instance per stream."""

    def __init__(self, max_points: int = 20000, n_features: int = 1500):
        self.detector = cv2.ORB_create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.max_points = max_points
        self.prev_kp = None
        self.prev_desc = None
        self.prev_shape = None
        self.points: Deque[np.ndarray] = deque()
        self.colors: Deque[np.ndarray] = deque()
        self.total = 0
        self.R = np.eye(3)
        self.t = np.zeros((3, 1))

    def _K(self, w: int, h: int) -> np.ndarray:
        f = 0.9 * w  # ≈ 58° HFOV when the camera is uncalibrated
        return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)

    def add_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        start = time.perf_counter()
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, desc = self.detector.detectAndCompute(gray, None)
        info = {"keypoints": len(kp), "matches": 0, "inliers": 0, "new_points": 0}

        if desc is not None and self.prev_desc is not None and self.prev_shape == gray.shape:
            pairs = self.matcher.knnMatch(self.prev_desc, desc, k=2)
            good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
            info["matches"] = len(good)
            if len(good) >= 30:
                p1 = np.float32([self.prev_kp[m.queryIdx].pt for m in good])
                p2 = np.float32([kp[m.trainIdx].pt for m in good])
                parallax = float(np.median(np.linalg.norm(p1 - p2, axis=1)))
                K = self._K(w, h)
                E, mask = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
                if E is not None and E.shape == (3, 3) and parallax > 2.0:
                    n_in, R, t, pose_mask = cv2.recoverPose(E, p1, p2, K, mask=mask)
                    info["inliers"] = int(n_in)
                    if n_in >= 20:
                        sel = pose_mask.ravel() > 0
                        P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
                        P2 = K @ np.hstack([R, t])
                        X = cv2.triangulatePoints(P1, P2, p1[sel].T, p2[sel].T)
                        X = (X[:3] / X[3:]).T
                        ok = np.isfinite(X).all(axis=1) & (X[:, 2] > 0.1) & (X[:, 2] < 50)
                        X, src = X[ok], p2[sel][ok]
                        if len(X):
                            # (R, t) map world -> previous camera; invert to bring points to world.
                            Xw = (self.R.T @ (X.T - self.t)).T
                            self.R, self.t = R @ self.R, R @ self.t + t
                            xs = np.clip(src[:, 0].astype(int), 0, w - 1)
                            ys = np.clip(src[:, 1].astype(int), 0, h - 1)
                            self.points.append(Xw * np.array([1, -1, -1]))
                            self.colors.append(frame[ys, xs])
                            self.total += len(Xw)
                            info["new_points"] = int(len(Xw))
                            while self.total > self.max_points and len(self.points) > 1:
                                self.total -= len(self.points.popleft())
                                self.colors.popleft()

        self.prev_kp, self.prev_desc, self.prev_shape = kp, desc, gray.shape
        info["total_points"] = self.total
        info["inference_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return info

    def get_point_cloud(self, max_points: int = 4000) -> Dict[str, Any]:
        if not self.points:
            return {"points": [], "colors": [], "count": 0, "method": "sparse SfM"}
        pts = np.concatenate(list(self.points))
        cols = np.concatenate(list(self.colors))
        if len(pts) > max_points:
            idx = np.random.default_rng(0).choice(len(pts), max_points, replace=False)
            pts, cols = pts[idx], cols[idx]
        # Normalise scale for display.
        center = np.median(pts, axis=0)
        scale = np.percentile(np.linalg.norm(pts - center, axis=1), 90) + 1e-6
        pts = (pts - center) / scale * 3.0
        return {"points": np.round(pts, 3).reshape(-1).tolist(), "colors": _pack_colors(cols),
                "count": int(len(pts)), "method": "sparse SfM"}

    def reset(self) -> None:
        self.__init__(self.max_points)
