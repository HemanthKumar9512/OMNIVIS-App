"""
OMNIVIS — Pose & Gait Analysis
Uses YOLOv8-pose COCO-17 keypoints to derive per-person posture
(standing / sitting / walking / running / fallen), joint angles and,
for walking people, cadence and left/right symmetry.
"""
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from modules.tracking import iou_matrix

# COCO keypoint indices
NOSE, L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 0, 5, 6, 11, 12, 13, 14, 15, 16
KP_CONF = 0.35


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


class _PersonState:
    def __init__(self):
        self.samples: Deque[Tuple[float, float, float, float, float]] = deque(maxlen=90)  # t, cx, cy, h, ankle_sep
        self.knees: Deque[Tuple[float, float]] = deque(maxlen=90)
        self.fallen_frames = 0
        self.last_seen = 0.0


class GaitAnalyzer:
    """One instance per stream."""

    def __init__(self):
        self.people: Dict[int, _PersonState] = {}

    def analyze(self, persons: List[Dict], tracks: List[Dict], now: Optional[float] = None) -> Dict[str, Any]:
        start = time.perf_counter()
        now = time.time() if now is None else now
        person_tracks = [t for t in tracks if t.get("class_name") == "person"]
        if persons and person_tracks:
            pb = np.array([[p["bbox"]["x1"], p["bbox"]["y1"], p["bbox"]["x2"], p["bbox"]["y2"]] for p in persons])
            tb = np.array([[t["bbox"]["x1"], t["bbox"]["y1"], t["bbox"]["x2"], t["bbox"]["y2"]] for t in person_tracks])
            iou = iou_matrix(pb, tb)
            for i, p in enumerate(persons):
                j = int(np.argmax(iou[i]))
                if iou[i, j] > 0.3:
                    p["track_id"] = person_tracks[j]["track_id"]

        for p in persons:
            p.update(self._analyze_person(p, now))

        for tid in [k for k, s in self.people.items() if now - s.last_seen > 5.0]:
            del self.people[tid]
        return {"persons": persons, "inference_ms": round((time.perf_counter() - start) * 1000, 2)}

    def _analyze_person(self, p: Dict, now: float) -> Dict[str, Any]:
        k = np.array(p["keypoints"], dtype=np.float64)
        vis = k[:, 2] >= KP_CONF
        pt = lambda i: k[i, :2]  # noqa: E731
        b = p["bbox"]
        bw, bh = b["x2"] - b["x1"], b["y2"] - b["y1"]
        out: Dict[str, Any] = {"angles": {}}

        if vis[L_HIP] and vis[L_KNEE] and vis[L_ANK]:
            out["angles"]["left_knee"] = round(_angle(pt(L_HIP), pt(L_KNEE), pt(L_ANK)), 1)
        if vis[R_HIP] and vis[R_KNEE] and vis[R_ANK]:
            out["angles"]["right_knee"] = round(_angle(pt(R_HIP), pt(R_KNEE), pt(R_ANK)), 1)
        if vis[L_SH] and vis[L_HIP] and vis[L_KNEE]:
            out["angles"]["left_hip"] = round(_angle(pt(L_SH), pt(L_HIP), pt(L_KNEE)), 1)
        if vis[R_SH] and vis[R_HIP] and vis[R_KNEE]:
            out["angles"]["right_hip"] = round(_angle(pt(R_SH), pt(R_HIP), pt(R_KNEE)), 1)

        torso_tilt = None
        if vis[[L_SH, R_SH, L_HIP, R_HIP]].all():
            sh = (pt(L_SH) + pt(R_SH)) / 2
            hip = (pt(L_HIP) + pt(R_HIP)) / 2
            v = sh - hip
            # 0° = upright, 90° = horizontal, 180° = upside down
            torso_tilt = float(np.degrees(np.arctan2(abs(v[0]), -v[1])))
            out["torso_tilt"] = round(torso_tilt, 1)

        tid = p.get("track_id")
        state = None
        if tid is not None:
            state = self.people.setdefault(tid, _PersonState())
            state.last_seen = now
            ankle_sep = float(k[L_ANK, 0] - k[R_ANK, 0]) if vis[L_ANK] and vis[R_ANK] else np.nan
            state.samples.append((now, (b["x1"] + b["x2"]) / 2, (b["y1"] + b["y2"]) / 2, bh, ankle_sep))
            if "left_knee" in out["angles"] and "right_knee" in out["angles"]:
                state.knees.append((out["angles"]["left_knee"], out["angles"]["right_knee"]))

        # ── Posture ──────────────────────────────────────────────
        lying = (torso_tilt is not None and torso_tilt > 60) or (bw > 1.3 * bh and torso_tilt is None)
        if state is not None:
            state.fallen_frames = state.fallen_frames + 1 if lying else 0
            fallen = state.fallen_frames >= 3
        else:
            fallen = lying and bw > 1.3 * bh
        speed = self._speed(state, now)  # body-heights per second
        out["speed_bh_per_s"] = round(speed, 2) if speed is not None else None

        knees = [out["angles"].get("left_knee"), out["angles"].get("right_knee")]
        knees = [x for x in knees if x is not None]
        thigh_horizontal = False
        if vis[L_HIP] and vis[L_KNEE]:
            d = pt(L_KNEE) - pt(L_HIP)
            thigh_horizontal = abs(d[1]) < 0.6 * abs(d[0]) + 1e-6
        elif vis[R_HIP] and vis[R_KNEE]:
            d = pt(R_KNEE) - pt(R_HIP)
            thigh_horizontal = abs(d[1]) < 0.6 * abs(d[0]) + 1e-6

        if fallen:
            posture = "fallen"
        elif knees and min(knees) < 125 and thigh_horizontal and (speed is None or speed < 0.3):
            posture = "sitting"
        elif speed is not None and speed > 1.6:
            posture = "running"
        elif speed is not None and speed > 0.25:
            posture = "walking"
        else:
            posture = "standing"
        out["posture"] = posture

        if posture in ("walking", "running") and state is not None:
            out.update(self._gait_metrics(state))
        return out

    @staticmethod
    def _speed(state: Optional[_PersonState], now: float) -> Optional[float]:
        if state is None or len(state.samples) < 3:
            return None
        recent = [s for s in state.samples if now - s[0] <= 1.5]
        if len(recent) < 3 or recent[-1][0] - recent[0][0] < 0.3:
            return None
        dt = recent[-1][0] - recent[0][0]
        dist = np.hypot(recent[-1][1] - recent[0][1], recent[-1][2] - recent[0][2])
        height = np.median([s[3] for s in recent])
        return float(dist / max(height, 1.0) / dt)

    @staticmethod
    def _gait_metrics(state: _PersonState) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        samples = [s for s in state.samples if not np.isnan(s[4])]
        if len(samples) >= 12:
            t = np.array([s[0] for s in samples])
            sep = np.array([s[4] for s in samples])
            sep = sep - sep.mean()
            crossings = np.sum(np.diff(np.sign(sep)) != 0)  # each crossing ≈ one step
            duration = t[-1] - t[0]
            if duration > 1.5 and crossings >= 2:
                out["cadence_spm"] = round(float(crossings / duration * 60.0), 1)
        if len(state.knees) >= 10:
            kn = np.array(state.knees)
            rl, rr = np.ptp(kn[:, 0]), np.ptp(kn[:, 1])
            if max(rl, rr) > 5:
                out["knee_symmetry"] = round(float(min(rl, rr) / max(rl, rr)), 2)  # 1.0 = symmetric
        return out

    def reset(self) -> None:
        self.people.clear()
