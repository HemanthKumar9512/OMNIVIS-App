"""
OMNIVIS — Anomaly Detection
Hybrid engine:
  * Rule-based, time-aware scene rules (loitering, abandoned object, fall,
    pedestrian near moving vehicle, wrong-way, stopped vehicle, crowding,
    lighting change, sudden motion).
  * Unsupervised ensemble (rolling z-score + Isolation Forest + One-Class SVM)
    fitted online on the stream's own recent history, so it adapts to each scene.

Each stream must have its own AnomalyDetector instance.
"""
import logging
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

SEVERITY_RANK = {"green": 0, "yellow": 1, "red": 2}
PERSON = {"person"}
VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle"}
CARRIED_OBJECTS = {"backpack", "suitcase", "handbag"}

FEATURE_NAMES = [
    "detection_count", "person_count", "vehicle_count", "mean_area",
    "flow_mean", "moving_fraction", "track_count", "mean_speed", "max_speed",
    "brightness", "contrast",
]
# Minimum std per feature (in feature units) so constant features don't explode z-scores.
STD_FLOOR = np.array([1.0, 1.0, 1.0, 0.02, 0.5, 0.05, 1.0, 0.05, 0.1, 0.04, 0.04])


class _TrackState:
    __slots__ = ("first_seen", "last_seen", "history", "class_name", "anchor", "anchor_since", "dir_votes")

    def __init__(self, t: float, cx: float, cy: float, class_name: str):
        self.first_seen = t
        self.last_seen = t
        self.history: Deque[Tuple[float, float, float]] = deque(maxlen=30)
        self.history.append((t, cx, cy))
        self.class_name = class_name
        self.anchor = (cx, cy)
        self.anchor_since = t
        self.dir_votes: Deque[int] = deque(maxlen=10)


class AnomalyDetector:
    def __init__(self, window: int = 300, warmup: int = 40, refit_every: int = 150,
                 event_cooldown_s: float = 8.0, level_hold_s: float = 2.0,
                 loiter_seconds: float = 30.0, abandoned_seconds: float = 20.0,
                 crowd_threshold: int = 8):
        self.window = window
        self.warmup = warmup
        self.refit_every = refit_every
        self.event_cooldown_s = event_cooldown_s
        self.level_hold_s = level_hold_s
        self.loiter_seconds = loiter_seconds
        self.abandoned_seconds = abandoned_seconds
        self.crowd_threshold = crowd_threshold

        self.history: Deque[np.ndarray] = deque(maxlen=window)
        self.tracks: Dict[int, _TrackState] = {}
        self.brightness_ema: Optional[float] = None
        self.traffic_direction = 0.0  # EMA of vehicle horizontal motion sign
        self.smoothed_score = 0.0
        self.frames_since_fit = 0
        self.last_event_time: Dict[str, float] = {}
        self.level = "green"
        self.level_until = 0.0

        self._scaler = self._iforest = self._svm = None
        self._svm_scale = 1.0
        self.is_fitted = False
        try:
            from sklearn.ensemble import IsolationForest  # noqa: F401
            self._sklearn = True
        except ImportError:
            self._sklearn = False
            logger.warning("scikit-learn missing — anomaly ensemble uses statistics only")

    # ── Public API ─────────────────────────────────────────────
    def detect(self, detections: List[Dict], tracks: List[Dict], frame_size: Tuple[int, int],
               flow: Optional[Dict[str, Any]] = None, brightness: Optional[Tuple[float, float]] = None,
               persons: Optional[List[Dict]] = None, now: Optional[float] = None) -> Dict[str, Any]:
        start = time.perf_counter()
        now = time.time() if now is None else now
        w, h = frame_size
        diag = float(np.hypot(w, h))

        speeds = self._update_tracks(tracks, now, diag)
        features = self._features(detections, tracks, speeds, flow, brightness, w, h)

        active: List[Dict[str, Any]] = []
        active += self._scene_rules(detections, tracks, speeds, flow, brightness, persons, now, diag)

        scores = self._ensemble_scores(features)
        overall = float(np.mean(list(scores.values()))) if scores else 0.0
        self.smoothed_score = 0.8 * self.smoothed_score + 0.2 * overall
        votes = sum(1 for s in scores.values() if s >= 0.5)
        if len(self.history) >= self.warmup and (votes >= 2 or self.smoothed_score >= 0.55):
            severity = "red" if (votes >= 3 or self.smoothed_score >= 0.75) else "yellow"
            active.append({
                "type": "statistical_outlier",
                "severity": severity,
                "score": round(self.smoothed_score, 3),
                "description": "Scene deviates from learned baseline: " + self._explain(features),
                "scores": {k: round(v, 3) for k, v in scores.items()},
            })

        self.history.append(features)
        self.frames_since_fit += 1
        if self._sklearn and len(self.history) >= max(self.warmup, 60) and \
                (not self.is_fitted or self.frames_since_fit >= self.refit_every):
            self._fit()

        # Alert level with a short hold to avoid flicker.
        frame_level = max((a["severity"] for a in active), key=lambda s: SEVERITY_RANK[s], default="green")
        if SEVERITY_RANK[frame_level] >= SEVERITY_RANK[self.level] or now >= self.level_until:
            if frame_level != "green":
                self.level_until = now + self.level_hold_s
            self.level = frame_level

        events = []
        for a in active:
            last = self.last_event_time.get(a["type"], 0.0)
            if now - last >= self.event_cooldown_s:
                self.last_event_time[a["type"]] = now
                events.append({**a, "timestamp": now})

        return {
            "alert_level": self.level,
            "overall_score": round(self.smoothed_score, 4),
            "anomalies": active,
            "events": events,
            "is_fitted": self.is_fitted,
            "samples": len(self.history),
            "inference_ms": round((time.perf_counter() - start) * 1000, 2),
        }

    def reset(self) -> None:
        self.__init__(self.window, self.warmup, self.refit_every, self.event_cooldown_s,
                      self.level_hold_s, self.loiter_seconds, self.abandoned_seconds, self.crowd_threshold)

    # ── Track bookkeeping ──────────────────────────────────────
    def _update_tracks(self, tracks: List[Dict], now: float, diag: float) -> Dict[int, float]:
        """Update per-track state; return speed per track in frame-diagonals per second."""
        speeds: Dict[int, float] = {}
        for t in tracks:
            tid = t["track_id"]
            cx, cy = t["center"]
            st = self.tracks.get(tid)
            if st is None:
                st = self.tracks[tid] = _TrackState(now, cx, cy, t.get("class_name", "object"))
            else:
                st.history.append((now, cx, cy))
                st.last_seen = now
                st.class_name = t.get("class_name", st.class_name)
            # Speed over the last ~1 s of history.
            hist = st.history
            t0, x0, y0 = hist[0]
            for ht, hx, hy in hist:
                if now - ht <= 1.0:
                    t0, x0, y0 = ht, hx, hy
                    break
            dt = now - t0
            speeds[tid] = float(np.hypot(cx - x0, cy - y0) / diag / dt) if dt > 0.15 else 0.0
            # Re-anchor when the object moves more than 5 % of the diagonal.
            if np.hypot(cx - st.anchor[0], cy - st.anchor[1]) / diag > 0.05:
                st.anchor, st.anchor_since = (cx, cy), now
        for tid in [k for k, s in self.tracks.items() if now - s.last_seen > 10.0]:
            del self.tracks[tid]
        return speeds

    # ── Features & ensemble ────────────────────────────────────
    @staticmethod
    def _features(detections, tracks, speeds, flow, brightness, w, h) -> np.ndarray:
        areas = [(d["bbox"]["x2"] - d["bbox"]["x1"]) * (d["bbox"]["y2"] - d["bbox"]["y1"]) / (w * h)
                 for d in detections]
        sp = list(speeds.values())
        return np.array([
            len(detections),
            sum(1 for d in detections if d.get("class_name") in PERSON),
            sum(1 for d in detections if d.get("class_name") in VEHICLES),
            float(np.mean(areas)) if areas else 0.0,
            float(flow["mean_magnitude"]) if flow else 0.0,
            float(flow.get("moving_fraction", 0.0)) if flow else 0.0,
            len(tracks),
            float(np.mean(sp)) if sp else 0.0,
            float(np.max(sp)) if sp else 0.0,
            (brightness[0] / 255.0) if brightness else 0.5,
            (brightness[1] / 128.0) if brightness else 0.3,
        ], dtype=np.float64)

    def _ensemble_scores(self, x: np.ndarray) -> Dict[str, float]:
        if len(self.history) < self.warmup:
            return {}
        hist = np.array(self.history)
        mean = hist.mean(axis=0)
        std = np.maximum(hist.std(axis=0), STD_FLOOR)
        z = np.abs((x - mean) / std)
        self._last_z = z
        scores = {"statistical": float(np.clip((z.max() - 3.0) / 3.0, 0.0, 1.0))}
        if self.is_fitted:
            xs = self._scaler.transform(x.reshape(1, -1))
            # decision_function > 0 is normal; map the anomalous side to [0, 1].
            scores["isolation_forest"] = float(np.clip(-self._iforest.decision_function(xs)[0] / 0.1, 0, 1))
            scores["one_class_svm"] = float(np.clip(-self._svm.decision_function(xs)[0] / self._svm_scale, 0, 1))
        return scores

    def _fit(self) -> None:
        try:
            from sklearn.ensemble import IsolationForest
            from sklearn.preprocessing import StandardScaler
            from sklearn.svm import OneClassSVM
            X = np.array(self.history)
            scaler = StandardScaler().fit(X)
            scaler.scale_ = np.maximum(scaler.scale_, STD_FLOOR)
            Xs = scaler.transform(X)
            iforest = IsolationForest(n_estimators=100, contamination="auto", random_state=0).fit(Xs)
            svm = OneClassSVM(kernel="rbf", nu=0.02, gamma="scale").fit(Xs)
            df = svm.decision_function(Xs)
            self._svm_scale = float(max(np.std(df) * 3.0, 1e-3))
            self._scaler, self._iforest, self._svm = scaler, iforest, svm
            self.is_fitted = True
            self.frames_since_fit = 0
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Anomaly model fit failed: %s", exc)

    def _explain(self, x: np.ndarray) -> str:
        z = getattr(self, "_last_z", None)
        if z is None:
            return "unusual activity"
        top = np.argsort(z)[::-1][:2]
        labels = {
            "detection_count": "object count", "person_count": "number of people",
            "vehicle_count": "number of vehicles", "mean_area": "object size",
            "flow_mean": "motion intensity", "moving_fraction": "moving area",
            "track_count": "tracked objects", "mean_speed": "average speed",
            "max_speed": "peak speed", "brightness": "brightness", "contrast": "contrast",
        }
        return ", ".join(f"{labels[FEATURE_NAMES[i]]} ({z[i]:.1f}σ)" for i in top if z[i] > 2.0) or "unusual activity"

    # ── Scene rules ────────────────────────────────────────────
    def _scene_rules(self, detections, tracks, speeds, flow, brightness, persons, now, diag) -> List[Dict]:
        out: List[Dict] = []

        def add(kind, severity, score, desc, track_id=None):
            out.append({"type": kind, "severity": severity, "score": round(score, 3),
                        "description": desc, **({"track_id": track_id} if track_id is not None else {})})

        people = [t for t in tracks if t.get("class_name") in PERSON]
        vehicles = [t for t in tracks if t.get("class_name") in VEHICLES]

        # Crowding.
        n_people = sum(1 for d in detections if d.get("class_name") in PERSON)
        if n_people >= self.crowd_threshold:
            add("crowd", "yellow", min(1.0, n_people / (2 * self.crowd_threshold)),
                f"Crowd forming: {n_people} people in view")

        # Loitering: a person staying within a small area for a long time.
        for t in people:
            st = self.tracks.get(t["track_id"])
            if st and now - st.anchor_since >= self.loiter_seconds:
                add("loitering", "yellow", 0.6,
                    f"Person #{t['track_id']} loitering for {int(now - st.anchor_since)} s", t["track_id"])
                break

        # Abandoned object: a bag left static with no person nearby.
        for t in tracks:
            if t.get("class_name") not in CARRIED_OBJECTS:
                continue
            st = self.tracks.get(t["track_id"])
            if not st or now - st.anchor_since < self.abandoned_seconds:
                continue
            cx, cy = t["center"]
            near = any(np.hypot(cx - p["center"][0], cy - p["center"][1]) / diag < 0.12 for p in people)
            if not near:
                add("abandoned_object", "red", 0.85,
                    f"Unattended {t['class_name']} (#{t['track_id']}) for {int(now - st.anchor_since)} s",
                    t["track_id"])
                break

        # Fall detection from pose posture.
        for p in persons or []:
            if p.get("posture") == "fallen":
                add("person_fallen", "red", 0.9, "Possible fall detected — person lying on the ground",
                    p.get("track_id"))
                break

        # Vehicle rules.
        moving_vehicles = [v for v in vehicles if speeds.get(v["track_id"], 0) > 0.05]
        if moving_vehicles:
            vx_signs = [np.sign(v["velocity"][0]) for v in moving_vehicles if abs(v["velocity"][0]) > 1.0]
            if vx_signs:
                self.traffic_direction = 0.95 * self.traffic_direction + 0.05 * float(np.mean(vx_signs))
        for v in vehicles:
            st = self.tracks.get(v["track_id"])
            if st is None:
                continue
            vx = v["velocity"][0]
            if abs(vx) > 1.5:
                st.dir_votes.append(int(np.sign(vx)))
            if (abs(self.traffic_direction) > 0.5 and len(st.dir_votes) >= 6 and
                    len(moving_vehicles) >= 3 and
                    sum(1 for s in st.dir_votes if s == -np.sign(self.traffic_direction)) >= 5):
                add("wrong_way", "red", 0.85, f"{v['class_name'].title()} #{v['track_id']} moving against traffic",
                    v["track_id"])
                break
        if len(moving_vehicles) >= 2:
            for v in vehicles:
                st = self.tracks.get(v["track_id"])
                if st and speeds.get(v["track_id"], 1) < 0.01 and now - st.anchor_since > 10.0 \
                        and now - st.first_seen > 10.0:
                    add("stopped_vehicle", "yellow", 0.6,
                        f"{v['class_name'].title()} #{v['track_id']} stopped while traffic flows", v["track_id"])
                    break
        for p in people:
            px1, py1, px2, py2 = p["bbox"].values()
            for v in moving_vehicles:
                if speeds.get(v["track_id"], 0) < 0.12:
                    continue
                vx1, vy1, vx2, vy2 = v["bbox"].values()
                gap = max(vx1 - px2, px1 - vx2, vy1 - py2, py1 - vy2, 0.0) / diag
                if gap < 0.03:
                    add("pedestrian_risk", "red", 0.8,
                        f"Pedestrian #{p['track_id']} very close to moving {v['class_name']}", p["track_id"])
                    break
            if out and out[-1]["type"] == "pedestrian_risk":
                break

        # Sudden motion burst.
        if flow and flow.get("moving_fraction", 0) > 0.35 and flow.get("mean_magnitude", 0) > 6.0:
            add("sudden_motion", "yellow", min(1.0, flow["mean_magnitude"] / 15.0),
                f"Sudden large-scale motion ({flow['mean_magnitude']:.1f} px/frame)")

        # Lighting change (camera covered, lights off, flash).
        if brightness is not None:
            b = brightness[0]
            if self.brightness_ema is not None and abs(b - self.brightness_ema) > 45:
                add("lighting_change", "yellow", min(1.0, abs(b - self.brightness_ema) / 100),
                    "Sudden lighting change" + (" — camera may be covered" if b < 25 else ""))
                self.brightness_ema = b
            else:
                self.brightness_ema = b if self.brightness_ema is None else 0.9 * self.brightness_ema + 0.1 * b
        return out
