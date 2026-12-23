"""
OMNIVIS — Perception Pipeline
  * ModelRegistry: process-wide, thread-safe holder of heavy models
    (YOLO detect/seg/pose, MiDaS, YuNet, RAFT) — loaded once, shared by all streams.
  * StreamPipeline: per-stream state (tracker, flow history, anomaly baseline, …)
    and the per-frame orchestration with frame-budget scheduling for costly modules.
"""
import base64
import logging
import os
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("omnivis.pipeline")

MODULES = ["detection", "segmentation", "face", "optical_flow", "depth", "reconstruction",
           "tracking", "scene_graph", "trajectory", "anomaly", "gait"]

DEFAULT_ENABLED = {
    "detection": True, "segmentation": True, "face": True, "optical_flow": True, "depth": True,
    "reconstruction": True, "tracking": True, "scene_graph": True, "trajectory": True,
    "anomaly": True, "gait": False,
}
# OMNIVIS_DEFAULT_MODULES="detection,tracking,…" overrides the modules a new stream starts with.
if os.getenv("OMNIVIS_DEFAULT_MODULES"):
    _on = {m.strip() for m in os.environ["OMNIVIS_DEFAULT_MODULES"].split(",")}
    DEFAULT_ENABLED = {m: m in _on for m in MODULES}


def encode_jpeg(img: np.ndarray, quality: int = 75) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("ascii") if ok else ""


def decode_image(b64: str) -> Optional[np.ndarray]:
    if "," in b64[:64]:  # tolerate data URLs
        b64 = b64.split(",", 1)[1]
    try:
        arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def limit_size(frame: np.ndarray, max_width: int = 960) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    return cv2.resize(frame, (max_width, int(round(h * max_width / w))), interpolation=cv2.INTER_AREA)


# ═══════════════════════════════════════════════════════════════
#  Model registry (shared)
# ═══════════════════════════════════════════════════════════════
class ModelRegistry:
    def __init__(self):
        from modules.detection import YOLOModelPool, resolve_device
        self.device = resolve_device()
        self.is_gpu = self.device.startswith("cuda")
        self.default_variant = os.getenv("OMNIVIS_MODEL", "yolov8n")
        self.pool = YOLOModelPool(self.device)
        from modules.onnx_runtime import use_onnx
        self.onnx = use_onnx()
        self.imgsz = int(os.getenv("OMNIVIS_IMGSZ", "640" if self.device.startswith("cuda") else "512"))
        self.detector = None
        self.depth = None
        self.face = None
        self.raft = None
        self.raft_device = "cpu"
        self._status: Dict[str, Dict[str, Any]] = {m: {"state": "pending", "detail": ""} for m in MODULES}
        for m in ("tracking", "scene_graph", "trajectory", "anomaly", "optical_flow", "reconstruction"):
            self._status[m] = {"state": "ready", "detail": ""}
        self._status["optical_flow"]["detail"] = "DIS dense flow (CPU)"
        self._status["reconstruction"]["detail"] = "Depth back-projection / sparse SfM"
        self._lock = threading.Lock()
        self._depth_loading = False

    # ── Loading ────────────────────────────────────────────────
    def warmup(self) -> None:
        """Load core models. Safe to call from a background thread."""
        from modules.detection import ObjectDetector
        self._set("detection", "loading", self.default_variant)
        self._set("segmentation", "loading", f"{self.default_variant}-seg")
        try:
            self.detector = ObjectDetector(self.pool, self.default_variant, imgsz=self.imgsz, preload=True)
            self._set("detection", "ready", f"{self.default_variant} on {self.device}")
        except Exception as exc:
            self._set("detection", "error", str(exc))
            self._set("segmentation", "error", "detector unavailable")
            logger.exception("Detector failed to load")
        if self.detector is not None:
            try:
                self.pool.load(f"{self.default_variant}-seg")
                self._set("segmentation", "ready", f"{self.default_variant}-seg (instance masks)")
            except Exception as exc:
                self._set("segmentation", "error", str(exc))

        try:
            from modules.face import FaceAnalyzer
            self.face = FaceAnalyzer()
            self._set("face", "ready", self.face.detector_type)
        except Exception as exc:
            self._set("face", "error", str(exc))

        self.ensure_depth(block=True)

        from modules.optical_flow import OpticalFlowEngine
        self.raft, self.raft_device = OpticalFlowEngine.load_raft()
        if self.raft is not None:
            self._set("optical_flow", "ready", "RAFT-small (CUDA)")
        self._set("gait", "ready", "YOLOv8n-pose (loads on first use)")
        logger.info("Model warm-up complete: %s", {k: v["state"] for k, v in self._status.items()})

    def ensure_depth(self, block: bool = False) -> None:
        if self.depth is not None or self._depth_loading or self._status["depth"]["state"] == "error":
            return
        self._depth_loading = True

        def _load():
            self._set("depth", "loading", "MiDaS")
            try:
                from modules.depth import DepthEstimator
                self.depth = DepthEstimator()
                self._set("depth", "ready", f"MiDaS {self.depth.model_type} on {self.depth.device}")
            except Exception as exc:
                self._set("depth", "error", f"MiDaS unavailable: {exc}")
                logger.warning("Depth model unavailable: %s", exc)
            finally:
                self._depth_loading = False

        if block:
            _load()
        else:
            threading.Thread(target=_load, daemon=True).start()

    def _set(self, module: str, state: str, detail: str = "") -> None:
        with self._lock:
            self._status[module] = {"state": state, "detail": detail}

    def status(self) -> Dict[str, Any]:
        with self._lock:
            st = {k: dict(v) for k, v in self._status.items()}
        if self.detector is not None:
            st["gait"]["state"] = "ready" if self.pool.is_loaded("yolov8n-pose") else (
                "loading" if self.pool.is_loading("yolov8n-pose") else st["gait"]["state"])
        return {
            "device": self.device,
            "gpu": self.is_gpu,
            "default_model": self.default_variant,
            "loaded_models": self.pool.loaded_names(),
            "available_models": self.available_models(),
            "runtime": "onnx" if self.onnx else "torch",
            "modules": st,
        }

    def available_models(self) -> List[str]:
        """Detector variants this server can serve (ONNX mode: only exported ones)."""
        from modules.detection import SUPPORTED_VARIANTS
        if not self.onnx:
            return list(SUPPORTED_VARIANTS)
        from modules.onnx_runtime import MODELS_DIR
        return [v for v in SUPPORTED_VARIANTS if (MODELS_DIR / f"{v}.onnx").exists()]


# ═══════════════════════════════════════════════════════════════
#  Per-stream pipeline
# ═══════════════════════════════════════════════════════════════
class StreamPipeline:
    def __init__(self, registry: ModelRegistry):
        from modules.anomaly import AnomalyDetector
        from modules.gait import GaitAnalyzer
        from modules.optical_flow import OpticalFlowEngine
        from modules.reconstruction import DepthPointCloud, SfMReconstructor
        from modules.scene_graph import SceneGraphBuilder
        from modules.tracking import ByteTracker
        from modules.trajectory import TrajectoryPredictor

        self.reg = registry
        self.enabled: Dict[str, bool] = dict(DEFAULT_ENABLED)
        self.config: Dict[str, Any] = {
            "model_variant": registry.default_variant,
            "confidence": 0.35,
            "nms_threshold": 0.45,
            "privacy_blur": False,
            # Run expensive modules every N frames (CPU defaults keep the stream fluid).
            "depth_interval": int(os.getenv("OMNIVIS_DEPTH_INTERVAL", "1" if registry.is_gpu else "3")),
            "face_interval": int(os.getenv("OMNIVIS_FACE_INTERVAL", "1" if registry.is_gpu else "2")),
            "sfm_interval": 2,
        }
        self.tracker = ByteTracker()
        self.flow = OpticalFlowEngine(raft_model=registry.raft, device=registry.raft_device)
        self.anomaly = AnomalyDetector()
        self.trajectory = TrajectoryPredictor()
        self.gait = GaitAnalyzer()
        self.scene = SceneGraphBuilder()
        self.cloud = DepthPointCloud()
        self.sfm = SfMReconstructor()
        self.frame_index = 0
        self._nearness: Optional[np.ndarray] = None
        self._faces: List[Dict] = []
        self._done_times: deque = deque(maxlen=30)
        self._lock = threading.Lock()

    # ── Configuration ──────────────────────────────────────────
    def apply_config(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Accepts ``{"module": name, "enabled": bool, ...detection params}`` or ``{"modules": {...}}``."""
        with self._lock:
            if isinstance(data.get("modules"), dict):
                for name, val in data["modules"].items():
                    enabled = val.get("enabled") if isinstance(val, dict) else val
                    if name in self.enabled and enabled is not None:
                        self.enabled[name] = bool(enabled)
            module = data.get("module")
            if module in self.enabled and "enabled" in data:
                self.enabled[module] = bool(data["enabled"])

            conf = data.get("confidence", data.get("confidence_threshold"))
            if conf is not None:
                self.config["confidence"] = float(np.clip(float(conf), 0.01, 0.99))
            if data.get("nms_threshold") is not None:
                self.config["nms_threshold"] = float(np.clip(float(data["nms_threshold"]), 0.05, 0.95))
            variant = data.get("model_variant")
            if variant:
                if variant not in self.reg.available_models():
                    raise ValueError(f"Model '{variant}' is not available on this server")
                self.config["model_variant"] = variant
            if "privacy_blur" in data:
                self.config["privacy_blur"] = bool(data["privacy_blur"])
            for key in ("depth_interval", "face_interval"):
                if data.get(key) is not None:
                    self.config[key] = int(np.clip(int(data[key]), 1, 30))
        if self.enabled["depth"] or self.enabled["reconstruction"]:
            self.reg.ensure_depth()
        return {"enabled": dict(self.enabled), "config": dict(self.config)}

    def reset(self) -> None:
        with self._lock:
            for m in (self.tracker, self.flow, self.anomaly, self.trajectory, self.gait, self.sfm):
                m.reset()
            self.frame_index = 0
            self._nearness = None
            self._faces = []
            self._done_times.clear()

    # ── Frame processing ───────────────────────────────────────
    def process(self, frame: np.ndarray, include_frame: bool = False) -> Dict[str, Any]:
        with self._lock:
            return self._process(frame, include_frame)

    def _process(self, frame: np.ndarray, include_frame: bool) -> Dict[str, Any]:
        t_start = time.perf_counter()
        now = time.time()
        frame = limit_size(frame)
        h, w = frame.shape[:2]
        en, cfg, reg = self.enabled, self.config, self.reg
        self.frame_index += 1
        idx = self.frame_index
        timings: Dict[str, float] = {}
        res: Dict[str, Any] = {"timestamp": now, "frame_index": idx, "frame_size": [w, h]}

        def timed(name):
            class _T:
                def __enter__(s):
                    s.t = time.perf_counter()

                def __exit__(s, *a):
                    timings[name] = round((time.perf_counter() - s.t) * 1000, 1)
            return _T()

        # 1 ─ Detection (+ instance masks when segmentation is on)
        dets: List[Dict] = []
        if en["detection"] and reg.detector is not None:
            with timed("detection"):
                d = reg.detector.detect(frame, cfg["model_variant"], cfg["confidence"], cfg["nms_threshold"],
                                        segment=en["segmentation"])
            dets = d["detections"]
            if not en["segmentation"]:
                for det in dets:
                    det.pop("polygon", None)
            status = reg.detector.model_status(cfg["model_variant"], en["segmentation"])
            res["detection"] = {
                "detections": dets, "count": len(dets), "model": d.get("model"),
                "device": d.get("device"), "inference_ms": d.get("inference_ms", 0),
                "loading_model": status["requested"] if status["loading"] else None,
                "model_error": status["error"],
            }
            res["segmentation"] = {"enabled": en["segmentation"], "has_masks": bool(d.get("has_masks"))}

        # 2 ─ Tracking (always updated, even with no detections, so tracks age out)
        tracks: List[Dict] = []
        if en["tracking"]:
            with timed("tracking"):
                tracks = self.tracker.update(dets)
            res["tracking"] = {
                "tracks": tracks, "track_count": len(tracks),
                "trails": {str(k): v for k, v in self.tracker.get_trails().items()},
            }

        # 3 ─ Optical flow
        flow = None
        if en["optical_flow"]:
            with timed("optical_flow"):
                flow = self.flow.compute_flow(frame)
            if flow is not None:
                res["optical_flow"] = {
                    "image": encode_jpeg(flow["visualization"], 70),
                    "mean_magnitude": round(flow["mean_magnitude"], 3),
                    "max_magnitude": round(flow["max_magnitude"], 3),
                    "moving_fraction": round(flow["moving_fraction"], 3),
                    "direction_deg": None if flow["dominant_direction_deg"] is None
                    else round(flow["dominant_direction_deg"], 1),
                    "method": flow["method"],
                }
        else:
            self.flow.reset()

        # 4 ─ Depth (scheduled)
        depth_fresh = False
        want_depth = en["depth"] or en["reconstruction"]
        if want_depth and reg.depth is not None and \
                (self._nearness is None or idx % cfg["depth_interval"] == 0):
            with timed("depth"):
                dres = reg.depth.estimate(frame)
            self._nearness = dres["nearness"]
            depth_fresh = True
            if en["depth"]:
                res["depth"] = {"image": encode_jpeg(dres["colored"], 75), "model": dres["model"],
                                "mean_nearness": round(dres["mean_nearness"], 3)}
        elif not want_depth:
            self._nearness = None
        if want_depth and reg.depth is None:
            reg.ensure_depth()
        if self._nearness is not None and en["depth"]:
            from modules.depth import DepthEstimator
            for det in dets:
                det["nearness"] = round(DepthEstimator.object_nearness(self._nearness, det["bbox"], w, h), 3)
            for t in tracks:
                t["nearness"] = round(DepthEstimator.object_nearness(self._nearness, t["bbox"], w, h), 3)

        # 5 ─ 3D reconstruction
        if en["reconstruction"]:
            if self._nearness is not None:
                if depth_fresh:
                    with timed("reconstruction"):
                        pc = self.cloud.build(frame, self._nearness)
                    res["reconstruction"] = {**pc, "total_points": pc["count"]}
            elif idx % cfg["sfm_interval"] == 0:
                with timed("reconstruction"):
                    info = self.sfm.add_frame(frame)
                    payload = {"total_points": info["total_points"], "method": "sparse SfM",
                               "keypoints": info["keypoints"], "inliers": info["inliers"]}
                    if info["new_points"]:
                        payload.update(self.sfm.get_point_cloud())
                res["reconstruction"] = payload

        # 6 ─ Faces (scheduled; cached between runs)
        if en["face"] and reg.face is not None:
            if idx % cfg["face_interval"] == 0 or not self._faces:
                with timed("face"):
                    self._faces = reg.face.analyze(frame)["faces"]
            res["face"] = {"faces": self._faces, "face_count": len(self._faces), "detector": reg.face.detector_type}
        else:
            self._faces = []

        # 7 ─ Pose & gait
        persons: List[Dict] = []
        if en["gait"] and reg.detector is not None:
            with timed("pose"):
                pose = reg.detector.estimate_pose(frame)
                persons = self.gait.analyze(pose["persons"], tracks, now)["persons"]
            res["pose"] = {"persons": persons, "count": len(persons),
                           "loading": bool(pose.get("loading")), "error": pose.get("error")}

        # 8 ─ Trajectory forecasting
        if en["trajectory"] and en["tracking"]:
            with timed("trajectory"):
                tr = self.trajectory.update(tracks, (w, h))
            res["trajectory"] = {"predictions": {str(k): v for k, v in tr["predictions"].items()}}

        # 9 ─ Scene graph
        if en["scene_graph"]:
            with timed("scene_graph"):
                res["scene_graph"] = self.scene.build(dets, (w, h))

        # 10 ─ Anomalies
        if en["anomaly"]:
            small = cv2.resize(frame, (160, max(1, int(160 * h / w))), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            with timed("anomaly"):
                a = self.anomaly.detect(dets, tracks, (w, h), flow,
                                        (float(gray.mean()), float(gray.std())), persons, now)
            res["anomaly"] = {"alert_level": a["alert_level"], "overall_score": a["overall_score"],
                              "anomalies": a["anomalies"], "events": a["events"],
                              "is_fitted": a["is_fitted"], "samples": a["samples"]}

        if include_frame:
            out = reg.face.blur_faces(frame, self._faces) if (cfg["privacy_blur"] and self._faces) else frame
            res["frame"] = encode_jpeg(out, 80)

        total_ms = (time.perf_counter() - t_start) * 1000
        self._done_times.append(time.perf_counter())
        res["timings"] = timings
        res["total_inference_ms"] = round(total_ms, 1)
        res["fps"] = self.fps()
        return res

    def fps(self) -> float:
        if len(self._done_times) < 2:
            return 0.0
        span = self._done_times[-1] - self._done_times[0]
        return round((len(self._done_times) - 1) / span, 2) if span > 0 else 0.0


# ═══════════════════════════════════════════════════════════════
#  System metrics
# ═══════════════════════════════════════════════════════════════
_nvml_handle = None


def system_metrics() -> Dict[str, float]:
    global _nvml_handle
    out = {"cpu_percent": 0.0, "memory_percent": 0.0, "gpu_util": 0.0, "gpu_memory_mb": 0.0}
    try:
        import psutil
        out["cpu_percent"] = float(psutil.cpu_percent(interval=None))
        out["memory_percent"] = float(psutil.virtual_memory().percent)
    except Exception:
        pass
    try:
        from modules.onnx_runtime import torch_available
        if not torch_available():
            raise ImportError
        import torch
        if torch.cuda.is_available():
            out["gpu_memory_mb"] = round(torch.cuda.memory_allocated() / 1048576, 1)
            try:
                import pynvml
                if _nvml_handle is None:
                    pynvml.nvmlInit()
                    _nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                out["gpu_util"] = float(pynvml.nvmlDeviceGetUtilizationRates(_nvml_handle).gpu)
            except Exception:
                pass
    except Exception:
        pass
    return out
