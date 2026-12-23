"""
OMNIVIS — Object Detection / Instance Segmentation / Pose Module
Ultralytics YOLOv8 (detect, -seg, -pose) with lazy, thread-safe model loading.

Models are resolved from ``backend/models`` (or ``backend/``) and downloaded
from the official Ultralytics release on first use. With ``OMNIVIS_RUNTIME=onnx``
(or when PyTorch is not installed) the ONNX exports run on onnxruntime instead. Switching models never
blocks the stream: the new model loads in the background while the previous
one keeps serving frames.
"""
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BACKEND_DIR / "models"

SUPPORTED_VARIANTS = ["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"]

# COCO-17 skeleton (pairs of keypoint indices) used by the pose overlay.
POSE_SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4),
]


def resolve_device() -> str:
    from modules.onnx_runtime import use_onnx
    if use_onnx():
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:  # pragma: no cover - torch missing
        pass
    return "cpu"


def resolve_weights(name: str) -> str:
    """Return a local path for ``name`` (e.g. ``yolov8n-seg``), downloading it if needed."""
    fname = name if name.endswith(".pt") else f"{name}.pt"
    for candidate in (MODELS_DIR / fname, BACKEND_DIR / fname):
        if candidate.exists():
            return str(candidate)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    from ultralytics.utils.downloads import attempt_download_asset
    path = attempt_download_asset(str(MODELS_DIR / fname))
    if not Path(path).exists():
        raise FileNotFoundError(f"Could not obtain weights for {name}")
    return str(path)


class YOLOModelPool:
    """Caches YOLO models by name; loads them synchronously or in the background."""

    def __init__(self, device: Optional[str] = None):
        self.device = device or resolve_device()
        self._models: Dict[str, Any] = {}
        self._locks: Dict[str, threading.Lock] = {}
        self._loading: Dict[str, bool] = {}
        self._errors: Dict[str, str] = {}
        self._pool_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yolo-loader")

    def is_loaded(self, name: str) -> bool:
        return name in self._models

    def is_loading(self, name: str) -> bool:
        return self._loading.get(name, False)

    def error(self, name: str) -> Optional[str]:
        return self._errors.get(name)

    def loaded_names(self) -> List[str]:
        return list(self._models.keys())

    def load(self, name: str):
        """Blocking load (no-op when cached)."""
        if name in self._models:
            return self._models[name]
        with self._pool_lock:
            if name in self._models:
                return self._models[name]
            self._loading[name] = True
        try:
            from modules.onnx_runtime import OnnxYOLO, resolve_onnx, use_onnx
            t0 = time.perf_counter()
            if use_onnx():
                model = OnnxYOLO(resolve_onnx(name))
            else:
                from ultralytics import YOLO
                model = YOLO(resolve_weights(name))
            # Warm-up so the first real frame is not slow.
            model.predict(np.zeros((320, 320, 3), dtype=np.uint8), imgsz=320,
                          device=self.device, verbose=False)
            self._models[name] = model
            self._locks[name] = threading.Lock()
            self._errors.pop(name, None)
            logger.info("Loaded %s on %s in %.1fs", name, self.device, time.perf_counter() - t0)
            return model
        except Exception as exc:
            self._errors[name] = str(exc)
            logger.error("Failed to load %s: %s", name, exc)
            raise
        finally:
            self._loading[name] = False

    def load_async(self, name: str) -> None:
        if name in self._models or self._loading.get(name):
            return
        self._loading[name] = True

        def _job():
            try:
                self._loading[name] = False  # let load() take ownership
                self.load(name)
            except Exception:
                pass

        self._executor.submit(_job)

    def predict(self, name: str, frame: np.ndarray, **kwargs):
        model = self._models[name]
        with self._locks[name]:
            return model.predict(frame, device=self.device, verbose=False, **kwargs)


class ObjectDetector:
    """YOLOv8 detector with optional instance masks (``-seg``) and pose (``-pose``)."""

    def __init__(self, pool: Optional[YOLOModelPool] = None, default_variant: str = "yolov8n",
                 imgsz: int = 640, preload: bool = True):
        self.pool = pool or YOLOModelPool()
        self.default_variant = default_variant
        self.imgsz = imgsz
        self.half = self.pool.device.startswith("cuda")
        if preload:
            self.pool.load(default_variant)

    @property
    def device(self) -> str:
        return self.pool.device

    # ── Model selection ────────────────────────────────────────
    def _pick_model(self, variant: str, segment: bool) -> Optional[str]:
        """Return the best *loaded* model for the request, scheduling the ideal one."""
        wanted = f"{variant}-seg" if segment else variant
        if self.pool.is_loaded(wanted):
            return wanted
        if not self.pool.error(wanted):
            self.pool.load_async(wanted)
        # Fall back to anything already loaded, preferring the same task.
        fallbacks = [f"{self.default_variant}-seg", f"{variant}", self.default_variant] if segment \
            else [variant, self.default_variant, f"{variant}-seg", f"{self.default_variant}-seg"]
        for name in fallbacks:
            if self.pool.is_loaded(name):
                return name
        for name in self.pool.loaded_names():
            if not name.endswith("-pose"):
                return name
        return None

    def model_status(self, variant: str, segment: bool) -> Dict[str, Any]:
        wanted = f"{variant}-seg" if segment else variant
        return {
            "requested": wanted,
            "loading": self.pool.is_loading(wanted),
            "error": self.pool.error(wanted),
        }

    # ── Inference ──────────────────────────────────────────────
    def detect(self, frame: np.ndarray, variant: Optional[str] = None, confidence: float = 0.35,
               iou: float = 0.45, segment: bool = False, max_det: int = 100) -> Dict[str, Any]:
        start = time.perf_counter()
        variant = variant or self.default_variant
        name = self._pick_model(variant, segment)
        if name is None:
            return {"detections": [], "inference_ms": 0.0, "model": None,
                    "device": self.device, "error": "No detection model loaded"}

        results = self.pool.predict(name, frame, conf=confidence, iou=iou, imgsz=self.imgsz,
                                    half=self.half, max_det=max_det)
        detections = self._parse(results[0], with_masks=name.endswith("-seg"))
        return {
            "detections": detections,
            "inference_ms": round((time.perf_counter() - start) * 1000, 1),
            "model": name,
            "device": self.device,
            "has_masks": name.endswith("-seg"),
        }

    def estimate_pose(self, frame: np.ndarray, confidence: float = 0.4) -> Dict[str, Any]:
        """Run YOLOv8n-pose; returns persons with 17 COCO keypoints ``[x, y, score]``."""
        start = time.perf_counter()
        name = "yolov8n-pose"
        if not self.pool.is_loaded(name):
            if not self.pool.error(name):
                self.pool.load_async(name)
            return {"persons": [], "inference_ms": 0.0, "loading": self.pool.is_loading(name),
                    "error": self.pool.error(name)}
        r = self.pool.predict(name, frame, conf=confidence, imgsz=self.imgsz, half=self.half)[0]
        persons = []
        if r.keypoints is not None and r.boxes is not None and len(r.boxes):
            kpts = r.keypoints.data.cpu().numpy()  # (N, 17, 3)
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes[i]
                persons.append({
                    "bbox": {"x1": round(float(x1), 1), "y1": round(float(y1), 1),
                             "x2": round(float(x2), 1), "y2": round(float(y2), 1)},
                    "confidence": round(float(confs[i]), 3),
                    "keypoints": [[round(float(p[0]), 1), round(float(p[1]), 1), round(float(p[2]), 2)]
                                  for p in kpts[i]],
                })
        return {"persons": persons, "inference_ms": round((time.perf_counter() - start) * 1000, 1)}

    @staticmethod
    def _parse(r, with_masks: bool) -> List[Dict[str, Any]]:
        detections: List[Dict[str, Any]] = []
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            return detections
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        polygons = None
        if with_masks and r.masks is not None:
            polygons = r.masks.xy  # list of (K, 2) arrays in image coordinates
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[i]
            cls_id = int(clss[i])
            det = {
                "class_name": r.names.get(cls_id, f"class_{cls_id}"),
                "class_id": cls_id,
                "confidence": round(float(confs[i]), 4),
                "bbox": {"x1": round(float(x1), 1), "y1": round(float(y1), 1),
                         "x2": round(float(x2), 1), "y2": round(float(y2), 1)},
            }
            if polygons is not None and i < len(polygons) and len(polygons[i]) >= 3:
                poly = polygons[i].astype(np.float32).reshape(-1, 1, 2)
                poly = cv2.approxPolyDP(poly, 1.5, True).reshape(-1, 2)
                det["polygon"] = poly.round().astype(int).tolist()
            detections.append(det)
        return detections
