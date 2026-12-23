"""
OMNIVIS — Monocular Depth Estimation
MiDaS (Intel ISL) relative inverse-depth estimation.

MiDaS predicts *relative* inverse depth (larger = closer); it has no metric
scale. We therefore expose a normalised "nearness" map in [0, 1] plus
per-object relative distances instead of pretending to output metres.
"""
import logging
import os
import threading
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def hub_load(repo: str, name: str, **kwargs):
    """torch.hub.load without GitHub API calls.

    MiDaS's hubconf itself calls torch.hub.load (for its EfficientNet backbone) with
    validation on, which queries api.github.com and fails when the anonymous rate limit
    is hit (common on shared CI/cloud IPs). Validation only guards against forked
    refs, which do not apply to these pinned public repos, so turn it off for the call.
    """
    import torch
    hub = torch.hub
    original = getattr(hub, "_validate_not_a_forked_repo", None)
    if original is not None:
        hub._validate_not_a_forked_repo = lambda *a, **k: None
    try:
        return hub.load(repo, name, trust_repo=True, skip_validation=True, verbose=False, **kwargs)
    finally:
        if original is not None:
            hub._validate_not_a_forked_repo = original


class DepthEstimator:
    """MiDaS depth estimator. ``MiDaS_small`` on CPU, ``DPT_Hybrid`` on GPU by default."""

    COLORMAPS = {
        "inferno": cv2.COLORMAP_INFERNO,
        "magma": cv2.COLORMAP_MAGMA,
        "plasma": cv2.COLORMAP_PLASMA,
        "turbo": cv2.COLORMAP_TURBO,
        "viridis": cv2.COLORMAP_VIRIDIS,
    }

    def __init__(self, model_type: Optional[str] = None, colormap: str = "inferno"):
        from modules.onnx_runtime import OnnxMiDaS, use_onnx
        self.colormap = colormap
        self._lock = threading.Lock()
        self.onnx = None
        if use_onnx():
            t0 = time.perf_counter()
            self.onnx = OnnxMiDaS()
            self.device = "cpu"
            self.model_type = "MiDaS_small"
            logger.info("MiDaS_small (ONNX) loaded in %.1fs", time.perf_counter() - t0)
            return
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        default_model = "DPT_Hybrid" if self.device == "cuda" else "MiDaS_small"
        self.model_type = model_type or os.getenv("OMNIVIS_DEPTH_MODEL", default_model)
        self._load_model()

    def _load_model(self) -> None:
        import torch
        t0 = time.perf_counter()
        self.model = hub_load("intel-isl/MiDaS", self.model_type)
        self.model.to(self.device).eval()
        transforms = hub_load("intel-isl/MiDaS", "transforms")
        if self.model_type in ("DPT_Large", "DPT_Hybrid"):
            self.transform = transforms.dpt_transform
        else:
            self.transform = transforms.small_transform
        logger.info("MiDaS %s loaded on %s in %.1fs", self.model_type, self.device, time.perf_counter() - t0)

    def estimate(self, frame: np.ndarray, out_width: int = 320) -> Dict[str, Any]:
        """Return normalised nearness map (1 = closest) at ``out_width`` and a colourised view."""
        start = time.perf_counter()
        h, w = frame.shape[:2]
        out_h = max(1, int(round(h * out_width / w)))

        if self.onnx is not None:
            with self._lock:
                raw = self.onnx.predict(frame)
            pred = cv2.resize(raw, (out_width, out_h), interpolation=cv2.INTER_CUBIC)
            return self._finish(pred, start)

        import torch
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with self._lock, torch.no_grad():
            batch = self.transform(rgb).to(self.device)
            pred = self.model(batch)
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=(out_h, out_width), mode="bicubic", align_corners=False
            ).squeeze().float().cpu().numpy()
        return self._finish(pred, start)

    def _finish(self, pred: np.ndarray, start: float) -> Dict[str, Any]:
        # Robust normalisation (ignore extreme outliers).
        lo, hi = np.percentile(pred, 2), np.percentile(pred, 98)
        nearness = np.clip((pred - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)

        colored = cv2.applyColorMap((nearness * 255).astype(np.uint8),
                                    self.COLORMAPS.get(self.colormap, cv2.COLORMAP_INFERNO))
        return {
            "nearness": nearness,
            "colored": colored,
            "mean_nearness": float(nearness.mean()),
            "inference_ms": round((time.perf_counter() - start) * 1000, 1),
            "model": self.model_type,
        }

    @staticmethod
    def object_nearness(nearness: np.ndarray, bbox: Dict[str, float], frame_w: int, frame_h: int) -> float:
        """Median nearness inside a bbox given in full-frame coordinates (1 = very close)."""
        dh, dw = nearness.shape[:2]
        sx, sy = dw / frame_w, dh / frame_h
        x1 = int(np.clip(bbox["x1"] * sx, 0, dw - 1))
        x2 = int(np.clip(bbox["x2"] * sx, x1 + 1, dw))
        y1 = int(np.clip(bbox["y1"] * sy, 0, dh - 1))
        y2 = int(np.clip(bbox["y2"] * sy, y1 + 1, dh))
        roi = nearness[y1:y2, x1:x2]
        return float(np.median(roi)) if roi.size else 0.0
