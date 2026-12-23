"""
OMNIVIS — Optical Flow & Motion Intelligence
Dense DIS optical flow on a downscaled frame (fast on CPU), Farneback fallback, RAFT on GPU.
"""
import logging
import os
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class OpticalFlowEngine:
    """Per-stream dense optical flow. Keep one instance per video stream (it is stateful)."""

    def __init__(self, method: str = "auto", work_width: int = 320, raft_model=None, device: str = "cpu"):
        self.work_width = work_width
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_rgb: Optional[np.ndarray] = None
        self.raft_model = raft_model
        self.device = device
        if method == "auto":
            method = "raft" if raft_model is not None else "dis"
        self.method = method
        self._dis = None
        if method == "dis":
            try:
                self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            except Exception:
                self.method = "farneback"

    @staticmethod
    def load_raft():
        """Load RAFT-small on CUDA. Returns (model, device) or (None, 'cpu')."""
        from modules.onnx_runtime import torch_available
        if os.getenv("OMNIVIS_DISABLE_RAFT") or not torch_available():
            return None, "cpu"
        try:
            import torch
            if not torch.cuda.is_available():
                return None, "cpu"
            from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
            model = raft_small(weights=Raft_Small_Weights.DEFAULT).to("cuda").eval()
            logger.info("RAFT-small optical flow loaded on CUDA")
            return model, "cuda"
        except Exception as exc:
            logger.info("RAFT unavailable (%s) — using DIS optical flow", exc)
            return None, "cpu"

    def reset(self) -> None:
        self.prev_gray = None
        self.prev_rgb = None

    def compute_flow(self, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        """Compute flow against the previous frame. Returns None for the very first frame."""
        start = time.perf_counter()
        h, w = frame.shape[:2]
        scale = self.work_width / float(w)
        small = cv2.resize(frame, (self.work_width, max(8, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.prev_gray, self.prev_rgb = gray, small
            return None

        if self.method == "raft" and self.raft_model is not None:
            try:
                flow = self._compute_raft(self.prev_rgb, small)
            except Exception as exc:
                logger.warning("RAFT failed (%s), falling back to Farneback", exc)
                self.method = "farneback"
                flow = self._compute_farneback(self.prev_gray, gray)
        elif self.method == "dis" and self._dis is not None:
            flow = self._dis.calc(self.prev_gray, gray, None)
        else:
            flow = self._compute_farneback(self.prev_gray, gray)

        self.prev_gray, self.prev_rgb = gray, small

        # Express magnitudes in full-resolution pixels/frame.
        flow_full = flow / scale
        mag, ang = cv2.cartToPolar(flow_full[..., 0], flow_full[..., 1])

        hsv = np.zeros((*gray.shape, 3), dtype=np.uint8)
        hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)  # hue = direction (OpenCV hue is 0..180)
        hsv[..., 1] = 255
        # Fixed scale (0..12 px/frame) so brightness is comparable between frames.
        hsv[..., 2] = np.clip(mag * (255.0 / 12.0), 0, 255).astype(np.uint8)
        viz = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        moving = mag > 1.0
        return {
            "flow": flow_full,
            "visualization": viz,
            "mean_magnitude": float(mag.mean()),
            "max_magnitude": float(np.percentile(mag, 99.5)),
            "moving_fraction": float(moving.mean()),
            "dominant_direction_deg": float(np.degrees(np.arctan2(flow_full[..., 1][moving].mean(),
                                                                   flow_full[..., 0][moving].mean())))
            if moving.any() else None,
            "inference_ms": round((time.perf_counter() - start) * 1000, 1),
            "method": {"raft": "RAFT", "dis": "DIS"}.get(self.method, "Farneback"),
        }

    @staticmethod
    def _compute_farneback(prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray:
        return cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None, pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )

    def _compute_raft(self, prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> np.ndarray:
        import torch
        h, w = prev_bgr.shape[:2]
        nh, nw = (h // 8) * 8, (w // 8) * 8

        def to_tensor(img):
            rgb = cv2.cvtColor(cv2.resize(img, (nw, nh)), cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            return (t * 2 - 1).to(self.device)

        with torch.no_grad():
            flow = self.raft_model(to_tensor(prev_bgr), to_tensor(curr_bgr))[-1][0]
        flow = flow.permute(1, 2, 0).cpu().numpy()
        flow = cv2.resize(flow, (w, h))
        flow[..., 0] *= w / nw
        flow[..., 1] *= h / nh
        return flow
