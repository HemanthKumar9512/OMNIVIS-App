"""
OMNIVIS — lightweight ONNX Runtime backend (no PyTorch)

Used on small hosts (e.g. 512 MB / 0.1 CPU free tiers) where loading PyTorch is
not possible. Runs the same YOLOv8 detect / seg / pose and MiDaS models exported
with ``deploy/export_onnx.py`` and returns result objects that mimic the
Ultralytics API (``boxes.xyxy.cpu().numpy()``, ``masks.xy``, ``keypoints.data``),
so the rest of the pipeline is unchanged.

Runtime selection (``OMNIVIS_RUNTIME``): ``torch`` | ``onnx`` | ``auto`` (default:
torch when installed, otherwise onnx).
"""
import ast
import importlib.util
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def use_onnx() -> bool:
    mode = os.getenv("OMNIVIS_RUNTIME", "auto").lower()
    if mode == "onnx":
        return True
    if mode == "torch":
        return False
    return importlib.util.find_spec("torch") is None


def torch_available() -> bool:
    return not use_onnx() and importlib.util.find_spec("torch") is not None


def _session(path: Path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    threads = int(os.getenv("OMNIVIS_ORT_THREADS", "0"))  # 0 = onnxruntime default
    if threads > 0:
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Arena growth is what blows small memory limits; keep allocations tight.
    opts.enable_cpu_mem_arena = os.getenv("OMNIVIS_ORT_ARENA", "0") == "1"
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def resolve_onnx(name: str) -> Path:
    path = MODELS_DIR / (name if name.endswith(".onnx") else f"{name}.onnx")
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} not found in backend/models — run `python deploy/export_onnx.py`")
    return path


# ── Ultralytics-compatible result containers ──────────────────
class _Arr:
    __slots__ = ("a",)

    def __init__(self, a: np.ndarray):
        self.a = a

    def cpu(self):
        return self

    def numpy(self) -> np.ndarray:
        return self.a


class _Boxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy, self.conf, self.cls = _Arr(xyxy), _Arr(conf), _Arr(cls)
        self._n = len(xyxy)

    def __len__(self) -> int:
        return self._n


class _Masks:
    def __init__(self, xy: List[np.ndarray]):
        self.xy = xy


class _Keypoints:
    def __init__(self, data: np.ndarray):
        self.data = _Arr(data)


class OnnxResult:
    def __init__(self, names: Dict[int, str], boxes: _Boxes, masks: Optional[_Masks] = None,
                 keypoints: Optional[_Keypoints] = None):
        self.names, self.boxes, self.masks, self.keypoints = names, boxes, masks, keypoints


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# ── YOLOv8 ────────────────────────────────────────────────────
class OnnxYOLO:
    """YOLOv8 detect / seg / pose exported to ONNX (fixed square input)."""

    def __init__(self, path: Path):
        self.sess = _session(path)
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 320
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.names: Dict[int, str] = ast.literal_eval(meta["names"]) if "names" in meta else {}
        self.task = meta.get("task", "detect")
        self.nc = len(self.names) or 80

    def _letterbox(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        r = min(self.size / h, self.size / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        px, py = (self.size - nw) / 2, (self.size - nh) / 2
        img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else frame
        top, left = int(round(py - 0.1)), int(round(px - 0.1))
        img = cv2.copyMakeBorder(img, top, self.size - nh - top, left, self.size - nw - left,
                                 cv2.BORDER_CONSTANT, value=(114, 114, 114))
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)  # NCHW float32 RGB
        return blob, r, left, top

    def predict(self, frame: np.ndarray, conf: float = 0.25, iou: float = 0.45, max_det: int = 100,
                **_: Any) -> List[OnnxResult]:
        h, w = frame.shape[:2]
        blob, r, px, py = self._letterbox(frame)
        outputs = self.sess.run(None, {self.input_name: blob})
        pred = outputs[0][0].T  # (N, 4 + nc + extra)

        nc = 1 if self.task == "pose" else self.nc
        scores_all = pred[:, 4:4 + nc]
        cls = scores_all.argmax(1)
        scores = scores_all[np.arange(len(pred)), cls]
        keep = scores > conf
        pred, cls, scores = pred[keep], cls[keep], scores[keep]

        empty = OnnxResult(self.names, _Boxes(np.zeros((0, 4), np.float32), np.zeros(0, np.float32),
                                             np.zeros(0, np.float32)))
        if not len(pred):
            return [empty]

        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        boxes_lb = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        # Class-aware NMS via coordinate offsets (equivalent to batched NMS).
        offset = cls[:, None].astype(np.float32) * (self.size * 2)
        ob = boxes_lb + offset
        idx = cv2.dnn.NMSBoxes(np.column_stack([ob[:, :2], ob[:, 2:] - ob[:, :2]]).tolist(),
                               scores.tolist(), conf, iou)
        idx = np.array(idx).reshape(-1)[:max_det]
        if not len(idx):
            return [empty]
        idx = idx[np.argsort(-scores[idx])]
        boxes_lb, cls, scores, pred = boxes_lb[idx], cls[idx], scores[idx], pred[idx]

        xyxy = boxes_lb.copy()
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - px) / r
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - py) / r
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
        result = OnnxResult(self.names, _Boxes(xyxy.astype(np.float32), scores.astype(np.float32),
                                               cls.astype(np.float32)))

        if self.task == "segment" and len(outputs) > 1:
            result.masks = _Masks(self._polygons(pred[:, 4 + nc:4 + nc + 32], outputs[1][0],
                                                 boxes_lb, r, px, py, w, h))
        elif self.task == "pose":
            k = pred[:, 5:5 + 51].reshape(-1, 17, 3).copy()
            k[..., 0] = ((k[..., 0] - px) / r).clip(0, w)
            k[..., 1] = ((k[..., 1] - py) / r).clip(0, h)
            if k[..., 2].max() > 1.0 or k[..., 2].min() < 0.0:  # logits in some exports
                k[..., 2] = _sigmoid(k[..., 2])
            result.keypoints = _Keypoints(k.astype(np.float32))
        return [result]

    def _polygons(self, coeffs: np.ndarray, protos: np.ndarray, boxes_lb: np.ndarray,
                  r: float, px: int, py: int, w: int, h: int) -> List[np.ndarray]:
        c, mh, mw = protos.shape
        masks = _sigmoid(coeffs @ protos.reshape(c, -1)).reshape(-1, mh, mw)
        sx, sy = mw / self.size, mh / self.size
        polys: List[np.ndarray] = []
        for m, (x1, y1, x2, y2) in zip(masks, boxes_lb):
            # Crop to the box in prototype space, then map the crop to image space.
            a0, b0 = int(max(0, np.floor(x1 * sx))), int(max(0, np.floor(y1 * sy)))
            a1, b1 = int(min(mw, np.ceil(x2 * sx))), int(min(mh, np.ceil(y2 * sy)))
            if a1 - a0 < 2 or b1 - b0 < 2:
                polys.append(np.zeros((0, 2), np.float32))
                continue
            crop = m[b0:b1, a0:a1]
            # Image-space extent of the crop.
            ix0, iy0 = (a0 / sx - px) / r, (b0 / sy - py) / r
            ix1, iy1 = (a1 / sx - px) / r, (b1 / sy - py) / r
            tw, th = max(2, int(round(ix1 - ix0))), max(2, int(round(iy1 - iy0)))
            up = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_LINEAR) > 0.5
            # Clear pixels outside the detection box (as Ultralytics' crop_mask does).
            bx0, by0 = int(round((x1 - px) / r - ix0)), int(round((y1 - py) / r - iy0))
            bx1, by1 = int(round((x2 - px) / r - ix0)), int(round((y2 - py) / r - iy0))
            boxmask = np.zeros_like(up)
            boxmask[max(0, by0):max(0, by1), max(0, bx0):max(0, bx1)] = True
            up &= boxmask
            contours, _ = cv2.findContours(up.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                polys.append(np.zeros((0, 2), np.float32))
                continue
            cnt = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
            cnt[:, 0] = (cnt[:, 0] + ix0).clip(0, w)
            cnt[:, 1] = (cnt[:, 1] + iy0).clip(0, h)
            polys.append(cnt)
        return polys


# ── MiDaS ─────────────────────────────────────────────────────
class OnnxMiDaS:
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, path: Optional[Path] = None):
        self.sess = _session(path or resolve_onnx("midas_small"))
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 256

    def predict(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Relative inverse depth at the model's resolution (larger = closer)."""
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (self.size, self.size), interpolation=cv2.INTER_CUBIC),
                           cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = ((rgb - self.MEAN) / self.STD).transpose(2, 0, 1)[None]
        return self.sess.run(None, {self.input_name: np.ascontiguousarray(x)})[0].reshape(self.size, self.size)
