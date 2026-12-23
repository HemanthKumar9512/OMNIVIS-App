"""
OMNIVIS — Face Detection
OpenCV YuNet (CNN face detector with 5 landmarks) with a Haar-cascade fallback.
Faces are optionally blurred for privacy-preserving output.
"""
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
YUNET_FILE = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
LANDMARK_NAMES = ["right_eye", "left_eye", "nose", "right_mouth", "left_mouth"]


class FaceAnalyzer:
    def __init__(self, score_threshold: float = 0.7):
        self.score_threshold = score_threshold
        self._lock = threading.Lock()
        self.detector_type = "none"
        self._yunet = None
        self._haar = None
        self._load()

    def _load(self) -> None:
        if not YUNET_FILE.exists():
            try:
                import urllib.request
                MODELS_DIR.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(YUNET_URL, YUNET_FILE)
            except Exception as exc:
                logger.warning("Could not download YuNet model: %s", exc)
        if YUNET_FILE.exists() and hasattr(cv2, "FaceDetectorYN"):
            try:
                self._yunet = cv2.FaceDetectorYN.create(str(YUNET_FILE), "", (320, 320),
                                                        self.score_threshold, 0.3, 5000)
                self.detector_type = "YuNet"
                logger.info("Face detector: YuNet")
                return
            except Exception as exc:
                logger.warning("YuNet init failed: %s", exc)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if cascade.empty():
            raise RuntimeError("No face detector available")
        self._haar = cascade
        self.detector_type = "Haar cascade"
        logger.info("Face detector: Haar cascade (fallback)")

    def analyze(self, frame: np.ndarray, max_side: int = 640) -> Dict[str, Any]:
        start = time.perf_counter()
        h, w = frame.shape[:2]
        scale = min(1.0, max_side / float(max(h, w)))
        small = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) \
            if scale < 1.0 else frame
        faces = self._run_yunet(small) if self._yunet is not None else self._run_haar(small)
        if scale < 1.0:
            inv = 1.0 / scale
            for f in faces:
                f["bbox"] = {k: round(v * inv, 1) for k, v in f["bbox"].items()}
                f["landmarks"] = [[round(x * inv, 1), round(y * inv, 1)] for x, y in f["landmarks"]]
        return {
            "faces": faces,
            "face_count": len(faces),
            "detector": self.detector_type,
            "inference_ms": round((time.perf_counter() - start) * 1000, 1),
        }

    def _run_yunet(self, frame: np.ndarray) -> List[Dict]:
        h, w = frame.shape[:2]
        with self._lock:
            self._yunet.setInputSize((w, h))
            _, raw = self._yunet.detect(frame)
        faces = []
        if raw is None:
            return faces
        for f in raw:
            x, y, fw, fh = f[:4]
            faces.append({
                "bbox": {"x1": round(float(max(x, 0)), 1), "y1": round(float(max(y, 0)), 1),
                         "x2": round(float(min(x + fw, w)), 1), "y2": round(float(min(y + fh, h)), 1)},
                "confidence": round(float(f[14]), 3),
                "landmarks": [[round(float(f[4 + 2 * i]), 1), round(float(f[5 + 2 * i]), 1)] for i in range(5)],
            })
        return faces

    def _run_haar(self, frame: np.ndarray) -> List[Dict]:
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        with self._lock:
            rects = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(36, 36))
        return [{"bbox": {"x1": float(x), "y1": float(y), "x2": float(x + w), "y2": float(y + h)},
                 "confidence": None, "landmarks": []} for (x, y, w, h) in rects]

    @staticmethod
    def blur_faces(frame: np.ndarray, faces: List[Dict]) -> np.ndarray:
        out = frame.copy()
        for f in faces:
            b = f["bbox"]
            x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
            if x2 - x1 > 4 and y2 - y1 > 4:
                roi = out[y1:y2, x1:x2]
                k = max(15, ((x2 - x1) // 3) | 1)
                out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
        return out
