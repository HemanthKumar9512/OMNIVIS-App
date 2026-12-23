"""
OMNIVIS — Scan image analysis (experimental, non-diagnostic)

Wraps ``modules.medical.MedicalScanAnalyzer``, which measures image statistics
(intensity distribution, edge density, texture, symmetry, bright/dark regions)
with fixed thresholds — it is not a trained or clinically validated model.

For a public app those measurements must not be presented as diagnoses, so this
wrapper reports them as neutral *image observations*: what was measured, how far
it is above the analyzer's threshold, and where. Clinical interpretations,
"urgent" recommendations and "within normal limits" statements are omitted, and
every response carries a disclaimer.
"""
import base64
import re
import threading
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

DISCLAIMER = (
    "Experimental image analysis for demonstration only. It measures pixel statistics "
    "with fixed thresholds, is not a medical device, has not been clinically validated, "
    "and cannot detect or rule out any condition. Always consult a qualified clinician."
)

MODALITIES = {"auto", "x-ray", "mri", "ct_scan", "ultrasound"}

# finding_type -> (neutral label, group)
LABELS: Dict[str, tuple] = {
    "poor_image_quality": ("Low sharpness", "quality"),
    "low_contrast": ("Low contrast", "quality"),
    "underexposed": ("Underexposed", "quality"),
    "overexposed": ("Overexposed", "quality"),
    "high_noise": ("High image noise", "quality"),
    "speckle_artifact": ("Speckle pattern", "quality"),
    "anatomical_asymmetry": ("Left/right intensity asymmetry", "feature"),
    "bimodal_intensity": ("Bimodal intensity distribution", "feature"),
    "heterogeneous_echotexture": ("Heterogeneous texture", "feature"),
    "heterogeneous_tissue": ("High texture entropy", "feature"),
    "high_frequency_anomaly": ("High-frequency detail", "feature"),
    "high_texture_contrast": ("High texture contrast", "feature"),
    "low_texture_homogeneity": ("Low texture homogeneity", "feature"),
    "hyperdense_areas": ("Large bright areas", "feature"),
    "hyperintense_regions": ("Large bright regions", "feature"),
    "hypodense_areas": ("Large dark areas", "feature"),
    "hypointense_regions": ("Large dark regions", "feature"),
    "increased_interstitial_markings": ("High edge density", "feature"),
    "irregular_opacity": ("Elongated bright region", "feature"),
    "multiple_opacities": ("Multiple large bright regions", "feature"),
    "suspected_mass": ("Compact bright region", "feature"),
    "suspicious_borders": ("Irregular region boundary", "feature"),
    "well_defined_lesion": ("Well-defined round region", "feature"),
}
LEVEL = {"low": "low", "medium": "medium", "high": "high", "critical": "high"}
COLORS = {"low": (94, 197, 34), "medium": (11, 158, 245), "high": (68, 68, 239)}  # BGR

_analyzer = None
_lock = threading.Lock()


def _get_analyzer():
    global _analyzer
    with _lock:
        if _analyzer is None:
            from modules.medical import MedicalScanAnalyzer
            _analyzer = MedicalScanAnalyzer()
        return _analyzer


def _measurement(description: str) -> str:
    """The measured quantity, e.g. 'density: 37.0%', from the analyzer's description."""
    m = re.search(r"\(([^()]*\d[^()]*)\)", description or "")
    return m.group(1) if m else ""


def _annotate(image: np.ndarray, observations: List[Dict[str, Any]]) -> np.ndarray:
    out = image.copy()
    scale = max(1.0, out.shape[1] / 640)
    for i, ob in enumerate(o for o in observations if o.get("region")):
        r = ob["region"]
        color = COLORS[ob["level"]]
        cv2.rectangle(out, (r["x"], r["y"]), (r["x"] + r["w"], r["y"] + r["h"]), color, max(1, int(2 * scale)))
        cv2.putText(out, str(i + 1), (r["x"] + 4, r["y"] + int(18 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * scale, color, max(1, int(2 * scale)), cv2.LINE_AA)
    return out


def analyze_scan(image: np.ndarray, modality: str = "auto", max_side: int = 1024) -> Dict[str, Any]:
    start = time.perf_counter()
    if modality not in MODALITIES:
        raise ValueError(f"Unknown modality '{modality}'")
    h, w = image.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        image = cv2.resize(image, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    raw = _get_analyzer().analyze(image, modality)

    observations, quality = [], []
    for f in raw.get("findings", []):
        label, group = LABELS.get(f["type"], (f["type"].replace("_", " ").capitalize(), "feature"))
        item = {
            "type": f["type"],
            "label": label,
            "measurement": _measurement(f.get("description", "")),
            "level": LEVEL.get(f.get("severity", "low"), "low"),
            "region": f.get("region"),
        }
        (quality if group == "quality" else observations).append(item)

    order = {"high": 0, "medium": 1, "low": 2}
    observations.sort(key=lambda o: order[o["level"]])
    flagged = sum(1 for o in observations if o["level"] != "low")
    if not observations:
        summary = "No image features exceeded the analyzer's thresholds."
    else:
        summary = (f"{len(observations)} image feature(s) exceeded the analyzer's thresholds "
                   f"({flagged} notably). These are pixel statistics, not findings.")
    if quality:
        summary += f" Image quality notes: {', '.join(q['label'].lower() for q in quality)}."

    annotated = _annotate(image, observations)
    ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {
        "estimated_modality": raw.get("scan_type", "unknown"),
        "modality_source": "selected" if modality != "auto" else "estimated from image statistics",
        "observations": observations,
        "quality": quality,
        "feature_score": round(float(raw.get("risk_score", 0.0)), 3),
        "summary": summary,
        "annotated_image": base64.b64encode(buf).decode("ascii") if ok else None,
        "image_size": [int(image.shape[1]), int(image.shape[0])],
        "inference_ms": round((time.perf_counter() - start) * 1000, 1),
        "disclaimer": DISCLAIMER,
    }


def decode_upload(data: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img
