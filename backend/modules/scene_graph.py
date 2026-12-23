"""
OMNIVIS — Scene Graph Construction
Geometric + semantic relationship inference between detected objects.
Optionally uses relative depth (MiDaS nearness) for "in front of" / "behind".
"""
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

VEHICLES = {"car", "bus", "truck", "motorcycle", "bicycle", "train", "boat", "airplane"}
RIDEABLE = {"bicycle", "motorcycle", "horse", "elephant", "skateboard", "surfboard", "skis", "snowboard"}
SEATS = {"chair", "couch", "bench", "bed", "toilet"}
SURFACES = {"dining table", "bed", "couch", "bench", "desk"}
HANDHELD = {"cell phone", "cup", "bottle", "wine glass", "book", "remote", "knife", "fork", "spoon",
            "umbrella", "handbag", "scissors", "toothbrush", "hair drier", "sports ball", "frisbee",
            "tennis racket", "baseball bat", "baseball glove", "kite", "banana", "apple", "orange",
            "sandwich", "donut", "hot dog", "pizza", "cake", "teddy bear", "mouse"}
WEARABLE = {"tie", "backpack", "handbag"}
DEVICES = {"laptop", "keyboard", "tv", "mouse", "cell phone"}


def _box(b: Dict[str, float]) -> Tuple[float, float, float, float]:
    return b.get("x1", 0.0), b.get("y1", 0.0), b.get("x2", 0.0), b.get("y2", 0.0)


def _overlap_ratio(inner: Dict, outer: Dict) -> float:
    """Fraction of ``inner``'s area that lies inside ``outer``."""
    ax1, ay1, ax2, ay2 = _box(inner)
    bx1, by1, bx2, by2 = _box(outer)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    area = max((ax2 - ax1) * (ay2 - ay1), 1e-6)
    return (iw * ih) / area


class SceneGraphBuilder:
    """Builds a scene graph (nodes, directed edges, triplets) from detections."""

    def __init__(self, max_nodes: int = 12):
        self.max_nodes = max_nodes

    def build(self, detections: List[Dict], frame_size: Tuple[int, int]) -> Dict[str, Any]:
        start = time.perf_counter()
        w, h = frame_size
        diag = float(np.hypot(w, h))
        dets = sorted(detections, key=lambda d: d.get("confidence", 0), reverse=True)[: self.max_nodes]

        nodes = []
        for i, d in enumerate(dets):
            x1, y1, x2, y2 = _box(d["bbox"])
            nodes.append({
                "id": i,
                "label": d.get("class_name", "object"),
                "confidence": round(float(d.get("confidence", 0)), 3),
                "center": [round((x1 + x2) / 2 / w, 4), round((y1 + y2) / 2 / h, 4)],
                "area": round((x2 - x1) * (y2 - y1) / (w * h), 5),
                "track_id": d.get("track_id"),
                "nearness": d.get("nearness"),
                "bbox": d["bbox"],
            })

        edges = []
        for i in range(len(nodes)):
            for j in range(len(nodes)):
                if i == j:
                    continue
                rel = self._relation(nodes[i], nodes[j], diag)
                if rel is not None:
                    edges.append({"source": i, "target": j, "predicate": rel[0], "confidence": rel[1]})

        # Keep only the strongest relation per unordered pair.
        best: Dict[Tuple[int, int], Dict] = {}
        for e in edges:
            key = (min(e["source"], e["target"]), max(e["source"], e["target"]))
            if key not in best or e["confidence"] > best[key]["confidence"]:
                best[key] = e
        edges = sorted(best.values(), key=lambda e: e["confidence"], reverse=True)

        triplets = [{
            "subject": nodes[e["source"]]["label"],
            "predicate": e["predicate"],
            "object": nodes[e["target"]]["label"],
            "confidence": e["confidence"],
        } for e in edges if e["confidence"] >= 0.4]

        for n in nodes:
            n.pop("bbox", None)

        return {
            "nodes": nodes,
            "edges": edges,
            "triplets": triplets,
            "inference_ms": round((time.perf_counter() - start) * 1000, 2),
        }

    @staticmethod
    def _relation(a: Dict, b: Dict, diag: float) -> Optional[Tuple[str, float]]:
        """Most specific predicate for ``a  <predicate>  b`` or None."""
        la, lb = a["label"], b["label"]
        ax1, ay1, ax2, ay2 = _box(a["bbox"])
        bx1, by1, bx2, by2 = _box(b["bbox"])
        a_in_b = _overlap_ratio(a["bbox"], b["bbox"])
        b_in_a = _overlap_ratio(b["bbox"], a["bbox"])
        acx, acy = (ax1 + ax2) / 2, (ay1 + ay2) / 2
        bcx, bcy = (bx1 + bx2) / 2, (by1 + by2) / 2
        dist = float(np.hypot(acx - bcx, acy - bcy)) / max(diag, 1.0)

        # ── Semantic, person-centric relations ──────────────────
        if la == "person":
            if lb in RIDEABLE and b_in_a > 0.3 and acy < bcy:
                return "riding", round(0.6 + 0.3 * b_in_a, 3)
            if lb in VEHICLES and a_in_b > 0.6:
                na, nb = a.get("nearness"), b.get("nearness")
                in_front = (na is not None and nb is not None and na - nb > 0.05) or \
                    ay2 >= by2 - 0.12 * (by2 - by1)  # feet at the vehicle's ground line
                if in_front:
                    return "in front of", round(0.5 + 0.3 * a_in_b, 3)
                return "inside", round(0.5 + 0.4 * a_in_b, 3)
            if lb in SEATS and (b_in_a > 0.25 or a_in_b > 0.25) and acy < bcy:
                return "sitting on", round(0.55 + 0.3 * max(a_in_b, b_in_a), 3)
            if lb in WEARABLE and b_in_a > 0.7:
                return "wearing", round(0.5 + 0.4 * b_in_a, 3)
            if lb in HANDHELD and b_in_a > 0.6:
                return "holding", round(0.5 + 0.4 * b_in_a, 3)
            if lb in DEVICES and dist < 0.25:
                return "using", round(0.75 - dist, 3)

        # ── Support: a rests on b ───────────────────────────────
        if lb in SURFACES and la != "person":
            horizontal = max(0.0, min(ax2, bx2) - max(ax1, bx1)) / max(ax2 - ax1, 1e-6)
            if horizontal > 0.6 and ay2 <= by1 + 0.35 * (by2 - by1) and ay2 >= by1 - 0.1 * (by2 - by1):
                return "on", round(0.55 + 0.3 * horizontal, 3)

        # ── Containment ─────────────────────────────────────────
        if a_in_b > 0.9 and b_in_a < 0.5:
            return "inside", round(0.45 + 0.4 * a_in_b, 3)

        # ── Depth ordering (needs MiDaS nearness) ───────────────
        na, nb = a.get("nearness"), b.get("nearness")
        if na is not None and nb is not None and dist < 0.35 and abs(na - nb) > 0.2:
            return ("in front of" if na > nb else "behind"), round(min(0.9, 0.4 + abs(na - nb)), 3)

        # ── Proximity / layout ──────────────────────────────────
        if dist < 0.18:
            return "next to", round(0.85 - 2 * dist, 3)
        if dist < 0.4:
            dx, dy = bcx - acx, bcy - acy
            if abs(dx) >= abs(dy):
                return ("left of" if dx > 0 else "right of"), round(0.6 - dist, 3)
            return ("above" if dy > 0 else "below"), round(0.6 - dist, 3)
        return None
