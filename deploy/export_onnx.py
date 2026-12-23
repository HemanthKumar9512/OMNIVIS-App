"""
Export OMNIVIS models to ONNX for the lightweight (torch-free) runtime.

    python deploy/export_onnx.py [--imgsz 320] [--out backend/models]

Produces yolov8n.onnx, yolov8n-seg.onnx, yolov8n-pose.onnx and midas_small.onnx.
Needs torch + ultralytics + onnx (build-time only; the runtime needs onnxruntime).
"""
import inspect
import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))


def export_yolo(name: str, imgsz: int, out: Path) -> None:
    from ultralytics import YOLO
    from modules.detection import resolve_weights
    target = out / f"{name}.onnx"
    if target.exists():
        print("exists:", target)
        return
    model = YOLO(resolve_weights(name))
    path = model.export(format="onnx", imgsz=imgsz, simplify=True, opset=12, dynamic=False)
    shutil.move(path, target)
    print("exported:", target)


def export_midas(out: Path, size: int = 256) -> None:
    import torch
    target = out / "midas_small.onnx"
    if target.exists():
        print("exists:", target)
        return
    model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True, skip_validation=True, verbose=False).eval()
    dummy = torch.zeros(1, 3, size, size)
    kwargs = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False  # torch>=2.9 defaults to the dynamo exporter (needs onnxscript)
    torch.onnx.export(model, dummy, str(target), opset_version=12,
                      input_names=["image"], output_names=["depth"], **kwargs)
    print("exported:", target)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=int(os.getenv("OMNIVIS_IMGSZ", "320")))
    ap.add_argument("--out", default=str(ROOT / "backend" / "models"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("yolov8n", "yolov8n-seg", "yolov8n-pose"):
        export_yolo(name, args.imgsz, out)
    export_midas(out)


if __name__ == "__main__":
    main()
