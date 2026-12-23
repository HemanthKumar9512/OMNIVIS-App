"""Download all model weights at image build time so the deployed app starts warm."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
os.chdir(os.path.join(os.path.dirname(__file__), "..", "backend"))

from modules.detection import resolve_weights  # noqa: E402

for name in ("yolov8n", "yolov8n-seg", "yolov8n-pose", "yolov8s"):
    print("weights:", resolve_weights(name), flush=True)

from modules.face import FaceAnalyzer  # noqa: E402
print("face:", FaceAnalyzer().detector_type, flush=True)

from modules.depth import DepthEstimator  # noqa: E402
print("depth:", DepthEstimator().model_type, flush=True)
