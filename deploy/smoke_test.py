"""
End-to-end smoke test against a running OMNIVIS server.

    python deploy/smoke_test.py [--base http://localhost:10000] [--image bus.jpg]

Checks: health, WebSocket hello, detections on a real image (default modules and
all modules), session summary and PDF report. Exits non-zero on failure.
"""
import argparse
import asyncio
import base64
import json
import sys
import time
import urllib.request

import websockets

ALL_MODULES = ["detection", "segmentation", "face", "optical_flow", "depth", "reconstruction",
               "tracking", "scene_graph", "trajectory", "anomaly", "gait"]
SAMPLE = "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg"


def wait_healthy(base: str, timeout: float) -> dict:
    end = time.time() + timeout
    last = None
    while time.time() < end:
        try:
            last = json.loads(urllib.request.urlopen(f"{base}/api/health", timeout=10).read())
            if last.get("status") == "healthy":
                return last
        except Exception as exc:  # server still starting
            last = {"error": str(exc)}
        time.sleep(3)
    raise SystemExit(f"FAIL: server not healthy after {timeout:.0f}s: {last}")


async def stream(base: str, img: bytes, frames: int, all_modules: bool) -> str:
    ws_url = base.replace("http", "ws", 1) + "/ws/stream"
    async with websockets.connect(ws_url, max_size=2 ** 24, open_timeout=60) as ws:
        hello = json.loads(await ws.recv())
        assert hello["type"] == "hello", hello
        info = hello["data"]
        print(f"hello: v{info['version']} runtime={info.get('runtime')} models={info.get('available_models')}")
        if all_modules:
            await ws.send(json.dumps({"type": "config", "data": {"modules": {m: True for m in ALL_MODULES}}}))
        await ws.send(json.dumps({"type": "start", "data": {"source_type": "file_image"}}))
        b64 = base64.b64encode(img).decode()
        session, best = None, 0
        for fid in range(1, frames + 1):
            t0 = time.time()
            await ws.send(json.dumps({"type": "frame", "data": {"frame": b64, "frame_id": fid}}))
            while True:
                msg = json.loads(await asyncio.wait_for(ws.recv(), 180))
                if msg["type"] == "error":
                    raise SystemExit(f"FAIL: server error {msg['data']}")
                if msg["type"] == "result":
                    d = msg["data"]
                    assert d["frame_id"] == fid, "result for wrong frame"
                    dets = d["detection"]["detections"]
                    best = max(best, len(dets))
                    session = d.get("session_id") or session
                    print(f"  frame {fid}: {time.time() - t0:5.1f}s  server {d['total_inference_ms']:.0f} ms  "
                          f"dets={len(dets)} masks={sum(1 for x in dets if x.get('polygon'))} "
                          f"pose={len(d.get('pose', {}).get('persons', []))} "
                          f"depth={'yes' if d.get('depth', {}).get('image') else '-'}")
                    break
        if best < 3:
            raise SystemExit(f"FAIL: expected >=3 detections on the sample image, got {best}")
        return session


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:10000")
    ap.add_argument("--image", default=None, help="local image (default: Ultralytics bus.jpg)")
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--startup-timeout", type=float, default=300)
    args = ap.parse_args()
    base = args.base.rstrip("/")

    health = wait_healthy(base, args.startup_timeout)
    print("health:", health.get("status"), "modules:", len(health.get("modules_loaded", [])))
    img = open(args.image, "rb").read() if args.image else urllib.request.urlopen(SAMPLE, timeout=30).read()

    print("default modules:")
    asyncio.run(stream(base, img, args.frames, all_modules=False))
    print("all modules:")
    session = asyncio.run(stream(base, img, args.frames, all_modules=True))

    time.sleep(3)  # recorder flushes every 2 s
    summary = json.loads(urllib.request.urlopen(f"{base}/api/session/{session}/summary", timeout=30).read())
    assert summary["frame_count"] >= 1, summary
    pdf = urllib.request.urlopen(f"{base}/api/session/{session}/report", timeout=60).read()
    if not pdf.startswith(b"%PDF"):
        raise SystemExit("FAIL: report is not a PDF")
    print(f"summary: {summary['frame_count']} frames, classes={summary.get('class_counts')}; report {len(pdf)} bytes")
    index = urllib.request.urlopen(f"{base}/", timeout=30).read()
    if b'id="root"' not in index:
        raise SystemExit("FAIL: UI not served")
    print("PASS")


if __name__ == "__main__":
    sys.exit(main())
