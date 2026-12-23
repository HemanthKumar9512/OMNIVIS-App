"""
OMNIVIS — FastAPI application
REST API + real-time perception over WebSocket.

WebSocket protocol (/ws/stream), JSON messages ``{"type": ..., "data": {...}}``:
  client → server
    frame   {frame: <base64 JPEG>, frame_id: int}      process one client-captured frame
    config  {module, enabled, confidence_threshold, nms_threshold, model_variant, ...}
            or {modules: {name: bool}}                   update this stream's pipeline
    start   {source_type: webcam|file_image|file_video} begin a new recorded session
    source  {action: start|stop, url}                    server-side RTSP / HTTP / YouTube source
    reset   {}                                           clear tracker / anomaly baseline
    ping    {}
  server → client
    hello, result, config_ack, session, status, error, pong
"""
import asyncio
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("YOLO_VERBOSE", "False")

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(BACKEND_DIR / ".env")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from fastapi import FastAPI, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from db.recorder import SessionRecorder, ensure_guest_user  # noqa: E402
from db.session import close_db, init_db  # noqa: E402
from pipeline import ModelRegistry, StreamPipeline, decode_image, system_metrics  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
logger = logging.getLogger("omnivis")

VERSION = "2.0.0"
registry = ModelRegistry()
executor = ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 2) // 2), thread_name_prefix="infer")
active_streams = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    await ensure_guest_user()
    (BACKEND_DIR / "uploads").mkdir(exist_ok=True)
    if os.getenv("OMNIVIS_SKIP_WARMUP") != "1":
        threading.Thread(target=registry.warmup, name="warmup", daemon=True).start()
    yield
    await close_db()
    executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(
    title="OMNIVIS API",
    description="Omniscient Vision Intelligence System — real-time perception engine",
    version=VERSION,
    lifespan=lifespan,
)
_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_credentials=_origins != ["*"],
                   allow_methods=["*"], allow_headers=["*"])

from api.routes import router  # noqa: E402  (imports registry from this module lazily)

app.include_router(router, prefix="/api")

from api.streams import router as stream_router  # noqa: E402

app.include_router(stream_router)


def _json_default(o: Any):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Not serialisable: {type(o)}")


# ═══════════════════════════════════════════════════════════════
#  Server-side video sources (RTSP / HTTP / file URL / YouTube)
# ═══════════════════════════════════════════════════════════════
def check_public_url(url: str) -> Optional[str]:
    """Return an error message if `url` is not an allowed stream source.

    Public deployments must not let visitors make the server fetch internal
    addresses (SSRF), so private, loopback, link-local and reserved hosts are
    refused unless OMNIVIS_ALLOW_PRIVATE_URLS=1 (the default for local use).
    """
    import ipaddress
    import socket
    from urllib.parse import urlparse

    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https", "rtsp", "rtmp"):
        return "Only http(s), rtsp and rtmp URLs are supported"
    if not parsed.hostname:
        return "Invalid URL"
    if os.getenv("OMNIVIS_ALLOW_PRIVATE_URLS", "1") == "1":
        return None
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except socket.gaierror:
        return f"Cannot resolve host {parsed.hostname}"
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return "Private or internal addresses are not allowed on this server"
    return None


class URLSource:
    """Reads frames from a URL in a background thread, keeping only the newest frame."""

    def __init__(self, url: str):
        self.url = url.strip()
        self.latest: Optional[np.ndarray] = None
        self.seq = 0
        self.error: Optional[str] = None
        self.ended = False
        self.running = True
        self.kind = "youtube" if ("youtube.com" in self.url or "youtu.be" in self.url) else (
            "rtsp" if self.url.lower().startswith(("rtsp://", "rtmp://")) else "url")
        self._thread = threading.Thread(target=self._run, name="url-source", daemon=True)
        self._thread.start()

    def _resolve(self):
        if self.kind != "youtube":
            return self.url, self.kind == "rtsp"
        try:
            import yt_dlp
        except ImportError:
            raise RuntimeError("YouTube support requires 'yt-dlp' (pip install yt-dlp)")
        opts = {"quiet": True, "no_warnings": True, "format": "best[height<=720][vcodec!=none][acodec!=none]/best"}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(self.url, download=False)
        return info["url"], bool(info.get("is_live"))

    def _run(self) -> None:
        try:
            src, live = self._resolve()
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                raise RuntimeError("Could not open stream (check the URL and that it is reachable)")
            fps = cap.get(cv2.CAP_PROP_FPS)
            delay = 1.0 / fps if (not live and fps and 1 <= fps <= 120) else 0.0
            while self.running:
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    self.ended = True
                    break
                self.latest = frame
                self.seq += 1
                if delay:
                    time.sleep(max(0.0, delay - (time.perf_counter() - t0)))
            cap.release()
        except Exception as exc:
            self.error = str(exc)
            logger.warning("URL source failed: %s", exc)

    def stop(self) -> None:
        self.running = False


# ═══════════════════════════════════════════════════════════════
#  WebSocket stream connection
# ═══════════════════════════════════════════════════════════════
class StreamConnection:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.pipe = StreamPipeline(registry)
        self.recorder = SessionRecorder()
        self.latest: Optional[tuple] = None  # (frame, frame_id)
        self.wakeup = asyncio.Event()
        self.source: Optional[URLSource] = None
        self.source_seq = 0
        self.source_type = "webcam"
        self.closed = False
        self._send_lock = asyncio.Lock()

    async def send(self, type_: str, data: Dict[str, Any]) -> None:
        if self.closed:
            return
        text = json.dumps({"type": type_, "data": data}, default=_json_default, separators=(",", ":"))
        async with self._send_lock:
            await self.ws.send_text(text)

    def modules_on(self):
        return [k for k, v in self.pipe.enabled.items() if v]

    async def run(self) -> None:
        await self.send("hello", {"version": VERSION, **registry.status(),
                                  "enabled": self.pipe.enabled, "config": self.pipe.config})
        reader = asyncio.create_task(self._reader())
        processor = asyncio.create_task(self._processor())
        done, pending = await asyncio.wait({reader, processor}, return_when=asyncio.FIRST_COMPLETED)
        self.closed = True
        for t in pending:
            t.cancel()
        for t in done:
            if t.exception() and not isinstance(t.exception(), WebSocketDisconnect):
                logger.error("Stream task failed: %r", t.exception())
        if self.source:
            self.source.stop()
        await self.recorder.stop()

    async def _reader(self) -> None:
        while True:
            raw = await self.ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await self.send("error", {"message": "Invalid JSON"})
                continue
            kind, data = msg.get("type"), msg.get("data") or {}

            if kind == "frame":
                frame = decode_image(data.get("frame", ""))
                if frame is None:
                    await self.send("error", {"message": "Could not decode frame", "frame_id": data.get("frame_id")})
                    continue
                if self.source:  # client frames override a server-side source
                    self.source.stop()
                    self.source = None
                self.latest = (frame, data.get("frame_id"))
                self.wakeup.set()
            elif kind == "config":
                try:
                    state = self.pipe.apply_config(data)
                    await self.send("config_ack", {"module": data.get("module"), "status": "ok", **state})
                except (ValueError, TypeError) as exc:
                    await self.send("error", {"message": str(exc)})
            elif kind == "start":
                self.source_type = data.get("source_type", "webcam")
                self.pipe.reset()
                sid = await self.recorder.start(self.source_type, data.get("source_url"), self.modules_on())
                await self.send("session", {"session_id": sid, "source_type": self.source_type})
            elif kind == "source":
                await self._handle_source(data)
            elif kind == "reset":
                self.pipe.reset()
                await self.send("status", {"message": "Pipeline state reset", "level": "info"})
            elif kind == "ping":
                await self.send("pong", {"t": data.get("t"), "server_time": time.time()})

    async def _handle_source(self, data: Dict[str, Any]) -> None:
        if self.source:
            self.source.stop()
            self.source = None
        if data.get("action", "start") != "start":
            await self.send("status", {"message": "Stream stopped", "level": "info", "source": "stopped"})
            return
        url = (data.get("url") or "").strip()
        if not url:
            await self.send("error", {"message": "Please enter a stream URL"})
            return
        problem = await asyncio.get_running_loop().run_in_executor(None, check_public_url, url)
        if problem:
            await self.send("error", {"message": problem, "source": "error"})
            return
        self.source = URLSource(url)
        self.source_seq = 0
        self.pipe.reset()
        stype = "youtube" if self.source.kind == "youtube" else "rtsp"
        sid = await self.recorder.start(stype, url, self.modules_on())
        await self.send("session", {"session_id": sid, "source_type": stype})
        await self.send("status", {"message": f"Connecting to {self.source.kind.upper()} source…",
                                   "level": "info", "source": "connecting"})
        self.wakeup.set()

    async def _next_frame(self):
        """Wait for the next frame from the client or the server-side source."""
        while True:
            if self.latest is not None:
                item, self.latest = self.latest, None
                return item[0], item[1], False
            src = self.source
            if src is not None:
                if src.error:
                    self.source = None
                    await self.send("error", {"message": f"Stream error: {src.error}", "source": "error"})
                    continue
                if src.seq != self.source_seq and src.latest is not None:
                    self.source_seq = src.seq
                    return src.latest, src.seq, True
                if src.ended:
                    self.source = None
                    await self.send("status", {"message": "Stream ended", "level": "info", "source": "ended"})
                    continue
                await asyncio.sleep(0.01)
                continue
            self.wakeup.clear()
            await self.wakeup.wait()

    async def _processor(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            frame, frame_id, server_side = await self._next_frame()
            if self.recorder.session_id is None:
                h, w = frame.shape[:2]
                sid = await self.recorder.start(self.source_type, None, self.modules_on(), f"{w}x{h}")
                await self.send("session", {"session_id": sid, "source_type": self.source_type})
            try:
                result = await loop.run_in_executor(executor, self.pipe.process, frame, server_side)
            except Exception as exc:
                logger.exception("Pipeline error")
                await self.send("error", {"message": f"Processing failed: {exc}", "frame_id": frame_id})
                continue
            sysm = system_metrics()
            result.update({
                "frame_id": frame_id,
                "server_source": server_side,
                "session_id": self.recorder.session_id,
                "system_metrics": sysm,
                "cpu_util": sysm["cpu_percent"],
                "gpu_util": sysm["gpu_util"],
                "gpu_memory": sysm["gpu_memory_mb"],
            })
            await self.send("result", result)
            await self.recorder.record(result, sysm, self.modules_on())


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket):
    global active_streams
    await ws.accept()
    active_streams += 1
    logger.info("Stream client connected (%d active)", active_streams)
    try:
        await StreamConnection(ws).run()
    except WebSocketDisconnect:
        pass
    finally:
        active_streams -= 1
        logger.info("Stream client disconnected (%d active)", active_streams)


@app.websocket("/ws/metrics")
async def ws_metrics(ws: WebSocket):
    """Pushes system metrics and model status once per second."""
    await ws.accept()
    try:
        while True:
            await ws.send_json({"type": "metrics", "data": {**system_metrics(), "streams": active_streams,
                                                            "timestamp": time.time()}})
            await asyncio.sleep(1.0)
    except (WebSocketDisconnect, RuntimeError):
        pass


# ═══════════════════════════════════════════════════════════════
#  Serve the built frontend (single-process deployment)
# ═══════════════════════════════════════════════════════════════
FRONTEND_DIST = BACKEND_DIR.parent / "frontend" / "dist"
if (FRONTEND_DIST / "index.html").exists() and os.getenv("OMNIVIS_SERVE_FRONTEND", "1") == "1":
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(FRONTEND_DIST / "index.html")

    @app.get("/{path:path}", include_in_schema=False)
    async def spa(path: str):
        if path.startswith(("api/", "ws/", "stream/")):
            from fastapi import HTTPException
            raise HTTPException(status_code=404, detail="Not found")
        file = (FRONTEND_DIST / path).resolve()
        if path and FRONTEND_DIST in file.parents and file.is_file():
            return FileResponse(file)
        return FileResponse(FRONTEND_DIST / "index.html")
else:
    @app.get("/", include_in_schema=False)
    async def root():
        return {"name": "OMNIVIS", "version": VERSION, "docs": "/docs"}
