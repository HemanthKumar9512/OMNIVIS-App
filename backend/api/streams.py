"""
OMNIVIS — MJPEG streaming endpoints (server-side sources with inference overlay)

    GET  /stream/video?source=…&source_type=rtsp|http|youtube|file|webcam
    POST /stream/create   → {stream_id, mjpeg_url}
    GET  /stream/managed/{stream_id}
    POST /stream/{stream_id}/stop
    GET  /stream/list
    GET  /stream/{stream_id}/info

Each stream gets its own StreamPipeline. Frames are produced by a synchronous
generator that Starlette runs in a worker thread, so inference never blocks the
event loop. On public deployments (OMNIVIS_ALLOW_PRIVATE_URLS=0) local webcam /
file sources and private network addresses are refused.
"""
import os
import threading
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

router = APIRouter(prefix="/stream", tags=["streaming"])

MAX_STREAMS = int(os.getenv("OMNIVIS_MAX_MJPEG_STREAMS", "2"))
_active = 0
_active_lock = threading.Lock()

TYPE_MAP = {
    "webcam": "WEBCAM", "file": "VIDEO_FILE", "video_file": "VIDEO_FILE", "rtsp": "RTSP",
    "youtube": "YOUTUBE", "http": "HTTP_STREAM", "http_stream": "HTTP_STREAM",
}


def _source_type(name: str):
    from modules.streaming import StreamSource
    key = TYPE_MAP.get(name.lower())
    if key is None:
        raise HTTPException(status_code=400, detail=f"source_type must be one of {sorted(TYPE_MAP)}")
    return getattr(StreamSource, key)


def _check_source(source: str, src_type) -> None:
    from main import check_public_url
    from modules.streaming import StreamSource
    if src_type in (StreamSource.WEBCAM, StreamSource.VIDEO_FILE):
        if os.getenv("OMNIVIS_ALLOW_PRIVATE_URLS", "1") != "1":
            raise HTTPException(status_code=403, detail="Local webcam/file sources are disabled on this server")
        return
    problem = check_public_url(source)
    if problem:
        raise HTTPException(status_code=400, detail=problem)


def _resolve_youtube(source: str) -> str:
    """Turn a YouTube page URL into a direct media URL OpenCV can read."""
    from main import URLSource
    src = URLSource(source)
    url, _ = src._resolve()
    return url


def _pipeline(modules: Optional[str]):
    from api.routes import _registry
    from pipeline import StreamPipeline
    reg = _registry()
    if reg.detector is None:
        raise HTTPException(status_code=503, detail="Models are still loading, retry shortly")
    pipe = StreamPipeline(reg)
    if modules:
        wanted = {m.strip() for m in modules.split(",") if m.strip()}
        pipe.apply_config({"modules": {m: (m in wanted) for m in pipe.enabled}})
    return pipe


def _acquire() -> None:
    global _active
    with _active_lock:
        if _active >= MAX_STREAMS:
            raise HTTPException(status_code=429, detail=f"At most {MAX_STREAMS} MJPEG streams at a time")
        _active += 1


def _release() -> None:
    global _active
    with _active_lock:
        _active = max(0, _active - 1)


def _mjpeg(generator):
    return StreamingResponse(generator, media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-cache"})


@router.get("/video")
def video_stream(
    source: str = Query("0", description="Webcam index, file path, RTSP/HTTP URL or YouTube URL"),
    source_type: str = Query("webcam"),
    width: int = Query(640, ge=64, le=1920),
    height: int = Query(480, ge=64, le=1080),
    fps: int = Query(30, ge=1, le=60),
    quality: int = Query(80, ge=10, le=95),
    modules: str = Query("detection,face,tracking", description="Comma-separated modules"),
):
    """MJPEG video stream with the inference overlay drawn server-side."""
    from modules.streaming import MJPEGStream, StreamConfig, StreamProcessor, StreamSource, VideoCapture

    src_type = _source_type(source_type)
    _check_source(source, src_type)
    pipe = _pipeline(modules)
    if src_type == StreamSource.YOUTUBE:
        source = _resolve_youtube(source)
    config = StreamConfig(source_type=src_type, source=source, width=width, height=height, fps=fps,
                          quality=quality, modules=[m.strip() for m in modules.split(",")])
    capture = VideoCapture(config)
    if not capture.open():
        raise HTTPException(status_code=400, detail="Failed to open source")
    _acquire()
    mjpeg = MJPEGStream(StreamProcessor(pipe, config))

    def frames():
        try:
            yield from mjpeg.generate_frames_with_overlay(capture)
        finally:
            capture.release()
            _release()

    return _mjpeg(frames())


@router.post("/create")
def create_stream(
    source: str = Query("0"),
    source_type: str = Query("webcam"),
    width: int = Query(640, ge=64, le=1920),
    height: int = Query(480, ge=64, le=1080),
    fps: int = Query(30, ge=1, le=60),
    modules: str = Query("detection,face,tracking"),
):
    """Create a managed stream; view it at the returned ``mjpeg_url``."""
    from modules.streaming import StreamConfig, StreamSource, stream_manager

    src_type = _source_type(source_type)
    _check_source(source, src_type)
    if len(stream_manager.active_streams) >= MAX_STREAMS:
        raise HTTPException(status_code=429, detail=f"At most {MAX_STREAMS} managed streams at a time")
    if src_type == StreamSource.YOUTUBE:
        source = _resolve_youtube(source)
    config = StreamConfig(source_type=src_type, source=source, width=width, height=height, fps=fps,
                          modules=[m.strip() for m in modules.split(",")])
    stream_id = stream_manager.create_stream(config, _pipeline(modules))
    if not stream_manager.start_stream(stream_id):
        stream_manager.stop_stream(stream_id)
        raise HTTPException(status_code=400, detail="Failed to open source")
    return {"stream_id": stream_id, "source_type": source_type, "mjpeg_url": f"/stream/managed/{stream_id}"}


@router.get("/managed/{stream_id}")
def managed_stream(stream_id: str):
    from modules.streaming import stream_manager
    if stream_id not in stream_manager.active_streams:
        raise HTTPException(status_code=404, detail=f"Stream {stream_id} not found")
    return _mjpeg(stream_manager.stream_generator(stream_id))


@router.post("/{stream_id}/stop")
def stop_stream(stream_id: str):
    from modules.streaming import stream_manager
    return {"stream_id": stream_id, "stopped": stream_manager.stop_stream(stream_id)}


@router.get("/list")
def list_streams():
    from modules.streaming import stream_manager
    return {"streams": stream_manager.list_streams()}


@router.get("/{stream_id}/info")
def stream_info(stream_id: str):
    from modules.streaming import stream_manager
    info = stream_manager.get_stream_info(stream_id)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Stream {stream_id} not found")
    return info
