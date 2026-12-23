"""
OMNIVIS — REST API Routes
"""
import asyncio
import io
import os
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from api.auth import (
    create_access_token, create_refresh_token, decode_token, generate_api_key, get_current_user,
    get_github_user_info, get_google_user_info, get_optional_user, hash_api_key, hash_password,
    require_role, verify_password,
)
from api.schemas import (
    CalibrationResult, HealthResponse, LoginRequest, ModelSwitchRequest, OAuthCallback,
    RefreshRequest, RegisterRequest, SessionOut, TokenResponse, UserOut,
)
from db.models import Anomaly, Detection, Metric, Session, User, UserRole
from db.recorder import ensure_guest_user
from db.session import get_db

router = APIRouter()
START_TIME = time.time()
UPLOAD_DIR = Path(__file__).resolve().parent.parent / "uploads"
MAX_UPLOAD_MB = int(os.getenv("OMNIVIS_MAX_UPLOAD_MB", "200"))
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".mp4", ".webm", ".avi", ".mov", ".mkv"}


def _registry():
    from main import registry
    return registry


def _tokens(user: User) -> TokenResponse:
    role = user.role.value if hasattr(user.role, "value") else str(user.role)
    return TokenResponse(access_token=create_access_token(str(user.id), role),
                         refresh_token=create_refresh_token(str(user.id)))


# ── Auth ──────────────────────────────────────────────────────
@router.post("/auth/register", response_model=TokenResponse, tags=["auth"])
async def register(req: RegisterRequest, db: AsyncSession = Depends(get_db)):
    email = req.email.strip().lower()
    if (await db.execute(select(User).where(User.email == email))).scalar_one_or_none():
        raise HTTPException(status_code=400, detail="Email already registered")
    user = User(email=email, hashed_password=hash_password(req.password), full_name=req.full_name,
                role=UserRole.VIEWER)
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return _tokens(user)


@router.post("/auth/login", response_model=TokenResponse, tags=["auth"])
async def login(req: LoginRequest, db: AsyncSession = Depends(get_db)):
    user = (await db.execute(select(User).where(User.email == req.email.strip().lower()))).scalar_one_or_none()
    if not user or not user.is_active or not user.hashed_password or \
            not verify_password(req.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return _tokens(user)


@router.post("/auth/refresh", response_model=TokenResponse, tags=["auth"])
async def refresh(req: RefreshRequest, db: AsyncSession = Depends(get_db)):
    payload = decode_token(req.refresh_token)
    if payload.type != "refresh":
        raise HTTPException(status_code=401, detail="Not a refresh token")
    user = await db.get(User, payload.sub)
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="User not found or inactive")
    return _tokens(user)


@router.post("/auth/oauth/{provider}", response_model=TokenResponse, tags=["auth"])
async def oauth_login(provider: str, callback: OAuthCallback, db: AsyncSession = Depends(get_db)):
    if provider == "google":
        info = await get_google_user_info(callback.code)
        email, name, avatar, oauth_id = info.get("email"), info.get("name"), info.get("picture"), info.get("id")
    elif provider == "github":
        info = await get_github_user_info(callback.code)
        email, name, avatar, oauth_id = info.get("email"), info.get("login"), info.get("avatar_url"), str(info.get("id"))
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported provider: {provider}")
    if not email:
        raise HTTPException(status_code=400, detail="Could not get email from OAuth provider")
    email = email.lower()
    user = (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()
    if not user:
        user = User(email=email, full_name=name, avatar_url=avatar, oauth_provider=provider,
                    oauth_id=oauth_id, role=UserRole.VIEWER)
        db.add(user)
        await db.commit()
        await db.refresh(user)
    return _tokens(user)


@router.get("/auth/me", response_model=UserOut, tags=["auth"])
async def get_me(user: User = Depends(get_current_user)):
    return UserOut(id=str(user.id), email=user.email, full_name=user.full_name, role=user.role,
                   tier=user.tier, avatar_url=user.avatar_url, created_at=user.created_at)


@router.post("/auth/api-key", tags=["auth"])
async def generate_user_api_key(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    api_key = generate_api_key()
    db_user = await db.get(User, user.id)
    db_user.api_key_hash = hash_api_key(api_key)
    await db.commit()
    return {"api_key": api_key, "message": "Store this key securely — it won't be shown again."}


# ── Inference ────────────────────────────────────────────────
async def _read_upload(file: UploadFile) -> bytes:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext or file.content_type}'")
    content = await file.read()
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_MB} MB")
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")
    return content


@router.post("/infer", tags=["inference"])
async def infer_image(
    file: UploadFile = File(...),
    modules: str = Form("detection,segmentation,depth,scene_graph,face"),
    confidence: float = Form(0.35),
    variant: Optional[str] = Form(None, alias="model_variant"),
):
    """Run the perception pipeline on a single image and return JSON results."""
    import cv2
    import numpy as np
    from pipeline import StreamPipeline

    content = await _read_upload(file)
    frame = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    reg = _registry()
    if reg.detector is None:
        raise HTTPException(status_code=503, detail="Models are still loading, retry shortly")

    wanted = {m.strip() for m in modules.split(",") if m.strip()}
    pipe = StreamPipeline(reg)
    cfg = {"modules": {m: (m in wanted) for m in pipe.enabled}, "confidence": confidence}
    if variant:
        cfg["model_variant"] = variant
    try:
        pipe.apply_config(cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    pipe.config["depth_interval"] = 1
    pipe.config["face_interval"] = 1
    from main import executor
    result = await asyncio.get_running_loop().run_in_executor(executor, pipe.process, frame, False)
    result.pop("reconstruction", None)
    return result


@router.post("/upload", tags=["inference"])
async def upload_media(file: UploadFile = File(...), user: Optional[User] = Depends(get_optional_user),
                       db: AsyncSession = Depends(get_db)):
    """Store an image or video. Creates a session record for authenticated users."""
    content = await _read_upload(file)
    UPLOAD_DIR.mkdir(exist_ok=True)
    file_id = str(uuid.uuid4())
    ext = Path(file.filename or "").suffix.lower()
    path = UPLOAD_DIR / f"{file_id}{ext}"
    path.write_bytes(content)
    is_image = ext in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    out = {"file_id": file_id, "file_type": "image" if is_image else "video",
           "file_size": len(content), "url": f"/api/upload/{file_id}"}
    if user:
        session = Session(user_id=user.id, source_type="file_image" if is_image else "file_video",
                          source_url=str(path))
        db.add(session)
        await db.commit()
        out["session_id"] = session.id
    return out


@router.post("/upload/simple", tags=["inference"])
async def upload_media_simple(file: UploadFile = File(...), db: AsyncSession = Depends(get_db)):
    """Anonymous upload (kept for older clients); same validation as /upload."""
    return await upload_media(file=file, user=None, db=db)


@router.get("/upload/{file_id}", tags=["inference"])
async def get_uploaded_file(file_id: str):
    try:
        uuid.UUID(file_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid file id")
    for path in UPLOAD_DIR.glob(f"{file_id}.*"):
        return FileResponse(path)
    raise HTTPException(status_code=404, detail="File not found")


# ── Sessions & reports ───────────────────────────────────────
# ── Scan image analysis (experimental, non-diagnostic) ───────
MEDICAL_MAX_MB = 20


async def _run_scan_analysis(content: bytes, scan_type: str):
    from main import executor
    from modules.scan_analysis import MODALITIES, analyze_scan, decode_upload
    if scan_type not in MODALITIES:
        raise HTTPException(status_code=400, detail=f"scan_type must be one of {sorted(MODALITIES)}")
    if len(content) > MEDICAL_MAX_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Image exceeds {MEDICAL_MAX_MB} MB")
    image = decode_upload(content)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image (use PNG or JPEG)")
    return await asyncio.get_running_loop().run_in_executor(executor, analyze_scan, image, scan_type)


@router.post("/medical/analyze", tags=["medical"])
async def analyze_medical_scan(file: UploadFile = File(...), scan_type: str = Form("auto")):
    """Measure image statistics of a scan image. Experimental, not a diagnosis."""
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")
    return await _run_scan_analysis(content, scan_type)


@router.post("/medical/analyze-base64", tags=["medical"])
async def analyze_medical_scan_base64(req: dict):
    """Same as /medical/analyze with a base64 (or data URL) image: {"image": ..., "scan_type": "auto"}."""
    import base64
    data = str(req.get("image") or "")
    if "," in data[:64]:
        data = data.split(",", 1)[1]
    try:
        content = base64.b64decode(data, validate=False)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image")
    if not content:
        raise HTTPException(status_code=400, detail="Missing image")
    return await _run_scan_analysis(content, str(req.get("scan_type") or "auto"))


@router.get("/sessions", response_model=List[SessionOut], tags=["sessions"])
async def list_sessions(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db),
                        limit: int = Query(default=20, le=100), offset: int = 0):
    rows = (await db.execute(select(Session).where(Session.user_id == user.id)
                             .order_by(Session.started_at.desc()).offset(offset).limit(limit))).scalars().all()
    return [SessionOut(id=str(s.id), source_type=s.source_type, started_at=s.started_at, ended_at=s.ended_at,
                       frame_count=s.frame_count or 0, total_detections=s.total_detections or 0,
                       avg_fps=s.avg_fps, active_modules=s.active_modules or []) for s in rows]


async def _session_for(session_id: str, user: Optional[User], db: AsyncSession) -> Session:
    session = await db.get(Session, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    guest_id = await ensure_guest_user()
    if session.user_id != guest_id and (user is None or user.id != session.user_id):
        raise HTTPException(status_code=403, detail="Not your session")
    return session


@router.get("/session/{session_id}/summary", tags=["sessions"])
async def session_summary(session_id: str, user: Optional[User] = Depends(get_optional_user),
                          db: AsyncSession = Depends(get_db)):
    s = await _session_for(session_id, user, db)
    classes = (await db.execute(select(Detection.class_name, func.count()).where(Detection.session_id == s.id)
                                .group_by(Detection.class_name))).all()
    anomalies = (await db.execute(select(Anomaly.anomaly_type, func.count()).where(Anomaly.session_id == s.id)
                                  .group_by(Anomaly.anomaly_type))).all()
    return {
        "id": s.id, "source_type": s.source_type.value, "started_at": s.started_at, "ended_at": s.ended_at,
        "frame_count": s.frame_count or 0, "total_detections": s.total_detections or 0,
        "avg_fps": s.avg_fps, "active_modules": s.active_modules or [],
        "class_counts": {c: n for c, n in classes}, "anomaly_counts": {a: n for a, n in anomalies},
    }


@router.get("/session/{session_id}/report", tags=["sessions"])
async def download_report(session_id: str, user: Optional[User] = Depends(get_optional_user),
                          db: AsyncSession = Depends(get_db)):
    """Generate a PDF report for a session (guest live sessions are accessible by id)."""
    from utils.reporter import ReportGenerator

    s = await _session_for(session_id, user, db)
    dets = (await db.execute(select(Detection).where(Detection.session_id == s.id).limit(5000))).scalars().all()
    anoms = (await db.execute(select(Anomaly).where(Anomaly.session_id == s.id)
                              .order_by(Anomaly.timestamp))).scalars().all()
    mets = (await db.execute(select(Metric).where(Metric.session_id == s.id)
                             .order_by(Metric.timestamp).limit(2000))).scalars().all()
    pdf = ReportGenerator().generate_report(
        session_data={
            "id": s.id,
            "source_type": s.source_type.value if s.source_type else "unknown",
            "started_at": s.started_at.strftime("%Y-%m-%d %H:%M:%S UTC") if s.started_at else "-",
            "ended_at": s.ended_at.strftime("%Y-%m-%d %H:%M:%S UTC") if s.ended_at else "In progress",
            "frame_count": s.frame_count or 0,
            "avg_fps": s.avg_fps or 0,
            "active_modules": s.active_modules or [],
        },
        detections=[{"class_name": d.class_name, "confidence": d.confidence, "frame_id": d.frame_id} for d in dets],
        anomalies=[{"timestamp": a.timestamp.strftime("%H:%M:%S") if a.timestamp else "", "anomaly_type": a.anomaly_type,
                    "severity": a.severity.value if a.severity else "green", "score": a.score,
                    "description": a.description or ""} for a in anoms],
        metrics=[{"fps": m.fps or 0, "inference_ms": m.inference_ms or 0, "gpu_util": m.gpu_util or 0,
                  "cpu_util": m.cpu_util or 0} for m in mets],
    )
    return StreamingResponse(io.BytesIO(pdf), media_type="application/pdf", headers={
        "Content-Disposition": f'attachment; filename="omnivis_report_{session_id[:8]}.pdf"'})


# ── Models & system ──────────────────────────────────────────
@router.get("/modules", tags=["system"])
async def modules_status():
    return _registry().status()


@router.post("/model/switch", tags=["models"])
async def switch_model(req: ModelSwitchRequest, user: User = Depends(require_role(UserRole.ANALYST, UserRole.ADMIN))):
    """Pre-load a detection model so streams can switch to it instantly."""
    if req.module.value != "detection":
        raise HTTPException(status_code=400, detail=f"Model switching is not supported for '{req.module.value}'")
    variant = req.variant or req.model_name
    if variant not in _registry().available_models():
        raise HTTPException(status_code=400, detail=f"Model '{variant}' is not available on this server")
    _registry().pool.load_async(variant)
    return {"status": "loading", "model": variant}


@router.get("/metrics/live", tags=["metrics"], response_class=PlainTextResponse)
async def live_metrics():
    """System metrics in Prometheus text exposition format."""
    from main import active_streams
    from pipeline import system_metrics
    m = system_metrics()
    lines = []
    for name, help_, value, kind in [
        ("omnivis_cpu_usage_percent", "CPU usage", m["cpu_percent"], "gauge"),
        ("omnivis_memory_usage_percent", "RAM usage", m["memory_percent"], "gauge"),
        ("omnivis_gpu_utilization_percent", "GPU utilisation", m["gpu_util"], "gauge"),
        ("omnivis_gpu_memory_mb", "GPU memory allocated", m["gpu_memory_mb"], "gauge"),
        ("omnivis_active_streams", "Connected WebSocket streams", active_streams, "gauge"),
        ("omnivis_uptime_seconds", "Process uptime", round(time.time() - START_TIME), "counter"),
    ]:
        lines += [f"# HELP {name} {help_}", f"# TYPE {name} {kind}", f"{name} {value}"]
    return PlainTextResponse("\n".join(lines) + "\n")


@router.post("/calibrate", response_model=CalibrationResult, tags=["calibration"])
async def calibrate_camera(
    files: List[UploadFile] = File(..., description="At least 5 photos of a chessboard pattern"),
    pattern_cols: int = Form(9),
    pattern_rows: int = Form(6),
    square_size_mm: float = Form(25.0),
):
    """Intrinsic camera calibration from chessboard images (inner-corner counts)."""
    import cv2
    import numpy as np
    from utils.calibration import CameraCalibrator

    calib = CameraCalibrator((pattern_cols, pattern_rows), square_size_mm)
    found = 0
    for f in files:
        img = cv2.imdecode(np.frombuffer(await _read_upload(f), np.uint8), cv2.IMREAD_COLOR)
        if img is not None and calib.add_frame(img)[0]:
            found += 1
    result = await asyncio.get_running_loop().run_in_executor(None, calib.calibrate)
    if not result.get("success"):
        return CalibrationResult(success=False, message=f"{result['message']} (pattern found in {found}/{len(files)} images)")
    return CalibrationResult(success=True, rms_error=result["rms_error"], camera_matrix=result["camera_matrix"],
                             distortion_coeffs=result["distortion_coeffs"], message=result["message"])


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check():
    from main import VERSION, active_streams
    reg = _registry()
    st = reg.status()
    gpu_name = None
    if reg.is_gpu:
        import torch
        gpu_name = torch.cuda.get_device_name(0)
    ready = [k for k, v in st["modules"].items() if v["state"] == "ready"]
    return HealthResponse(
        status="healthy" if reg.detector is not None else "starting",
        version=VERSION,
        gpu_available=reg.is_gpu,
        gpu_name=gpu_name,
        active_sessions=active_streams,
        uptime_seconds=round(time.time() - START_TIME, 1),
        modules_loaded=ready,
    )
