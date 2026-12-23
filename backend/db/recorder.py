"""
OMNIVIS — Session Recorder
Persists a live stream's statistics (session aggregates, periodic metrics,
anomaly events and sampled detections) so reports can be generated later.
"""
import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import select

from db.models import Anomaly, AlertSeverity, Detection, Metric, Session, SourceType, User, UserRole
from db.session import async_session_factory

logger = logging.getLogger("omnivis.recorder")

GUEST_EMAIL = "guest@omnivis.local"
_guest_id: Optional[str] = None


async def ensure_guest_user() -> str:
    """Return the id of the shared guest account used for anonymous streams."""
    global _guest_id
    if _guest_id:
        return _guest_id
    async with async_session_factory() as db:
        user = (await db.execute(select(User).where(User.email == GUEST_EMAIL))).scalar_one_or_none()
        if user is None:
            user = User(email=GUEST_EMAIL, full_name="Guest", role=UserRole.VIEWER, is_active=False)
            db.add(user)
            await db.commit()
            await db.refresh(user)
        _guest_id = user.id
    return _guest_id


def _source_type(value: str) -> SourceType:
    try:
        return SourceType(value)
    except ValueError:
        return SourceType.WEBCAM


class SessionRecorder:
    FLUSH_SECONDS = 2.0

    def __init__(self, user_id: Optional[str] = None):
        self.user_id = user_id
        self.session_id: Optional[str] = None
        self._reset_counters()

    def _reset_counters(self) -> None:
        self.frames = 0
        self.total_detections = 0
        self.fps_sum = 0.0
        self.last_flush = 0.0
        self._pending_metric: Optional[Dict[str, Any]] = None
        self._pending_dets: List[Dict[str, Any]] = []
        self._pending_frame = 0

    async def start(self, source_type: str, source_url: Optional[str], modules: List[str],
                    resolution: Optional[str] = None) -> Optional[str]:
        await self.stop()
        self._reset_counters()
        try:
            uid = self.user_id or await ensure_guest_user()
            async with async_session_factory() as db:
                s = Session(user_id=uid, source_type=_source_type(source_type), source_url=source_url,
                            active_modules=modules, resolution=resolution)
                db.add(s)
                await db.commit()
                self.session_id = s.id
        except Exception as exc:
            logger.warning("Could not start session record: %s", exc)
            self.session_id = None
        return self.session_id

    async def record(self, result: Dict[str, Any], sysm: Dict[str, float], modules: List[str]) -> None:
        if not self.session_id:
            return
        self.frames += 1
        dets = result.get("detection", {}).get("detections", [])
        self.total_detections += len(dets)
        self.fps_sum += result.get("fps", 0.0)
        self._pending_metric = {
            "fps": result.get("fps", 0.0),
            "inference_ms": result.get("total_inference_ms", 0.0),
            "gpu_util": sysm.get("gpu_util", 0.0),
            "gpu_memory_mb": sysm.get("gpu_memory_mb", 0.0),
            "cpu_util": sysm.get("cpu_percent", 0.0),
            "detection_count": len(dets),
            "tracking_count": result.get("tracking", {}).get("track_count", 0),
        }
        self._pending_dets = dets
        self._pending_frame = result.get("frame_index", self.frames)

        events = result.get("anomaly", {}).get("events", [])
        now = time.time()
        if not events and now - self.last_flush < self.FLUSH_SECONDS:
            return
        try:
            async with async_session_factory() as db:
                for e in events:
                    db.add(Anomaly(session_id=self.session_id, frame_id=self._pending_frame,
                                   anomaly_type=e["type"], severity=AlertSeverity(e["severity"]),
                                   score=float(e.get("score", 0.0)), description=e.get("description")))
                if now - self.last_flush >= self.FLUSH_SECONDS:
                    self.last_flush = now
                    db.add(Metric(session_id=self.session_id, **self._pending_metric))
                    for d in self._pending_dets[:50]:
                        b = d["bbox"]
                        db.add(Detection(session_id=self.session_id, frame_id=self._pending_frame,
                                         class_name=d["class_name"], class_id=d.get("class_id"),
                                         confidence=d["confidence"], bbox_x1=b["x1"], bbox_y1=b["y1"],
                                         bbox_x2=b["x2"], bbox_y2=b["y2"], track_id=d.get("track_id")))
                    s = await db.get(Session, self.session_id)
                    if s is not None:
                        s.frame_count = self.frames
                        s.total_detections = self.total_detections
                        s.avg_fps = round(self.fps_sum / max(self.frames, 1), 2)
                        s.active_modules = modules
                await db.commit()
        except Exception as exc:
            logger.warning("Session record failed: %s", exc)

    async def stop(self) -> None:
        if not self.session_id:
            return
        try:
            async with async_session_factory() as db:
                s = await db.get(Session, self.session_id)
                if s is not None:
                    s.ended_at = datetime.utcnow()
                    s.frame_count = self.frames
                    s.total_detections = self.total_detections
                    if self.frames:
                        s.avg_fps = round(self.fps_sum / self.frames, 2)
                await db.commit()
        except Exception as exc:
            logger.warning("Could not close session record: %s", exc)
        self.session_id = None
