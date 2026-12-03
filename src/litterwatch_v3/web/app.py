"""Unified FastAPI backend serving JMB Dashboard (/), Database Manager, Camera Studio (/camera), & SSE."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import re
import tempfile
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session, sessionmaker

from litterwatch_v3.cameras import list_cameras, pick_default_camera_id
from litterwatch_v3.config import (
    DEFAULT_HOTSPOT_POLYGON,
    AppConfig,
    RuleConfig,
    load_config,
)
from litterwatch_v3.detector import DetectorProtocol
from litterwatch_v3.models import (
    AlertOutbox,
    Incident,
    clear_incidents,
    create_sqlite_hot_backup,
    delete_incidents,
    init_engine_and_session,
    purge_expired_evidence,
    resolve_sqlite_file_path,
    utc_now,
)
from litterwatch_v3.pipeline import (
    ALLOWED_VIDEO_EXTENSIONS,
    EventBus,
    LivePipelineManager,
    validate_video_source,
)


WEB_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_KNOWN_SAMPLE_LABELS = {
    "gen_pos_cloth_drop.mp4": "Cloth drop (Positive)",
    "gen_pos_dumbbell_drop.mp4": "Dumbbell drop + linger (Positive)",
    "gen_pos_bottle_drop.mp4": "Bottle drop (Positive)",
    "gen_neg_fire_extinguisher_walk.mp4": "Fire extinguisher walk-past (Negative)",
    "gen_neg_hold_bottle_walk.mp4": "Carry bottle walk-through (Negative)",
    "gen_neg_set_down_pickup.mp4": "Set down & pick up (Negative)",
    "gen_neg_lighting_shadow.mp4": "Dim shadow flicker (Negative)",
    "real_cctv_1.mp4": "Real CCTV 1 — Corridor bag drop",
    "real_cctv_2.mp4": "Real CCTV 2 — Plaza bin bag drop",
    "real_cctv_3.mp4": "Real CCTV 3 — Plaza briefcase drop",
    "real_cctv_4.mp4": "Real CCTV 4 — Cabinet bag drop",
    "real_cctv_neg_walk_1.mp4": "Real CCTV Neg — Corridor walk-past",
}


class ReviewRequest(BaseModel):
    status: Literal["confirmed", "false_alarm"]
    reviewer_note: str = ""


class IncidentUpdateRequest(BaseModel):
    location_name: Optional[str] = Field(default=None, min_length=1, max_length=128)
    item_label: Optional[str] = Field(default=None, min_length=1, max_length=64)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    trigger_reason: Optional[str] = Field(default=None, min_length=1, max_length=32)
    owner_track_id: Optional[str] = Field(default=None, max_length=64)
    status: Optional[Literal["pending", "confirmed", "false_alarm"]] = None
    reviewer_note: Optional[str] = None

    @field_validator("location_name", "item_label", "trigger_reason")
    @classmethod
    def _reject_blank_required_text(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not value.strip():
            raise ValueError("Field cannot be blank or whitespace-only")
        return value


class BulkDeleteRequest(BaseModel):
    ids: list[int] = Field(..., min_length=1)
    delete_media: bool = True


class BulkUpdateRequest(BaseModel):
    ids: list[int] = Field(..., min_length=1)
    status: Literal["pending", "confirmed", "false_alarm"]
    reviewer_note: Optional[str] = None


class ClearDatabaseRequest(BaseModel):
    target: Literal["incidents", "outbox"] = "incidents"
    status_filter: Literal["all", "pending", "confirmed", "false_alarm"] = "all"
    delete_media: bool = True


class ZoneUpdateRequest(BaseModel):
    polygon: list[list[float]] = Field(..., min_length=3)


class VisionConfigPatchRequest(BaseModel):
    detector_profile: Optional[Literal["edge_lite", "open_vocab"]] = None
    conf_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    person_conf_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    imgsz: Optional[int] = Field(default=None, ge=128, le=1920)
    clahe_low_light: Optional[bool] = None
    enable_small_drop_patch: Optional[bool] = None
    show_pose_skeleton: Optional[bool] = None
    show_debug_zones: Optional[bool] = None
    stationary_seconds: Optional[float] = Field(default=None, ge=0.2, le=60.0)
    hand_link_ratio: Optional[float] = Field(default=None, ge=0.08, le=1.0)
    body_link_ratio: Optional[float] = Field(default=None, ge=0.04, le=1.0)
    release_dist_ratio: Optional[float] = Field(default=None, ge=0.05, le=1.0)
    require_walk_away: Optional[bool] = None
    walk_away_ratio: Optional[float] = Field(default=None, ge=0.1, le=3.0)
    trail_lookback_s: Optional[float] = Field(default=None, ge=0.5, le=15.0)


class PipelineStartRequest(BaseModel):
    source: Optional[str] = None
    clahe_low_light: Optional[bool] = None
    loop_video: bool = False


def serialize_incident(inc: Incident) -> dict[str, Any]:
    snap_url = (
        f"/media/snapshots/{Path(inc.snapshot_path).name}"
        if inc.snapshot_path and not inc.media_purged
        else None
    )
    raw_url = (
        f"/media/snapshots/{Path(inc.raw_snapshot_path).name}"
        if inc.raw_snapshot_path and not inc.media_purged
        else None
    )
    clip_url = (
        f"/media/clips/{Path(inc.clip_path).name}"
        if inc.clip_path and inc.clip_ready and not inc.media_purged
        else None
    )
    return {
        "id": inc.id,
        "created_at": inc.created_at.isoformat() if inc.created_at else None,
        "location_name": inc.location_name,
        "item_label": inc.item_label,
        "confidence": round(float(inc.confidence), 3),
        "trigger_reason": inc.trigger_reason,
        "track_id": inc.track_id,
        "owner_track_id": inc.owner_track_id,
        "snapshot_url": snap_url,
        "raw_snapshot_url": raw_url,
        "clip_url": clip_url,
        "clip_ready": bool(inc.clip_ready),
        "status": inc.status,
        "reviewer_note": inc.reviewer_note or "",
        "reviewed_at": inc.reviewed_at.isoformat() if inc.reviewed_at else None,
        "alert_status": inc.alert_status,
        "media_purged": bool(inc.media_purged),
        "purged_at": inc.purged_at.isoformat() if inc.purged_at else None,
    }


def _format_sse(event_type: str, data: dict[str, Any], seq: Optional[int] = None) -> str:
    lines: list[str] = []
    if seq is not None:
        lines.append(f"id: {seq}")
    lines.append(f"event: {event_type}")
    lines.append(f"data: {json.dumps(data)}")
    lines.append("")
    return "\n".join(lines) + "\n"


def _count_files(folder: Path) -> int:
    if not folder.exists() or not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if p.is_file() and p.name != ".gitkeep")


def create_app(
    config_path: Optional[Path] = None,
    config: Optional[AppConfig] = None,
    session_factory: Optional[sessionmaker[Session]] = None,
    detector_factory: Optional[Callable[[AppConfig], DetectorProtocol]] = None,
    autostart: bool = False,
) -> FastAPI:
    """Create and configure the unified LitterWatch V3 FastAPI application."""
    cfg = config or load_config(config_path)
    cfg_file_path = Path(config_path).resolve() if config_path else (cfg.project_root / "config.yaml")

    clips_dir = cfg.resolve_path(cfg.evidence.clips_dir)
    snapshots_dir = cfg.resolve_path(cfg.evidence.snapshots_dir)
    outbox_dir = cfg.resolve_path(cfg.alerts.outbox_dir)
    uploads_dir = cfg.resolve_path("data/uploads")
    clips_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    outbox_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir.mkdir(parents=True, exist_ok=True)

    owns_engine = session_factory is None
    engine = None
    if session_factory is None:
        engine, session_factory = init_engine_and_session(cfg.resolved_database_url())

    event_bus = EventBus()
    pipeline_mgr = LivePipelineManager(
        config=cfg,
        session_factory=session_factory,
        config_path=cfg_file_path,
        detector_factory=detector_factory,
        event_bus=event_bus,
        incident_serializer=serialize_incident,
    )

    @asynccontextmanager
    async def lifespan(app_inst: FastAPI):
        with session_factory() as session:
            purge_expired_evidence(
                session,
                retention_days=cfg.evidence.retention_days,
                base_dir=cfg.project_root,
            )
        if autostart:
            pipeline_mgr.start()
        try:
            yield
        finally:
            pipeline_mgr.stop()
            if owns_engine and engine is not None:
                engine.dispose()

    app = FastAPI(title="LitterWatch V3", version="0.3.0", lifespan=lifespan)
    app.state.config = cfg
    app.state.session_factory = session_factory
    app.state.pipeline = pipeline_mgr
    app.state.event_bus = event_bus
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.mount("/media/clips", StaticFiles(directory=str(clips_dir)), name="clips")
    app.mount("/media/snapshots", StaticFiles(directory=str(snapshots_dir)), name="snapshots")

    def get_db():
        with session_factory() as session:
            yield session

    @app.get("/", response_class=HTMLResponse)
    def dashboard_page(request: Request):
        return templates.TemplateResponse(
            request=request,
            name="dashboard.html",
            context={
                "location_name": cfg.location_name,
                "retention_days": cfg.evidence.retention_days,
                "default_polygon": DEFAULT_HOTSPOT_POLYGON,
                "active_view": "dashboard",
            },
        )

    @app.get("/camera", response_class=HTMLResponse)
    def camera_page(request: Request):
        return templates.TemplateResponse(
            request=request,
            name="camera.html",
            context={
                "location_name": cfg.location_name,
                "retention_days": cfg.evidence.retention_days,
                "default_polygon": DEFAULT_HOTSPOT_POLYGON,
                "active_view": "camera",
            },
        )

    @app.get("/api/health")
    def health():
        db_url = cfg.resolved_database_url()
        backend = "postgresql" if db_url.startswith("postgresql") else "sqlite"
        return {
            "status": "ok",
            "version": "0.3.0",
            "location_name": cfg.location_name,
            "database_backend": backend,
            "retention_days": cfg.evidence.retention_days,
            "dry_run": cfg.alerts.dry_run,
            "pipeline": pipeline_mgr.status(),
            "vision": pipeline_mgr.get_vision_config(),
            "polygon": cfg.rules.hotspot_polygon,
        }

    @app.get("/api/database/info")
    def database_info(db: Session = Depends(get_db)):
        db_url = cfg.resolved_database_url()
        backend = "postgresql" if db_url.startswith("postgresql") else "sqlite"
        db_file = resolve_sqlite_file_path(db_url)
        size_bytes = 0
        if db_file is not None and db_file.exists():
            size_bytes += db_file.stat().st_size
            wal_file = Path(f"{db_file}-wal")
            if wal_file.exists():
                size_bytes += wal_file.stat().st_size

        all_inc = db.query(Incident.status).all()
        counts = {
            "incidents": len(all_inc),
            "pending": sum(1 for (s,) in all_inc if s == "pending"),
            "confirmed": sum(1 for (s,) in all_inc if s == "confirmed"),
            "false_alarm": sum(1 for (s,) in all_inc if s == "false_alarm"),
            "outbox": db.query(AlertOutbox).count(),
        }
        return {
            "backend": backend,
            "db_file_path": str(db_file) if db_file is not None else None,
            "db_size_bytes": size_bytes,
            "clips_dir": str(clips_dir),
            "snapshots_dir": str(snapshots_dir),
            "outbox_dir": str(outbox_dir),
            "media_files": {
                "clips": _count_files(clips_dir),
                "snapshots": _count_files(snapshots_dir),
                "outbox": _count_files(outbox_dir),
            },
            "counts": counts,
        }

    @app.get("/api/database/backup.db")
    def download_sqlite_backup():
        db_url = cfg.resolved_database_url()
        if resolve_sqlite_file_path(db_url) is None:
            raise HTTPException(
                status_code=400,
                detail="Hot file backup is only supported for file-backed SQLite databases",
            )
        stamp = utc_now().strftime("%Y%m%d_%H%M%S")
        with tempfile.TemporaryDirectory(prefix="lwv3_bkp_") as tmp_dir:
            tmp_file = Path(tmp_dir) / f"litterwatch_v3_backup_{stamp}.db"
            create_sqlite_hot_backup(db_url, tmp_file)
            payload = tmp_file.read_bytes()
        return Response(
            content=payload,
            media_type="application/vnd.sqlite3",
            headers={
                "Content-Disposition": f'attachment; filename="litterwatch_v3_backup_{stamp}.db"'
            },
        )

    @app.post("/api/database/clear")
    def clear_database_table(payload: ClearDatabaseRequest, db: Session = Depends(get_db)):
        if payload.target == "incidents":
            res = clear_incidents(
                db,
                status_filter=payload.status_filter,
                delete_media=payload.delete_media,
                base_dir=cfg.project_root,
                outbox_dir=outbox_dir,
            )
            event_bus.publish("incident_deleted", {"ids": res["ids"], "cleared": True})
            return res

        deleted_outbox = db.query(AlertOutbox).delete()
        db.commit()
        deleted_files = 0
        if payload.delete_media and outbox_dir.exists():
            for p in outbox_dir.iterdir():
                if p.is_file() and p.name != ".gitkeep":
                    try:
                        p.unlink()
                        deleted_files += 1
                    except OSError:
                        pass
        event_bus.publish("outbox_updated", {"cleared": True})
        return {"deleted_outbox": deleted_outbox, "deleted_files": deleted_files}

    @app.get("/api/events")
    async def sse_events(
        request: Request,
        once: bool = Query(default=False),
        last_seq: Optional[int] = Query(default=None),
    ):
        start_seq = event_bus.current_seq if last_seq is None else last_seq

        async def _stream():
            seq = start_seq
            yield _format_sse(
                "connected",
                {
                    "seq": seq,
                    "pipeline": pipeline_mgr.status(),
                    "polygon": cfg.rules.hotspot_polygon,
                    "vision": pipeline_mgr.get_vision_config(),
                },
            )
            if once:
                _, buffered = event_bus.wait_for_events(seq, timeout_s=0.01)
                for item_seq, ev_type, payload in buffered:
                    yield _format_sse(ev_type, payload, seq=item_seq)
                return

            while True:
                if await request.is_disconnected():
                    break
                new_seq, items = await asyncio.to_thread(event_bus.wait_for_events, seq, 5.0)
                if items:
                    for item_seq, ev_type, payload in items:
                        yield _format_sse(ev_type, payload, seq=item_seq)
                    seq = new_seq
                else:
                    yield ": keepalive\n\n"

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/incidents")
    def list_incidents(
        status: Literal["all", "pending", "confirmed", "false_alarm"] = Query("all"),
        limit: int = Query(default=250, ge=1, le=2000),
        db: Session = Depends(get_db),
    ):
        q = db.query(Incident)
        if status != "all":
            q = q.filter(Incident.status == status)
        rows = q.order_by(Incident.created_at.desc(), Incident.id.desc()).limit(limit).all()
        return [serialize_incident(r) for r in rows]

    @app.get("/api/incidents/export.csv")
    def export_incidents_csv(db: Session = Depends(get_db)):
        rows = db.query(Incident).order_by(Incident.created_at.asc(), Incident.id.asc()).all()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "created_at",
                "location_name",
                "item_label",
                "confidence",
                "trigger_reason",
                "owner_track_id",
                "status",
                "reviewer_note",
                "reviewed_at",
                "alert_status",
                "media_purged",
            ]
        )
        for inc in rows:
            writer.writerow(
                [
                    inc.id,
                    inc.created_at.isoformat() if inc.created_at else "",
                    inc.location_name,
                    inc.item_label,
                    f"{inc.confidence:.3f}",
                    inc.trigger_reason,
                    inc.owner_track_id or "",
                    inc.status,
                    inc.reviewer_note or "",
                    inc.reviewed_at.isoformat() if inc.reviewed_at else "",
                    inc.alert_status,
                    str(bool(inc.media_purged)).lower(),
                ]
            )
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="litterwatch_v3_incidents.csv"'},
        )

    @app.get("/api/incidents/export.json")
    def export_incidents_json(db: Session = Depends(get_db)):
        rows = db.query(Incident).order_by(Incident.created_at.asc(), Incident.id.asc()).all()
        payload = json.dumps([serialize_incident(r) for r in rows], indent=2)
        return Response(
            content=payload,
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="litterwatch_v3_incidents.json"'},
        )

    @app.post("/api/incidents/bulk-delete")
    def bulk_delete_incidents(payload: BulkDeleteRequest, db: Session = Depends(get_db)):
        res = delete_incidents(
            db,
            payload.ids,
            delete_media=payload.delete_media,
            base_dir=cfg.project_root,
            outbox_dir=outbox_dir,
        )
        if res["ids"]:
            event_bus.publish("incident_deleted", {"ids": res["ids"]})
        return res

    @app.post("/api/incidents/bulk-update")
    def bulk_update_incidents(payload: BulkUpdateRequest, db: Session = Depends(get_db)):
        clean_ids = sorted({int(i) for i in payload.ids if int(i) > 0})
        rows = db.query(Incident).filter(Incident.id.in_(clean_ids)).all()
        now = utc_now()
        for inc in rows:
            inc.status = payload.status
            inc.reviewed_at = None if payload.status == "pending" else now
            if payload.reviewer_note is not None:
                inc.reviewer_note = payload.reviewer_note.strip()
        if rows:
            db.commit()
            event_bus.publish("incident_updated", {"ids": [r.id for r in rows], "bulk": True})
        return {"updated_incidents": len(rows), "ids": [r.id for r in rows]}

    @app.get("/api/incidents/{incident_id}")
    def get_incident(incident_id: int, db: Session = Depends(get_db)):
        inc = db.get(Incident, incident_id)
        if inc is None:
            raise HTTPException(status_code=404, detail="Incident not found")
        return serialize_incident(inc)

    @app.patch("/api/incidents/{incident_id}")
    def update_incident_fields(
        incident_id: int,
        payload: IncidentUpdateRequest,
        db: Session = Depends(get_db),
    ):
        inc = db.get(Incident, incident_id)
        if inc is None:
            raise HTTPException(status_code=404, detail="Incident not found")

        if payload.location_name is not None:
            inc.location_name = payload.location_name.strip()
        if payload.item_label is not None:
            inc.item_label = payload.item_label.strip()
        if payload.confidence is not None:
            inc.confidence = float(payload.confidence)
        if payload.trigger_reason is not None:
            inc.trigger_reason = payload.trigger_reason.strip()
        if payload.owner_track_id is not None:
            cleaned_owner = payload.owner_track_id.strip()
            inc.owner_track_id = cleaned_owner or None
        if payload.reviewer_note is not None:
            inc.reviewer_note = payload.reviewer_note.strip()
        if payload.status is not None:
            inc.status = payload.status
            inc.reviewed_at = None if payload.status == "pending" else utc_now()

        db.commit()
        db.refresh(inc)
        serialized = serialize_incident(inc)
        event_bus.publish("incident_updated", serialized)
        return serialized

    @app.delete("/api/incidents/{incident_id}")
    def remove_incident(
        incident_id: int,
        delete_media: bool = Query(default=True),
        db: Session = Depends(get_db),
    ):
        inc = db.get(Incident, incident_id)
        if inc is None:
            raise HTTPException(status_code=404, detail="Incident not found")
        res = delete_incidents(
            db,
            [incident_id],
            delete_media=delete_media,
            base_dir=cfg.project_root,
            outbox_dir=outbox_dir,
        )
        event_bus.publish("incident_deleted", {"ids": [incident_id]})
        return {"id": incident_id, **res}

    @app.post("/api/incidents/{incident_id}/review")
    def review_incident(
        incident_id: int,
        payload: ReviewRequest,
        db: Session = Depends(get_db),
    ):
        inc = db.get(Incident, incident_id)
        if inc is None:
            raise HTTPException(status_code=404, detail="Incident not found")
        inc.status = payload.status
        inc.reviewer_note = payload.reviewer_note.strip()
        inc.reviewed_at = utc_now()
        db.commit()
        db.refresh(inc)
        serialized = serialize_incident(inc)
        event_bus.publish("incident_updated", serialized)
        return serialized

    @app.get("/api/stats/weekly")
    def weekly_stats(db: Session = Depends(get_db)):
        rows = db.query(Incident).order_by(Incident.created_at.asc()).all()
        summary = {"total": 0, "pending": 0, "confirmed": 0, "false_alarm": 0}
        buckets: dict[str, dict[str, int]] = defaultdict(
            lambda: {"total": 0, "pending": 0, "confirmed": 0, "false_alarm": 0}
        )
        for inc in rows:
            summary["total"] += 1
            if inc.status in summary:
                summary[inc.status] += 1
            iso_year, iso_week, _ = inc.created_at.isocalendar()
            key = f"{iso_year}-W{iso_week:02d}"
            buckets[key]["total"] += 1
            if inc.status in buckets[key]:
                buckets[key][inc.status] += 1

        weeks = [{"week": k, **buckets[k]} for k in sorted(buckets.keys())]
        return {"summary": summary, "weeks": weeks}

    @app.get("/api/config/zone")
    def get_zone():
        return {
            "polygon": cfg.rules.hotspot_polygon,
            "default_polygon": DEFAULT_HOTSPOT_POLYGON,
            "location_name": cfg.location_name,
        }

    @app.put("/api/config/zone")
    def update_zone(payload: ZoneUpdateRequest):
        try:
            RuleConfig(hotspot_polygon=payload.polygon)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        saved = pipeline_mgr.update_zone(payload.polygon, persist=True)
        return {"polygon": saved}

    @app.get("/api/config/vision")
    def get_vision_config():
        return pipeline_mgr.get_vision_config()

    @app.put("/api/config/vision")
    def update_vision_config(payload: VisionConfigPatchRequest):
        patch = payload.model_dump(exclude_none=True)
        return pipeline_mgr.update_vision_config(patch, persist=True)

    @app.post("/api/video/upload")
    async def upload_video_clip(file: UploadFile = File(...)):
        orig_name = Path(file.filename or "clip.mp4").name
        ext = Path(orig_name).suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video format '{ext}'. Use MP4, MOV, AVI, MKV, or WebM.",
            )
        safe_stem = _SAFE_FILENAME_RE.sub("_", Path(orig_name).stem).strip("._") or "clip"
        stamp = utc_now().strftime("%Y%m%d_%H%M%S")
        dest_name = f"{stamp}_{safe_stem}{ext}"
        dest_path = uploads_dir / dest_name
        max_upload_bytes = 512 * 1024 * 1024
        total_bytes = 0
        try:
            with dest_path.open("wb") as out_fp:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_upload_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail="Uploaded video exceeds 512 MB limit.",
                        )
                    out_fp.write(chunk)
            if total_bytes == 0:
                raise HTTPException(status_code=400, detail="Uploaded video file is empty")
        except Exception:
            if dest_path.exists():
                try:
                    dest_path.unlink()
                except OSError:
                    pass
            raise
        finally:
            await file.close()
        rel_source = f"data/uploads/{dest_name}"
        return {"source": rel_source, "filename": orig_name, "bytes": total_bytes}

    @app.get("/api/clips/samples")
    def list_sample_clips():
        scan_groups = [
            ("Generated Scenarios", cfg.resolve_path("data/test_clips/generated")),
            ("Real CCTV Benchmarks", cfg.resolve_path("data/test_clips/real_cctv")),
            ("Uploaded Clips", uploads_dir),
        ]
        samples: list[dict[str, str]] = []
        for group_label, folder in scan_groups:
            if not folder.exists() or not folder.is_dir():
                continue
            for path in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
                if not path.is_file() or path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
                    continue
                try:
                    rel_src = path.relative_to(cfg.project_root).as_posix()
                except ValueError:
                    rel_src = str(path)
                human_label = _KNOWN_SAMPLE_LABELS.get(path.name)
                if not human_label:
                    cleaned = re.sub(r"[_-]+", " ", path.stem).strip()
                    human_label = cleaned[:1].upper() + cleaned[1:] if cleaned else path.name
                samples.append(
                    {
                        "source": rel_src,
                        "label": human_label,
                        "group": group_label,
                        "filename": path.name,
                    }
                )
        return {"samples": samples}

    @app.get("/api/stream/snapshot")
    def stream_snapshot():
        jpeg = pipeline_mgr.get_raw_snapshot_jpeg()
        return Response(content=jpeg, media_type="image/jpeg")

    @app.get("/api/stream/mjpeg")
    async def stream_mjpeg(
        request: Request,
        max_frames: Optional[int] = Query(default=None, ge=1, le=500),
        hide_zone: bool = Query(default=False),
    ):
        async def _frame_gen():
            sent = 0
            while max_frames is None or sent < max_frames:
                if await request.is_disconnected():
                    break
                jpeg = await asyncio.to_thread(pipeline_mgr.get_latest_jpeg, hide_zone)
                if jpeg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    )
                sent += 1
                if max_frames is not None and sent >= max_frames:
                    break
                await asyncio.sleep(0.065)

        return StreamingResponse(
            _frame_gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/api/cameras")
    def get_cameras():
        cameras = list_cameras()
        return {
            "cameras": cameras,
            "current_source": pipeline_mgr.status()["source"],
            "recommended_source": pick_default_camera_id(cameras),
        }

    @app.post("/api/pipeline/start")
    def start_pipeline(payload: Optional[PipelineStartRequest] = None):
        req = payload or PipelineStartRequest()
        validated_source: Optional[str] = None
        if req.source is not None and req.source.strip() != "":
            try:
                validated_source = validate_video_source(req.source, cfg)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return pipeline_mgr.start(
            source=validated_source,
            clahe_low_light=req.clahe_low_light,
            loop_video=req.loop_video,
        )

    @app.post("/api/pipeline/stop")
    def stop_pipeline():
        return pipeline_mgr.stop()

    @app.post("/api/pipeline/recalibrate")
    def recalibrate_pipeline():
        return pipeline_mgr.recalibrate_background()

    @app.get("/api/outbox")
    def list_outbox(
        limit: int = Query(default=250, ge=1, le=2000),
        db: Session = Depends(get_db),
    ):
        rows = (
            db.query(AlertOutbox)
            .order_by(AlertOutbox.created_at.desc(), AlertOutbox.id.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "incident_id": r.incident_id,
                "recipient": r.recipient,
                "subject": r.subject,
                "status": r.status,
                "attempts": r.attempts,
                "last_error": r.last_error,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "sent_at": r.sent_at.isoformat() if r.sent_at else None,
            }
            for r in rows
        ]

    @app.delete("/api/outbox/{outbox_id}")
    def remove_outbox_entry(outbox_id: int, db: Session = Depends(get_db)):
        row = db.get(AlertOutbox, outbox_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Outbox entry not found")
        db.delete(row)
        db.commit()
        event_bus.publish("outbox_updated", {"deleted_id": outbox_id})
        return {"id": outbox_id, "deleted": 1}

    @app.post("/api/maintenance/purge-pdpa")
    def trigger_pdpa_purge(db: Session = Depends(get_db)):
        result = purge_expired_evidence(
            db,
            retention_days=cfg.evidence.retention_days,
            base_dir=cfg.project_root,
        )
        event_bus.publish("pdpa_purged", result)
        return result

    return app


def get_default_app() -> FastAPI:
    """Factory entrypoint for `uvicorn --factory litterwatch_v3.web.app:get_default_app`."""
    return create_app()
