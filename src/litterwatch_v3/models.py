"""SQLAlchemy database models, engine initialization, CRUD/deletion helpers, and PDPA purge."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)
from sqlalchemy.types import TypeDecorator


def utc_now() -> datetime:
    """Return current UTC datetime with timezone info."""
    return datetime.now(timezone.utc)


class UTCDateTime(TypeDecorator):
    """Store datetimes as UTC naive in SQLite/Postgres and return timezone-aware UTC."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: Optional[datetime], dialect) -> Optional[datetime]:
        if value is None:
            return None
        if value.tzinfo is None:
            return value
        return value.astimezone(timezone.utc).replace(tzinfo=None)

    def process_result_value(self, value: Optional[datetime], dialect) -> Optional[datetime]:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class Base(DeclarativeBase):
    pass


class Incident(Base):
    __tablename__ = "incidents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now, index=True)
    location_name: Mapped[str] = mapped_column(String(128), default="Desa Mentari Hotspot 1")
    item_label: Mapped[str] = mapped_column(String(64))
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    trigger_reason: Mapped[str] = mapped_column(String(32), default="held_and_dropped")
    track_id: Mapped[str] = mapped_column(String(64), default="")
    owner_track_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    snapshot_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    raw_snapshot_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    clip_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    clip_ready: Mapped[bool] = mapped_column(Boolean, default=False)

    status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    reviewer_note: Mapped[str] = mapped_column(Text, default="")
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime, nullable=True)

    alert_status: Mapped[str] = mapped_column(String(32), default="pending")
    media_purged: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    purged_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime, nullable=True)

    outbox_entries: Mapped[list["AlertOutbox"]] = relationship(
        "AlertOutbox", back_populates="incident", cascade="all, delete-orphan"
    )


class AlertOutbox(Base):
    __tablename__ = "alert_outbox"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    incident_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("incidents.id", ondelete="CASCADE"), index=True
    )
    recipient: Mapped[str] = mapped_column(String(256), default="")
    subject: Mapped[str] = mapped_column(String(256))
    body_html: Mapped[str] = mapped_column(Text)
    snapshot_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="queued", index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now)
    sent_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime, nullable=True)

    incident: Mapped[Incident] = relationship("Incident", back_populates="outbox_entries")


def resolve_sqlite_file_path(database_url: str) -> Optional[Path]:
    """Return resolved Path for file-backed SQLite URLs, or None for memory/PostgreSQL."""
    if not database_url.startswith("sqlite:///"):
        return None
    raw = database_url[len("sqlite:///") :]
    if not raw or raw == ":memory:":
        return None
    return Path(raw).resolve()


def init_engine_and_session(database_url: str) -> tuple[Engine, sessionmaker[Session]]:
    """Initialize SQLAlchemy engine, enable SQLite WAL if applicable, and create tables."""
    is_sqlite = database_url.startswith("sqlite")
    connect_args = {"check_same_thread": False} if is_sqlite else {}
    if is_sqlite and database_url != "sqlite:///:memory:":
        db_file = Path(database_url[len("sqlite:///") :])
        db_file.parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(database_url, connect_args=connect_args, future=True)

    if is_sqlite:
        is_memory = database_url == "sqlite:///:memory:"

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            if not is_memory:
                cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.close()

    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    return engine, session_factory


def _unlink_incident_media_files(
    inc: Incident,
    base_dir: Optional[Path] = None,
    outbox_dir: Optional[Path] = None,
) -> int:
    """Remove clip, snapshots, and dry-run outbox artifacts for a single Incident."""
    deleted_files = 0
    seen: set[Path] = set()
    for attr in ("snapshot_path", "raw_snapshot_path", "clip_path"):
        raw_path = getattr(inc, attr)
        if not raw_path:
            continue
        p = Path(raw_path)
        if not p.is_absolute() and base_dir is not None:
            p = (base_dir / p).resolve()
        if p in seen:
            continue
        seen.add(p)
        if p.exists() and p.is_file():
            try:
                p.unlink()
                deleted_files += 1
            except OSError:
                pass

    if outbox_dir is not None and outbox_dir.exists() and outbox_dir.is_dir():
        for ext in ("html", "json"):
            for cand in outbox_dir.glob(f"*_incident_{inc.id}.{ext}"):
                if cand.is_file():
                    try:
                        cand.unlink()
                        deleted_files += 1
                    except OSError:
                        pass
    return deleted_files


def delete_incidents(
    session: Session,
    incident_ids: list[int],
    delete_media: bool = True,
    base_dir: Optional[Path] = None,
    outbox_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Delete specified Incident rows (cascading to AlertOutbox) and optional media files."""
    clean_ids = sorted({int(i) for i in incident_ids if int(i) > 0})
    if not clean_ids:
        return {"deleted_incidents": 0, "deleted_files": 0, "ids": []}

    rows = session.query(Incident).filter(Incident.id.in_(clean_ids)).all()
    if not rows:
        return {"deleted_incidents": 0, "deleted_files": 0, "ids": []}

    deleted_ids: list[int] = []
    deleted_files = 0
    for inc in rows:
        deleted_ids.append(inc.id)
        if delete_media:
            deleted_files += _unlink_incident_media_files(
                inc, base_dir=base_dir, outbox_dir=outbox_dir
            )
        session.delete(inc)

    session.commit()
    return {
        "deleted_incidents": len(deleted_ids),
        "deleted_files": deleted_files,
        "ids": deleted_ids,
    }


def clear_incidents(
    session: Session,
    status_filter: str = "all",
    delete_media: bool = True,
    base_dir: Optional[Path] = None,
    outbox_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Delete all incidents matching status_filter ('all', 'pending', 'confirmed', 'false_alarm')."""
    q = session.query(Incident.id)
    if status_filter != "all":
        q = q.filter(Incident.status == status_filter)
    ids = [r[0] for r in q.all()]
    return delete_incidents(
        session,
        ids,
        delete_media=delete_media,
        base_dir=base_dir,
        outbox_dir=outbox_dir,
    )


def create_sqlite_hot_backup(database_url: str, dest_path: Path) -> Path:
    """Create a consistent hot backup of a live SQLite database using sqlite3.backup()."""
    src_file = resolve_sqlite_file_path(database_url)
    if src_file is None or not src_file.exists():
        raise ValueError("Live SQLite database file is not available for file backup")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(str(src_file))
    dst_conn = sqlite3.connect(str(dest_path))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return dest_path


def purge_expired_evidence(
    session: Session,
    retention_days: int = 14,
    now: Optional[datetime] = None,
    base_dir: Optional[Path] = None,
) -> dict[str, int]:
    """Delete media files older than retention_days while preserving anonymized metadata."""
    current = now or utc_now()
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    cutoff = current - timedelta(days=retention_days)

    expired = (
        session.query(Incident)
        .filter(Incident.media_purged == False, Incident.created_at < cutoff)  # noqa: E712
        .all()
    )

    purged_incidents = 0
    deleted_files = 0
    for inc in expired:
        deleted_files += _unlink_incident_media_files(inc, base_dir=base_dir)
        inc.media_purged = True
        inc.purged_at = current
        inc.clip_ready = False
        purged_incidents += 1

    if purged_incidents:
        session.commit()
    return {"purged_incidents": purged_incidents, "deleted_files": deleted_files}
