"""CLI utility for inspecting, editing, backing up, exporting, and deleting LitterWatch V3 database records."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from litterwatch_v3.config import load_config  # noqa: E402
from litterwatch_v3.models import (  # noqa: E402
    AlertOutbox,
    Incident,
    clear_incidents,
    create_sqlite_hot_backup,
    delete_incidents,
    init_engine_and_session,
    resolve_sqlite_file_path,
    utc_now,
)
from litterwatch_v3.web.app import serialize_incident  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect, edit, export, backup, or delete records in the LitterWatch V3 database."
    )
    parser.add_argument("--config", type=str, default=None, help="Optional path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Show database file path, size, and record counts")

    p_list = sub.add_parser("list", help="List incident records in a formatted table")
    p_list.add_argument(
        "--status",
        choices=("all", "pending", "confirmed", "false_alarm"),
        default="all",
        help="Filter incidents by status",
    )
    p_list.add_argument("--limit", type=int, default=50, help="Maximum rows to display")

    p_edit = sub.add_parser("edit", help="Edit fields of an existing incident by ID")
    p_edit.add_argument("id", type=int, help="Incident ID to modify")
    p_edit.add_argument(
        "--status",
        choices=("pending", "confirmed", "false_alarm"),
        default=None,
        help="New verification status",
    )
    p_edit.add_argument("--label", type=str, default=None, help="New item_label")
    p_edit.add_argument("--location", type=str, default=None, help="New location_name")
    p_edit.add_argument("--note", type=str, default=None, help="New reviewer_note")

    p_del = sub.add_parser("delete", help="Delete one or more incident IDs")
    p_del.add_argument("ids", type=int, nargs="+", help="Incident ID(s) to delete")
    p_del.add_argument(
        "--keep-media",
        action="store_true",
        help="Keep .mp4 clip and .jpg snapshot files on disk instead of deleting them",
    )

    p_clear = sub.add_parser("clear", help="Clear records from incidents or alert_outbox")
    p_clear.add_argument(
        "--target",
        choices=("incidents", "outbox"),
        default="incidents",
        help="Table to clear",
    )
    p_clear.add_argument(
        "--status",
        choices=("all", "pending", "confirmed", "false_alarm"),
        default="all",
        help="Status filter when clearing incidents",
    )
    p_clear.add_argument(
        "--keep-media",
        action="store_true",
        help="Keep media files on disk",
    )
    p_clear.add_argument(
        "--yes",
        action="store_true",
        required=True,
        help="Confirm permanent deletion",
    )

    p_bkp = sub.add_parser("backup", help="Create a hot backup of the SQLite .db file")
    p_bkp.add_argument("--out", type=str, required=True, help="Output backup .db path")

    p_exp = sub.add_parser("export", help="Export all incidents to .csv or .json")
    p_exp.add_argument("--out", type=str, required=True, help="Output .csv or .json path")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    db_url = cfg.resolved_database_url()
    outbox_dir = cfg.resolve_path(cfg.alerts.outbox_dir)
    clips_dir = cfg.resolve_path(cfg.evidence.clips_dir)
    snaps_dir = cfg.resolve_path(cfg.evidence.snapshots_dir)

    engine, session_factory = init_engine_and_session(db_url)
    try:
        if args.command == "info":
            db_file = resolve_sqlite_file_path(db_url)
            size_bytes = 0
            if db_file and db_file.exists():
                size_bytes = db_file.stat().st_size
                wal = Path(f"{db_file}-wal")
                if wal.exists():
                    size_bytes += wal.stat().st_size
            with session_factory() as session:
                statuses = [r[0] for r in session.query(Incident.status).all()]
                out_cnt = session.query(AlertOutbox).count()
            print(f"Database URL : {db_url}")
            print(f"SQLite File  : {db_file if db_file else '(PostgreSQL / in-memory)'}")
            print(f"File Size    : {size_bytes:,} bytes")
            print(f"Clips Dir    : {clips_dir}")
            print(f"Snapshots Dir: {snaps_dir}")
            print(
                f"Incidents    : {len(statuses)} total "
                f"(pending={statuses.count('pending')}, "
                f"confirmed={statuses.count('confirmed')}, "
                f"false_alarm={statuses.count('false_alarm')})"
            )
            print(f"Alert Outbox : {out_cnt} row(s)")
            return 0

        if args.command == "list":
            with session_factory() as session:
                q = session.query(Incident)
                if args.status != "all":
                    q = q.filter(Incident.status == args.status)
                rows = (
                    q.order_by(Incident.created_at.desc(), Incident.id.desc())
                    .limit(max(1, args.limit))
                    .all()
                )
            if not rows:
                print("No incidents found.")
                return 0
            header = f"{'ID':>4}  {'UTC Timestamp':<19}  {'Status':<11}  {'Item':<16}  {'Conf':>5}  {'Location':<24}  Note"
            print(header)
            print("-" * len(header))
            for r in rows:
                ts = r.created_at.strftime("%Y-%m-%d %H:%M:%S") if r.created_at else "-"
                print(
                    f"{r.id:>4}  {ts:<19}  {r.status:<11}  {r.item_label[:16]:<16}  "
                    f"{r.confidence * 100:>4.0f}%  {r.location_name[:24]:<24}  {r.reviewer_note or ''}"
                )
            return 0

        if args.command == "edit":
            with session_factory() as session:
                inc = session.get(Incident, args.id)
                if inc is None:
                    print(f"Error: Incident #{args.id} not found.", file=sys.stderr)
                    return 1
                if args.status is not None:
                    inc.status = args.status
                    inc.reviewed_at = None if args.status == "pending" else utc_now()
                if args.label is not None:
                    inc.item_label = args.label.strip()
                if args.location is not None:
                    inc.location_name = args.location.strip()
                if args.note is not None:
                    inc.reviewer_note = args.note.strip()
                session.commit()
                print(
                    f"Updated incident #{inc.id}: status={inc.status}, "
                    f"item={inc.item_label}, location={inc.location_name}"
                )
            return 0

        if args.command == "delete":
            with session_factory() as session:
                res = delete_incidents(
                    session,
                    args.ids,
                    delete_media=not args.keep_media,
                    base_dir=cfg.project_root,
                    outbox_dir=outbox_dir,
                )
            print(
                f"Deleted {res['deleted_incidents']} incident(s) {res['ids']} "
                f"and {res['deleted_files']} media file(s)."
            )
            return 0

        if args.command == "clear":
            with session_factory() as session:
                if args.target == "incidents":
                    res = clear_incidents(
                        session,
                        status_filter=args.status,
                        delete_media=not args.keep_media,
                        base_dir=cfg.project_root,
                        outbox_dir=outbox_dir,
                    )
                    print(
                        f"Cleared {res['deleted_incidents']} incident(s) "
                        f"and {res['deleted_files']} media file(s)."
                    )
                else:
                    cnt = session.query(AlertOutbox).delete()
                    session.commit()
                    deleted_files = 0
                    if not args.keep_media and outbox_dir.exists():
                        for p in outbox_dir.iterdir():
                            if p.is_file() and p.name != ".gitkeep":
                                try:
                                    p.unlink()
                                    deleted_files += 1
                                except OSError:
                                    pass
                    print(f"Cleared {cnt} alert_outbox record(s) and {deleted_files} outbox file(s).")
            return 0

        if args.command == "backup":
            dest = Path(args.out).resolve()
            create_sqlite_hot_backup(db_url, dest)
            print(f"Saved hot SQLite backup to: {dest} ({dest.stat().st_size:,} bytes)")
            return 0

        if args.command == "export":
            out_path = Path(args.out).resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with session_factory() as session:
                rows = session.query(Incident).order_by(Incident.id.asc()).all()
                if out_path.suffix.lower() == ".json":
                    out_path.write_text(
                        json.dumps([serialize_incident(r) for r in rows], indent=2),
                        encoding="utf-8",
                    )
                else:
                    with out_path.open("w", encoding="utf-8", newline="") as f:
                        writer = csv.writer(f)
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
            print(f"Exported {len(rows)} incident(s) to: {out_path}")
            return 0

    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    sys.exit(main())
