"""Tests for LitterWatch V3 Database Manager REST APIs, media cleanup, hot backup, and CLI tool."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from litterwatch_v3.models import AlertOutbox, Incident, init_engine_and_session, utc_now
from litterwatch_v3.web.app import create_app

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import manage_db  # noqa: E402


def test_v3_database_crud_bulk_delete_media_cleanup_and_backup(temp_db, tmp_path: Path):
    cfg, session_factory = temp_db
    clips_dir = cfg.resolve_path(cfg.evidence.clips_dir)
    snaps_dir = cfg.resolve_path(cfg.evidence.snapshots_dir)
    outbox_dir = cfg.resolve_path(cfg.alerts.outbox_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)
    snaps_dir.mkdir(parents=True, exist_ok=True)
    outbox_dir.mkdir(parents=True, exist_ok=True)

    # Create real dummy media files on disk for Incident 1 & 2
    snap1 = snaps_dir / "inc1.jpg"
    raw1 = snaps_dir / "inc1_raw.jpg"
    clip1 = clips_dir / "inc1.mp4"
    snap2 = snaps_dir / "inc2.jpg"
    snap3 = snaps_dir / "inc3.jpg"
    for p in (snap1, raw1, clip1, snap2, snap3):
        p.write_bytes(b"test-media-bytes")

    with session_factory() as session:
        inc1 = Incident(
            created_at=utc_now(),
            location_name="Block A Lobby",
            item_label="bottle",
            confidence=0.91,
            trigger_reason="held_and_dropped",
            owner_track_id="p:1",
            snapshot_path=str(snap1),
            raw_snapshot_path=str(raw1),
            clip_path=str(clip1),
            clip_ready=True,
            status="pending",
        )
        inc2 = Incident(
            created_at=utc_now(),
            location_name="Block B Stairwell",
            item_label="cloth",
            confidence=0.88,
            trigger_reason="person_footprint_drop",
            owner_track_id="p:2",
            snapshot_path=str(snap2),
            status="false_alarm",
        )
        inc3 = Incident(
            created_at=utc_now(),
            location_name="Block C Lift",
            item_label="cup",
            confidence=0.83,
            trigger_reason="held_and_dropped",
            snapshot_path=str(snap3),
            status="pending",
        )
        session.add_all([inc1, inc2, inc3])
        session.commit()
        session.refresh(inc1)
        id1, id2, id3 = inc1.id, inc2.id, inc3.id

        out1_html = outbox_dir / f"20261201_120000_incident_{id1}.html"
        out1_html.write_text("<p>alert</p>", encoding="utf-8")

        ob1 = AlertOutbox(
            incident_id=id1,
            recipient="jmb@example.local",
            subject="Alert 1",
            body_html="<p>1</p>",
            status="dry_run",
            attempts=1,
        )
        ob3 = AlertOutbox(
            incident_id=id3,
            recipient="jmb@example.local",
            subject="Alert 3",
            body_html="<p>3</p>",
            status="dry_run",
            attempts=1,
        )
        session.add_all([ob1, ob3])
        session.commit()
        session.refresh(ob3)
        ob3_id = ob3.id

    app = create_app(
        config_path=cfg.project_root / "config.yaml",
        config=cfg,
        session_factory=session_factory,
    )
    with TestClient(app) as client:
        # 1. Dashboard renders Database Manager tab
        r_dash = client.get("/")
        assert r_dash.status_code == 200
        assert "Database manager" in r_dash.text
        assert "dbIncidentsBody" in r_dash.text

        # 2. Database info endpoint
        r_info = client.get("/api/database/info")
        assert r_info.status_code == 200
        info = r_info.json()
        assert info["backend"] == "sqlite"
        assert info["counts"]["incidents"] == 3
        assert info["counts"]["outbox"] == 2
        assert info["db_size_bytes"] > 0

        # 3. Inline PATCH edit
        r_patch = client.patch(
            f"/api/incidents/{id1}",
            json={
                "item_label": "plastic bottle",
                "location_name": "Desa Mentari Block A",
                "status": "confirmed",
                "reviewer_note": "Verified via V3 DB editor",
            },
        )
        assert r_patch.status_code == 200
        patched = r_patch.json()
        assert patched["item_label"] == "plastic bottle"
        assert patched["location_name"] == "Desa Mentari Block A"
        assert patched["status"] == "confirmed"
        assert patched["reviewed_at"] is not None

        # Reject whitespace-only item_label / location_name
        r_blank = client.patch(f"/api/incidents/{id1}", json={"item_label": "   "})
        assert r_blank.status_code == 422

        # 4. Hot SQLite .db backup download is a valid SQLite database
        r_bkp = client.get("/api/database/backup.db")
        assert r_bkp.status_code == 200
        bkp_file = tmp_path / "downloaded_backup.db"
        bkp_file.write_bytes(r_bkp.content)
        conn = sqlite3.connect(str(bkp_file))
        try:
            cnt = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
            assert cnt == 3
        finally:
            conn.close()

        # 5. JSON export
        r_json = client.get("/api/incidents/export.json")
        assert r_json.status_code == 200
        assert len(r_json.json()) == 3

        # 6. Single incident DELETE removes DB row, cascaded outbox row, AND media files
        r_del1 = client.delete(f"/api/incidents/{id1}?delete_media=true")
        assert r_del1.status_code == 200
        assert r_del1.json()["deleted_incidents"] == 1
        assert not snap1.exists()
        assert not raw1.exists()
        assert not clip1.exists()
        assert not out1_html.exists()
        assert client.get(f"/api/incidents/{id1}").status_code == 404

        # 7. Bulk status update & single outbox delete
        r_bupd = client.post(
            "/api/incidents/bulk-update",
            json={"ids": [id3], "status": "confirmed", "reviewer_note": "Batch confirmed"},
        )
        assert r_bupd.status_code == 200
        assert r_bupd.json()["updated_incidents"] == 1

        r_ob_del = client.delete(f"/api/outbox/{ob3_id}")
        assert r_ob_del.status_code == 200

        # 8. Bulk delete id2
        r_bdel = client.post(
            "/api/incidents/bulk-delete",
            json={"ids": [id2], "delete_media": True},
        )
        assert r_bdel.status_code == 200
        assert r_bdel.json()["deleted_incidents"] == 1
        assert not snap2.exists()

        # 9. SSE stream includes incident_deleted
        r_sse = client.get("/api/events?once=1&last_seq=0")
        assert r_sse.status_code == 200
        assert "event: incident_deleted" in r_sse.text

        # 10. Clear remaining incidents
        r_clr = client.post(
            "/api/database/clear",
            json={"target": "incidents", "status_filter": "all", "delete_media": True},
        )
        assert r_clr.status_code == 200
        assert r_clr.json()["deleted_incidents"] == 1
        assert not snap3.exists()
        assert client.get("/api/database/info").json()["counts"]["incidents"] == 0


def test_manage_db_cli_commands(temp_app_config, tmp_path: Path, capsys):
    cfg, cfg_path = temp_app_config
    engine, session_factory = init_engine_and_session(cfg.resolved_database_url())
    try:
        with session_factory() as session:
            inc = Incident(
                created_at=utc_now(),
                location_name="CLI Test Spot",
                item_label="wrapper",
                confidence=0.85,
                trigger_reason="person_footprint_drop",
                status="pending",
            )
            session.add(inc)
            session.commit()
            inc_id = inc.id
    finally:
        engine.dispose()

    assert manage_db.main(["--config", str(cfg_path), "info"]) == 0
    assert manage_db.main(["--config", str(cfg_path), "list"]) == 0
    out_text = capsys.readouterr().out
    assert "CLI Test Spot" in out_text

    assert (
        manage_db.main(
            [
                "--config",
                str(cfg_path),
                "edit",
                str(inc_id),
                "--status",
                "confirmed",
                "--label",
                "plastic wrapper",
                "--note",
                "Edited from CLI",
            ]
        )
        == 0
    )

    exp_json = tmp_path / "cli_export.json"
    bkp_db = tmp_path / "cli_backup.db"
    assert manage_db.main(["--config", str(cfg_path), "export", "--out", str(exp_json)]) == 0
    assert exp_json.exists()
    assert manage_db.main(["--config", str(cfg_path), "backup", "--out", str(bkp_db)]) == 0
    assert bkp_db.exists()

    ob_artifact = cfg.resolve_path(cfg.alerts.outbox_dir) / "sample_outbox.html"
    ob_artifact.parent.mkdir(parents=True, exist_ok=True)
    ob_artifact.write_text("<p>outbox</p>", encoding="utf-8")
    assert manage_db.main(["--config", str(cfg_path), "clear", "--target", "outbox", "--yes"]) == 0
    assert not ob_artifact.exists()

    assert manage_db.main(["--config", str(cfg_path), "delete", str(inc_id)]) == 0
    assert manage_db.main(["--config", str(cfg_path), "clear", "--yes"]) == 0
