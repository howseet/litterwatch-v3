"""Tests for unified V2 FastAPI routes (/, /camera), inline zone PUT, live vision PUT, upload & SSE."""

from __future__ import annotations

import csv
import io
from datetime import timedelta

from fastapi.testclient import TestClient

import litterwatch_v3.web.app as web_app_mod
from litterwatch_v3.config import load_config
from litterwatch_v3.models import Incident, utc_now
from litterwatch_v3.web.app import create_app


def test_unified_dashboard_camera_studio_and_sync_api(temp_db, monkeypatch):
    monkeypatch.setattr(
        web_app_mod,
        "list_cameras",
        lambda: [
            {
                "id": "0",
                "index": 0,
                "name": "Animaze Virtual Camera",
                "label": "Camera 0: Animaze Virtual Camera",
                "is_virtual": True,
                "backend": "dshow",
            },
            {
                "id": "1",
                "index": 1,
                "name": "Integrated Camera",
                "label": "Camera 1: Integrated Camera",
                "is_virtual": False,
                "backend": "dshow",
            },
        ],
    )
    cfg, session_factory = temp_db
    with session_factory() as session:
        old_inc = Incident(
            created_at=utc_now() - timedelta(days=20),
            location_name=cfg.location_name,
            item_label="bottle",
            confidence=0.91,
            trigger_reason="held_and_dropped",
            owner_track_id="p:1",
        )
        new_inc = Incident(
            created_at=utc_now(),
            location_name=cfg.location_name,
            item_label="cup",
            confidence=0.84,
            trigger_reason="person_footprint_drop",
            owner_track_id="p:2",
        )
        session.add_all([old_inc, new_inc])
        session.commit()
        new_id = new_inc.id

    app = create_app(
        config_path=cfg.project_root / "config.yaml",
        config=cfg,
        session_factory=session_factory,
    )
    with TestClient(app) as client:
        # Both views render cleanly
        r_dash = client.get("/")
        assert r_dash.status_code == 200
        assert "LitterWatch" in r_dash.text
        assert "dashZoneSvg" in r_dash.text

        r_cam = client.get("/camera")
        assert r_cam.status_code == 200
        assert "Camera studio" in r_cam.text
        assert "camZoneSvg" in r_cam.text
        assert "testingDrawer" in r_cam.text

        # Cameras, Sample Clips + Health
        r_cams = client.get("/api/cameras")
        assert r_cams.status_code == 200
        assert r_cams.json()["recommended_source"] == "1"

        r_samples = client.get("/api/clips/samples")
        assert r_samples.status_code == 200
        assert isinstance(r_samples.json()["samples"], list)

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["version"] == "0.3.0"

        # Inline zone PUT persists and publishes SSE zone_updated
        new_poly = [[0.12, 0.3], [0.88, 0.3], [0.9, 0.9], [0.1, 0.9]]
        r_put = client.put("/api/config/zone", json={"polygon": new_poly})
        assert r_put.status_code == 200
        assert load_config(cfg.project_root / "config.yaml").rules.hotspot_polygon == new_poly

        # Live vision PUT updates config and persists
        r_vis = client.put(
            "/api/config/vision",
            json={
                "require_walk_away": True,
                "stationary_seconds": 4.5,
                "conf_threshold": 0.35,
            },
        )
        assert r_vis.status_code == 200
        vdata = r_vis.json()
        assert vdata["require_walk_away"] is True
        assert vdata["stationary_seconds"] == 4.5
        reloaded = load_config(cfg.project_root / "config.yaml")
        assert reloaded.rules.require_walk_away is True
        assert reloaded.detection.conf_threshold == 0.35

        # SSE stream delivers buffered sync events with ?once=1&last_seq=0
        r_sse = client.get("/api/events?once=1&last_seq=0")
        assert r_sse.status_code == 200
        assert "event: connected" in r_sse.text
        assert "event: zone_updated" in r_sse.text
        assert "event: vision_config_updated" in r_sse.text

        # Video upload endpoint
        r_up = client.post(
            "/api/video/upload",
            files={"file": ("demo_clip.mp4", b"fake-mp4-bytes", "video/mp4")},
        )
        assert r_up.status_code == 200
        assert r_up.json()["source"].startswith("data/uploads/")

        r_bad_up = client.post(
            "/api/video/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert r_bad_up.status_code == 400

        # Review incident + stats + CSV + PDPA
        r_rev = client.post(
            f"/api/incidents/{new_id}/review",
            json={"status": "confirmed", "reviewer_note": "Confirmed in V2 test"},
        )
        assert r_rev.status_code == 200
        assert r_rev.json()["status"] == "confirmed"

        r_stats = client.get("/api/stats/weekly")
        assert r_stats.status_code == 200
        assert r_stats.json()["summary"]["confirmed"] == 1

        r_csv = client.get("/api/incidents/export.csv")
        assert r_csv.status_code == 200
        rows = list(csv.reader(io.StringIO(r_csv.text)))
        assert len(rows) == 3

        # Both normal and hide_zone MJPEG frames work
        r_mjpeg_0 = client.get("/api/stream/mjpeg?max_frames=1&hide_zone=0")
        r_mjpeg_1 = client.get("/api/stream/mjpeg?max_frames=1&hide_zone=1")
        assert r_mjpeg_0.status_code == 200 and b"--frame" in r_mjpeg_0.content
        assert r_mjpeg_1.status_code == 200 and b"--frame" in r_mjpeg_1.content

        r_purge = client.post("/api/maintenance/purge-pdpa")
        assert r_purge.status_code == 200
        assert "purged_incidents" in r_purge.json()
