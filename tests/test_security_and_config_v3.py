"""Unit tests for config secret-persistence safety, pipeline source validation, and schema limits."""

from __future__ import annotations

import yaml
from fastapi.testclient import TestClient

from litterwatch_v3.config import AppConfig, load_config, save_config
from litterwatch_v3.pipeline import validate_video_source
from litterwatch_v3.web.app import create_app


def test_save_config_never_persists_dotenv_or_env_secrets(tmp_path, monkeypatch):
    cfg_path = tmp_path / "config.yaml"
    dotenv_path = tmp_path / ".env"

    initial = AppConfig(project_root=tmp_path)
    save_config(initial, cfg_path)

    dotenv_path.write_text(
        "\n".join(
            [
                "DATABASE_URL=postgresql://lw_user:db_secret_pass@db.example.com:5432/lw",
                "SMTP_USER=alerts@example.com",
                "SMTP_PASSWORD=super-secret-app-password",
                "SMTP_TO=jmb@example.com",
                "ALERT_DRY_RUN=false",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SMTP_FROM", "env-override@example.com")

    loaded = load_config(cfg_path)
    assert loaded.database_url.startswith("postgresql://")
    assert loaded.alerts.smtp_user == "alerts@example.com"
    assert loaded.alerts.smtp_password == "super-secret-app-password"
    assert loaded.alerts.smtp_from == "env-override@example.com"
    assert loaded.alerts.dry_run is False

    # Mutate a normal non-secret setting and persist back to config.yaml
    loaded.detection.conf_threshold = 0.42
    save_config(loaded, cfg_path)

    raw_text = cfg_path.read_text(encoding="utf-8")
    assert "super-secret-app-password" not in raw_text
    assert "db_secret_pass" not in raw_text
    assert "alerts@example.com" not in raw_text
    assert "env-override@example.com" not in raw_text

    saved_yaml = yaml.safe_load(raw_text)
    assert saved_yaml["detection"]["conf_threshold"] == 0.42
    assert saved_yaml["database_url"] == "sqlite:///data/litterwatch_v3.db"
    assert saved_yaml["alerts"]["smtp_user"] == ""
    assert saved_yaml["alerts"]["smtp_password"] == ""
    assert saved_yaml["alerts"]["smtp_from"] == ""
    assert saved_yaml["alerts"]["smtp_to"] == ""
    assert saved_yaml["alerts"]["dry_run"] is True


def test_pipeline_start_rejects_path_traversal_and_invalid_extensions(temp_db):
    cfg, session_factory = temp_db
    app = create_app(
        config_path=cfg.project_root / "config.yaml",
        config=cfg,
        session_factory=session_factory,
    )
    with TestClient(app) as client:
        # Path traversal outside project_root must return HTTP 400
        r_trav = client.post("/api/pipeline/start", json={"source": "../../etc/passwd"})
        assert r_trav.status_code == 400

        r_trav_mp4 = client.post("/api/pipeline/start", json={"source": "../outside_secret.mp4"})
        assert r_trav_mp4.status_code == 400

        # Non-video file inside project_root must return HTTP 400
        r_bad_ext = client.post("/api/pipeline/start", json={"source": "config.yaml"})
        assert r_bad_ext.status_code == 400

        # trigger_reason > 32 chars must be rejected with 422 (matches models.py String(32))
        r_patch = client.patch(
            "/api/incidents/1",
            json={"trigger_reason": "x" * 33},
        )
        assert r_patch.status_code == 422


def test_validate_video_source_allows_camera_urls_and_project_videos(tmp_path):
    cfg = AppConfig(project_root=tmp_path)
    assert validate_video_source("0", cfg) == "0"
    assert validate_video_source("rtsp://192.168.1.50:554/stream1", cfg) == "rtsp://192.168.1.50:554/stream1"
    assert validate_video_source("http://127.0.0.1:8080/video.mjpg", cfg) == "http://127.0.0.1:8080/video.mjpg"
    assert validate_video_source("data/uploads/demo.mp4", cfg) == "data/uploads/demo.mp4"
