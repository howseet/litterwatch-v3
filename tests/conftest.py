"""Shared pytest fixtures for LitterWatch V3."""

from __future__ import annotations

from pathlib import Path

import pytest

from litterwatch_v3.config import AppConfig, save_config
from litterwatch_v3.models import init_engine_and_session


@pytest.fixture
def temp_app_config(tmp_path: Path) -> tuple[AppConfig, Path]:
    models_dir = Path(__file__).resolve().parents[1] / "models"
    cfg = AppConfig(
        location_name="Test Hotspot V2",
        database_url=f"sqlite:///{(tmp_path / 'test_v2.db').as_posix()}",
        project_root=tmp_path,
    )
    cfg.camera.inference_stride = 1
    cfg.detection.pose_model_path = str(models_dir / "yolo11n-pose.pt")
    cfg.detection.object_model_path = str(models_dir / "yolo11n.pt")
    cfg.alerts.dry_run = True
    cfg.alerts.outbox_dir = "outbox"
    cfg.evidence.clips_dir = "clips"
    cfg.evidence.snapshots_dir = "snapshots"
    cfg_path = save_config(cfg, tmp_path / "config.yaml")
    return cfg, cfg_path


@pytest.fixture
def temp_db(temp_app_config):
    cfg, _ = temp_app_config
    engine, session_factory = init_engine_and_session(cfg.resolved_database_url())
    try:
        yield cfg, session_factory
    finally:
        engine.dispose()
