"""Configuration schema, YAML loading/saving, and .env overrides for LitterWatch V3."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, Field, field_validator


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = DEFAULT_PROJECT_ROOT / "config.yaml"

DEFAULT_HOTSPOT_POLYGON: list[list[float]] = [
    [0.15, 0.45],
    [0.85, 0.45],
    [0.85, 0.92],
    [0.15, 0.92],
]


class CameraConfig(BaseModel):
    source: str = "0"
    target_fps: float = Field(default=15.0, gt=0.0, le=120.0)
    frame_width: int = Field(default=1280, ge=160)
    frame_height: int = Field(default=720, ge=120)
    inference_stride: int = Field(default=2, ge=1, le=30)


class DetectionConfig(BaseModel):
    detector_profile: Literal["edge_lite", "open_vocab"] = "edge_lite"
    pose_model_path: str = "models/yolo11n-pose.pt"
    object_model_path: str = "models/yolo11n.pt"
    open_vocab_model_path: str = "models/yoloe-11s-seg.pt"
    open_vocab_litter_classes: list[str] = Field(
        default_factory=lambda: [
            "plastic bottle",
            "drink can",
            "disposable cup",
            "plastic bag",
            "food wrapper",
            "tissue paper",
            "cardboard box",
            "trash bag",
        ]
    )
    open_vocab_distractor_classes: list[str] = Field(
        default_factory=lambda: [
            "fire extinguisher",
            "trash bin",
            "chair",
            "table",
            "backpack",
        ]
    )
    custom_litter_model_path: str | None = None
    device: str = "auto"
    conf_threshold: float = Field(default=0.25, ge=0.05, le=0.95)
    person_conf_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    custom_conf_threshold: float = Field(default=0.25, ge=0.05, le=0.95)
    imgsz: int = Field(default=640, ge=128, le=1920)
    litter_class_names: list[str] = Field(
        default_factory=lambda: [
            "bottle",
            "cup",
            "wine glass",
            "bowl",
            "backpack",
            "handbag",
            "suitcase",
            "banana",
            "apple",
            "sandwich",
            "orange",
            "book",
        ]
    )
    clahe_low_light: bool = False
    low_light_luma_threshold: float = Field(default=75.0, ge=0.0, le=255.0)
    enable_small_drop_patch: bool = True
    patch_diff_threshold: float = Field(default=18.0, ge=5.0, le=120.0)
    patch_min_area_px: int = Field(default=120, ge=16)
    patch_max_area_px: int = Field(default=180000, ge=100)
    patch_min_edge_delta: float = Field(default=16.0, ge=0.0, le=100.0)
    patch_min_confirm_frames: int = Field(default=2, ge=1, le=20)
    show_pose_skeleton: bool = True
    show_debug_zones: bool = False


class RuleConfig(BaseModel):
    hotspot_polygon: list[list[float]] = Field(
        default_factory=lambda: [list(pt) for pt in DEFAULT_HOTSPOT_POLYGON]
    )
    warmup_seconds: float = Field(default=2.0, ge=0.0, le=60.0)
    baseline_match_radius_ratio: float = Field(default=0.06, ge=0.01, le=0.35)
    hand_link_ratio: float = Field(default=0.32, ge=0.08, le=1.0)
    body_link_ratio: float = Field(default=0.22, ge=0.04, le=1.0)
    release_dist_ratio: float = Field(default=0.24, ge=0.05, le=1.0)
    stationary_seconds: float = Field(default=3.0, ge=0.2, le=60.0)
    stationary_drift_ratio: float = Field(default=0.08, ge=0.01, le=0.5)
    require_walk_away: bool = False
    walk_away_ratio: float = Field(default=0.65, ge=0.1, le=3.0)
    trail_lookback_s: float = Field(default=6.0, ge=0.5, le=20.0)
    dedup_radius_px: float = Field(default=80.0, ge=5.0)
    dedup_cooldown_s: float = Field(default=300.0, ge=1.0)

    @field_validator("hotspot_polygon")
    @classmethod
    def validate_polygon(cls, poly: list[list[float]]) -> list[list[float]]:
        if len(poly) < 3:
            raise ValueError("hotspot_polygon must contain at least 3 points")
        cleaned: list[list[float]] = []
        for pt in poly:
            if len(pt) != 2:
                raise ValueError("Each polygon vertex must be [x_norm, y_norm]")
            x = max(0.0, min(1.0, float(pt[0])))
            y = max(0.0, min(1.0, float(pt[1])))
            cleaned.append([round(x, 4), round(y, 4)])
        return cleaned


class EvidenceConfig(BaseModel):
    pre_roll_s: float = Field(default=6.0, ge=0.5, le=30.0)
    post_roll_s: float = Field(default=4.0, ge=0.5, le=30.0)
    retention_days: int = Field(default=14, ge=1, le=365)
    clips_dir: str = "data/clips"
    snapshots_dir: str = "data/snapshots"


class AlertConfig(BaseModel):
    dry_run: bool = True
    cooldown_seconds: float = Field(default=60.0, ge=0.0)
    outbox_dir: str = "data/outbox"
    dashboard_base_url: str = "http://127.0.0.1:8000"
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = ""
    smtp_to: str = ""


class AppConfig(BaseModel):
    location_name: str = "Desa Mentari Hotspot 1"
    database_url: str = "sqlite:///data/litterwatch_v3.db"
    camera: CameraConfig = Field(default_factory=CameraConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    rules: RuleConfig = Field(default_factory=RuleConfig)
    evidence: EvidenceConfig = Field(default_factory=EvidenceConfig)
    alerts: AlertConfig = Field(default_factory=AlertConfig)
    project_root: Path = Field(default=DEFAULT_PROJECT_ROOT, exclude=True)
    env_preserved_values: dict[str, Any] = Field(default_factory=dict, exclude=True)

    def resolve_path(self, path_str: str | Path) -> Path:
        p = Path(path_str)
        if p.is_absolute():
            return p
        return (self.project_root / p).resolve()

    def resolved_database_url(self) -> str:
        if self.database_url.startswith("sqlite:///"):
            raw_path = self.database_url[len("sqlite:///") :]
            if raw_path == ":memory:":
                return self.database_url
            p = Path(raw_path)
            if not p.is_absolute():
                p = (self.project_root / p).resolve()
            return f"sqlite:///{p.as_posix()}"
        return self.database_url


def polygon_to_pixels(polygon: list[list[float]], width: int, height: int) -> np.ndarray:
    """Convert normalized [0..1] polygon points to OpenCV int32 pixel coordinates."""
    pts: list[list[int]] = []
    max_x = max(1, width - 1)
    max_y = max(1, height - 1)
    for x_norm, y_norm in polygon:
        px = int(round(max(0.0, min(1.0, float(x_norm))) * max_x))
        py = int(round(max(0.0, min(1.0, float(y_norm))) * max_y))
        pts.append([px, py])
    return np.array(pts, dtype=np.int32)


def _read_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not dotenv_path.exists():
        return values
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        values[key.strip()] = val.strip().strip('"').strip("'")
    return values


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _apply_env_overrides(
    data: dict[str, Any], project_root: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    dotenv_vals = _read_dotenv_file(project_root / ".env")
    preserved: dict[str, Any] = {}
    default_app = AppConfig()
    default_alerts = AlertConfig()

    def get_env(name: str) -> str | None:
        if name in os.environ:
            return os.environ[name]
        return dotenv_vals.get(name)

    db_url = get_env("DATABASE_URL")
    if db_url:
        preserved["database_url"] = data.get("database_url", default_app.database_url)
        data["database_url"] = db_url

    alerts = dict(data.get("alerts") or {})
    env_alert_map = {
        "SMTP_HOST": ("smtp_host", str),
        "SMTP_PORT": ("smtp_port", int),
        "SMTP_USER": ("smtp_user", str),
        "SMTP_PASSWORD": ("smtp_password", str),
        "SMTP_FROM": ("smtp_from", str),
        "SMTP_TO": ("smtp_to", str),
        "ALERT_DRY_RUN": ("dry_run", _parse_bool),
        "DASHBOARD_BASE_URL": ("dashboard_base_url", str),
    }
    for env_key, (cfg_key, caster) in env_alert_map.items():
        val = get_env(env_key)
        if val is not None and val != "":
            preserved[f"alerts.{cfg_key}"] = alerts.get(
                cfg_key, getattr(default_alerts, cfg_key)
            )
            alerts[cfg_key] = caster(val)
    data["alerts"] = alerts
    return data, preserved


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load AppConfig from YAML with optional .env and environment overrides."""
    path = Path(config_path).resolve() if config_path else DEFAULT_CONFIG_PATH
    project_root = path.parent if path.exists() else DEFAULT_PROJECT_ROOT
    raw: dict[str, Any] = {}
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded
    raw, preserved = _apply_env_overrides(raw, project_root)
    raw["project_root"] = project_root
    raw["env_preserved_values"] = preserved
    return AppConfig.model_validate(raw)


def save_config(config: AppConfig, config_path: str | Path | None = None) -> Path:
    """Persist AppConfig cleanly back to YAML without leaking .env/environment secrets."""
    path = Path(config_path).resolve() if config_path else (config.project_root / "config.yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = config.model_dump(mode="json")
    for key, orig_val in config.env_preserved_values.items():
        if key == "database_url":
            payload["database_url"] = orig_val
        elif key.startswith("alerts.") and isinstance(payload.get("alerts"), dict):
            sub_key = key[len("alerts.") :]
            payload["alerts"][sub_key] = orig_val
    if isinstance(payload.get("alerts"), dict):
        payload["alerts"]["smtp_password"] = ""
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path
