"""Live pipeline manager, SSE event bus, deterministic video runner, and HUD drawing for V3."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from sqlalchemy.orm import Session, sessionmaker

from litterwatch_v3.alerts import AlertService
from litterwatch_v3.cameras import open_camera_capture
from litterwatch_v3.config import AppConfig, DetectionConfig, RuleConfig, polygon_to_pixels, save_config
from litterwatch_v3.detector import (
    POSE_SKELETON_EDGES,
    DetectorProtocol,
    FrameDetections,
    PoseGuidedDetector,
)
from litterwatch_v3.drop_patch import PersonFootprintDropDetector
from litterwatch_v3.evidence import EvidenceManager
from litterwatch_v3.models import Incident, purge_expired_evidence, utc_now
from litterwatch_v3.rules import HoldToDropStateMachine, ItemOverlay, LitterEvent


# BGR colors matching Prototype V3 Studio palette
ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm"})
_STREAM_URL_PREFIXES: tuple[str, ...] = ("rtsp://", "http://", "https://")


def is_stream_url(source: str) -> bool:
    """Return True when source uses an allowed network video stream scheme."""
    return source.strip().lower().startswith(_STREAM_URL_PREFIXES)


def validate_video_source(source: str, config: AppConfig) -> str:
    """Validate a pipeline video source against path traversal and unsupported file types."""
    cleaned = source.strip()
    if not cleaned:
        raise ValueError("Video source cannot be empty")
    if cleaned.isdigit() or is_stream_url(cleaned):
        return cleaned

    resolved = config.resolve_path(cleaned).resolve()
    project_root = config.project_root.resolve()
    if not resolved.is_relative_to(project_root):
        raise ValueError("Local video source must reside within the project directory")
    if resolved.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video format '{resolved.suffix}'. "
            "Use MP4, MOV, AVI, MKV, or WebM."
        )
    return cleaned
_STATE_COLORS: dict[str, tuple[int, int, int]] = {
    "LITTERED": (68, 68, 239),          # Crimson #EF4444
    "STATIONARY": (11, 158, 245),       # Amber #F59E0B
    "DROPPED": (59, 185, 250),          # Warm gold
    "HELD": (212, 182, 6),              # Cyan-teal
    "BACKGROUND_STATIC": (128, 128, 120),
    "OUTSIDE_ZONE": (115, 115, 105),
}


class EventBus:
    """Thread-safe SSE event ring buffer for synchronizing / and /camera in real time."""

    def __init__(self, max_events: int = 250) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._seq = 0
        self._events: deque[tuple[int, str, dict[str, Any]]] = deque(maxlen=max_events)

    @property
    def current_seq(self) -> int:
        with self._lock:
            return self._seq

    def publish(self, event_type: str, data: dict[str, Any]) -> int:
        with self._cond:
            self._seq += 1
            self._events.append((self._seq, event_type, data))
            self._cond.notify_all()
            return self._seq

    def wait_for_events(
        self, last_seq: int, timeout_s: float = 15.0
    ) -> tuple[int, list[tuple[int, str, dict[str, Any]]]]:
        with self._cond:
            items = [ev for ev in self._events if ev[0] > last_seq]
            if items:
                return self._seq, items
            self._cond.wait(timeout=timeout_s)
            items = [ev for ev in self._events if ev[0] > last_seq]
            return self._seq, items


def _draw_label_pill(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    accent_bgr: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.50
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad_x, pad_y = 6, 4
    h, w = canvas.shape[:2]
    px1 = max(0, min(w - tw - 2 * pad_x, x))
    py1 = max(0, y - th - 2 * pad_y)
    px2 = min(w, px1 + tw + 2 * pad_x)
    py2 = min(h, py1 + th + 2 * pad_y + baseline // 2)
    cv2.rectangle(canvas, (px1, py1), (px2, py2), (18, 22, 28), -1)
    cv2.rectangle(canvas, (px1, py1), (px2, py2), accent_bgr, 1)
    cv2.putText(
        canvas,
        text,
        (px1 + pad_x, py2 - pad_y - baseline // 2 + 1),
        font,
        scale,
        (242, 245, 248),
        thickness,
        cv2.LINE_AA,
    )


def draw_annotations(
    frame: np.ndarray,
    polygon_px: np.ndarray,
    detections: FrameDetections,
    overlays: list[ItemOverlay],
    banner_text: str = "",
    show_zone: bool = True,
    show_pose: bool = True,
    show_debug: bool = False,
    hand_link_ratio: float = 0.32,
    debug_footprints: list[np.ndarray] | None = None,
    debug_pending_blobs: list[tuple[tuple[float, float, float, float], int]] | None = None,
) -> np.ndarray:
    """Draw clean HUD overlays (sensing frame, optional pose skeleton, and item states)."""
    canvas = frame.copy()

    if show_debug and debug_footprints:
        cv2.drawContours(canvas, debug_footprints, -1, (190, 210, 70), 1, cv2.LINE_AA)

    if show_zone and len(polygon_px) >= 3:
        overlay_img = canvas.copy()
        cv2.fillPoly(overlay_img, [polygon_px], (74, 198, 120))
        cv2.addWeighted(overlay_img, 0.11, canvas, 0.89, 0, canvas)
        cv2.polylines(canvas, [polygon_px], isClosed=True, color=(82, 210, 128), thickness=2, lineType=cv2.LINE_AA)

    if show_debug and debug_pending_blobs:
        for p_bbox, p_cnt in debug_pending_blobs:
            bx1, by1, bx2, by2 = [int(round(v)) for v in p_bbox]
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (160, 190, 230), 1)
            _draw_label_pill(canvas, f"confirming ({p_cnt})", bx1, max(22, by1 - 2), (160, 190, 230))

    for person in detections.persons:
        x1, y1, x2, y2 = [int(round(v)) for v in person.bbox]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (240, 165, 65), 2)
        _draw_label_pill(canvas, person.track_id, x1, max(22, y1 - 2), (240, 165, 65))

        if show_pose and person.keypoints:
            for a_name, b_name in POSE_SKELETON_EDGES:
                ka = person.keypoints.get(a_name)
                kb = person.keypoints.get(b_name)
                if ka is None or kb is None or ka[2] < 0.30 or kb[2] < 0.30:
                    continue
                pa = (int(round(ka[0])), int(round(ka[1])))
                pb = (int(round(kb[0])), int(round(kb[1])))
                cv2.line(canvas, pa, pb, (220, 190, 90), 1, cv2.LINE_AA)

            for wx, wy in person.wrists:
                center = (int(round(wx)), int(round(wy)))
                cv2.circle(canvas, center, 4, (80, 230, 255), -1, cv2.LINE_AA)
                if show_debug:
                    rad = max(14, int(round(hand_link_ratio * person.height_px)))
                    cv2.circle(canvas, center, rad, (80, 230, 255), 1, cv2.LINE_AA)

    for ov in overlays:
        if ov.state == "BACKGROUND_STATIC" and not show_debug:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in ov.bbox]
        color = _STATE_COLORS.get(ov.state, (200, 200, 200))
        thickness = 3 if ov.state == "LITTERED" else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        if ov.state == "LITTERED":
            text = f"LITTERED: {ov.label}"
        elif ov.state in {"STATIONARY", "DROPPED"}:
            text = f"{ov.label} ({ov.stationary_elapsed_s:.1f}/{ov.required_s:.1f}s)"
        elif ov.state == "HELD":
            text = f"HELD: {ov.label}"
        elif ov.state == "OUTSIDE_ZONE":
            text = f"{ov.label} (outside)"
        else:
            text = f"STATIC: {ov.label}"
        _draw_label_pill(canvas, text, x1, max(24, y1 - 2), color)

    if banner_text:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.48
        thickness = 1
        (tw, th), _ = cv2.getTextSize(banner_text, font, scale, thickness)
        bx1, by1 = 12, 12
        bx2 = min(canvas.shape[1] - 12, bx1 + 26 + tw + 12)
        by2 = min(canvas.shape[0] - 12, by1 + th + 14)
        if bx2 > bx1 + 20 and by2 > by1 + 10:
            roi = canvas[by1:by2, bx1:bx2]
            chip_bg = np.full_like(roi, (24, 18, 13))
            cv2.addWeighted(chip_bg, 0.76, roi, 0.24, 0, roi)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (62, 50, 40), 1)
            dot_bgr = (11, 158, 245) if "CALIBRATING" in banner_text.upper() else (94, 197, 34)
            cv2.circle(canvas, (bx1 + 12, (by1 + by2) // 2), 4, dot_bgr, -1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                banner_text,
                (bx1 + 24, by2 - 7),
                font,
                scale,
                (242, 245, 248),
                thickness,
                cv2.LINE_AA,
            )

    return canvas


def _record_incident_to_db(
    session: Session,
    location_name: str,
    event: LitterEvent,
) -> Incident:
    inc = Incident(
        created_at=utc_now(),
        location_name=location_name,
        item_label=event.item_label,
        confidence=float(event.confidence),
        trigger_reason=event.trigger_reason,
        track_id=event.track_id,
        owner_track_id=event.owner_track_id,
        status="pending",
        alert_status="pending",
    )
    session.add(inc)
    session.commit()
    session.refresh(inc)
    return inc


@dataclass
class VideoRunResult:
    video_path: str
    events: list[LitterEvent] = field(default_factory=list)
    first_event_latency_s: Optional[float] = None
    first_event_video_ts_s: Optional[float] = None
    total_frames: int = 0
    fps: float = 15.0
    avg_inference_ms: float = 0.0
    incident_ids: list[int] = field(default_factory=list)


class LitterWatchPipeline:
    """Stateless runner for deterministic video-file processing & evaluation."""

    @staticmethod
    def process_video_file(
        video_path: str | Path,
        config: AppConfig,
        detector: DetectorProtocol,
        session_factory: Optional[sessionmaker[Session]] = None,
        save_evidence: bool = True,
        send_alerts: bool = True,
        enforce_alert_cooldown: bool = True,
        inference_stride: Optional[int] = None,
        zone_override: Optional[list[list[float]]] = None,
        show_window: bool = False,
    ) -> VideoRunResult:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Unable to open video file: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.1 or fps > 120.0:
            fps = config.camera.target_fps

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or config.camera.frame_width)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or config.camera.frame_height)
        stride = max(1, inference_stride if inference_stride is not None else config.camera.inference_stride)

        rule_cfg = config.rules.model_copy(deep=True)
        if zone_override is not None:
            rule_cfg.hotspot_polygon = zone_override

        detector.reset_tracker()
        state_machine = HoldToDropStateMachine(rule_cfg, width, height)
        drop_patch = (
            PersonFootprintDropDetector(
                warmup_seconds=rule_cfg.warmup_seconds,
                trail_lookback_s=rule_cfg.trail_lookback_s,
                diff_threshold=config.detection.patch_diff_threshold,
                min_area_px=config.detection.patch_min_area_px,
                max_area_px=config.detection.patch_max_area_px,
                min_edge_delta=config.detection.patch_min_edge_delta,
                min_confirm_frames=config.detection.patch_min_confirm_frames,
            )
            if config.detection.enable_small_drop_patch
            else None
        )
        evidence_mgr = (
            EvidenceManager(
                config.evidence,
                config.project_root,
                fps=fps,
                session_factory=session_factory,
            )
            if save_evidence
            else None
        )
        alert_svc = AlertService(config.alerts, config.project_root) if send_alerts else None

        result = VideoRunResult(video_path=str(video_path), fps=fps)
        last_detections = FrameDetections()
        inference_times_ms: list[float] = []
        first_trigger_wall_t0: Optional[float] = None

        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                if frame.shape[1] != width or frame.shape[0] != height:
                    width, height = frame.shape[1], frame.shape[0]
                    state_machine.update_dimensions_and_polygon(
                        rule_cfg.hotspot_polygon, width, height
                    )

                timestamp_s = frame_idx / fps

                if frame_idx % stride == 0:
                    t0 = time.perf_counter()
                    det = detector.detect_and_track(frame)
                    if drop_patch is not None:
                        patch_items = drop_patch.detect_dropped_patches(
                            timestamp_s, frame, state_machine.polygon_px, det
                        )
                        if patch_items:
                            det = FrameDetections(
                                persons=det.persons,
                                items=[*det.items, *patch_items],
                            )
                    last_detections = det
                    inference_times_ms.append((time.perf_counter() - t0) * 1000.0)

                events, overlays = state_machine.update(timestamp_s, last_detections)
                dbg_fp, dbg_blobs = (
                    drop_patch.get_debug_overlays()
                    if drop_patch is not None and config.detection.show_debug_zones
                    else ([], [])
                )
                rem_warmup = drop_patch.warmup_remaining_s(timestamp_s) if drop_patch is not None else 0.0
                if rem_warmup > 0.0:
                    banner = f"CALIBRATING BACKGROUND ({rem_warmup:.1f}s) - Keep sensing frame clear"
                else:
                    banner = f"LitterWatch V3 | t={timestamp_s:.1f}s | {config.location_name}"

                annotated = draw_annotations(
                    frame,
                    state_machine.polygon_px,
                    last_detections,
                    overlays,
                    banner_text=banner,
                    show_zone=True,
                    show_pose=config.detection.show_pose_skeleton,
                    show_debug=config.detection.show_debug_zones,
                    hand_link_ratio=rule_cfg.hand_link_ratio,
                    debug_footprints=dbg_fp,
                    debug_pending_blobs=dbg_blobs,
                )

                if evidence_mgr is not None:
                    evidence_mgr.push_frame(timestamp_s, annotated)

                for evt in events:
                    if first_trigger_wall_t0 is None:
                        first_trigger_wall_t0 = time.perf_counter()
                        result.first_event_video_ts_s = evt.timestamp_s
                    result.events.append(evt)

                    if session_factory is not None:
                        with session_factory() as session:
                            inc = _record_incident_to_db(session, config.location_name, evt)
                            result.incident_ids.append(inc.id)
                            if evidence_mgr is not None:
                                snap_p, raw_p, clip_p = evidence_mgr.capture_incident_evidence(
                                    incident_id=inc.id,
                                    raw_frame=frame,
                                    annotated_frame=annotated,
                                    timestamp_tag=f"f{frame_idx}",
                                    async_encode=False,
                                )
                                inc.snapshot_path = snap_p
                                inc.raw_snapshot_path = raw_p
                                inc.clip_path = clip_p
                                session.commit()
                            if alert_svc is not None:
                                alert_svc.send_incident_alert(
                                    inc, session, enforce_cooldown=enforce_alert_cooldown
                                )
                    elif evidence_mgr is not None:
                        evidence_mgr.capture_incident_evidence(
                            incident_id=None,
                            raw_frame=frame,
                            annotated_frame=annotated,
                            timestamp_tag=f"f{frame_idx}",
                            async_encode=False,
                        )

                if show_window:
                    cv2.imshow("LitterWatch V3", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_idx += 1
        finally:
            cap.release()
            if show_window:
                cv2.destroyAllWindows()

        if evidence_mgr is not None:
            evidence_mgr.flush_all(wait=True)

        if first_trigger_wall_t0 is not None:
            result.first_event_latency_s = time.perf_counter() - first_trigger_wall_t0

        result.total_frames = frame_idx
        result.avg_inference_ms = (
            sum(inference_times_ms) / len(inference_times_ms) if inference_times_ms else 0.0
        )
        return result


def _render_placeholder_frame(
    polygon: list[list[float]],
    message: str = "Camera idle - Select a source and click Start monitor",
    width: int = 960,
    height: int = 540,
    show_zone: bool = True,
    show_message: bool = False,
) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = (20, 15, 11)
    for x in range(0, width, 48):
        cv2.line(img, (x, 0), (x, height), (29, 23, 18), 1)
    for y in range(0, height, 48):
        cv2.line(img, (0, y), (width, y), (29, 23, 18), 1)

    if show_zone:
        poly_px = polygon_to_pixels(polygon, width, height)
        if len(poly_px) >= 3:
            ov = img.copy()
            cv2.fillPoly(ov, [poly_px], (80, 205, 110))
            cv2.addWeighted(ov, 0.10, img, 0.90, 0, img)
            cv2.polylines(img, [poly_px], True, (110, 205, 80), 2, cv2.LINE_AA)

    if show_message and message:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.56
        thickness = 1
        text = message[:90]
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        px1 = max(20, (width - tw) // 2 - 20)
        py1 = max(20, (height - th) // 2 - 14)
        px2 = min(width - 20, px1 + tw + 40)
        py2 = min(height - 20, py1 + th + 28)
        cv2.rectangle(img, (px1, py1), (px2, py2), (24, 30, 38), -1)
        cv2.rectangle(img, (px1, py1), (px2, py2), (90, 165, 230), 1)
        cv2.putText(
            img,
            text,
            (px1 + 20, py2 - 11),
            font,
            scale,
            (238, 242, 246),
            thickness,
            cv2.LINE_AA,
        )

    return img


class LivePipelineManager:
    """Thread-safe background webcam/video monitor with live SSE sync & clean-zone rendering."""

    def __init__(
        self,
        config: AppConfig,
        session_factory: sessionmaker[Session],
        config_path: Optional[Path] = None,
        detector_factory: Optional[Callable[[AppConfig], DetectorProtocol]] = None,
        event_bus: Optional[EventBus] = None,
        incident_serializer: Optional[Callable[[Incident], dict[str, Any]]] = None,
    ) -> None:
        self.config = config
        self.session_factory = session_factory
        self.config_path = config_path or (config.project_root / "config.yaml")
        self.detector_factory = detector_factory or (
            lambda cfg: PoseGuidedDetector(cfg.detection, project_root=cfg.project_root)
        )
        self.event_bus = event_bus or EventBus()
        self.incident_serializer = incident_serializer

        self._lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._detector_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._run_seq = 0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._initializing = False
        self._phase_message = "Standby"
        self._source = config.camera.source
        self._loop_video = False
        self._frame_count = 0
        self._fps_actual = 0.0
        self._inference_ms = 0.0
        self._last_error: Optional[str] = None
        self._frame_timestamps: deque[float] = deque(maxlen=15)
        self._detector: Optional[DetectorProtocol] = None
        self._state_machine: Optional[HoldToDropStateMachine] = None
        self._drop_patch: Optional[PersonFootprintDropDetector] = None
        self._latest_raw: Optional[np.ndarray] = None
        self._latest_annotated: Optional[np.ndarray] = None
        self._latest_draw_state: Optional[
            tuple[
                np.ndarray,
                np.ndarray,
                FrameDetections,
                list[ItemOverlay],
                str,
                list[np.ndarray],
                list[tuple[tuple[float, float, float, float], int]],
            ]
        ] = None

    def _get_or_create_detector(self) -> DetectorProtocol:
        with self._detector_lock:
            if self._detector is None:
                self._detector = self.detector_factory(self.config)
            detector = self._detector
        with self._infer_lock:
            with self._proc_lock:
                detector.apply_config(self.config.detection)
        return detector

    def _publish_status(self) -> None:
        self.event_bus.publish("pipeline_status", self.status())

    def start(
        self,
        source: Optional[str] = None,
        clahe_low_light: Optional[bool] = None,
        loop_video: bool = False,
    ) -> dict[str, Any]:
        need_restart = False
        with self._lock:
            new_source = (
                source.strip()
                if source is not None and source.strip() != ""
                else self._source
            )
            new_clahe = (
                bool(clahe_low_light)
                if clahe_low_light is not None
                else self.config.detection.clahe_low_light
            )
            new_loop = bool(loop_video)
            if self._running:
                if (
                    new_source != self._source
                    or new_clahe != self.config.detection.clahe_low_light
                    or new_loop != self._loop_video
                ):
                    need_restart = True
                else:
                    return self.status()

        if need_restart:
            self.stop()

        with self._lock:
            if self._running:
                return self.status()
            self._source = new_source
            self.config.camera.source = self._source
            self.config.detection.clahe_low_light = new_clahe
            self._loop_video = new_loop
            self._last_error = None
            self._latest_raw = None
            self._latest_annotated = None
            self._latest_draw_state = None
            self._frame_count = 0
            self._fps_actual = 0.0
            self._inference_ms = 0.0
            self._frame_timestamps.clear()
            self._initializing = True
            self._phase_message = "Loading detection models..."
            self._run_seq += 1
            run_id = self._run_seq
            self._stop_event.clear()
            self._running = True
            self._thread = threading.Thread(
                target=self._run_loop,
                args=(self._source, self._loop_video, run_id),
                daemon=True,
            )
            self._thread.start()
        self._publish_status()
        return self.status()

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=12.0)
        with self._lock:
            self._running = False
            self._initializing = False
            self._phase_message = "Standby"
        self._publish_status()
        return self.status()

    def update_zone(self, polygon: list[list[float]], persist: bool = True) -> list[list[float]]:
        validated = RuleConfig(hotspot_polygon=polygon).hotspot_polygon
        self.config.rules.hotspot_polygon = validated
        with self._proc_lock:
            if self._state_machine is not None:
                self._state_machine.update_dimensions_and_polygon(
                    validated,
                    self._state_machine.frame_width,
                    self._state_machine.frame_height,
                    reset_baseline=True,
                )
            if self._drop_patch is not None:
                self._drop_patch.reset()
        if persist:
            save_config(self.config, self.config_path)
        self.event_bus.publish("zone_updated", {"polygon": validated})
        return validated

    def get_vision_config(self) -> dict[str, Any]:
        d = self.config.detection
        r = self.config.rules
        return {
            "detector_profile": d.detector_profile,
            "conf_threshold": d.conf_threshold,
            "person_conf_threshold": d.person_conf_threshold,
            "imgsz": d.imgsz,
            "clahe_low_light": d.clahe_low_light,
            "enable_small_drop_patch": d.enable_small_drop_patch,
            "show_pose_skeleton": d.show_pose_skeleton,
            "show_debug_zones": d.show_debug_zones,
            "stationary_seconds": r.stationary_seconds,
            "hand_link_ratio": r.hand_link_ratio,
            "body_link_ratio": r.body_link_ratio,
            "release_dist_ratio": r.release_dist_ratio,
            "require_walk_away": r.require_walk_away,
            "walk_away_ratio": r.walk_away_ratio,
            "trail_lookback_s": r.trail_lookback_s,
            "warmup_seconds": r.warmup_seconds,
            "profile_error": getattr(self._detector, "last_profile_error", None),
        }

    def update_vision_config(self, patch: dict[str, Any], persist: bool = True) -> dict[str, Any]:
        """Validate and apply live detection & rule parameter changes without restarting stream."""
        det_data = self.config.detection.model_dump()
        rule_data = self.config.rules.model_dump()
        for k, v in patch.items():
            if v is None:
                continue
            if k in det_data:
                det_data[k] = v
            if k in rule_data:
                rule_data[k] = v

        new_det = DetectionConfig.model_validate(det_data)
        new_rules = RuleConfig.model_validate(rule_data)

        prepared_ov = None
        detector_ref = self._detector
        if detector_ref is not None and hasattr(detector_ref, "prepare_open_vocab"):
            prepared_ov = detector_ref.prepare_open_vocab(new_det)

        with self._infer_lock:
            with self._proc_lock:
                self.config.detection = new_det
                self.config.rules = new_rules
                if self._detector is not None:
                    if prepared_ov is not None and hasattr(self._detector, "prepare_open_vocab"):
                        self._detector.apply_config(new_det, prepared_open_vocab=prepared_ov)
                    else:
                        self._detector.apply_config(new_det)
                if self._state_machine is not None:
                    self._state_machine.config = new_rules
                if self._drop_patch is not None:
                    self._drop_patch.trail_lookback_s = new_rules.trail_lookback_s
                    self._drop_patch.diff_threshold = new_det.patch_diff_threshold
                    self._drop_patch.min_area_px = new_det.patch_min_area_px
                    self._drop_patch.max_area_px = new_det.patch_max_area_px
                    self._drop_patch.min_edge_delta = new_det.patch_min_edge_delta
                    self._drop_patch.min_confirm_frames = new_det.patch_min_confirm_frames

        if persist:
            save_config(self.config, self.config_path)

        payload = self.get_vision_config()
        self.event_bus.publish("vision_config_updated", payload)
        return payload

    def recalibrate_background(self) -> dict[str, Any]:
        with self._proc_lock:
            if self._drop_patch is not None:
                self._drop_patch.reset()
            if self._state_machine is not None:
                self._state_machine.reset()
        return {
            "ok": True,
            "message": f"Background recalibration started (keep zone clear for {self.config.rules.warmup_seconds:.1f} s)",
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            device = getattr(self._detector, "device", self.config.detection.device)
            return {
                "running": self._running,
                "initializing": self._initializing,
                "phase_message": self._phase_message,
                "source": self._source,
                "loop_video": self._loop_video,
                "frame_count": self._frame_count,
                "fps": round(self._fps_actual, 2),
                "inference_ms": round(self._inference_ms, 1),
                "last_error": self._last_error,
                "clahe_low_light": self.config.detection.clahe_low_light,
                "detector_profile": self.config.detection.detector_profile,
                "device": device,
                "pose_model": self.config.detection.pose_model_path,
                "object_model": self.config.detection.object_model_path,
            }

    def get_latest_jpeg(self, hide_zone: bool = False) -> bytes:
        with self._lock:
            if not hide_zone:
                frm = self._latest_annotated.copy() if self._latest_annotated is not None else None
                draw_state = None
            else:
                draw_state = self._latest_draw_state
                frm = None
            err = self._last_error
            initializing = self._initializing
            phase = self._phase_message

        if hide_zone and draw_state is not None:
            raw_f, poly_px, dets, ovs, banner, dbg_fp, dbg_blobs = draw_state
            frm = draw_annotations(
                raw_f,
                poly_px,
                dets,
                ovs,
                banner_text=banner,
                show_zone=False,
                show_pose=self.config.detection.show_pose_skeleton,
                show_debug=self.config.detection.show_debug_zones,
                hand_link_ratio=self.config.rules.hand_link_ratio,
                debug_footprints=dbg_fp,
                debug_pending_blobs=dbg_blobs,
            )

        if frm is None:
            msg = err if err else (phase if initializing else "Camera idle - Select a source and click Start monitor")
            frm = _render_placeholder_frame(
                self.config.rules.hotspot_polygon,
                message=msg,
                show_zone=not hide_zone,
                show_message=bool(err or initializing),
            )
        ok, buf = cv2.imencode(".jpg", frm, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return buf.tobytes() if ok else b""

    def get_raw_snapshot_jpeg(self) -> bytes:
        with self._lock:
            frm = self._latest_raw.copy() if self._latest_raw is not None else None
        if frm is None:
            frm = _render_placeholder_frame(
                self.config.rules.hotspot_polygon,
                message="Adjust sensing frame corners directly over live feed",
            )
        ok, buf = cv2.imencode(".jpg", frm, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else b""

    def _open_capture(self, source: str) -> cv2.VideoCapture:
        cleaned = validate_video_source(source, self.config)
        if cleaned.isdigit():
            return open_camera_capture(
                int(cleaned),
                self.config.camera.frame_width,
                self.config.camera.frame_height,
                self.config.camera.target_fps,
            )
        if is_stream_url(cleaned):
            return cv2.VideoCapture(cleaned)
        resolved = self.config.resolve_path(cleaned).resolve()
        return cv2.VideoCapture(str(resolved))

    def _run_loop(self, source: str, loop_video: bool, run_id: int = 0) -> None:
        cap: Optional[cv2.VideoCapture] = None
        evidence_mgr: Optional[EvidenceManager] = None
        try:
            with self._lock:
                if run_id and self._run_seq != run_id:
                    return
                self._initializing = True
                self._phase_message = f"Loading {self.config.detection.detector_profile} models..."
            self._publish_status()

            detector = self._get_or_create_detector()
            with self._infer_lock:
                detector.reset_tracker()

            with self._lock:
                if run_id and self._run_seq != run_id:
                    return
                self._phase_message = f"Opening video source ({source})..."
            self._publish_status()

            cap = self._open_capture(source)
            if not cap.isOpened():
                with self._lock:
                    if not run_id or self._run_seq == run_id:
                        self._last_error = f"Cannot open video source: {source}"
                        self._initializing = False
                        self._phase_message = "Error"
                        self._running = False
                self._publish_status()
                return

            with self._lock:
                if run_id and self._run_seq != run_id:
                    return
                self._phase_message = "Warming up first frame inference..."
            self._publish_status()

            is_file = (not source.isdigit()) and (not is_stream_url(source))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0.1 or fps > 120.0:
                fps = self.config.camera.target_fps

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self.config.camera.frame_width)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self.config.camera.frame_height)
            stride = max(1, self.config.camera.inference_stride)

            state_machine = HoldToDropStateMachine(self.config.rules, width, height)
            drop_patch = PersonFootprintDropDetector(
                warmup_seconds=self.config.rules.warmup_seconds,
                trail_lookback_s=self.config.rules.trail_lookback_s,
                diff_threshold=self.config.detection.patch_diff_threshold,
                min_area_px=self.config.detection.patch_min_area_px,
                max_area_px=self.config.detection.patch_max_area_px,
                min_edge_delta=self.config.detection.patch_min_edge_delta,
                min_confirm_frames=self.config.detection.patch_min_confirm_frames,
            )
            with self._proc_lock:
                self._state_machine = state_machine
                self._drop_patch = drop_patch

            def _notify_clip_ready(inc_id: int) -> None:
                if self.incident_serializer is None:
                    return
                with self.session_factory() as s:
                    inc_row = s.get(Incident, inc_id)
                    if inc_row is not None:
                        self.event_bus.publish("incident_updated", self.incident_serializer(inc_row))

            evidence_mgr = EvidenceManager(
                self.config.evidence,
                self.config.project_root,
                fps=fps,
                session_factory=self.session_factory,
                on_clip_ready=_notify_clip_ready,
            )
            alert_svc = AlertService(self.config.alerts, self.config.project_root)

            frame_idx = 0
            last_detections = FrameDetections()
            last_retry_t = time.monotonic()
            last_purge_t = time.monotonic()
            last_status_pub_t = time.monotonic()
            target_period = 1.0 / max(1.0, fps)

            while not self._stop_event.is_set():
                t_frame_start = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    if is_file and loop_video:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        with self._infer_lock:
                            detector.reset_tracker()
                        with self._proc_lock:
                            state_machine.reset()
                            drop_patch.reset()
                        last_detections = FrameDetections()
                        frame_idx = 0
                        continue
                    break

                if frame.shape[1] != width or frame.shape[0] != height:
                    width, height = frame.shape[1], frame.shape[0]
                    with self._proc_lock:
                        state_machine.update_dimensions_and_polygon(
                            self.config.rules.hotspot_polygon, width, height
                        )

                timestamp_s = (frame_idx / fps) if is_file else time.monotonic()

                if frame_idx % stride == 0:
                    t0 = time.perf_counter()
                    with self._infer_lock:
                        raw_det = detector.detect_and_track(frame)
                    with self._proc_lock:
                        if self.config.detection.enable_small_drop_patch:
                            patch_items = drop_patch.detect_dropped_patches(
                                timestamp_s, frame, state_machine.polygon_px, raw_det
                            )
                            if patch_items:
                                raw_det = FrameDetections(
                                    persons=raw_det.persons,
                                    items=[*raw_det.items, *patch_items],
                                )
                        last_detections = raw_det
                    inf_ms = (time.perf_counter() - t0) * 1000.0
                    with self._lock:
                        self._inference_ms = inf_ms

                with self._proc_lock:
                    events, overlays = state_machine.update(timestamp_s, last_detections)
                    rem_warmup = (
                        drop_patch.warmup_remaining_s(timestamp_s)
                        if self.config.detection.enable_small_drop_patch
                        else 0.0
                    )
                    poly_px_copy = state_machine.polygon_px.copy()
                    show_pose = self.config.detection.show_pose_skeleton
                    show_debug = self.config.detection.show_debug_zones
                    hand_ratio = self.config.rules.hand_link_ratio
                    dbg_fp, dbg_blobs = (
                        drop_patch.get_debug_overlays()
                        if show_debug and self.config.detection.enable_small_drop_patch
                        else ([], [])
                    )

                if rem_warmup > 0.0:
                    banner = f"CALIBRATING ({rem_warmup:.1f}s) - Keep sensing frame clear"
                else:
                    banner = (
                        f"LitterWatch V3 | {self.config.location_name} | "
                        f"{self._fps_actual:.1f} FPS | {self._inference_ms:.0f} ms"
                    )
                annotated = draw_annotations(
                    frame,
                    poly_px_copy,
                    last_detections,
                    overlays,
                    banner_text=banner,
                    show_zone=True,
                    show_pose=show_pose,
                    show_debug=show_debug,
                    hand_link_ratio=hand_ratio,
                    debug_footprints=dbg_fp,
                    debug_pending_blobs=dbg_blobs,
                )

                evidence_mgr.push_frame(timestamp_s, annotated)

                for evt in events:
                    with self.session_factory() as session:
                        inc = _record_incident_to_db(session, self.config.location_name, evt)
                        snap_p, raw_p, clip_p = evidence_mgr.capture_incident_evidence(
                            incident_id=inc.id,
                            raw_frame=frame,
                            annotated_frame=annotated,
                            timestamp_tag=f"live_{frame_idx}",
                            async_encode=True,
                        )
                        inc.snapshot_path = snap_p
                        inc.raw_snapshot_path = raw_p
                        inc.clip_path = clip_p
                        session.commit()
                        alert_svc.send_incident_alert(inc, session, enforce_cooldown=True)
                        session.refresh(inc)
                        payload = (
                            self.incident_serializer(inc)
                            if self.incident_serializer is not None
                            else {
                                "id": inc.id,
                                "item_label": inc.item_label,
                                "confidence": inc.confidence,
                                "trigger_reason": inc.trigger_reason,
                                "status": inc.status,
                            }
                        )
                        self.event_bus.publish("incident_created", payload)

                now_mono = time.monotonic()
                if (now_mono - last_retry_t) >= 30.0:
                    last_retry_t = now_mono
                    with self.session_factory() as session:
                        alert_svc.retry_queued_alerts(session)

                if (now_mono - last_purge_t) >= 3600.0:
                    last_purge_t = now_mono
                    with self.session_factory() as session:
                        purge_expired_evidence(
                            session,
                            retention_days=self.config.evidence.retention_days,
                            base_dir=self.config.project_root,
                        )

                dt = max(1e-4, now_mono - t_frame_start)
                became_ready = False
                with self._lock:
                    self._latest_raw = frame
                    self._latest_annotated = annotated
                    self._latest_draw_state = (
                        frame.copy(),
                        poly_px_copy,
                        last_detections,
                        overlays,
                        banner,
                        dbg_fp,
                        dbg_blobs,
                    )
                    self._frame_count = frame_idx + 1
                    self._frame_timestamps.append(now_mono)
                    if len(self._frame_timestamps) >= 2:
                        span = max(1e-3, self._frame_timestamps[-1] - self._frame_timestamps[0])
                        self._fps_actual = min(60.0, (len(self._frame_timestamps) - 1) / span)
                    else:
                        self._fps_actual = min(60.0, 1.0 / dt)
                    if self._initializing:
                        self._initializing = False
                        self._phase_message = "Live"
                        became_ready = True

                if became_ready or (now_mono - last_status_pub_t) >= 2.0:
                    last_status_pub_t = now_mono
                    self._publish_status()

                frame_idx += 1
                if is_file:
                    sleep_s = target_period - (time.monotonic() - t_frame_start)
                    if sleep_s > 0.002:
                        time.sleep(sleep_s)

        except Exception as exc:
            with self._lock:
                if not run_id or self._run_seq == run_id:
                    self._last_error = str(exc)
        finally:
            if cap is not None:
                cap.release()
            if evidence_mgr is not None:
                evidence_mgr.flush_all(wait=True)
            should_pub = False
            with self._lock:
                if not run_id or self._run_seq == run_id:
                    self._initializing = False
                    self._phase_message = "Standby"
                    self._running = False
                    should_pub = True
            if should_pub:
                self._publish_status()
