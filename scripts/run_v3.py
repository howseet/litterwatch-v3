"""CLI entrypoint for LitterWatch V3 unified dashboard, Camera Studio, and video processing."""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import uvicorn

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from litterwatch_v3.alerts import AlertService  # noqa: E402
from litterwatch_v3.cameras import list_cameras, open_camera_capture  # noqa: E402
from litterwatch_v3.config import AppConfig, load_config  # noqa: E402
from litterwatch_v3.detector import FrameDetections, PoseGuidedDetector  # noqa: E402
from litterwatch_v3.drop_patch import PersonFootprintDropDetector  # noqa: E402
from litterwatch_v3.evidence import EvidenceManager  # noqa: E402
from litterwatch_v3.models import Incident, init_engine_and_session, purge_expired_evidence, utc_now  # noqa: E402
from litterwatch_v3.pipeline import LitterWatchPipeline, draw_annotations  # noqa: E402
from litterwatch_v3.rules import HoldToDropStateMachine  # noqa: E402
from litterwatch_v3.web.app import create_app  # noqa: E402


def _run_standalone_webcam(cfg: AppConfig, source_idx: int, show: bool) -> None:
    engine, session_factory = init_engine_and_session(cfg.resolved_database_url())
    with session_factory() as session:
        purge_expired_evidence(
            session,
            retention_days=cfg.evidence.retention_days,
            base_dir=cfg.project_root,
        )

    detector = PoseGuidedDetector(cfg.detection, project_root=cfg.project_root)
    cap = open_camera_capture(
        source_idx,
        cfg.camera.frame_width,
        cfg.camera.frame_height,
        cfg.camera.target_fps,
    )
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open webcam index {source_idx}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or cfg.camera.target_fps)
    if fps <= 0.1 or fps > 120.0:
        fps = cfg.camera.target_fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or cfg.camera.frame_width)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or cfg.camera.frame_height)

    state_machine = HoldToDropStateMachine(cfg.rules, width, height)
    drop_patch = (
        PersonFootprintDropDetector(
            warmup_seconds=cfg.rules.warmup_seconds,
            trail_lookback_s=cfg.rules.trail_lookback_s,
            diff_threshold=cfg.detection.patch_diff_threshold,
            min_area_px=cfg.detection.patch_min_area_px,
            max_area_px=cfg.detection.patch_max_area_px,
            min_edge_delta=cfg.detection.patch_min_edge_delta,
            min_confirm_frames=cfg.detection.patch_min_confirm_frames,
        )
        if cfg.detection.enable_small_drop_patch
        else None
    )
    evidence_mgr = EvidenceManager(
        cfg.evidence, cfg.project_root, fps=fps, session_factory=session_factory
    )
    alert_svc = AlertService(cfg.alerts, cfg.project_root)

    frame_idx = 0
    last_det = FrameDetections()
    stride = max(1, cfg.camera.inference_stride)
    print(f"LitterWatch V3 running on source={source_idx} ({detector.device}). Press 'q' or Ctrl+C to stop.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            ts = time.monotonic()
            if frame_idx % stride == 0:
                det = detector.detect_and_track(frame)
                if drop_patch is not None:
                    patch_items = drop_patch.detect_dropped_patches(
                        ts, frame, state_machine.polygon_px, det
                    )
                    if patch_items:
                        det = FrameDetections(persons=det.persons, items=[*det.items, *patch_items])
                last_det = det
            events, overlays = state_machine.update(ts, last_det)
            annotated = draw_annotations(
                frame,
                state_machine.polygon_px,
                last_det,
                overlays,
                banner_text=f"LitterWatch V3 | {cfg.location_name}",
                show_zone=True,
                show_pose=cfg.detection.show_pose_skeleton,
                show_debug=cfg.detection.show_debug_zones,
                hand_link_ratio=cfg.rules.hand_link_ratio,
            )
            evidence_mgr.push_frame(ts, annotated)

            for evt in events:
                with session_factory() as session:
                    inc = Incident(
                        created_at=utc_now(),
                        location_name=cfg.location_name,
                        item_label=evt.item_label,
                        confidence=float(evt.confidence),
                        trigger_reason=evt.trigger_reason,
                        track_id=evt.track_id,
                        owner_track_id=evt.owner_track_id,
                    )
                    session.add(inc)
                    session.commit()
                    session.refresh(inc)
                    snap_p, raw_p, clip_p = evidence_mgr.capture_incident_evidence(
                        incident_id=inc.id,
                        raw_frame=frame,
                        annotated_frame=annotated,
                        timestamp_tag=f"cam_{frame_idx}",
                        async_encode=True,
                    )
                    inc.snapshot_path = snap_p
                    inc.raw_snapshot_path = raw_p
                    inc.clip_path = clip_p
                    session.commit()
                    alert_status = alert_svc.send_incident_alert(inc, session)
                    print(
                        f"[ALERT] Incident #{inc.id}: {evt.item_label} "
                        f"({evt.trigger_reason}) -> alert={alert_status}"
                    )

            if show:
                cv2.imshow("LitterWatch V3 Monitor", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_idx += 1
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()
        evidence_mgr.flush_all(wait=True)
        engine.dispose()


def _run_preflight_check(config_path: str | None) -> int:
    """Verify dependencies, model weights, ffmpeg, test clips, cameras, and database access."""
    cfg = load_config(config_path)
    print(f"LitterWatch V3 Preflight Check ({sys.platform}, Python {sys.version.split()[0]})")
    print("-" * 64)

    ok_all = True
    try:
        import torch

        device_info = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[OK] PyTorch {torch.__version__} (active device fallback: {device_info})")
    except Exception as exc:
        print(f"[FAIL] PyTorch import failed: {exc}")
        ok_all = False

    pose_p = cfg.resolve_path(cfg.detection.pose_model_path)
    obj_p = cfg.resolve_path(cfg.detection.object_model_path)
    for label, mp in (("Pose model", pose_p), ("Object model", obj_p)):
        if mp.exists():
            print(f"[OK] {label}: {mp} ({mp.stat().st_size / (1024 * 1024):.1f} MB)")
        else:
            print(f"[INFO] {label}: {mp} missing locally (will auto-download on first run)")

    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        print(f"[OK] ffmpeg found: {ffmpeg_exe} (H.264 browser clips enabled)")
    else:
        print("[WARN] ffmpeg not found in PATH (OpenCV mp4v fallback will be used; install ffmpeg for inline browser video playback)")

    sample_dir = cfg.resolve_path("data/test_clips")
    sample_count = len(list(sample_dir.rglob("*.mp4"))) if sample_dir.exists() else 0
    print(f"[OK] Built-in test clips found: {sample_count} MP4 file(s) in {sample_dir}")

    try:
        engine, _ = init_engine_and_session(cfg.resolved_database_url())
        engine.dispose()
        print(f"[OK] Database ready: {cfg.resolved_database_url()}")
    except Exception as exc:
        print(f"[FAIL] Database check failed: {exc}")
        ok_all = False

    cams = list_cameras()
    if cams:
        print(f"[OK] Detected {len(cams)} camera(s): " + ", ".join(c["label"] for c in cams))
    else:
        print("[INFO] No webcams detected (you can still run Built-in Test Clips or uploaded videos)")

    return 0 if ok_all else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run LitterWatch V3 unified dashboard (/), Camera Studio (/camera), or CLI monitor."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--source", type=str, default=None, help="Camera index or local video file path")
    parser.add_argument("--serve", action="store_true", help="Launch FastAPI server (/, /#database, /camera)")
    parser.add_argument("--autostart", action="store_true", help="With --serve, start monitoring immediately")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    parser.add_argument("--show", action="store_true", help="Show OpenCV preview window without --serve")
    parser.add_argument("--clahe", action="store_true", help="Enable CLAHE low-light enhancement")
    parser.add_argument("--list-cameras", action="store_true", help="List detected cameras and exit")
    parser.add_argument("--check", action="store_true", help="Run clone/setup preflight diagnostics and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.check:
        return _run_preflight_check(args.config)
    if args.list_cameras:
        cameras = list_cameras()
        if not cameras:
            print("No cameras detected.")
        for cam in cameras:
            kind = "[virtual]" if cam.get("is_virtual") else "[physical]"
            print(f"{cam['id']}: {cam['name']} {kind}")
        return 0

    cfg = load_config(args.config)
    if args.source is not None:
        cfg.camera.source = args.source
    if args.clahe:
        cfg.detection.clahe_low_light = True

    if args.serve:
        app = create_app(
            config_path=Path(args.config) if args.config else None,
            config=cfg,
            autostart=args.autostart,
        )
        host_disp = "127.0.0.1" if args.host == "0.0.0.0" else args.host
        print(f"Dashboard:        http://{host_disp}:{args.port}/")
        print(f"Database Manager: http://{host_disp}:{args.port}/#database")
        print(f"Camera Studio:    http://{host_disp}:{args.port}/camera")
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    src = cfg.camera.source
    if src.isdigit():
        _run_standalone_webcam(cfg, int(src), show=args.show)
        return 0

    video_path = cfg.resolve_path(src)
    engine, session_factory = init_engine_and_session(cfg.resolved_database_url())
    try:
        detector = PoseGuidedDetector(cfg.detection, project_root=cfg.project_root)
        res = LitterWatchPipeline.process_video_file(
            video_path=video_path,
            config=cfg,
            detector=detector,
            session_factory=session_factory,
            save_evidence=True,
            send_alerts=True,
            show_window=args.show,
        )
        print(
            f"Processed {res.total_frames} frames ({res.fps:.1f} FPS) | "
            f"avg inference={res.avg_inference_ms:.1f} ms | "
            f"events={len(res.events)} | incidents={res.incident_ids}"
        )
    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    sys.exit(main())
