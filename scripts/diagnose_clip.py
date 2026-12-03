"""Per-second diagnostic trace runner for real YOLO11n-Pose + drop-patch debugging."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from litterwatch_v3.config import load_config  # noqa: E402
from litterwatch_v3.detector import FrameDetections, PoseGuidedDetector  # noqa: E402
from litterwatch_v3.drop_patch import PersonFootprintDropDetector  # noqa: E402
from litterwatch_v3.pipeline import draw_annotations  # noqa: E402
from litterwatch_v3.rules import HoldToDropStateMachine  # noqa: E402


def diagnose_video(
    video_path: Path,
    config_path: Path | None = None,
    zone_override: list[list[float]] | None = None,
    stride: int | None = None,
    save_video: Path | None = None,
    sample_interval_s: float = 1.0,
) -> dict:
    cfg = load_config(config_path)
    rule_cfg = cfg.rules.model_copy(deep=True)
    if zone_override is not None:
        rule_cfg.hotspot_polygon = zone_override

    detector = PoseGuidedDetector(cfg.detection, project_root=cfg.project_root)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or cfg.camera.target_fps)
    if fps <= 0.1 or fps > 120.0:
        fps = cfg.camera.target_fps
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or cfg.camera.frame_width)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or cfg.camera.frame_height)
    inf_stride = max(1, stride if stride is not None else cfg.camera.inference_stride)

    sm = HoldToDropStateMachine(rule_cfg, w, h)
    dp = (
        PersonFootprintDropDetector(
            warmup_seconds=rule_cfg.warmup_seconds,
            trail_lookback_s=rule_cfg.trail_lookback_s,
            diff_threshold=cfg.detection.patch_diff_threshold,
            min_area_px=cfg.detection.patch_min_area_px,
            max_area_px=cfg.detection.patch_max_area_px,
            min_edge_delta=cfg.detection.patch_min_edge_delta,
            min_confirm_frames=cfg.detection.patch_min_confirm_frames,
        )
        if cfg.detection.enable_small_drop_patch
        else None
    )

    writer = None
    if save_video is not None:
        save_video.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(save_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_idx = 0
    last_det = FrameDetections()
    last_log_ts = -999.0
    all_events = []

    print(f"=== Diagnosing {video_path.name} ({w}x{h} @ {fps:.1f}fps, stride={inf_stride}) ===")
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            ts = frame_idx / fps
            if frame_idx % inf_stride == 0:
                det = detector.detect_and_track(frame)
                if dp is not None:
                    patches = dp.detect_dropped_patches(ts, frame, sm.polygon_px, det)
                    if patches:
                        det = FrameDetections(persons=det.persons, items=[*det.items, *patches])
                last_det = det

            events, overlays = sm.update(ts, last_det)
            for ev in events:
                all_events.append(ev)
                print(
                    f"  [EVENT t={ev.timestamp_s:.2f}s] {ev.track_id} {ev.item_label} "
                    f"reason={ev.trigger_reason} owner={ev.owner_track_id} conf={ev.confidence:.2f}"
                )

            if (ts - last_log_ts) >= sample_interval_s:
                last_log_ts = ts
                p_str = [f"{p.track_id}(w={len(p.wrists)})" for p in last_det.persons]
                y_str = [f"{i.track_id}:{i.label}({i.source})" for i in last_det.items]
                ov_str = [f"{o.track_id}:{o.state}({o.stationary_elapsed_s:.1f}s)" for o in overlays]
                pending_str = []
                if dp is not None:
                    _, pblobs = dp.get_debug_overlays()
                    pending_str = [f"cand@{[int(x) for x in b]}x{c}" for b, c in pblobs]
                print(
                    f"  t={ts:5.1f}s | persons={p_str} | items={y_str} | ov={ov_str}"
                    + (f" | pending={pending_str}" if pending_str else "")
                )

            if writer is not None:
                dbg_fp, dbg_bl = dp.get_debug_overlays() if dp is not None else ([], [])
                ann = draw_annotations(
                    frame,
                    sm.polygon_px,
                    last_det,
                    overlays,
                    banner_text=f"DIAG t={ts:.1f}s | {video_path.name}",
                    show_zone=True,
                    show_pose=True,
                    show_debug=True,
                    hand_link_ratio=rule_cfg.hand_link_ratio,
                    debug_footprints=dbg_fp,
                    debug_pending_blobs=dbg_bl,
                )
                writer.write(ann)
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    print(f"=== Done: {frame_idx} frames, {len(all_events)} event(s) ===")
    return {"frames": frame_idx, "events": all_events}


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose LitterWatch V3 detection timeline on a clip.")
    parser.add_argument("video", help="Path to video clip")
    parser.add_argument("--config", default=None)
    parser.add_argument("--zone", default=None, help="JSON polygon override")
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--save-video", default=None)
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args()

    zone = json.loads(args.zone) if args.zone else None
    diagnose_video(
        Path(args.video),
        config_path=Path(args.config) if args.config else None,
        zone_override=zone,
        stride=args.stride,
        save_video=Path(args.save_video) if args.save_video else None,
        sample_interval_s=args.interval,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
