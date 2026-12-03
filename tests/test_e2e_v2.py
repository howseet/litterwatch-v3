"""End-to-end V2 pipeline, evaluation benchmark, and real YOLO11n-Pose + YOLO11n CPU smoke tests."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from litterwatch_v3.detector import FrameDetections, PoseGuidedDetector, TrackedItem, TrackedPerson
from litterwatch_v3.pipeline import LitterWatchPipeline

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluate import render_markdown_report, run_evaluation  # noqa: E402


class _SeqMockDetector:
    def __init__(self, frame_fn) -> None:
        self.frame_fn = frame_fn
        self.frame_idx = 0
        self.device = "cpu-mock"

    def reset_tracker(self) -> None:
        self.frame_idx = 0

    def apply_config(self, config) -> None:
        pass

    def detect_and_track(self, frame: np.ndarray) -> FrameDetections:
        res = self.frame_fn(self.frame_idx, frame)
        self.frame_idx += 1
        return res


def _make_video(out_path: Path, num_frames: int, fps: float = 10.0, draw_fn=None) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frame = np.full((360, 640, 3), 50, dtype=np.uint8)
            if draw_fn is not None:
                draw_fn(i, frame)
            writer.write(frame)
    finally:
        writer.release()
    return out_path


def _pos_scenario(i: int, frame: np.ndarray) -> FrameDetections:
    if i < 22:
        return FrameDetections()
    if i < 32:
        return FrameDetections(
            persons=[
                TrackedPerson(
                    "p:1",
                    0.93,
                    (270, 120, 340, 300),
                    {"right_wrist": (318, 225, 0.90)},
                )
            ],
            items=[TrackedItem("c:1", "bottle", "yolo", 0.88, (305, 215, 330, 255))],
        )
    return FrameDetections(
        persons=[TrackedPerson("p:1", 0.92, (40, 120, 110, 300))],
        items=[TrackedItem("c:1", "bottle", "yolo", 0.88, (305, 225, 330, 265))],
    )


def _neg_pickup_scenario(i: int, frame: np.ndarray) -> FrameDetections:
    if i < 22:
        return FrameDetections()
    if i < 65:
        return FrameDetections(
            persons=[TrackedPerson("p:2", 0.91, (275, 120, 345, 300))],
            items=[TrackedItem("c:2", "backpack", "yolo", 0.85, (305, 235, 340, 285))],
        )
    return FrameDetections(persons=[TrackedPerson("p:2", 0.91, (30, 120, 100, 300))])


def test_e2e_pipeline_and_evaluation_v2(temp_db, tmp_path: Path):
    cfg, session_factory = temp_db
    pos_vid = _make_video(
        tmp_path / "in" / "pos.mp4",
        90,
        draw_fn=lambda i, f: cv2.rectangle(f, (305, 225), (330, 265), (220, 210, 40), -1) if i >= 22 else None,
    )
    neg_vid = _make_video(
        tmp_path / "in" / "neg.mp4",
        90,
        draw_fn=lambda i, f: cv2.rectangle(f, (305, 235), (340, 285), (40, 180, 220), -1) if 22 <= i < 65 else None,
    )

    res = LitterWatchPipeline.process_video_file(
        video_path=pos_vid,
        config=cfg,
        detector=_SeqMockDetector(_pos_scenario),
        session_factory=session_factory,
        save_evidence=True,
        send_alerts=True,
    )
    assert len(res.events) == 1
    assert res.events[0].trigger_reason == "held_and_dropped"
    assert len(res.incident_ids) == 1
    clips = list(cfg.resolve_path(cfg.evidence.clips_dir).glob("*.mp4"))
    assert len(clips) == 1 and clips[0].stat().st_size > 0
    outbox = list(cfg.resolve_path(cfg.alerts.outbox_dir).glob("*.html"))
    assert len(outbox) == 1

    manifest_csv = tmp_path / "manifest.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "filepath", "expected_label", "scenario", "lighting", "zone_override"])
        w.writerow(["L01", str(pos_vid), "littering", "held_and_dropped", "bright", ""])
        w.writerow(["N01", str(neg_vid), "non_littering", "set_down_pickup", "dim", ""])

    class _AltDet:
        def __init__(self) -> None:
            self.clip = -1
            self.idx = 0
            self.device = "cpu-mock"

        def reset_tracker(self) -> None:
            self.clip += 1
            self.idx = 0

        def apply_config(self, config) -> None:
            pass

        def detect_and_track(self, frame):
            fn = _pos_scenario if self.clip == 0 else _neg_pickup_scenario
            out = fn(self.idx, frame)
            self.idx += 1
            return out

    report = run_evaluation(
        manifest_path=manifest_csv,
        config=cfg,
        detector=_AltDet(),
        work_dir=tmp_path / "eval_work",
    )
    assert report["summary"]["tp"] == 1
    assert report["summary"]["tn"] == 1
    assert report["summary"]["checks"]["overall_pass"] is True
    assert "LitterWatch V3 Prototype Benchmark Report" in render_markdown_report(report)


def test_real_yolo11n_pose_and_object_cpu_smoke(temp_app_config):
    """Verify real yolo11n-pose.pt + yolo11n.pt + ByteTrack loads and tracks on CPU."""
    cfg, _ = temp_app_config
    cfg.detection.device = "cpu"
    detector = PoseGuidedDetector(cfg.detection, project_root=cfg.project_root)

    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    for _ in range(3):
        det = detector.detect_and_track(frame)
        assert isinstance(det, FrameDetections)
    detector.reset_tracker()
    det_after = detector.detect_and_track(frame)
    assert isinstance(det_after, FrameDetections)
