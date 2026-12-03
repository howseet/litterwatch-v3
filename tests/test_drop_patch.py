"""Tests for PersonFootprintDropDetector: cloths, dumbbells, small wrappers, shadow/distant rejection."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from litterwatch_v3.config import polygon_to_pixels
from litterwatch_v3.detector import FrameDetections, TrackedPerson
from litterwatch_v3.drop_patch import PersonFootprintDropDetector
from litterwatch_v3.pipeline import LitterWatchPipeline


class _SeqDetector:
    def __init__(self, frame_fn) -> None:
        self.frame_fn = frame_fn
        self.idx = 0
        self.device = "cpu-mock"

    def reset_tracker(self) -> None:
        self.idx = 0

    def apply_config(self, config) -> None:
        pass

    def detect_and_track(self, frame: np.ndarray) -> FrameDetections:
        res = self.frame_fn(self.idx, frame)
        self.idx += 1
        return res


def _write_video(
    out_path: Path,
    num_frames: int,
    draw_fn,
    fps: float = 10.0,
    width: int = 640,
    height: int = 360,
    tiled: bool = False,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), 205, dtype=np.uint8)
            if tiled:
                for gx in range(0, width, 80):
                    cv2.line(frame, (gx, 0), (gx, height), (175, 175, 175), 2)
                for gy in range(0, height, 80):
                    cv2.line(frame, (0, gy), (width, gy), (175, 175, 175), 2)
            draw_fn(i, frame)
            writer.write(frame)
    finally:
        writer.release()
    return out_path


def test_soft_shadow_and_distant_fixture_still_produce_zero_alerts(temp_db, tmp_path: Path):
    """Changes far from any person's hand/foot trail AND soft low-edge shadows produce 0 alerts."""
    cfg, session_factory = temp_db
    cfg.rules.hotspot_polygon = [[0.1, 0.2], [0.9, 0.2], [0.9, 0.95], [0.1, 0.95]]

    def _draw_scene(i: int, frame: np.ndarray) -> None:
        if 25 <= i <= 40:
            cv2.rectangle(frame, (80, 110), (150, 310), (60, 50, 40), -1)
        if i >= 26:
            cv2.rectangle(frame, (500, 240), (540, 275), (30, 30, 30), -1)
        if i >= 30:
            overlay = frame.copy()
            cv2.circle(overlay, (135, 300), 26, (165, 165, 165), -1)
            cv2.GaussianBlur(overlay, (31, 31), 12, dst=overlay)
            frame[:] = overlay

    vid = _write_video(tmp_path / "shadow_distant.mp4", 90, _draw_scene)

    def _det(i: int, frame: np.ndarray) -> FrameDetections:
        if 25 <= i <= 40:
            return FrameDetections(
                persons=[
                    TrackedPerson(
                        track_id="p:1",
                        confidence=0.92,
                        bbox=(80, 110, 150, 310),
                        keypoints={"right_wrist": (145, 200, 0.9)},
                    )
                ]
            )
        return FrameDetections()

    res = LitterWatchPipeline.process_video_file(
        video_path=vid,
        config=cfg,
        detector=_SeqDetector(_det),
        session_factory=session_factory,
        save_evidence=False,
        send_alerts=False,
    )
    assert len(res.events) == 0


def test_small_wrapper_dropped_inside_person_footprint_triggers(temp_db, tmp_path: Path):
    """Unrecognized crisp small wrapper dropped inside person's hand/foot footprint triggers."""
    cfg, session_factory = temp_db
    cfg.rules.hotspot_polygon = [[0.1, 0.3], [0.9, 0.3], [0.9, 0.95], [0.1, 0.95]]

    def _draw_drop(i: int, frame: np.ndarray) -> None:
        if 25 <= i <= 36:
            cv2.rectangle(frame, (260, 110), (330, 310), (55, 50, 45), -1)
        if i >= 32:
            cv2.rectangle(frame, (342, 268), (366, 286), (30, 45, 210), -1)

    vid = _write_video(tmp_path / "wrapper_drop.mp4", 90, _draw_drop)

    def _det(i: int, frame: np.ndarray) -> FrameDetections:
        if 25 <= i <= 36:
            return FrameDetections(
                persons=[
                    TrackedPerson(
                        track_id="p:7",
                        confidence=0.93,
                        bbox=(260, 110, 330, 310),
                        keypoints={"right_wrist": (345, 225, 0.92)},
                    )
                ]
            )
        return FrameDetections()

    res = LitterWatchPipeline.process_video_file(
        video_path=vid,
        config=cfg,
        detector=_SeqDetector(_det),
        session_factory=session_factory,
        save_evidence=False,
        send_alerts=False,
    )
    assert len(res.events) == 1
    assert res.events[0].trigger_reason == "person_footprint_drop"
    assert res.events[0].owner_track_id == "p:7"
    assert res.events[0].track_id.startswith("fg:")


def test_large_uniform_cloth_and_matte_dumbbell_register_in_720p(temp_db, tmp_path: Path):
    """Large neutral cloth (person exits completely) AND matte dark dumbbell (wrists occluded) both register."""
    cfg, session_factory = temp_db
    cfg.rules.hotspot_polygon = [[0.15, 0.35], [0.85, 0.35], [0.85, 0.97], [0.15, 0.97]]

    # 1. Large uniform white/grey cloth dropped inside 1280x720 tiled floor, then person exits completely
    #    Frame empty from t=3.1s through t=10.5s (survives well past trail_lookback_s)
    def _draw_cloth(i: int, frame: np.ndarray) -> None:
        if 22 <= i <= 30:
            cv2.rectangle(frame, (440, 180), (575, 600), (65, 55, 50), -1)
        if i >= 26:
            # Uniform light cloth (190x140 px, neutral low chroma)
            cv2.rectangle(frame, (585, 470), (775, 610), (242, 242, 242), -1)

    cloth_vid = _write_video(
        tmp_path / "cloth_drop.mp4",
        105,
        _draw_cloth,
        fps=10.0,
        width=1280,
        height=720,
        tiled=True,
    )

    def _det_cloth(i: int, frame: np.ndarray) -> FrameDetections:
        if 22 <= i <= 30:
            return FrameDetections(
                persons=[
                    TrackedPerson(
                        track_id="p:cloth",
                        confidence=0.92,
                        bbox=(440, 180, 575, 600),
                        keypoints={"right_wrist": (585, 410, 0.9)},
                    )
                ]
            )
        return FrameDetections()

    cloth_res = LitterWatchPipeline.process_video_file(
        video_path=cloth_vid,
        config=cfg,
        detector=_SeqDetector(_det_cloth),
        session_factory=session_factory,
        save_evidence=False,
        send_alerts=False,
    )
    assert len(cloth_res.events) == 1
    assert cloth_res.events[0].trigger_reason == "person_footprint_drop"
    assert cloth_res.events[0].owner_track_id == "p:cloth"

    # 2. Matte dark grey dumbbell set beside person with OCCLUDED wrists (keypoints={}),
    #    then person steps 80 px left while staying in frame (require_walk_away=False)
    def _draw_dumbbell(i: int, frame: np.ndarray) -> None:
        if 22 <= i <= 32:
            cv2.rectangle(frame, (480, 180), (620, 600), (60, 50, 45), -1)
        elif i > 32:
            cv2.rectangle(frame, (380, 180), (520, 600), (60, 50, 45), -1)
        if i >= 27:
            # Matte dark grey dumbbell (140x70 px, neutral low chroma)
            cv2.rectangle(frame, (635, 515), (775, 585), (125, 125, 125), -1)

    db_vid = _write_video(
        tmp_path / "dumbbell_drop.mp4",
        95,
        _draw_dumbbell,
        fps=10.0,
        width=1280,
        height=720,
    )

    def _det_dumbbell(i: int, frame: np.ndarray) -> FrameDetections:
        if 22 <= i <= 32:
            return FrameDetections(
                persons=[TrackedPerson("p:db", 0.90, (480, 180, 620, 600), keypoints={})]
            )
        if i > 32:
            return FrameDetections(
                persons=[TrackedPerson("p:db", 0.90, (380, 180, 520, 600), keypoints={})]
            )
        return FrameDetections()

    db_res = LitterWatchPipeline.process_video_file(
        video_path=db_vid,
        config=cfg,
        detector=_SeqDetector(_det_dumbbell),
        session_factory=session_factory,
        save_evidence=False,
        send_alerts=False,
    )
    assert len(db_res.events) == 1
    assert db_res.events[0].trigger_reason == "person_footprint_drop"
    assert db_res.events[0].owner_track_id == "p:db"


def test_person_present_during_warmup_does_not_create_ghost_false_alarm(temp_db, tmp_path: Path):
    """Person standing in frame during entire 2.0s warmup and leaving empty-handed triggers 0 events."""
    cfg, session_factory = temp_db
    cfg.rules.hotspot_polygon = [[0.15, 0.35], [0.85, 0.35], [0.85, 0.97], [0.15, 0.97]]

    def _draw_warmup_person(i: int, frame: np.ndarray) -> None:
        if i <= 24:
            cv2.rectangle(frame, (500, 180), (640, 600), (50, 45, 40), -1)

    vid = _write_video(
        tmp_path / "warmup_person.mp4",
        90,
        _draw_warmup_person,
        fps=10.0,
        width=1280,
        height=720,
    )

    def _det(i: int, frame: np.ndarray) -> FrameDetections:
        if i <= 24:
            return FrameDetections(
                persons=[TrackedPerson("p:warm", 0.91, (500, 180, 640, 600), keypoints={})]
            )
        return FrameDetections()

    res = LitterWatchPipeline.process_video_file(
        video_path=vid,
        config=cfg,
        detector=_SeqDetector(_det),
        session_factory=session_factory,
        save_evidence=False,
        send_alerts=False,
    )
    assert len(res.events) == 0


def test_global_camera_shift_recalibrates_drop_patch():
    dp = PersonFootprintDropDetector(warmup_seconds=1.0, camera_shift_frames=4)
    poly = polygon_to_pixels([[0.1, 0.2], [0.9, 0.2], [0.9, 0.9], [0.1, 0.9]], 320, 240)

    scene_a = np.full((240, 320, 3), 200, dtype=np.uint8)
    for i in range(10):
        dp.detect_dropped_patches(i * 0.2, scene_a, poly, FrameDetections())
    assert dp.is_ready

    scene_b = np.full((240, 320, 3), 40, dtype=np.uint8)
    cv2.rectangle(scene_b, (90, 90), (150, 170), (20, 170, 20), -1)
    for j in range(6):
        dp.detect_dropped_patches(2.5 + j * 0.2, scene_b, poly, FrameDetections())
    assert not dp.is_ready
