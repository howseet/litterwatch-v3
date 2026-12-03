"""Regression tests for V3 Open Vocab caching, warning suppression, and pipeline startup status."""

from __future__ import annotations

import shutil
import time
import warnings
from pathlib import Path

from litterwatch_v3.config import load_config
from litterwatch_v3.detector import FrameDetections, PoseGuidedDetector
from litterwatch_v3.pipeline import LivePipelineManager


def test_open_vocab_default_uses_cached_embeddings_without_torch_jit(monkeypatch):
    import torch

    project_root = Path(__file__).resolve().parents[1]
    cfg = load_config(project_root / "config.yaml")
    if not (project_root / cfg.detection.open_vocab_model_path).exists():
        return

    def _forbid_jit_load(*args, **kwargs):
        raise AssertionError("torch.jit._serialization.load should not run for default Open Vocab prompts")

    monkeypatch.setattr(torch.jit._serialization, "load", _forbid_jit_load)
    cfg.detection.detector_profile = "open_vocab"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        detector = PoseGuidedDetector(cfg.detection, project_root=project_root)

    assert detector.last_profile_error is None
    assert detector.open_vocab_model is not None
    jit_warnings = [w for w in caught if "torch.jit.load" in str(w.message)]
    assert not jit_warnings


def test_resolve_mobileclip_moves_root_copy_into_models_dir(temp_db):
    cfg, _ = temp_db
    root_clip = cfg.project_root / "mobileclip_blt.ts"
    root_clip.write_bytes(b"stub-mobileclip")

    detector = PoseGuidedDetector(cfg.detection, project_root=cfg.project_root)
    resolved = detector._resolve_mobileclip_path()

    expected = cfg.project_root / "models" / "mobileclip_blt.ts"
    assert resolved == expected
    assert expected.exists()
    assert not root_clip.exists()


def test_live_pipeline_reports_initializing_phase_and_prepares_outside_lock(temp_db):
    cfg, session_factory = temp_db
    sample_clip = Path(__file__).resolve().parents[1] / "data" / "test_clips" / "generated" / "gen_pos_bottle_drop.mp4"
    local_clip = cfg.project_root / "sample.mp4"
    shutil.copy2(sample_clip, local_clip)

    class SlowMockDetector:
        def __init__(self) -> None:
            self.device = "cpu"
            self.last_profile_error = None
            self.prepared_called = False
            self.applied_with_prepared = False
            time.sleep(0.15)

        def detect_and_track(self, frame):
            return FrameDetections()

        def reset_tracker(self):
            return None

        def prepare_open_vocab(self, new_det):
            self.prepared_called = new_det.detector_profile == "open_vocab"
            return ("stub_ov_model", {"bottle"}, "sig", None)

        def apply_config(self, new_det, prepared_open_vocab=None):
            if prepared_open_vocab is not None:
                self.applied_with_prepared = True

    mgr = LivePipelineManager(
        cfg,
        session_factory,
        detector_factory=lambda _c: SlowMockDetector(),
    )
    try:
        st_start = mgr.start(source=str(local_clip), loop_video=True)
        assert st_start["running"] is True
        assert st_start["initializing"] is True
        assert "Loading" in st_start["phase_message"]
        placeholder = mgr.get_latest_jpeg(hide_zone=False)
        assert len(placeholder) > 500

        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            cur = mgr.status()
            if not cur["initializing"] and cur["frame_count"] >= 2:
                break
            time.sleep(0.05)

        cur = mgr.status()
        assert cur["running"] is True
        assert cur["initializing"] is False
        assert cur["frame_count"] >= 2
        assert cur["phase_message"] == "Live"

        mgr.update_vision_config({"detector_profile": "open_vocab"}, persist=False)
        assert mgr._detector.prepared_called is True
        assert mgr._detector.applied_with_prepared is True

        # Rapid source switch does not allow an older thread exit to clobber the active run
        st_second = mgr.start(source=str(local_clip), clahe_low_light=True, loop_video=True)
        assert st_second["running"] is True
        time.sleep(0.25)
        assert mgr.status()["running"] is True
    finally:
        mgr.stop()
