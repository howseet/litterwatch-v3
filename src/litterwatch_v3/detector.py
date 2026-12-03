"""Pose-guided object detection and ByteTrack tracking wrapper for LitterWatch V3."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import shutil
from typing import Literal, Protocol
import warnings

import cv2
import numpy as np

from litterwatch_v3.config import DetectionConfig


COCO_KEYPOINT_NAMES: dict[int, str] = {
    0: "nose",
    5: "left_shoulder",
    6: "right_shoulder",
    7: "left_elbow",
    8: "right_elbow",
    9: "left_wrist",
    10: "right_wrist",
    11: "left_hip",
    12: "right_hip",
    13: "left_knee",
    14: "right_knee",
    15: "left_ankle",
    16: "right_ankle",
}

POSE_SKELETON_EDGES: tuple[tuple[str, str], ...] = (
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
)


@dataclass
class TrackedPerson:
    """Tracked person with COCO pose keypoints for wrist/body drop attribution."""

    track_id: str
    confidence: float
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    keypoints: dict[str, tuple[float, float, float]] = field(default_factory=dict)

    @property
    def height_px(self) -> float:
        return max(1.0, self.bbox[3] - self.bbox[1])

    @property
    def width_px(self) -> float:
        return max(1.0, self.bbox[2] - self.bbox[0])

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) * 0.5, (self.bbox[1] + self.bbox[3]) * 0.5)

    @property
    def bottom_center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) * 0.5, self.bbox[3])

    def _confident_points(self, names: tuple[str, ...], min_conf: float = 0.30) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        for name in names:
            kpt = self.keypoints.get(name)
            if kpt is None:
                continue
            x, y, c = kpt
            if c >= min_conf and (x > 0.0 or y > 0.0):
                pts.append((float(x), float(y)))
        return pts

    @property
    def wrists(self) -> list[tuple[float, float]]:
        return self._confident_points(("left_wrist", "right_wrist"))

    @property
    def elbows(self) -> list[tuple[float, float]]:
        return self._confident_points(("left_elbow", "right_elbow"))

    @property
    def ankles(self) -> list[tuple[float, float]]:
        return self._confident_points(("left_ankle", "right_ankle"))


@dataclass
class TrackedItem:
    """Candidate litter or handheld item tracked across frames."""

    track_id: str
    label: str
    source: Literal["yolo", "custom", "footprint_patch"]
    confidence: float
    bbox: tuple[float, float, float, float]
    origin_person_id: str | None = None

    @property
    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    @property
    def bottom_center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, y2)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class FrameDetections:
    """Combined per-frame person pose tracks and candidate item tracks."""

    persons: list[TrackedPerson] = field(default_factory=list)
    items: list[TrackedItem] = field(default_factory=list)


class DetectorProtocol(Protocol):
    """Protocol implemented by PoseGuidedDetector and deterministic test mock detectors."""

    def detect_and_track(self, frame: np.ndarray) -> FrameDetections:
        ...

    def reset_tracker(self) -> None:
        ...

    def apply_config(self, config: DetectionConfig) -> None:
        ...


def apply_clahe_low_light(
    frame: np.ndarray,
    luma_threshold: float = 110.0,
    force: bool = False,
) -> np.ndarray:
    """Enhance low-light frames via LAB L-channel CLAHE when dark or forced."""
    if frame is None or frame.size == 0:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    mean_luma = float(np.mean(l_chan))
    if not force and mean_luma >= luma_threshold:
        return frame
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


class PoseGuidedDetector:
    """Edge-portable YOLO11n-Pose + pluggable object detector with ByteTrack."""

    def __init__(
        self,
        config: DetectionConfig,
        project_root: Path | None = None,
    ) -> None:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            import torch
            from ultralytics import YOLO

            self.config = config.model_copy(deep=True)
            self.project_root = project_root or Path(__file__).resolve().parents[2]
            if config.device == "auto":
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                self.device = config.device

            self.last_profile_error: str | None = None

            self.pose_model = YOLO(self._ensure_weight_path(config.pose_model_path))
            self.object_model = YOLO(self._ensure_weight_path(config.object_model_path))
        self.object_names: dict[int, str] = dict(self.object_model.names)
        self._litter_class_ids: list[int] = self._compute_litter_class_ids(config.litter_class_names)
        self._object_query_classes: list[int] = sorted({0} | set(self._litter_class_ids))

        self.open_vocab_model = None
        self._open_vocab_litter_set: set[str] = set()
        self._open_vocab_signature: str | None = None
        if config.detector_profile == "open_vocab":
            self._init_open_vocab(self.config)

        self.custom_model = None
        self.custom_names: dict[int, str] = {}
        if config.custom_litter_model_path:
            custom_path = self._resolve_model_path(config.custom_litter_model_path)
            if custom_path.exists():
                self.custom_model = YOLO(str(custom_path))
                self.custom_names = dict(self.custom_model.names)

    def _resolve_model_path(self, raw: str) -> Path:
        p = Path(raw)
        if not p.is_absolute():
            p = (self.project_root / p).resolve()
        return p

    def _ensure_weight_path(self, raw: str) -> str:
        """Resolve a local weight/export path, downloading missing .pt checkpoints into models/."""
        resolved = self._resolve_model_path(raw)
        if resolved.exists():
            return str(resolved)
        if resolved.suffix.lower() == ".pt":
            resolved.parent.mkdir(parents=True, exist_ok=True)
            try:
                from ultralytics.utils.downloads import attempt_download_asset

                downloaded = Path(attempt_download_asset(resolved))
                if downloaded.exists():
                    return str(downloaded)
            except Exception:
                pass
            return resolved.name
        return raw

    def _compute_litter_class_ids(self, litter_class_names: list[str]) -> list[int]:
        wanted = {name.strip().lower() for name in litter_class_names}
        return sorted(
            cid for cid, cname in self.object_names.items() if cname.strip().lower() in wanted
        )

    @staticmethod
    def _build_open_vocab_prompts(config: DetectionConfig) -> tuple[list[str], list[str], str]:
        litter = [c.strip() for c in config.open_vocab_litter_classes if c.strip()]
        distractors = [c.strip() for c in config.open_vocab_distractor_classes if c.strip()]
        combined = litter + [d for d in distractors if d.lower() not in {x.lower() for x in litter}]
        payload = json.dumps(
            {
                "model": Path(config.open_vocab_model_path).name,
                "classes": [c.lower() for c in combined],
            },
            sort_keys=True,
        )
        sig = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return litter, combined, sig

    def _resolve_mobileclip_path(self) -> Path:
        """Ensure optional MobileCLIP TorchScript weights are stored under models/ rather than root."""
        models_dir = self.project_root / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        dest = models_dir / "mobileclip_blt.ts"
        if dest.exists():
            return dest
        root_copy = self.project_root / "mobileclip_blt.ts"
        if root_copy.exists():
            try:
                shutil.move(str(root_copy), str(dest))
                if dest.exists():
                    return dest
            except Exception:
                return root_copy
        from ultralytics.utils.downloads import attempt_download_asset

        downloaded = Path(attempt_download_asset(dest))
        return downloaded if downloaded.exists() else dest

    def _load_cached_text_pe(self, sig: str, combined: list[str]):
        """Load precomputed YOLOE prompt embeddings to skip loading 572 MB MobileCLIP at startup."""
        import torch

        candidates = (
            self.project_root / "models" / "yoloe_text_pe_default.pt",
            self.project_root / "models" / ".yoloe_text_pe_cache.pt",
        )
        for cache_path in candidates:
            if not cache_path.exists():
                continue
            try:
                data = torch.load(str(cache_path), map_location="cpu", weights_only=True)
                if not isinstance(data, dict) or "tpe" not in data:
                    continue
                if data.get("sig") == sig:
                    return data["tpe"]
            except Exception:
                continue
        return None

    def _save_cached_text_pe(self, sig: str, combined: list[str], tpe) -> None:
        import torch

        cache_path = self.project_root / "models" / ".yoloe_text_pe_cache.pt"
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"sig": sig, "classes": list(combined), "tpe": tpe.detach().cpu()}, str(cache_path))
        except Exception:
            pass

    def _build_open_vocab_bundle(
        self, config: DetectionConfig
    ) -> tuple[object | None, set[str], str | None, str | None]:
        """Build YOLOE model + prompt embeddings safely without emitting noisy torch.jit warnings."""
        try:
            import torch
            from ultralytics import YOLOE

            model_arg = self._ensure_weight_path(config.open_vocab_model_path)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning)
                model = YOLOE(model_arg)

            litter, combined, sig = self._build_open_vocab_prompts(config)
            if combined:
                tpe = self._load_cached_text_pe(sig, combined)
                if tpe is None:
                    clip_path = self._resolve_mobileclip_path()
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", category=FutureWarning)
                        from ultralytics.nn.text_model import MobileCLIPTS

                        param = next(model.model.parameters())
                        model.model.clip_model = MobileCLIPTS(param.device, weight=str(clip_path))
                        try:
                            tpe = model.model.get_text_pe(combined, cache_clip_model=True)
                        finally:
                            model.model.clip_model = None
                    self._save_cached_text_pe(sig, combined, tpe)
                else:
                    param = next(model.model.parameters())
                    tpe = tpe.to(device=param.device, dtype=param.dtype)
                model.set_classes(combined, tpe)

            return model, {c.lower() for c in litter}, sig, None
        except Exception as exc:
            return None, set(), None, f"Open-vocab profile unavailable, using edge_lite: {exc}"

    def prepare_open_vocab(self, config: DetectionConfig):
        """Prepare Open Vocab model outside realtime locks if active and not yet cached for config."""
        if config.detector_profile != "open_vocab":
            return None
        _, _, sig = self._build_open_vocab_prompts(config)
        if self.open_vocab_model is not None and self._open_vocab_signature == sig:
            return None
        return self._build_open_vocab_bundle(config)

    def _init_open_vocab(self, config: DetectionConfig | None = None) -> None:
        target_cfg = config or self.config
        _, _, sig = self._build_open_vocab_prompts(target_cfg)
        if self.open_vocab_model is not None and self._open_vocab_signature == sig:
            return
        model, litter_set, built_sig, err = self._build_open_vocab_bundle(target_cfg)
        self.open_vocab_model = model
        self._open_vocab_litter_set = litter_set
        self._open_vocab_signature = built_sig
        self.last_profile_error = err

    def apply_config(
        self,
        config: DetectionConfig,
        prepared_open_vocab: tuple[object | None, set[str], str | None, str | None] | None = None,
    ) -> None:
        """Apply live threshold/profile updates without re-opening the video source."""
        self.config = config.model_copy(deep=True)
        self._litter_class_ids = self._compute_litter_class_ids(config.litter_class_names)
        self._object_query_classes = sorted({0} | set(self._litter_class_ids))
        if config.detector_profile == "open_vocab":
            if prepared_open_vocab is not None:
                model, litter_set, sig, err = prepared_open_vocab
                if model is not None:
                    self.open_vocab_model = model
                    self._open_vocab_litter_set = litter_set
                    self._open_vocab_signature = sig
                self.last_profile_error = err
            else:
                self._init_open_vocab(self.config)
        else:
            self.last_profile_error = None

    def reset_tracker(self) -> None:
        """Reset Ultralytics ByteTrack state between independent video clips."""
        for model in (self.pose_model, self.object_model, self.open_vocab_model, self.custom_model):
            if model is None:
                continue
            predictor = getattr(model, "predictor", None)
            if predictor is not None and hasattr(predictor, "trackers"):
                for tracker in predictor.trackers:
                    if hasattr(tracker, "reset"):
                        tracker.reset()

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        if self.config.clahe_low_light:
            return apply_clahe_low_light(
                frame,
                luma_threshold=self.config.low_light_luma_threshold,
                force=False,
            )
        return frame

    def _extract_persons(self, proc_frame: np.ndarray) -> list[TrackedPerson]:
        persons: list[TrackedPerson] = []
        results = self.pose_model.track(
            proc_frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.config.person_conf_threshold,
            imgsz=self.config.imgsz,
            classes=[0],
            device=self.device,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return persons

        r0 = results[0]
        boxes = r0.boxes
        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = [float(c) for c in boxes.conf.cpu().tolist()]
        id_list = (
            [int(tid) for tid in boxes.id.cpu().tolist()]
            if boxes.id is not None
            else [None] * len(xyxy_list)
        )
        kpts_data = r0.keypoints.data.cpu().tolist() if r0.keypoints is not None and r0.keypoints.data is not None else None

        for idx, (xyxy, conf, tid) in enumerate(zip(xyxy_list, conf_list, id_list)):
            kpt_map: dict[str, tuple[float, float, float]] = {}
            if kpts_data is not None and idx < len(kpts_data):
                pts = kpts_data[idx]
                for k_idx, name in COCO_KEYPOINT_NAMES.items():
                    if k_idx < len(pts):
                        kx, ky, kc = pts[k_idx]
                        kpt_map[name] = (float(kx), float(ky), float(kc))
            persons.append(
                TrackedPerson(
                    track_id=f"p:{tid}" if tid is not None else f"p:u{idx}",
                    confidence=conf,
                    bbox=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                    keypoints=kpt_map,
                )
            )
        return persons

    def _extract_items_from_model(
        self,
        model,
        proc_frame: np.ndarray,
        names_map: dict[int, str],
        prefix: str,
        conf: float,
        classes: list[int] | None = None,
        allowed_labels_lower: set[str] | None = None,
    ) -> list[TrackedItem]:
        items: list[TrackedItem] = []
        kwargs: dict = {
            "persist": True,
            "tracker": "bytetrack.yaml",
            "conf": conf,
            "imgsz": self.config.imgsz,
            "device": self.device,
            "verbose": False,
        }
        if classes is not None:
            if not classes:
                return items
            kwargs["classes"] = classes

        results = model.track(proc_frame, **kwargs)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return items

        boxes = results[0].boxes
        if boxes.id is None:
            return items
        xyxy_list = boxes.xyxy.cpu().tolist()
        cls_list = [int(c) for c in boxes.cls.cpu().tolist()]
        conf_list = [float(c) for c in boxes.conf.cpu().tolist()]
        id_list = [int(tid) for tid in boxes.id.cpu().tolist()]

        for xyxy, cid, cconf, tid in zip(xyxy_list, cls_list, conf_list, id_list):
            label = str(names_map.get(cid, cid))
            if allowed_labels_lower is not None and label.strip().lower() not in allowed_labels_lower:
                continue
            items.append(
                TrackedItem(
                    track_id=f"{prefix}:{tid}",
                    label=label,
                    source="custom" if prefix == "m" else "yolo",
                    confidence=cconf,
                    bbox=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                )
            )
        return items

    @staticmethod
    def _bbox_iou(
        b1: tuple[float, float, float, float],
        b2: tuple[float, float, float, float],
    ) -> float:
        ix1 = max(b1[0], b2[0])
        iy1 = max(b1[1], b2[1])
        ix2 = min(b1[2], b2[2])
        iy2 = min(b1[3], b2[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
        a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
        denom = a1 + a2 - inter
        return (inter / denom) if denom > 0.0 else 0.0

    def detect_and_track(self, frame: np.ndarray) -> FrameDetections:
        proc_frame = self._preprocess(frame)
        persons = self._extract_persons(proc_frame)

        items: list[TrackedItem] = []
        if self.config.detector_profile == "open_vocab" and self.open_vocab_model is not None:
            ov_names = dict(getattr(self.open_vocab_model, "names", {}) or {})
            items.extend(
                self._extract_items_from_model(
                    self.open_vocab_model,
                    proc_frame,
                    ov_names,
                    prefix="v",
                    conf=self.config.conf_threshold,
                    allowed_labels_lower=self._open_vocab_litter_set,
                )
            )
        else:
            obj_raw = self._extract_items_from_model(
                self.object_model,
                proc_frame,
                self.object_names,
                prefix="c",
                conf=min(self.config.conf_threshold, self.config.person_conf_threshold),
                classes=self._object_query_classes,
            )
            for det_obj in obj_raw:
                if det_obj.label.strip().lower() == "person":
                    if det_obj.confidence >= self.config.person_conf_threshold:
                        if not any(self._bbox_iou(det_obj.bbox, p.bbox) >= 0.35 for p in persons):
                            persons.append(
                                TrackedPerson(
                                    track_id=f"pf:{det_obj.track_id}",
                                    confidence=det_obj.confidence,
                                    bbox=det_obj.bbox,
                                    keypoints={},
                                )
                            )
                elif det_obj.confidence >= self.config.conf_threshold:
                    items.append(det_obj)

        if self.custom_model is not None:
            items.extend(
                self._extract_items_from_model(
                    self.custom_model,
                    proc_frame,
                    self.custom_names,
                    prefix="m",
                    conf=self.config.custom_conf_threshold,
                )
            )

        return FrameDetections(persons=persons, items=items)
