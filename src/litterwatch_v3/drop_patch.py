"""Person-footprint-gated drop patch detector for dropped non-COCO items (cloths, wrappers, gear)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from litterwatch_v3.detector import FrameDetections, TrackedItem, TrackedPerson


@dataclass
class _FootprintSample:
    timestamp_s: float
    person_id: str
    cx: float
    cy: float
    radius_px: float


@dataclass
class _FootprintRect:
    timestamp_s: float
    person_id: str
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass
class _BlobTrack:
    blob_id: int
    centroid: tuple[float, float]
    bbox: tuple[float, float, float, float]
    last_seen_ts: float
    confirm_count: int
    origin_person_id: str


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


def _point_in_bbox(pt: tuple[float, float], bbox: tuple[float, float, float, float]) -> bool:
    return bbox[0] <= pt[0] <= bbox[2] and bbox[1] <= pt[1] <= bbox[3]


def _point_to_rect_distance(pt: tuple[float, float], rect: tuple[float, float, float, float]) -> float:
    dx = max(0.0, rect[0] - pt[0], pt[0] - rect[2])
    dy = max(0.0, rect[1] - pt[1], pt[1] - rect[3])
    return math.hypot(dx, dy)


def _sobel_magnitude(bgr_frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


class PersonFootprintDropDetector:
    """Detects newly dropped non-COCO objects strictly born inside recent person footprints.

    1. Birth provenance is gated strictly to `footprint_mask` (recent person wrist,
       ankle, and lower-body reach footprints inside the sensing frame).
    2. Once born, `_BlobTrack` stays tracked inside `active_blob_mask` even after the
       person walks out of frame and `_trails` expire, so the stationary timer can finish.
    3. Unobstructed background pixels occluded during warmup initialize cleanly on first reveal.
    4. Scale-invariant contour perimeter-band Sobel delta detects uniform matte cloths
       and neutral dark/light objects while still rejecting smooth soft shadows.
    """

    def __init__(
        self,
        warmup_seconds: float = 2.0,
        trail_lookback_s: float = 6.0,
        diff_threshold: float = 18.0,
        min_area_px: int = 120,
        max_area_px: int = 180000,
        min_edge_delta: float = 16.0,
        min_confirm_frames: int = 2,
        person_mask_margin_px: int = 10,
        max_match_dist_px: float = 55.0,
        stale_blob_timeout_s: float = 1.8,
        camera_shift_fraction: float = 0.35,
        camera_shift_frames: int = 5,
        ema_alpha: float = 0.004,
    ) -> None:
        self.warmup_seconds = max(0.0, float(warmup_seconds))
        self.trail_lookback_s = max(0.5, float(trail_lookback_s))
        self.diff_threshold = float(diff_threshold)
        self.min_area_px = max(16, int(min_area_px))
        self.max_area_px = max(self.min_area_px, int(max_area_px))
        self.min_edge_delta = max(0.0, float(min_edge_delta))
        self.min_confirm_frames = max(1, int(min_confirm_frames))
        self.person_mask_margin_px = max(0, int(person_mask_margin_px))
        self.max_match_dist_px = float(max_match_dist_px)
        self.stale_blob_timeout_s = float(stale_blob_timeout_s)
        self.camera_shift_fraction = float(camera_shift_fraction)
        self.camera_shift_frames = max(1, int(camera_shift_frames))
        self.ema_alpha = float(ema_alpha)

        self._first_ts: float | None = None
        self._bg_bgr: np.ndarray | None = None
        self._bg_lab: np.ndarray | None = None
        self._bg_sobel: np.ndarray | None = None
        self._bg_init_mask: np.ndarray | None = None
        self._is_ready: bool = False
        self._shift_streak: int = 0
        self._next_blob_id: int = 1
        self._blob_tracks: dict[int, _BlobTrack] = {}
        self._trails: deque[_FootprintSample] = deque()
        self._rect_trails: deque[_FootprintRect] = deque()
        self._last_debug_footprints: list[np.ndarray] = []

        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    @property
    def is_ready(self) -> bool:
        return self._is_ready

    def warmup_remaining_s(self, timestamp_s: float) -> float:
        if self._is_ready:
            return 0.0
        if self._first_ts is None:
            return self.warmup_seconds
        return max(0.0, self.warmup_seconds - (timestamp_s - self._first_ts))

    def reset(self) -> None:
        self._first_ts = None
        self._bg_bgr = None
        self._bg_lab = None
        self._bg_sobel = None
        self._bg_init_mask = None
        self._is_ready = False
        self._shift_streak = 0
        self._blob_tracks.clear()
        self._trails.clear()
        self._rect_trails.clear()
        self._last_debug_footprints.clear()

    def get_debug_overlays(self) -> tuple[list[np.ndarray], list[tuple[tuple[float, float, float, float], int]]]:
        """Return active footprint contours and pending blob bounding boxes for HUD debugging."""
        pending = [
            (tr.bbox, tr.confirm_count)
            for tr in self._blob_tracks.values()
            if tr.confirm_count < self.min_confirm_frames
        ]
        return list(self._last_debug_footprints), pending

    def _init_reference(
        self, timestamp_s: float, frame: np.ndarray, person_mask: np.ndarray
    ) -> None:
        self._first_ts = timestamp_s
        self._bg_bgr = frame.astype(np.float32)
        self._bg_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        self._bg_sobel = _sobel_magnitude(frame)
        self._bg_init_mask = person_mask == 0
        self._is_ready = self.warmup_seconds <= 0.0
        self._shift_streak = 0
        self._blob_tracks.clear()
        self._trails.clear()
        self._rect_trails.clear()
        self._last_debug_footprints.clear()

    @staticmethod
    def _build_person_mask(
        persons: list[TrackedPerson],
        height: int,
        width: int,
        margin_px: int,
    ) -> np.ndarray:
        mask = np.zeros((height, width), dtype=np.uint8)
        for p in persons:
            x1 = max(0, int(math.floor(p.bbox[0])) - margin_px)
            y1 = max(0, int(math.floor(p.bbox[1])) - margin_px)
            x2 = min(width, int(math.ceil(p.bbox[2])) + margin_px)
            y2 = min(height, int(math.ceil(p.bbox[3])) + margin_px)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 255
        return mask

    @staticmethod
    def _build_zone_mask(polygon_px: np.ndarray, height: int, width: int) -> np.ndarray:
        if len(polygon_px) < 3:
            return np.full((height, width), 255, dtype=np.uint8)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [polygon_px], 255)
        return mask

    def _record_person_trails(
        self,
        timestamp_s: float,
        persons: list[TrackedPerson],
        height: int,
        width: int,
    ) -> None:
        cutoff = timestamp_s - self.trail_lookback_s
        while self._trails and self._trails[0].timestamp_s < cutoff:
            self._trails.popleft()
        while self._rect_trails and self._rect_trails[0].timestamp_s < cutoff:
            self._rect_trails.popleft()

        for p in persons:
            h_px = max(40.0, p.height_px)
            w_px = max(20.0, p.width_px)
            x1, y1, x2, y2 = p.bbox

            # Lower-body & floor reach rectangle (catches drops even when wrists are occluded)
            rx1 = max(0, int(math.floor(x1 - 0.35 * w_px)))
            ry1 = max(0, int(math.floor(y1 + 0.35 * h_px)))
            rx2 = min(width, int(math.ceil(x2 + 0.35 * w_px)))
            ry2 = min(height, int(math.ceil(y2 + 0.10 * h_px)))
            if rx2 > rx1 and ry2 > ry1:
                self._rect_trails.append(_FootprintRect(timestamp_s, p.track_id, rx1, ry1, rx2, ry2))

            bc_x, bc_y = p.bottom_center
            self._trails.append(_FootprintSample(timestamp_s, p.track_id, bc_x, bc_y, max(36.0, 0.32 * h_px)))

            for wx, wy in p.wrists:
                hand_r = max(30.0, 0.28 * h_px)
                self._trails.append(_FootprintSample(timestamp_s, p.track_id, wx, wy, hand_r))
                self._trails.append(
                    _FootprintSample(
                        timestamp_s,
                        p.track_id,
                        wx,
                        min(float(height - 1), max(wy, min(y2 + 0.08 * h_px, wy + 0.30 * h_px))),
                        hand_r,
                    )
                )
            for ax, ay in p.ankles:
                self._trails.append(_FootprintSample(timestamp_s, p.track_id, ax, ay, max(28.0, 0.26 * h_px)))

    def _build_footprint_mask(self, height: int, width: int) -> np.ndarray:
        mask = np.zeros((height, width), dtype=np.uint8)
        for r in self._rect_trails:
            mask[r.y1 : r.y2, r.x1 : r.x2] = 255
        for s in self._trails:
            cv2.circle(
                mask,
                (int(round(s.cx)), int(round(s.cy))),
                max(8, int(round(s.radius_px))),
                255,
                -1,
            )
        return mask

    def _build_active_blob_mask(self, height: int, width: int, pad_px: int = 24) -> np.ndarray:
        mask = np.zeros((height, width), dtype=np.uint8)
        for tr in self._blob_tracks.values():
            x1 = max(0, int(math.floor(tr.bbox[0])) - pad_px)
            y1 = max(0, int(math.floor(tr.bbox[1])) - pad_px)
            x2 = min(width, int(math.ceil(tr.bbox[2])) + pad_px)
            y2 = min(height, int(math.ceil(tr.bbox[3])) + pad_px)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 255
        return mask

    def _nearest_trail_person(
        self, centroid: tuple[float, float], bbox: tuple[float, float, float, float]
    ) -> str | None:
        best_id: str | None = None
        best_dist = float("inf")
        for s in self._trails:
            d = math.hypot(centroid[0] - s.cx, centroid[1] - s.cy)
            if d <= s.radius_px * 1.4 and d < best_dist:
                best_dist = d
                best_id = s.person_id
        for r in self._rect_trails:
            d_rect = _point_to_rect_distance(centroid, (float(r.x1), float(r.y1), float(r.x2), float(r.y2)))
            overlaps = _bbox_iou(bbox, (float(r.x1), float(r.y1), float(r.x2), float(r.y2))) > 0.0
            if (overlaps or d_rect <= 24.0) and d_rect < best_dist:
                best_dist = d_rect
                best_id = r.person_id
        return best_id

    def _find_matching_track(
        self, centroid: tuple[float, float], bbox: tuple[float, float, float, float]
    ) -> int | None:
        best_tid: int | None = None
        best_score = float("inf")
        for tid, tr in self._blob_tracks.items():
            dist = math.hypot(centroid[0] - tr.centroid[0], centroid[1] - tr.centroid[1])
            iou = _bbox_iou(bbox, tr.bbox)
            if dist <= self.max_match_dist_px or iou >= 0.15:
                score = dist - iou * 40.0
                if score < best_score:
                    best_score = score
                    best_tid = tid
        return best_tid

    def _compute_compensated_diff(
        self,
        lab_f: np.ndarray,
        valid_bg_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self._bg_lab is not None
        l_delta = lab_f[:, :, 0] - self._bg_lab[:, :, 0]
        if np.any(valid_bg_mask):
            median_shift = float(np.median(l_delta[valid_bg_mask]))
            median_shift = max(-35.0, min(35.0, median_shift))
        else:
            median_shift = 0.0
        d_l = np.abs(l_delta - median_shift)
        d_a = lab_f[:, :, 1] - self._bg_lab[:, :, 1]
        d_b = lab_f[:, :, 2] - self._bg_lab[:, :, 2]
        d_chroma = np.hypot(d_a, d_b)
        score = 0.85 * d_l + 1.25 * d_chroma
        return score, d_chroma

    def _match_and_confirm(
        self,
        timestamp_s: float,
        detections: list[tuple[tuple[float, float, float, float], float, str, bool]],
    ) -> list[TrackedItem]:
        active_ids = list(self._blob_tracks.keys())
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        pairs: list[tuple[float, int, int]] = []

        det_centroids = [
            ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5) for b, _, _, _ in detections
        ]
        for d_idx, (bbox, _, _, _) in enumerate(detections):
            dc = det_centroids[d_idx]
            for tid in active_ids:
                tr = self._blob_tracks[tid]
                dist = math.hypot(dc[0] - tr.centroid[0], dc[1] - tr.centroid[1])
                iou = _bbox_iou(bbox, tr.bbox)
                if dist <= self.max_match_dist_px or iou >= 0.15:
                    pairs.append((dist - iou * 40.0, tid, d_idx))
        pairs.sort(key=lambda x: x[0])

        assigned: dict[int, int] = {}
        for _, tid, d_idx in pairs:
            if tid in used_tracks or d_idx in used_dets:
                continue
            used_tracks.add(tid)
            used_dets.add(d_idx)
            assigned[d_idx] = tid

        emitted: list[TrackedItem] = []
        for d_idx, (bbox, conf, origin_pid, can_birth) in enumerate(detections):
            centroid = det_centroids[d_idx]
            if d_idx in assigned:
                tid = assigned[d_idx]
                tr = self._blob_tracks[tid]
                tr.centroid = centroid
                tr.bbox = bbox
                tr.last_seen_ts = timestamp_s
                tr.confirm_count += 1
                if origin_pid:
                    tr.origin_person_id = origin_pid
            elif can_birth and origin_pid:
                tid = self._next_blob_id
                self._next_blob_id += 1
                tr = _BlobTrack(
                    blob_id=tid,
                    centroid=centroid,
                    bbox=bbox,
                    last_seen_ts=timestamp_s,
                    confirm_count=1,
                    origin_person_id=origin_pid,
                )
                self._blob_tracks[tid] = tr
            else:
                continue

            if tr.confirm_count >= self.min_confirm_frames:
                emitted.append(
                    TrackedItem(
                        track_id=f"fg:{tid}",
                        label="dropped item",
                        source="footprint_patch",
                        confidence=conf,
                        bbox=bbox,
                        origin_person_id=tr.origin_person_id,
                    )
                )

        stale = [
            tid
            for tid, tr in self._blob_tracks.items()
            if (timestamp_s - tr.last_seen_ts) > self.stale_blob_timeout_s
        ]
        for tid in stale:
            self._blob_tracks.pop(tid, None)

        return emitted

    def detect_dropped_patches(
        self,
        timestamp_s: float,
        frame: np.ndarray,
        polygon_px: np.ndarray,
        detections: FrameDetections,
    ) -> list[TrackedItem]:
        """Return confirmed small/unrecognized dropped items born inside recent person footprints."""
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        persons = detections.persons
        person_mask = self._build_person_mask(persons, h, w, self.person_mask_margin_px)
        self._record_person_trails(timestamp_s, persons, h, w)

        if self._bg_bgr is None or self._bg_bgr.shape[:2] != (h, w):
            self._init_reference(timestamp_s, frame, person_mask)
            return []

        assert self._bg_bgr is not None
        assert self._bg_lab is not None
        assert self._bg_sobel is not None
        assert self._bg_init_mask is not None

        unmasked = person_mask == 0
        first_seen = unmasked & (~self._bg_init_mask)
        if np.any(first_seen):
            self._bg_bgr[first_seen] = frame[first_seen].astype(np.float32)
            self._bg_init_mask[first_seen] = True
            bg_u8 = np.clip(self._bg_bgr, 0, 255).astype(np.uint8)
            self._bg_lab = cv2.cvtColor(bg_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
            self._bg_sobel = _sobel_magnitude(bg_u8)

        if not self._is_ready:
            blend_mask = unmasked & self._bg_init_mask & (~first_seen)
            if np.any(blend_mask):
                self._bg_bgr[blend_mask] = (
                    0.82 * self._bg_bgr[blend_mask]
                    + 0.18 * frame[blend_mask].astype(np.float32)
                )
                bg_u8 = np.clip(self._bg_bgr, 0, 255).astype(np.uint8)
                self._bg_lab = cv2.cvtColor(bg_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
                self._bg_sobel = _sobel_magnitude(bg_u8)

            first_ts = self._first_ts if self._first_ts is not None else timestamp_s
            if (timestamp_s - first_ts) >= self.warmup_seconds:
                self._is_ready = True
            return []

        lab_f = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        valid_non_person = unmasked & self._bg_init_mask
        diff_score, d_chroma = self._compute_compensated_diff(lab_f, valid_non_person)

        if np.any(valid_non_person):
            shift_thresh = max(28.0, self.diff_threshold * 1.45)
            shifted_frac = float(np.mean(diff_score[valid_non_person] > shift_thresh))
            if shifted_frac > self.camera_shift_fraction:
                self._shift_streak += 1
                if self._shift_streak >= self.camera_shift_frames:
                    self._init_reference(timestamp_s, frame, person_mask)
                    return []
            else:
                self._shift_streak = 0

        zone_mask = self._build_zone_mask(polygon_px, h, w)
        footprint_mask = self._build_footprint_mask(h, w)
        active_blob_mask = self._build_active_blob_mask(h, w, pad_px=24)

        fp_in_zone = cv2.bitwise_and(footprint_mask, zone_mask)
        fp_contours, _ = cv2.findContours(fp_in_zone, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        self._last_debug_footprints = list(fp_contours)

        scan_mask = cv2.bitwise_or(footprint_mask, active_blob_mask)
        if not np.any(scan_mask):
            return self._match_and_confirm(timestamp_s, [])

        fg_raw = ((diff_score >= self.diff_threshold) & self._bg_init_mask).astype(np.uint8) * 255
        fg_clean = cv2.morphologyEx(fg_raw, cv2.MORPH_OPEN, self._kernel_open)
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, self._kernel_close)

        allowed = cv2.bitwise_and(zone_mask, scan_mask)
        allowed = cv2.bitwise_and(allowed, cv2.bitwise_not(person_mask))
        fg_scan = cv2.bitwise_and(fg_clean, allowed)

        frame_sobel = _sobel_magnitude(frame)
        contours, _ = cv2.findContours(fg_scan, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        effective_max_area = max(self.max_area_px, int(0.22 * w * h))

        candidates: list[tuple[tuple[float, float, float, float], float, str, bool]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area_px:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if (bw * bh) > effective_max_area:
                continue

            bbox = (float(x), float(y), float(x + bw), float(y + bh))
            centroid = (x + bw * 0.5, y + bh * 0.5)

            overlaps_yolo = any(
                _bbox_iou(bbox, it.bbox) > 0.15 or _point_in_bbox(centroid, it.bbox)
                for it in detections.items
            )
            if overlaps_yolo:
                continue

            # Scale-invariant perimeter-band Sobel delta + chroma check
            ex1 = max(0, x - 5)
            ey1 = max(0, y - 5)
            ex2 = min(w, x + bw + 5)
            ey2 = min(h, y + bh + 5)
            roi_w = ex2 - ex1
            roi_h = ey2 - ey1
            if roi_w <= 0 or roi_h <= 0:
                continue

            cnt_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
            shifted_cnt = cnt - np.array([[[ex1, ey1]]], dtype=np.int32)
            cv2.drawContours(cnt_mask, [shifted_cnt], -1, 255, -1)
            dil = cv2.dilate(cnt_mask, self._kernel_close)
            ero = cv2.erode(cnt_mask, self._kernel_close)
            band_mask = (dil > 0) & (ero == 0)
            if not np.any(band_mask):
                band_mask = cnt_mask > 0

            sobel_diff_roi = np.abs(frame_sobel[ey1:ey2, ex1:ex2] - self._bg_sobel[ey1:ey2, ex1:ex2])
            band_edge_delta = float(np.mean(sobel_diff_roi[band_mask]))

            interior_mask = cnt_mask > 0
            mean_chroma = (
                float(np.mean(d_chroma[ey1:ey2, ex1:ex2][interior_mask]))
                if np.any(interior_mask)
                else 0.0
            )
            if band_edge_delta < self.min_edge_delta and mean_chroma < 14.0:
                continue

            matches_existing = self._find_matching_track(centroid, bbox) is not None
            touches_footprint = bool(
                np.any((footprint_mask[y : y + bh, x : x + bw] > 0) & (fg_scan[y : y + bh, x : x + bw] > 0))
            )
            origin_pid = self._nearest_trail_person(centroid, bbox) if touches_footprint else None
            can_birth = bool(touches_footprint and origin_pid is not None)

            if not matches_existing and not can_birth:
                continue

            roi_mask = fg_scan[y : y + bh, x : x + bw] > 0
            mean_diff = (
                float(np.mean(diff_score[y : y + bh, x : x + bw][roi_mask]))
                if np.any(roi_mask)
                else self.diff_threshold
            )
            conf = min(0.92, 0.52 + mean_diff / 110.0)
            candidates.append((bbox, conf, origin_pid or "", can_birth))

        emitted = self._match_and_confirm(timestamp_s, candidates)

        # Protect person regions, active drop-patch ROIs, and YOLO items from EMA adaptation
        updated_blob_mask = self._build_active_blob_mask(h, w, pad_px=24)
        protect = cv2.bitwise_or(fg_clean, person_mask)
        protect = cv2.bitwise_or(protect, updated_blob_mask)
        for it in detections.items:
            px1 = max(0, int(math.floor(it.bbox[0])) - 6)
            py1 = max(0, int(math.floor(it.bbox[1])) - 6)
            px2 = min(w, int(math.ceil(it.bbox[2])) + 6)
            py2 = min(h, int(math.ceil(it.bbox[3])) + 6)
            if px2 > px1 and py2 > py1:
                protect[py1:py2, px1:px2] = 255

        bg_update = (protect == 0) & self._bg_init_mask
        if np.any(bg_update):
            self._bg_bgr[bg_update] = (
                (1.0 - self.ema_alpha) * self._bg_bgr[bg_update]
                + self.ema_alpha * frame[bg_update].astype(np.float32)
            )
            bg_u8 = np.clip(self._bg_bgr, 0, 255).astype(np.uint8)
            self._bg_lab = cv2.cvtColor(bg_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
            self._bg_sobel = _sobel_magnitude(bg_u8)

        return emitted
