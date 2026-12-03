"""Strict person-originated hold-to-drop littering state machine for LitterWatch V3."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from litterwatch_v3.config import RuleConfig, polygon_to_pixels
from litterwatch_v3.detector import FrameDetections, TrackedItem, TrackedPerson


ItemVisualState = Literal[
    "BACKGROUND_STATIC",
    "HELD",
    "DROPPED",
    "STATIONARY",
    "LITTERED",
    "OUTSIDE_ZONE",
]


@dataclass
class LitterEvent:
    """Emitted when a person-originated item is dropped inside the sensing frame and left stationary."""

    timestamp_s: float
    track_id: str
    item_label: str
    confidence: float
    trigger_reason: Literal["held_and_dropped", "person_footprint_drop"]
    centroid: tuple[float, float]
    bbox: tuple[float, float, float, float]
    owner_track_id: str | None = None


@dataclass
class ItemOverlay:
    """Per-item overlay state rendered over live video and snapshots."""

    track_id: str
    label: str
    bbox: tuple[float, float, float, float]
    state: ItemVisualState
    stationary_elapsed_s: float = 0.0
    required_s: float = 3.0
    owner_track_id: str | None = None


@dataclass
class _CandidateState:
    track_id: str
    label: str
    source: str
    first_seen_ts: float
    last_seen_ts: float
    anchor_centroid: tuple[float, float]
    stationary_since_ts: float
    last_bbox: tuple[float, float, float, float]
    last_confidence: float
    owner_id: str
    owner_height_px: float
    provenance_verified: bool = True
    trigger_reason: Literal["held_and_dropped", "person_footprint_drop"] = "held_and_dropped"
    triggered: bool = False


@dataclass
class _LostProvenance:
    candidate: _CandidateState
    lost_ts: float


def _point_distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def bbox_edge_distance(
    b1: tuple[float, float, float, float],
    b2: tuple[float, float, float, float],
) -> float:
    """Minimum Euclidean distance between two axis-aligned bounding boxes (0 if overlapping)."""
    dx = max(0.0, b1[0] - b2[2], b2[0] - b1[2])
    dy = max(0.0, b1[1] - b2[3], b2[1] - b1[3])
    return math.hypot(dx, dy)


def point_to_bbox_distance(
    pt: tuple[float, float],
    bbox: tuple[float, float, float, float],
) -> float:
    """Minimum Euclidean distance from a point to an axis-aligned bounding box."""
    dx = max(0.0, bbox[0] - pt[0], pt[0] - bbox[2])
    dy = max(0.0, bbox[1] - pt[1], pt[1] - bbox[3])
    return math.hypot(dx, dy)


class HoldToDropStateMachine:
    """Strict person-originated hold-to-drop rule engine.

    Core invariants:
    1. Every candidate must originate near a tracked person (`HELD` via wrist/body
       proximity, or `person_footprint_drop` from `PersonFootprintDropDetector`).
    2. Objects first seen far from all persons (e.g. wall fire extinguisher,
       furniture, pre-existing trash) are permanently tagged `BACKGROUND_STATIC`
       and never trigger even if a person later walks past them or IDs flicker.
    3. Distances scale dynamically with person height `H`, removing sensitivity to
       camera distance and resolution changes.
    4. `HELD` provenance is preserved across the sensing-frame boundary so someone
       carrying an item from outside into the sensing frame and dropping it is caught.
    """

    def __init__(
        self,
        config: RuleConfig,
        frame_width: int,
        frame_height: int,
    ) -> None:
        self.config = config
        self.frame_width = max(1, int(frame_width))
        self.frame_height = max(1, int(frame_height))
        self.polygon_px = polygon_to_pixels(
            config.hotspot_polygon, self.frame_width, self.frame_height
        )

        self._first_ts: float | None = None
        self._background_static_ids: set[str] = set()
        self._background_static_anchors: list[tuple[float, float]] = []
        self._candidates: dict[str, _CandidateState] = {}
        self._lost_cache: dict[str, _LostProvenance] = {}
        self._recent_triggers: list[tuple[float, tuple[float, float]]] = []

    def update_dimensions_and_polygon(
        self,
        polygon: list[list[float]],
        frame_width: int,
        frame_height: int,
        reset_baseline: bool = False,
    ) -> None:
        self.config.hotspot_polygon = polygon
        self.frame_width = max(1, int(frame_width))
        self.frame_height = max(1, int(frame_height))
        self.polygon_px = polygon_to_pixels(polygon, self.frame_width, self.frame_height)
        if reset_baseline:
            self._first_ts = None
            self._background_static_ids.clear()
            self._background_static_anchors.clear()
            self._candidates.clear()
            self._lost_cache.clear()

    def reset(self) -> None:
        self._first_ts = None
        self._background_static_ids.clear()
        self._background_static_anchors.clear()
        self._candidates.clear()
        self._lost_cache.clear()
        self._recent_triggers.clear()

    def _baseline_radius_px(self) -> float:
        return max(18.0, self.config.baseline_match_radius_ratio * min(self.frame_width, self.frame_height))

    def _is_inside_zone(self, item: TrackedItem) -> bool:
        if len(self.polygon_px) < 3:
            return True
        bx, by = item.bottom_center
        if cv2.pointPolygonTest(self.polygon_px, (float(bx), float(by)), False) >= 0:
            return True
        cx, cy = item.centroid
        return cv2.pointPolygonTest(self.polygon_px, (float(cx), float(cy)), False) >= 0

    def _is_background_static(self, item: TrackedItem) -> bool:
        if item.track_id in self._background_static_ids:
            return True
        rad = self._baseline_radius_px()
        c = item.centroid
        for anchor in self._background_static_anchors:
            if _point_distance(c, anchor) <= rad:
                self._background_static_ids.add(item.track_id)
                return True
        return False

    def _mark_background_static(self, item: TrackedItem) -> None:
        self._background_static_ids.add(item.track_id)
        rad = self._baseline_radius_px() * 0.5
        c = item.centroid
        if not any(_point_distance(c, a) <= rad for a in self._background_static_anchors):
            self._background_static_anchors.append(c)

    def _is_spatial_duplicate(self, centroid: tuple[float, float], timestamp_s: float) -> bool:
        cutoff = timestamp_s - self.config.dedup_cooldown_s
        self._recent_triggers = [(ts, c) for ts, c in self._recent_triggers if ts >= cutoff]
        for _, trig_c in self._recent_triggers:
            if _point_distance(centroid, trig_c) <= self.config.dedup_radius_px:
                return True
        return False

    def _person_link_info(
        self,
        item: TrackedItem,
        persons: list[TrackedPerson],
        preferred_owner_id: str | None = None,
        is_footprint_patch: bool = False,
    ) -> tuple[bool, TrackedPerson | None, float, bool]:
        """Evaluate wrist/body link and normalized distance to tracked persons.

        Returns `(is_linked, best_person, nearest_norm_dist, released_from_owner)`.
        """
        if not persons:
            return False, None, float("inf"), True

        best_linked: TrackedPerson | None = None
        best_linked_score = float("inf")
        nearest_norm = float("inf")
        owner_present = False
        owner_released = False

        for p in persons:
            h_px = max(80.0, p.height_px)
            edge_dist = bbox_edge_distance(item.bbox, p.bbox)
            edge_norm = edge_dist / h_px
            if edge_norm < nearest_norm:
                nearest_norm = edge_norm

            wrist_pts = p.wrists or p.elbows
            if wrist_pts:
                wrist_dist = min(point_to_bbox_distance(w, item.bbox) for w in wrist_pts)
                wrist_norm = wrist_dist / h_px
            else:
                wrist_norm = float("inf")

            if is_footprint_patch:
                # Floor-resting patch blobs only stay HELD on direct overlap or tight wrist touch
                linked_by_wrist = wrist_norm <= 0.14
                linked_by_body = edge_dist <= 0.0
            else:
                linked_by_wrist = wrist_norm <= self.config.hand_link_ratio
                linked_by_body = edge_norm <= self.config.body_link_ratio

            if linked_by_wrist or linked_by_body:
                score = min(wrist_norm, edge_norm)
                if score < best_linked_score:
                    best_linked_score = score
                    best_linked = p

            if preferred_owner_id is not None and p.track_id == preferred_owner_id:
                owner_present = True
                if is_footprint_patch:
                    owner_released = not (linked_by_wrist or linked_by_body)
                else:
                    owner_released = (
                        (not linked_by_wrist)
                        and (not linked_by_body)
                        and (edge_norm > self.config.release_dist_ratio)
                        and (wrist_norm > self.config.release_dist_ratio)
                    )

        if preferred_owner_id is None:
            owner_released = best_linked is None
        elif not owner_present:
            owner_released = True

        return best_linked is not None, best_linked, nearest_norm, owner_released

    def _try_inherit_lost_candidate(
        self,
        item: TrackedItem,
        timestamp_s: float,
        active_seen_ids: set[str],
    ) -> _CandidateState | None:
        handoff_radius = min(90.0, 0.16 * min(self.frame_width, self.frame_height))
        best_source: str | None = None
        best_key: str | None = None
        best_dist = float("inf")

        for key, cand in self._candidates.items():
            if key in active_seen_ids or cand.triggered:
                continue
            if (timestamp_s - cand.last_seen_ts) > 1.5:
                continue
            d = _point_distance(item.centroid, cand.anchor_centroid)
            if d <= handoff_radius and d < best_dist:
                best_dist = d
                best_key = key
                best_source = "active"

        for key, entry in self._lost_cache.items():
            if (timestamp_s - entry.lost_ts) > 1.5:
                continue
            d = _point_distance(item.centroid, entry.candidate.anchor_centroid)
            if d <= handoff_radius and d < best_dist:
                best_dist = d
                best_key = key
                best_source = "lost"

        if best_key is None or best_source is None:
            return None

        if best_source == "active":
            inherited = self._candidates.pop(best_key)
            self._lost_cache.pop(best_key, None)
        else:
            inherited = self._lost_cache.pop(best_key).candidate

        inherited.track_id = item.track_id
        inherited.label = item.label
        inherited.last_seen_ts = timestamp_s
        inherited.last_bbox = item.bbox
        inherited.last_confidence = max(inherited.last_confidence, item.confidence)
        return inherited

    def update(
        self,
        timestamp_s: float,
        detections: FrameDetections,
    ) -> tuple[list[LitterEvent], list[ItemOverlay]]:
        if self._first_ts is None:
            self._first_ts = timestamp_s

        in_warmup = (timestamp_s - self._first_ts) <= self.config.warmup_seconds
        persons = detections.persons
        items = detections.items

        # Expire old lost-candidate handoff entries
        expired_lost = [k for k, v in self._lost_cache.items() if (timestamp_s - v.lost_ts) > 1.5]
        for k in expired_lost:
            self._lost_cache.pop(k, None)

        events: list[LitterEvent] = []
        overlays: list[ItemOverlay] = []
        frame_item_ids: set[str] = {it.track_id for it in items}
        seen_ids: set[str] = set()

        for item in items:
            seen_ids.add(item.track_id)
            inside = self._is_inside_zone(item)

            if item.source != "footprint_patch" and self._is_background_static(item):
                overlays.append(
                    ItemOverlay(
                        track_id=item.track_id,
                        label=item.label,
                        bbox=item.bbox,
                        state="BACKGROUND_STATIC",
                        required_s=self.config.stationary_seconds,
                    )
                )
                continue

            cand = self._candidates.get(item.track_id)
            linked, best_p, nearest_norm, owner_released = self._person_link_info(
                item,
                persons,
                preferred_owner_id=cand.owner_id if cand else None,
                is_footprint_patch=(item.source == "footprint_patch"),
            )

            if cand is None:
                if item.source == "footprint_patch":
                    if not inside or not item.origin_person_id:
                        continue
                    owner_h = 220.0
                    for p in persons:
                        if p.track_id == item.origin_person_id:
                            owner_h = p.height_px
                            break
                    cand = _CandidateState(
                        track_id=item.track_id,
                        label=item.label,
                        source=item.source,
                        first_seen_ts=timestamp_s,
                        last_seen_ts=timestamp_s,
                        anchor_centroid=item.centroid,
                        stationary_since_ts=timestamp_s,
                        last_bbox=item.bbox,
                        last_confidence=item.confidence,
                        owner_id=item.origin_person_id,
                        owner_height_px=owner_h,
                        provenance_verified=True,
                        trigger_reason="person_footprint_drop",
                    )
                    self._candidates[item.track_id] = cand
                else:
                    # Check ID-reset or patch->YOLO handoff from recently disappeared verified candidate
                    inherited = self._try_inherit_lost_candidate(item, timestamp_s, frame_item_ids)
                    if inherited is not None:
                        cand = inherited
                        self._candidates[item.track_id] = cand
                    elif in_warmup and not linked:
                        self._mark_background_static(item)
                        overlays.append(
                            ItemOverlay(
                                track_id=item.track_id,
                                label=item.label,
                                bbox=item.bbox,
                                state="BACKGROUND_STATIC",
                                required_s=self.config.stationary_seconds,
                            )
                        )
                        continue
                    elif linked and best_p is not None:
                        cand = _CandidateState(
                            track_id=item.track_id,
                            label=item.label,
                            source=item.source,
                            first_seen_ts=timestamp_s,
                            last_seen_ts=timestamp_s,
                            anchor_centroid=item.centroid,
                            stationary_since_ts=timestamp_s,
                            last_bbox=item.bbox,
                            last_confidence=item.confidence,
                            owner_id=best_p.track_id,
                            owner_height_px=best_p.height_px,
                            provenance_verified=True,
                            trigger_reason="held_and_dropped",
                        )
                        self._candidates[item.track_id] = cand
                    else:
                        # Strict origin enforcement: distant/unassociated items are static background
                        self._mark_background_static(item)
                        overlays.append(
                            ItemOverlay(
                                track_id=item.track_id,
                                label=item.label,
                                bbox=item.bbox,
                                state="BACKGROUND_STATIC",
                                required_s=self.config.stationary_seconds,
                            )
                        )
                        continue
            else:
                cand.last_seen_ts = timestamp_s
                cand.last_bbox = item.bbox
                cand.last_confidence = max(cand.last_confidence, item.confidence)

            if cand.triggered:
                overlays.append(
                    ItemOverlay(
                        track_id=item.track_id,
                        label=item.label,
                        bbox=item.bbox,
                        state="LITTERED",
                        stationary_elapsed_s=timestamp_s - cand.stationary_since_ts,
                        required_s=self.config.stationary_seconds,
                        owner_track_id=cand.owner_id,
                    )
                )
                continue

            if linked and best_p is not None:
                cand.owner_id = best_p.track_id
                cand.owner_height_px = best_p.height_px
                cand.anchor_centroid = item.centroid
                cand.stationary_since_ts = timestamp_s
                vis_state: ItemVisualState = "HELD" if inside else "OUTSIDE_ZONE"
                overlays.append(
                    ItemOverlay(
                        track_id=item.track_id,
                        label=item.label,
                        bbox=item.bbox,
                        state=vis_state,
                        stationary_elapsed_s=0.0,
                        required_s=self.config.stationary_seconds,
                        owner_track_id=cand.owner_id,
                    )
                )
                continue

            if not inside:
                cand.anchor_centroid = item.centroid
                cand.stationary_since_ts = timestamp_s
                overlays.append(
                    ItemOverlay(
                        track_id=item.track_id,
                        label=item.label,
                        bbox=item.bbox,
                        state="OUTSIDE_ZONE",
                        stationary_elapsed_s=0.0,
                        required_s=self.config.stationary_seconds,
                        owner_track_id=cand.owner_id,
                    )
                )
                continue

            drift_limit_px = max(14.0, self.config.stationary_drift_ratio * cand.owner_height_px)
            move_dist = _point_distance(item.centroid, cand.anchor_centroid)
            if move_dist > drift_limit_px:
                cand.anchor_centroid = item.centroid
                cand.stationary_since_ts = timestamp_s

            if not owner_released:
                cand.stationary_since_ts = timestamp_s
                vis_state = "DROPPED"
            elif self.config.require_walk_away and nearest_norm <= self.config.walk_away_ratio:
                vis_state = "DROPPED"
            else:
                elapsed = timestamp_s - cand.stationary_since_ts
                if elapsed >= self.config.stationary_seconds:
                    cand.triggered = True
                    if not self._is_spatial_duplicate(item.centroid, timestamp_s):
                        self._recent_triggers.append((timestamp_s, item.centroid))
                        events.append(
                            LitterEvent(
                                timestamp_s=timestamp_s,
                                track_id=item.track_id,
                                item_label=item.label,
                                confidence=cand.last_confidence,
                                trigger_reason=cand.trigger_reason,
                                centroid=item.centroid,
                                bbox=item.bbox,
                                owner_track_id=cand.owner_id,
                            )
                        )
                    vis_state = "LITTERED"
                else:
                    vis_state = "STATIONARY"

            overlays.append(
                ItemOverlay(
                    track_id=item.track_id,
                    label=item.label,
                    bbox=item.bbox,
                    state=vis_state,
                    stationary_elapsed_s=max(0.0, timestamp_s - cand.stationary_since_ts),
                    required_s=self.config.stationary_seconds,
                    owner_track_id=cand.owner_id,
                )
            )

        # Prune disappeared candidates; wait >= 0.6s before treating disappearance near person as pickup
        to_remove: list[str] = []
        for tid, cand in self._candidates.items():
            if tid in seen_ids:
                continue
            missing_s = timestamp_s - cand.last_seen_ts
            picked_up_close = False
            if missing_s >= 0.6:
                for p in persons:
                    h_px = max(80.0, p.height_px)
                    if (bbox_edge_distance(cand.last_bbox, p.bbox) / h_px) <= max(
                        self.config.body_link_ratio, 0.35
                    ):
                        picked_up_close = True
                        break
            if picked_up_close:
                to_remove.append(tid)
            elif missing_s > 1.8:
                to_remove.append(tid)
            elif not cand.triggered and tid not in self._lost_cache:
                self._lost_cache[tid] = _LostProvenance(candidate=cand, lost_ts=timestamp_s)

        for tid in to_remove:
            self._candidates.pop(tid, None)
            self._lost_cache.pop(tid, None)

        return events, overlays
