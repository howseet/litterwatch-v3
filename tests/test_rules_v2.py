"""Unit tests for strict person-originated HoldToDropStateMachine."""

from __future__ import annotations

from litterwatch_v3.config import RuleConfig
from litterwatch_v3.detector import FrameDetections, TrackedItem, TrackedPerson
from litterwatch_v3.rules import HoldToDropStateMachine


def _rule_cfg(*, require_walk_away: bool = False) -> RuleConfig:
    return RuleConfig(
        hotspot_polygon=[[0.2, 0.2], [0.8, 0.2], [0.8, 0.9], [0.2, 0.9]],
        warmup_seconds=2.0,
        baseline_match_radius_ratio=0.05,
        hand_link_ratio=0.32,
        body_link_ratio=0.20,
        release_dist_ratio=0.22,
        stationary_seconds=3.0,
        stationary_drift_ratio=0.08,
        require_walk_away=require_walk_away,
        walk_away_ratio=0.65,
        dedup_radius_px=70.0,
        dedup_cooldown_s=300.0,
    )


def _person(
    tid: str,
    cx: float,
    cy: float,
    h: float = 200.0,
    wrist: tuple[float, float] | None = None,
) -> TrackedPerson:
    w = h * 0.35
    wx, wy = wrist if wrist is not None else (cx + w * 0.45, cy - h * 0.05)
    return TrackedPerson(
        track_id=tid,
        confidence=0.92,
        bbox=(cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5),
        keypoints={
            "right_wrist": (wx, wy, 0.90),
            "right_elbow": (cx + w * 0.3, cy - h * 0.2, 0.90),
        },
    )


def _item(
    tid: str,
    label: str,
    cx: float,
    cy: float,
    source: str = "yolo",
    origin_pid: str | None = None,
) -> TrackedItem:
    return TrackedItem(
        track_id=tid,
        label=label,
        source=source,  # type: ignore[arg-type]
        confidence=0.86,
        bbox=(cx - 14, cy - 18, cx + 14, cy + 18),
        origin_person_id=origin_pid,
    )


def test_distant_fire_extinguisher_never_triggers_even_on_midvideo_flicker():
    sm = HoldToDropStateMachine(_rule_cfg(), 1000, 1000)
    # Warmup empty
    for t in [0.0, 1.0, 2.2]:
        ev, _ = sm.update(t, FrameDetections())
        assert not ev

    # Static fire extinguisher (misclassified as bottle) flickers on wall at (700, 300)
    # while person walks far away on left side (250, 600)
    for t in [3.0, 4.0, 5.0, 6.0, 7.5]:
        det = FrameDetections(
            persons=[_person("p:1", 250, 600)],
            items=[_item("c:99", "bottle", 700, 300)],
        )
        ev, overlays = sm.update(t, det)
        assert not ev
        assert overlays[0].state == "BACKGROUND_STATIC"

    # Even if a person walks near that already-static extinguisher later, stays BACKGROUND_STATIC
    for t in [8.0, 9.0, 11.5]:
        det = FrameDetections(
            persons=[_person("p:2", 680, 320)] if t == 8.0 else [],
            items=[_item("c:105", "bottle", 702, 302)],
        )
        ev, overlays = sm.update(t, det)
        assert not ev
        assert overlays[0].state == "BACKGROUND_STATIC"


def test_carried_from_outside_zone_then_dropped_inside_triggers():
    sm = HoldToDropStateMachine(_rule_cfg(require_walk_away=False), 1000, 1000)
    for t in [0.0, 1.0, 2.2]:
        sm.update(t, FrameDetections())

    # Person carries bottle OUTSIDE zone (100, 500) -> provenance captured while carried!
    for t in [2.5, 3.0]:
        ev, overlays = sm.update(
            t,
            FrameDetections(
                persons=[_person("p:1", 100, 500, wrist=(130, 490))],
                items=[_item("c:1", "bottle", 132, 495)],
            ),
        )
        assert not ev
        assert overlays[0].state == "OUTSIDE_ZONE"

    # Person steps INSIDE zone carrying bottle (450, 550) -> HELD
    ev, overlays = sm.update(
        3.5,
        FrameDetections(
            persons=[_person("p:1", 450, 550, wrist=(480, 540))],
            items=[_item("c:1", "bottle", 482, 542)],
        ),
    )
    assert not ev
    assert overlays[0].state == "HELD"

    # Person drops bottle at (500, 640) and separates beyond release_dist_ratio (0.22 * 200 = 44px)
    # Note require_walk_away=False: person stands 90px away, timer runs and triggers after 3.0s
    for t in [4.0, 5.5, 6.8]:
        ev, overlays = sm.update(
            t,
            FrameDetections(
                persons=[_person("p:1", 360, 550, wrist=(390, 520))],
                items=[_item("c:1", "bottle", 500, 640)],
            ),
        )
        assert not ev
        assert overlays[0].state == "STATIONARY"

    ev, overlays = sm.update(
        7.1,
        FrameDetections(
            persons=[_person("p:1", 360, 550, wrist=(390, 520))],
            items=[_item("c:1", "bottle", 500, 640)],
        ),
    )
    assert len(ev) == 1
    assert ev[0].trigger_reason == "held_and_dropped"
    assert ev[0].owner_track_id == "p:1"
    assert overlays[0].state == "LITTERED"


def test_require_walk_away_holds_until_person_departs():
    sm = HoldToDropStateMachine(_rule_cfg(require_walk_away=True), 1000, 1000)
    for t in [0.0, 2.2]:
        sm.update(t, FrameDetections())

    # Held at 2.5s
    sm.update(
        2.5,
        FrameDetections(
            persons=[_person("p:1", 500, 550, wrist=(535, 540))],
            items=[_item("c:2", "cup", 538, 542)],
        ),
    )
    # Dropped 65px away (< 0.65 * 200 = 130px) -> held in DROPPED state even past 3s!
    for t in [3.0, 4.5, 6.5, 7.5]:
        ev, overlays = sm.update(
            t,
            FrameDetections(
                persons=[_person("p:1", 430, 550, wrist=(450, 510))],
                items=[_item("c:2", "cup", 550, 630)],
            ),
        )
        assert not ev
        assert overlays[0].state == "DROPPED"

    # Person walks far away (> 130px) -> triggers immediately since stationary duration already >= 3s
    ev, overlays = sm.update(
        7.8,
        FrameDetections(
            persons=[_person("p:1", 150, 550)],
            items=[_item("c:2", "cup", 550, 630)],
        ),
    )
    assert len(ev) == 1
    assert overlays[0].state == "LITTERED"


def test_holding_while_walking_and_pickup_guard_never_trigger():
    sm = HoldToDropStateMachine(_rule_cfg(), 1000, 1000)
    for t in [0.0, 2.2]:
        sm.update(t, FrameDetections())

    # Walking while holding drink for 6 seconds
    for i in range(12):
        t = 2.5 + i * 0.5
        cx = 260 + i * 35
        ev, overlays = sm.update(
            t,
            FrameDetections(
                persons=[_person("p:1", cx, 550, wrist=(cx + 35, 540))],
                items=[_item("c:3", "cup", cx + 38, 542)],
            ),
        )
        assert not ev
        assert overlays[0].state == "HELD"

    # Set bag down right at feet (edge_dist == 0) for 4s, then pick up and vanish
    for t in [9.0, 10.0, 11.5, 13.0]:
        ev, _ = sm.update(
            t,
            FrameDetections(
                persons=[_person("p:2", 500, 550, wrist=(500, 490))],
                items=[_item("c:4", "backpack", 525, 620)],
            ),
        )
        assert not ev

    # Picked up and person walks off
    ev, _ = sm.update(
        13.5,
        FrameDetections(persons=[_person("p:2", 120, 550)], items=[]),
    )
    assert not ev


def test_id_reset_handoff_and_spatial_deduplication():
    sm = HoldToDropStateMachine(_rule_cfg(), 1000, 1000)
    for t in [0.0, 2.2]:
        sm.update(t, FrameDetections())

    sm.update(
        2.5,
        FrameDetections(
            persons=[_person("p:1", 500, 550, wrist=(535, 540))],
            items=[_item("c:5", "bottle", 538, 542)],
        ),
    )
    # Bottle drops at (560, 640), person walks off
    sm.update(3.0, FrameDetections(items=[_item("c:5", "bottle", 560, 640)]))
    # Brief 0.4s occlusion then ByteTrack assigns new ID c:50 at same spot -> inherits provenance!
    sm.update(3.4, FrameDetections())
    for t in [3.8, 5.2]:
        ev, overlays = sm.update(t, FrameDetections(items=[_item("c:50", "bottle", 562, 641)]))
        assert not ev
        assert overlays[0].state == "STATIONARY"

    ev1, _ = sm.update(6.3, FrameDetections(items=[_item("c:50", "bottle", 562, 641)]))
    assert len(ev1) == 1

    # Another occlusion + new ID c:51 at same spot -> suppressed by spatial deduplication
    sm.update(8.5, FrameDetections())
    sm.update(
        9.0,
        FrameDetections(
            persons=[_person("p:2", 560, 550, wrist=(560, 540))],
            items=[_item("c:51", "bottle", 562, 641)],
        ),
    )
    for t in [10.0, 12.0, 14.0]:
        ev2, _ = sm.update(t, FrameDetections(items=[_item("c:51", "bottle", 562, 641)]))
        assert not ev2


def test_footprint_patch_hands_off_to_same_frame_yolo_track_without_static_blacklist():
    sm = HoldToDropStateMachine(_rule_cfg(), 1000, 1000)
    for t in [0.0, 2.2]:
        sm.update(t, FrameDetections())

    # Frame 1 after drop: footprint patch detects dropped item near owner p:1 (then owner exits)
    ev0, ov0 = sm.update(
        3.0,
        FrameDetections(
            items=[_item("fg:1", "dropped item", 500, 620, source="footprint_patch", origin_pid="p:1")]
        ),
    )
    assert not ev0
    assert ov0[0].state == "STATIONARY"

    # Frame 2 (same cycle where YOLO starts seeing "bottle" and drop_patch suppresses fg:1)
    ev1, ov1 = sm.update(
        4.5,
        FrameDetections(items=[_item("c:99", "bottle", 502, 622, source="yolo")]),
    )
    assert not ev1
    assert ov1[0].state == "STATIONARY"
    assert ov1[0].label == "bottle"

    # Once total stationary duration reaches 3.0s (t >= 6.0), c:99 fires cleanly with inherited timer
    ev2, ov2 = sm.update(
        6.1,
        FrameDetections(items=[_item("c:99", "bottle", 502, 622, source="yolo")]),
    )
    assert len(ev2) == 1
    assert ev2[0].item_label == "bottle"
    assert ev2[0].owner_track_id == "p:1"
    assert ov2[0].state == "LITTERED"
