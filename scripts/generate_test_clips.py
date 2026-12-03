"""Generate photorealistic 720p H.264 test clips for LitterWatch V3 end-to-end verification."""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "data" / "test_clips" / "assets"
OUT_DIR = PROJECT_ROOT / "data" / "test_clips" / "generated"

W, H = 1280, 720
FPS = 15.0


def extract_white_bg_rgba(bgr: np.ndarray, white_thresh: int = 236, chroma_thresh: int = 18) -> np.ndarray:
    """Remove exterior white background via border flood-fill while preserving interior bright highlights."""
    ih, iw = bgr.shape[:2]
    b, g, r = cv2.split(bgr)
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    is_near_white = ((min_c >= white_thresh) & ((max_c - min_c) <= chroma_thresh)).astype(np.uint8)

    # Connected components of near-white pixels; any component touching border (or large enclosed arm/leg gap) becomes transparent
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(is_near_white, connectivity=8)
    bg_mask = np.zeros((ih, iw), dtype=bool)
    for lbl in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl]
        touches_border = x == 0 or y == 0 or (x + bw) >= iw or (y + bh) >= ih
        # Also remove large enclosed gaps (like between legs/arms) while keeping tiny sneaker/bottle speculars
        if touches_border or area > int(0.012 * ih * iw):
            bg_mask |= (labels == lbl)

    fg_mask = (~bg_mask).astype(np.uint8) * 255
    # Gentle edge feathering for natural compositing
    alpha = cv2.GaussianBlur(fg_mask, (3, 3), 0.7)
    rgba = np.dstack([bgr, alpha])
    return rgba


def resize_rgba_by_height(rgba: np.ndarray, target_h: int) -> np.ndarray:
    oh, ow = rgba.shape[:2]
    scale = target_h / max(1, oh)
    tw = max(4, int(round(ow * scale)))
    return cv2.resize(rgba, (tw, target_h), interpolation=cv2.INTER_AREA)


def trim_rgba_tight(rgba: np.ndarray, pad: int = 2) -> np.ndarray:
    ys, xs = np.where(rgba[:, :, 3] > 20)
    if len(xs) == 0 or len(ys) == 0:
        return rgba
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(rgba.shape[1], int(xs.max()) + 1 + pad)
    y2 = min(rgba.shape[0], int(ys.max()) + 1 + pad)
    return rgba[y1:y2, x1:x2].copy()


def alpha_blend(canvas: np.ndarray, rgba: np.ndarray, cx: float, bottom_y: float) -> None:
    """Alpha-blend RGBA sprite onto BGR canvas centered horizontally at cx with bottom at bottom_y."""
    sh, sw = rgba.shape[:2]
    x1 = int(round(cx - sw * 0.5))
    y1 = int(round(bottom_y - sh))
    x2 = x1 + sw
    y2 = y1 + sh

    cx1 = max(0, x1)
    cy1 = max(0, y1)
    cx2 = min(canvas.shape[1], x2)
    cy2 = min(canvas.shape[0], y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return

    sx1, sy1 = cx1 - x1, cy1 - y1
    sx2, sy2 = sx1 + (cx2 - cx1), sy1 + (cy2 - cy1)

    patch_rgba = rgba[sy1:sy2, sx1:sx2]
    alpha = (patch_rgba[:, :, 3:4].astype(np.float32)) / 255.0
    fg = patch_rgba[:, :, :3].astype(np.float32)
    bg = canvas[cy1:cy2, cx1:cx2].astype(np.float32)
    canvas[cy1:cy2, cx1:cx2] = np.clip(fg * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)


def add_contact_shadow(canvas: np.ndarray, cx: float, cy: float, rx: int, ry: int, darkness: float = 0.28) -> None:
    overlay = canvas.copy()
    cv2.ellipse(overlay, (int(round(cx)), int(round(cy))), (max(6, rx), max(3, ry)), 0, 0, 360, (25, 25, 25), -1)
    cv2.GaussianBlur(overlay, (21, 13), 6, dst=overlay)
    mask = np.zeros(canvas.shape[:2], dtype=np.float32)
    cv2.ellipse(mask, (int(round(cx)), int(round(cy))), (max(8, rx + 8), max(5, ry + 5)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (17, 11), 5)[:, :, None] * darkness
    canvas[:] = np.clip(overlay.astype(np.float32) * mask + canvas.astype(np.float32) * (1.0 - mask), 0, 255).astype(np.uint8)


def add_sensor_noise(frame: np.ndarray, rng: np.random.Generator, sigma: float = 1.4) -> np.ndarray:
    noise = rng.normal(0.0, sigma, frame.shape).astype(np.float32)
    return np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def tint_bottle_for_realism(bottle_rgba: np.ndarray) -> np.ndarray:
    """Add a subtle translucent blue bottle label band & cap tint so it looks like a Malaysian mineral bottle."""
    out = bottle_rgba.copy()
    bh, bw = out.shape[:2]
    alpha = out[:, :, 3] > 80
    ys = np.arange(bh)[:, None]
    # Blue cap near top 15%
    cap_mask = alpha & (ys <= int(0.16 * bh))
    out[cap_mask, 0] = np.clip(out[cap_mask, 0].astype(int) + 10, 0, 255)
    out[cap_mask, 1] = np.clip(out[cap_mask, 1].astype(int) - 40, 0, 255)
    out[cap_mask, 2] = np.clip(out[cap_mask, 2].astype(int) - 110, 0, 255)
    # Blue mineral-water label band at 42%..65% height
    lbl_mask = alpha & (ys >= int(0.42 * bh)) & (ys <= int(0.66 * bh))
    out[lbl_mask, 0] = 205
    out[lbl_mask, 1] = 120
    out[lbl_mask, 2] = 35
    return out


def write_h264_mp4(frames: list[np.ndarray], out_path: Path, fps: float = FPS) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{W}x{H}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for f in frames:
            proc.stdin.write(np.ascontiguousarray(f).tobytes())
        proc.stdin.close()
        proc.wait(timeout=60)
        if proc.returncode == 0 and out_path.exists():
            return out_path

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f in frames:
        writer.write(f)
    writer.release()
    return out_path


def find_wrist_offset(person_rgba: np.ndarray) -> tuple[float, float]:
    """Run YOLO11n-Pose on isolated person sprite to locate exact leading-hand offset."""
    pose_path = PROJECT_ROOT / "models" / "yolo11n-pose.pt"
    m = YOLO(str(pose_path))
    canvas = np.full((H, W, 3), 235, dtype=np.uint8)
    alpha_blend(canvas, person_rgba, W * 0.5, H * 0.88)
    res = m(canvas, verbose=False)[0]
    if res.keypoints is not None and len(res.keypoints.data) > 0:
        pts = res.keypoints.data[0].cpu().tolist()
        # Left wrist (index 9) is extended forward on the sprite
        wx, wy, wc = pts[9]
        if wc > 0.3:
            sh, sw = person_rgba.shape[:2]
            rel_x = (wx - W * 0.5) / sw
            rel_y = (H * 0.88 - wy) / sh
            return rel_x, rel_y
    return -0.26, 0.48


def generate_all(out_dir: Path = OUT_DIR) -> list[Path]:
    bg_raw = cv2.imread(str(ASSETS_DIR / "hallway_bg.png"))
    person_bgr = cv2.imread(str(ASSETS_DIR / "person_walk.png"))
    cloth_bgr = cv2.imread(str(ASSETS_DIR / "cloth_item.png"))
    dumbbell_bgr = cv2.imread(str(ASSETS_DIR / "dumbbell_item.png"))
    bottle_bgr = cv2.imread(str(ASSETS_DIR / "bottle_item.png"))

    assert bg_raw is not None and person_bgr is not None
    bg_base = cv2.resize(bg_raw, (W, H), interpolation=cv2.INTER_AREA)

    person_right_to_left = resize_rgba_by_height(trim_rgba_tight(extract_white_bg_rgba(person_bgr)), 370)
    person_left_to_right = cv2.flip(person_right_to_left, 1)

    cloth_rgba = resize_rgba_by_height(trim_rgba_tight(extract_white_bg_rgba(cloth_bgr)), 74)
    dumbbell_rgba = resize_rgba_by_height(trim_rgba_tight(extract_white_bg_rgba(dumbbell_bgr)), 52)
    bottle_rgba = resize_rgba_by_height(
        tint_bottle_for_realism(trim_rgba_tight(extract_white_bg_rgba(bottle_bgr))), 78
    )

    wrist_rel_x, wrist_rel_y = find_wrist_offset(person_right_to_left)
    rng = np.random.default_rng(42)
    written: list[Path] = []

    def render_walk_and_drop(
        filename: str,
        item_rgba: np.ndarray,
        drop_x: float,
        drop_floor_y: float,
        exit_completely: bool = True,
        pickup_after: bool = False,
    ) -> Path:
        frames: list[np.ndarray] = []
        total_frames = int(14.0 * FPS)  # 210 frames (14s)
        # Timeline: 0..42 (0..2.8s) warmup; 42..75 walk in to drop_x+70; 75..84 drop; 84..120 walk away; 120..210 stationary
        ph = person_right_to_left.shape[0]
        pw = person_right_to_left.shape[1]
        floor_y = drop_floor_y + 10.0

        for idx in range(total_frames):
            frm = bg_base.copy()
            t = idx / FPS

            if idx < 42:
                pass
            elif idx < 75:
                u = (idx - 42) / 33.0
                px = 1350.0 + u * ((drop_x + 70.0) - 1350.0)
                bob = math.sin(t * 7.5) * 3.5
                p_by = floor_y + bob
                add_contact_shadow(frm, px, floor_y, 58, 14)
                alpha_blend(frm, person_right_to_left, px, p_by)
                hx = px + wrist_rel_x * pw
                hy = p_by - wrist_rel_y * ph + item_rgba.shape[0] * 0.5
                alpha_blend(frm, item_rgba, hx, hy)
            elif idx < 84:
                # Set item down smoothly onto floor
                u = (idx - 75) / 8.0
                px = drop_x + 70.0
                hx0 = px + wrist_rel_x * pw
                hy0 = floor_y - wrist_rel_y * ph + item_rgba.shape[0] * 0.5
                ix = hx0 + u * (drop_x - hx0)
                iy = hy0 + u * (drop_floor_y - hy0)
                add_contact_shadow(frm, px, floor_y, 58, 14)
                alpha_blend(frm, person_right_to_left, px, floor_y)
                add_contact_shadow(frm, ix, iy, int(item_rgba.shape[1] * 0.45), 8, darkness=0.22 * u)
                alpha_blend(frm, item_rgba, ix, iy)
            elif pickup_after and idx >= 112:
                # Walk back, pick up item at frame 128, exit right
                if idx < 126:
                    u = (idx - 112) / 14.0
                    px = (drop_x + 210.0) + u * ((drop_x + 70.0) - (drop_x + 210.0))
                    add_contact_shadow(frm, drop_x, drop_floor_y, int(item_rgba.shape[1] * 0.45), 8, 0.22)
                    alpha_blend(frm, item_rgba, drop_x, drop_floor_y)
                    add_contact_shadow(frm, px, floor_y, 58, 14)
                    alpha_blend(frm, person_right_to_left, px, floor_y + math.sin(t * 7.5) * 3.5)
                elif idx < 175:
                    u = (idx - 126) / 49.0
                    px = (drop_x + 70.0) + u * (1380.0 - (drop_x + 70.0))
                    p_by = floor_y + math.sin(t * 7.5) * 3.5
                    add_contact_shadow(frm, px, floor_y, 58, 14)
                    alpha_blend(frm, person_left_to_right, px, p_by)
                    hx = px - wrist_rel_x * pw
                    hy = p_by - wrist_rel_y * ph + item_rgba.shape[0] * 0.5
                    alpha_blend(frm, item_rgba, hx, hy)
            else:
                # Item sits stationary on floor
                add_contact_shadow(frm, drop_x, drop_floor_y, int(item_rgba.shape[1] * 0.45), 8, 0.24)
                alpha_blend(frm, item_rgba, drop_x, drop_floor_y)
                if exit_completely:
                    if idx < 122:
                        u = (idx - 84) / 38.0
                        px = (drop_x + 70.0) + u * (-180.0 - (drop_x + 70.0))
                        add_contact_shadow(frm, px, floor_y, 58, 14)
                        alpha_blend(frm, person_right_to_left, px, floor_y + math.sin(t * 7.5) * 3.5)
                else:
                    # Step aside inside frame and linger there (tests stationary without exit)
                    u = min(1.0, (idx - 84) / 22.0)
                    px = (drop_x + 70.0) + u * 210.0
                    add_contact_shadow(frm, px, floor_y, 58, 14)
                    alpha_blend(frm, person_left_to_right, px, floor_y)

            frames.append(add_sensor_noise(frm, rng))
        return write_h264_mp4(frames, out_dir / filename)

    # 3 Positive littering clips
    written.append(render_walk_and_drop("gen_pos_cloth_drop.mp4", cloth_rgba, 560.0, 585.0, exit_completely=True))
    written.append(render_walk_and_drop("gen_pos_dumbbell_drop.mp4", dumbbell_rgba, 580.0, 580.0, exit_completely=False))
    written.append(render_walk_and_drop("gen_pos_bottle_drop.mp4", bottle_rgba, 620.0, 575.0, exit_completely=True))

    # Negative 1: Walk past wall-mounted fire extinguisher empty-handed
    frames_fe: list[np.ndarray] = []
    for idx in range(int(12.0 * FPS)):
        frm = bg_base.copy()
        if 42 <= idx <= 118:
            u = (idx - 42) / 76.0
            px = -100.0 + u * 1480.0
            add_contact_shadow(frm, px, 560.0, 58, 14)
            alpha_blend(frm, person_left_to_right, px, 560.0 + math.sin((idx / FPS) * 7.5) * 3.5)
        frames_fe.append(add_sensor_noise(frm, rng))
    written.append(write_h264_mp4(frames_fe, out_dir / "gen_neg_fire_extinguisher_walk.mp4"))

    # Negative 2: Walk slowly across sensing frame holding bottle entire time (never drop)
    frames_hold: list[np.ndarray] = []
    ph, pw = person_right_to_left.shape[:2]
    for idx in range(int(12.0 * FPS)):
        frm = bg_base.copy()
        if 42 <= idx <= 135:
            u = (idx - 42) / 93.0
            px = 1360.0 + u * (-1460.0)
            p_by = 575.0 + math.sin((idx / FPS) * 7.0) * 3.5
            add_contact_shadow(frm, px, 575.0, 58, 14)
            alpha_blend(frm, person_right_to_left, px, p_by)
            hx = px + wrist_rel_x * pw
            hy = p_by - wrist_rel_y * ph + bottle_rgba.shape[0] * 0.5
            alpha_blend(frm, bottle_rgba, hx, hy)
        frames_hold.append(add_sensor_noise(frm, rng))
    written.append(write_h264_mp4(frames_hold, out_dir / "gen_neg_hold_bottle_walk.mp4"))

    # Negative 3: Set dumbbell down briefly (~1.8s), pick back up, exit
    written.append(
        render_walk_and_drop(
            "gen_neg_set_down_pickup.mp4",
            dumbbell_rgba,
            600.0,
            585.0,
            exit_completely=False,
            pickup_after=True,
        )
    )

    # Negative 4: Global fluorescent brightness shift + soft moving floor shadow while person walks past
    frames_sh: list[np.ndarray] = []
    for idx in range(int(12.0 * FPS)):
        frm = bg_base.copy()
        if 55 <= idx <= 165:
            # 12% ambient dimming + gentle warm cast
            frm = np.clip(frm.astype(np.float32) * 0.88, 0, 255).astype(np.uint8)
            add_contact_shadow(frm, 640.0, 560.0, 48, 22, darkness=0.18)
        if 42 <= idx <= 105:
            u = (idx - 42) / 63.0
            px = -100.0 + u * 1480.0
            add_contact_shadow(frm, px, 550.0, 58, 14)
            alpha_blend(frm, person_left_to_right, px, 550.0 + math.sin((idx / FPS) * 7.5) * 3.5)
        frames_sh.append(add_sensor_noise(frm, rng))
    written.append(write_h264_mp4(frames_sh, out_dir / "gen_neg_lighting_shadow.mp4"))

    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate photorealistic test clips for LitterWatch V3.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    paths = generate_all(args.out_dir)
    for p in paths:
        print(f"Generated {p.name} ({p.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
