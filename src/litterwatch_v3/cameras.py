"""Camera discovery and cross-platform OpenCV capture helpers for LitterWatch V3."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2


VIRTUAL_CAMERA_KEYWORDS: tuple[str, ...] = (
    "virtual",
    "obs",
    "animaze",
    "snap",
    "manycam",
    "droidcam",
    "iriun",
    "epoccam",
)

_DSHOW_VIDEO_RE = re.compile(r'"([^"]+)"\s+\(video\)')


def is_virtual_camera_name(name: str) -> bool:
    """Return True when the device name matches common virtual camera drivers."""
    lowered = name.strip().lower()
    return any(kw in lowered for kw in VIRTUAL_CAMERA_KEYWORDS)


def parse_ffmpeg_dshow_video_devices(output: str) -> list[dict[str, Any]]:
    """Parse video devices from `ffmpeg -list_devices true -f dshow -i dummy` output."""
    devices: list[dict[str, Any]] = []
    for line in output.splitlines():
        if "alternative name" in line.lower():
            continue
        match = _DSHOW_VIDEO_RE.search(line)
        if not match:
            continue
        name = match.group(1).strip()
        idx = len(devices)
        devices.append(
            {
                "id": str(idx),
                "index": idx,
                "name": name,
                "label": f"Camera {idx}: {name}",
                "is_virtual": is_virtual_camera_name(name),
                "backend": "dshow",
            }
        )
    return devices


def _list_linux_v4l2_cameras(max_probe: int = 8) -> list[dict[str, Any]]:
    """Discover V4L2 video capture devices cleanly on Linux / Raspberry Pi."""
    devices: list[dict[str, Any]] = []
    sys_video = Path("/sys/class/video4linux")
    if sys_video.exists():
        indexed_entries: list[tuple[int, Path]] = []
        for entry in sys_video.glob("video*"):
            suffix = entry.name.replace("video", "")
            if suffix.isdigit():
                indexed_entries.append((int(suffix), entry))
        indexed_entries.sort(key=lambda pair: pair[0])
        for idx, entry in indexed_entries[: max(1, int(max_probe))]:
            name_file = entry / "name"
            name = (
                name_file.read_text(encoding="utf-8", errors="replace").strip()
                if name_file.exists()
                else f"Video {idx}"
            )
            cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
            opened = cap.isOpened()
            cap.release()
            if opened:
                devices.append(
                    {
                        "id": str(idx),
                        "index": idx,
                        "name": name,
                        "label": f"Camera {idx}: {name}",
                        "is_virtual": is_virtual_camera_name(name),
                        "backend": "v4l2",
                    }
                )
        if devices:
            return devices
    for idx in range(max_probe):
        cap = cv2.VideoCapture(idx)
        opened = cap.isOpened()
        cap.release()
        if opened:
            devices.append(
                {
                    "id": str(idx),
                    "index": idx,
                    "name": f"Camera {idx}",
                    "label": f"Camera {idx}",
                    "is_virtual": False,
                    "backend": "default",
                }
            )
    return devices


def list_cameras(max_probe: int = 6) -> list[dict[str, Any]]:
    """List available camera devices without holding capture handles open."""
    is_windows = sys.platform == "win32"
    if is_windows:
        ffmpeg_exe = shutil.which("ffmpeg")
        if ffmpeg_exe:
            try:
                proc = subprocess.run(
                    [ffmpeg_exe, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5,
                )
                devices = parse_ffmpeg_dshow_video_devices(proc.stdout or "")
                if devices:
                    return devices
            except Exception:
                pass

        devices = []
        for idx in range(max_probe):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            opened = cap.isOpened()
            cap.release()
            if opened:
                devices.append(
                    {
                        "id": str(idx),
                        "index": idx,
                        "name": f"Camera {idx}",
                        "label": f"Camera {idx}",
                        "is_virtual": False,
                        "backend": "dshow",
                    }
                )
        return devices

    return _list_linux_v4l2_cameras(max_probe=max_probe)


def pick_default_camera_id(cameras: list[dict[str, Any]]) -> str:
    """Return the first physical (non-virtual) camera ID, falling back to index 0."""
    for cam in cameras:
        if not cam.get("is_virtual", False):
            return str(cam["id"])
    if cameras:
        return str(cameras[0]["id"])
    return "0"


def open_camera_capture(
    index: int,
    width: int,
    height: int,
    fps: float,
) -> cv2.VideoCapture:
    """Open webcam using DirectShow on Windows or V4L2/default on Linux/Raspberry Pi."""
    if sys.platform == "win32":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
    elif sys.platform.startswith("linux"):
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
    else:
        cap = cv2.VideoCapture(index)

    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
    return cap
