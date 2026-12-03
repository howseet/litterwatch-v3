"""RAM-only pre/post-roll ring buffer and H.264 MP4 evidence writer for LitterWatch V3."""

from __future__ import annotations

import math
import shutil
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from sqlalchemy.orm import Session, sessionmaker

from litterwatch_v3.config import EvidenceConfig
from litterwatch_v3.models import Incident


class FrameRingBuffer:
    """Fixed-size in-memory ring buffer storing recent frames (no continuous disk recording)."""

    def __init__(self, max_frames: int) -> None:
        self.max_frames = max(1, int(max_frames))
        self._buf: deque[tuple[float, np.ndarray]] = deque(maxlen=self.max_frames)
        self._lock = threading.Lock()

    def push(self, timestamp_s: float, frame_bgr: np.ndarray) -> None:
        with self._lock:
            self._buf.append((float(timestamp_s), frame_bgr.copy()))

    def snapshot(self) -> list[tuple[float, np.ndarray]]:
        with self._lock:
            return [(ts, frm.copy()) for ts, frm in self._buf]

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()


def encode_clip_h264(frames: list[np.ndarray], fps: float, out_path: Path) -> bool:
    """Encode BGR frames to browser-playable H.264 MP4 via ffmpeg, falling back to OpenCV mp4v."""
    if not frames:
        return False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fps_safe = max(1.0, float(fps))
    h, w = frames[0].shape[:2]
    even_w = max(2, w - (w % 2))
    even_h = max(2, h - (h % 2))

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
            f"{even_w}x{even_h}",
            "-r",
            f"{fps_safe:.3f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        proc: Optional[subprocess.Popen[bytes]] = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            assert proc.stdin is not None
            for frm in frames:
                cropped = np.ascontiguousarray(frm[:even_h, :even_w])
                proc.stdin.write(cropped.tobytes())
            proc.stdin.close()
            if proc.stderr is not None:
                proc.stderr.read()
            proc.wait(timeout=60)
            if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
                return True
        except Exception:
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps_safe, (even_w, even_h))
    if not writer.isOpened():
        return False
    try:
        for frm in frames:
            writer.write(np.ascontiguousarray(frm[:even_h, :even_w]))
    finally:
        writer.release()
    return out_path.exists() and out_path.stat().st_size > 0


@dataclass
class _PendingClipJob:
    incident_id: Optional[int]
    clip_abs_path: Path
    frames: list[np.ndarray]
    remaining_post_frames: int
    fps: float
    async_encode: bool = True


class EvidenceManager:
    """Coordinates RAM pre-roll buffer, JPEG snapshots, and 10 s H.264 clip exports."""

    def __init__(
        self,
        config: EvidenceConfig,
        project_root: Path,
        fps: float = 15.0,
        session_factory: Optional[sessionmaker[Session]] = None,
        on_clip_ready: Optional[Callable[[int], None]] = None,
    ) -> None:
        self.config = config
        self.project_root = project_root
        self.fps = max(1.0, float(fps))
        self.session_factory = session_factory
        self.on_clip_ready = on_clip_ready

        self.clips_dir = self._resolve(config.clips_dir)
        self.snapshots_dir = self._resolve(config.snapshots_dir)
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        max_pre_frames = max(1, math.ceil(config.pre_roll_s * self.fps))
        self.ring_buffer = FrameRingBuffer(max_frames=max_pre_frames)

        self._lock = threading.Lock()
        self._pending_jobs: list[_PendingClipJob] = []
        self._encode_threads: list[threading.Thread] = []

    def _resolve(self, raw: str) -> Path:
        p = Path(raw)
        return p if p.is_absolute() else (self.project_root / p).resolve()

    def _to_stored_path(self, abs_path: Path) -> str:
        try:
            return abs_path.relative_to(self.project_root).as_posix()
        except ValueError:
            return abs_path.as_posix()

    def push_frame(self, timestamp_s: float, frame_bgr: np.ndarray) -> None:
        self.ring_buffer.push(timestamp_s, frame_bgr)
        completed: list[_PendingClipJob] = []
        with self._lock:
            still_pending: list[_PendingClipJob] = []
            for job in self._pending_jobs:
                job.frames.append(frame_bgr.copy())
                job.remaining_post_frames -= 1
                if job.remaining_post_frames <= 0:
                    completed.append(job)
                else:
                    still_pending.append(job)
            self._pending_jobs = still_pending

        for job in completed:
            self._finalize_job(job)

    def capture_incident_evidence(
        self,
        incident_id: Optional[int],
        raw_frame: np.ndarray,
        annotated_frame: np.ndarray,
        timestamp_tag: str,
        async_encode: bool = True,
    ) -> tuple[str, str, str]:
        """Save annotated/raw snapshots immediately and queue pre+post-roll MP4 encoding."""
        prefix = f"inc_{incident_id}_{timestamp_tag}" if incident_id is not None else f"evt_{timestamp_tag}"
        ann_path = self.snapshots_dir / f"{prefix}_annotated.jpg"
        raw_path = self.snapshots_dir / f"{prefix}_raw.jpg"
        clip_path = self.clips_dir / f"{prefix}.mp4"

        cv2.imwrite(str(ann_path), annotated_frame)
        cv2.imwrite(str(raw_path), raw_frame)

        pre_frames = [frm for _, frm in self.ring_buffer.snapshot()]
        if not pre_frames:
            pre_frames = [annotated_frame.copy()]

        post_count = max(1, math.ceil(self.config.post_roll_s * self.fps))
        job = _PendingClipJob(
            incident_id=incident_id,
            clip_abs_path=clip_path,
            frames=pre_frames,
            remaining_post_frames=post_count,
            fps=self.fps,
            async_encode=async_encode,
        )
        with self._lock:
            self._pending_jobs.append(job)

        return (
            self._to_stored_path(ann_path),
            self._to_stored_path(raw_path),
            self._to_stored_path(clip_path),
        )

    def _encode_and_mark(self, job: _PendingClipJob) -> None:
        ok = encode_clip_h264(job.frames, job.fps, job.clip_abs_path)
        if ok and job.incident_id is not None and self.session_factory is not None:
            with self.session_factory() as session:
                inc = session.get(Incident, job.incident_id)
                if inc is not None:
                    inc.clip_ready = True
                    session.commit()
            if self.on_clip_ready is not None:
                try:
                    self.on_clip_ready(job.incident_id)
                except Exception:
                    pass

    def _finalize_job(self, job: _PendingClipJob) -> None:
        if job.async_encode:
            t = threading.Thread(target=self._encode_and_mark, args=(job,), daemon=True)
            t.start()
            with self._lock:
                self._encode_threads = [th for th in self._encode_threads if th.is_alive()]
                self._encode_threads.append(t)
        else:
            self._encode_and_mark(job)

    def flush_all(self, wait: bool = True) -> None:
        """Finalize any active post-roll jobs immediately (used at video EOF or shutdown)."""
        with self._lock:
            jobs = list(self._pending_jobs)
            self._pending_jobs.clear()
        for job in jobs:
            if wait:
                job.async_encode = False
            self._finalize_job(job)
        if wait:
            self.wait_for_pending_encodes()

    def wait_for_pending_encodes(self, timeout_s: float = 30.0) -> None:
        with self._lock:
            threads = list(self._encode_threads)
        for t in threads:
            t.join(timeout=timeout_s)
