"""Export LitterWatch V3 YOLO11n + YOLO11n-Pose models to ONNX or NCNN for Raspberry Pi deployment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from litterwatch_v3.config import load_config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export LitterWatch V3 models to ONNX or NCNN for lightweight edge hardware (Raspberry Pi 4/5)."
    )
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument(
        "--format",
        choices=("onnx", "ncnn"),
        default="ncnn",
        help="Target edge runtime format (ncnn recommended for Raspberry Pi ARM CPU)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=480,
        help="Input resolution (480 recommended on Raspberry Pi; 640 on laptop)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)

    targets = [
        cfg.resolve_path(cfg.detection.pose_model_path),
        cfg.resolve_path(cfg.detection.object_model_path),
    ]
    for model_path in targets:
        if not model_path.exists():
            print(f"[SKIP] Missing model file: {model_path}")
            continue
        print(f"Exporting {model_path.name} -> {args.format} (imgsz={args.imgsz})...")
        model = YOLO(str(model_path))
        exported = model.export(format=args.format, imgsz=args.imgsz)
        print(f"[OK] Exported to: {exported}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
