"""20-clip automated benchmark CLI for LitterWatch V3 (Recall, FPR, and Alert Latency)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from litterwatch_v3.config import AppConfig, load_config  # noqa: E402
from litterwatch_v3.detector import DetectorProtocol, PoseGuidedDetector  # noqa: E402
from litterwatch_v3.models import init_engine_and_session  # noqa: E402
from litterwatch_v3.pipeline import LitterWatchPipeline  # noqa: E402


TARGET_RECALL = 0.80
TARGET_FPR = 0.20
TARGET_MAX_LATENCY_S = 30.0


def _parse_zone_override(raw: str) -> Optional[list[list[float]]]:
    text = (raw or "").strip()
    if not text:
        return None
    parsed = json.loads(text)
    if isinstance(parsed, list) and len(parsed) >= 3:
        return parsed
    return None


def _compute_bucket_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(1 for r in rows if r["outcome"] == "TP")
    fn = sum(1 for r in rows if r["outcome"] == "FN")
    fp = sum(1 for r in rows if r["outcome"] == "FP")
    tn = sum(1 for r in rows if r["outcome"] == "TN")
    pos = tp + fn
    neg = fp + tn
    recall = (tp / pos) if pos > 0 else None
    fpr = (fp / neg) if neg > 0 else None
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    return {
        "clips": len(rows),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "recall": round(recall, 4) if recall is not None else None,
        "false_alarm_rate": round(fpr, 4) if fpr is not None else None,
        "precision": round(precision, 4) if precision is not None else None,
    }


def run_evaluation(
    manifest_path: Path,
    config: AppConfig,
    detector: Optional[DetectorProtocol] = None,
    save_evidence: bool = True,
    send_alerts: bool = True,
    inference_stride: Optional[int] = None,
    work_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run LitterWatch V3 across every clip in manifest.csv and return structured metrics."""
    manifest_dir = manifest_path.resolve().parent
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        entries = [row for row in reader if (row.get("clip_id") or "").strip()]

    if not entries:
        raise ValueError(f"Manifest {manifest_path} contains no rows")

    det = detector or PoseGuidedDetector(config.detection, project_root=config.project_root)

    temp_ctx = None
    if work_dir is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix="lwv3_eval_")
        eval_root = Path(temp_ctx.name)
    else:
        eval_root = work_dir
        eval_root.mkdir(parents=True, exist_ok=True)

    eval_cfg = config.model_copy(deep=True)
    eval_cfg.evidence.clips_dir = str(eval_root / "clips")
    eval_cfg.evidence.snapshots_dir = str(eval_root / "snapshots")
    eval_cfg.alerts.outbox_dir = str(eval_root / "outbox")
    eval_cfg.alerts.dry_run = True
    eval_db_url = f"sqlite:///{(eval_root / 'eval.db').as_posix()}"

    engine, session_factory = init_engine_and_session(eval_db_url)
    clip_results: list[dict[str, Any]] = []

    try:
        for row in entries:
            clip_id = row["clip_id"].strip()
            raw_fp = Path(row["filepath"].strip())
            if not raw_fp.is_absolute():
                candidate = (manifest_dir / raw_fp).resolve()
                raw_fp = candidate if candidate.exists() else config.resolve_path(raw_fp)

            expected_label = row["expected_label"].strip().lower()
            if expected_label not in {"littering", "non_littering"}:
                raise ValueError(
                    f"Invalid expected_label '{expected_label}' for clip {clip_id}"
                )
            scenario = (row.get("scenario") or "unspecified").strip()
            lighting = (row.get("lighting") or "unspecified").strip()
            zone_override = _parse_zone_override(row.get("zone_override", ""))

            run_res = LitterWatchPipeline.process_video_file(
                video_path=raw_fp,
                config=eval_cfg,
                detector=det,
                session_factory=session_factory if save_evidence else None,
                save_evidence=save_evidence,
                send_alerts=send_alerts and save_evidence,
                enforce_alert_cooldown=False,
                inference_stride=inference_stride,
                zone_override=zone_override,
            )

            predicted_positive = len(run_res.events) > 0
            expected_positive = expected_label == "littering"

            if expected_positive and predicted_positive:
                outcome = "TP"
            elif expected_positive and not predicted_positive:
                outcome = "FN"
            elif not expected_positive and predicted_positive:
                outcome = "FP"
            else:
                outcome = "TN"

            clip_results.append(
                {
                    "clip_id": clip_id,
                    "filepath": str(raw_fp),
                    "expected_label": expected_label,
                    "predicted_label": "littering" if predicted_positive else "non_littering",
                    "outcome": outcome,
                    "event_count": len(run_res.events),
                    "scenario": scenario,
                    "lighting": lighting,
                    "first_event_latency_s": (
                        round(run_res.first_event_latency_s, 3)
                        if run_res.first_event_latency_s is not None
                        else None
                    ),
                    "avg_inference_ms": round(run_res.avg_inference_ms, 2),
                    "total_frames": run_res.total_frames,
                }
            )
    finally:
        engine.dispose()
        if temp_ctx is not None:
            temp_ctx.cleanup()

    overall = _compute_bucket_metrics(clip_results)
    latencies = [r["first_event_latency_s"] for r in clip_results if r["first_event_latency_s"] is not None]
    avg_latency_s = round(sum(latencies) / len(latencies), 3) if latencies else 0.0
    max_latency_s = round(max(latencies), 3) if latencies else 0.0

    recall_val = overall["recall"] if overall["recall"] is not None else 0.0
    fpr_val = overall["false_alarm_rate"] if overall["false_alarm_rate"] is not None else 0.0

    pass_recall = (overall["tp"] + overall["fn"] == 0) or (recall_val >= TARGET_RECALL)
    pass_fpr = (overall["fp"] + overall["tn"] == 0) or (fpr_val <= TARGET_FPR)
    pass_latency = max_latency_s <= TARGET_MAX_LATENCY_S

    by_scenario_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_lighting_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in clip_results:
        by_scenario_groups[r["scenario"]].append(r)
        by_lighting_groups[r["lighting"]].append(r)

    return {
        "manifest": str(manifest_path),
        "summary": {
            **overall,
            "avg_latency_s": avg_latency_s,
            "max_latency_s": max_latency_s,
            "targets": {
                "min_recall": TARGET_RECALL,
                "max_false_alarm_rate": TARGET_FPR,
                "max_latency_s": TARGET_MAX_LATENCY_S,
            },
            "checks": {
                "recall_pass": pass_recall,
                "false_alarm_pass": pass_fpr,
                "latency_pass": pass_latency,
                "overall_pass": pass_recall and pass_fpr and pass_latency,
            },
        },
        "by_lighting": {k: _compute_bucket_metrics(v) for k, v in sorted(by_lighting_groups.items())},
        "by_scenario": {k: _compute_bucket_metrics(v) for k, v in sorted(by_scenario_groups.items())},
        "clips": clip_results,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    checks = s["checks"]
    recall_pct = f"{s['recall'] * 100:.1f}%" if s["recall"] is not None else "N/A"
    fpr_pct = f"{s['false_alarm_rate'] * 100:.1f}%" if s["false_alarm_rate"] is not None else "N/A"
    prec_pct = f"{s['precision'] * 100:.1f}%" if s["precision"] is not None else "N/A"

    lines = [
        "# LitterWatch V3 Prototype Benchmark Report",
        "",
        f"- **Manifest:** `{report['manifest']}`",
        f"- **Clips Evaluated:** {s['clips']} (TP={s['tp']}, FN={s['fn']}, FP={s['fp']}, TN={s['tn']})",
        f"- **Overall Result:** **{'PASS' if checks['overall_pass'] else 'NEEDS IMPROVEMENT'}**",
        "",
        "| Metric | Measured | Target | Status |",
        "| --- | --- | --- | --- |",
        f"| Littering Detection Recall | {recall_pct} ({s['tp']}/{s['tp'] + s['fn']}) | >= 80.0% | {'PASS' if checks['recall_pass'] else 'FAIL'} |",
        f"| False Alarm Rate (FPR) | {fpr_pct} ({s['fp']}/{s['fp'] + s['tn']}) | <= 20.0% | {'PASS' if checks['false_alarm_pass'] else 'FAIL'} |",
        f"| Precision | {prec_pct} | - | - |",
        f"| Max Latency | {s['max_latency_s']:.2f} s (avg {s['avg_latency_s']:.2f} s) | <= 30.0 s | {'PASS' if checks['latency_pass'] else 'FAIL'} |",
        "",
        "| Clip ID | Expected | Predicted | Outcome | Scenario | Lighting | Latency (s) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in report["clips"]:
        lat = f"{c['first_event_latency_s']:.2f}" if c["first_event_latency_s"] is not None else "-"
        lines.append(
            f"| {c['clip_id']} | {c['expected_label']} | {c['predicted_label']} | "
            f"**{c['outcome']}** | {c['scenario']} | {c['lighting']} | {lat} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate LitterWatch V3 against a manifest.csv.")
    parser.add_argument("--manifest", required=True, help="Path to manifest.csv")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--out-json", default="eval_report.json")
    parser.add_argument("--out-md", default="eval_report.md")
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--no-evidence", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    report = run_evaluation(
        manifest_path=Path(args.manifest).resolve(),
        config=cfg,
        save_evidence=not args.no_evidence,
        send_alerts=not args.no_evidence,
        inference_stride=args.stride,
    )
    md_text = render_markdown_report(report)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    Path(args.out_md).write_text(md_text, encoding="utf-8")
    print(md_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
