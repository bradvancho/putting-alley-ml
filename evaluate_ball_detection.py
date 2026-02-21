#!/usr/bin/env python3
"""Evaluate golf ball detection in putting videos and compare multiple models.

Every run is saved to evaluation/run_metrics.json. Reports include:
- Per-video metrics (detection rate, confidence, track IDs)
- Comparison of all models run on each video (latest run per model)
- Model summary: one row per model, avg metrics across videos, sorted by detection rate

Use this to try new training runs (e.g. train3/weights/best.pt) and pick the best model for iOS.

Usage:
  python evaluate_ball_detection.py videos/                    # run default model, append to history
  python evaluate_ball_detection.py videos/ --model path.pt   # run a specific model
  python evaluate_ball_detection.py --compare-only            # print comparison from saved metrics only
  python evaluate_ball_detection.py videos/ --save            # also save annotated videos
"""
from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path

RUN_METRICS_FILENAME = "run_metrics.json"

# Suppress NNPACK "Unsupported hardware" warning (PyTorch falls back to other code; safe to ignore)
warnings.filterwarnings("ignore", message=".*NNPACK.*")

from ultralytics import YOLO


def get_ball_class_id(model: YOLO) -> int:
    """Use 'golf_ball' for custom model, else 'sports ball' (COCO)."""
    names = getattr(model, "names", {}) or {}
    for idx, name in names.items():
        if name == "golf_ball":
            return int(idx)
    for idx, name in names.items():
        if name == "sports ball":
            return int(idx)
    return 0


# Print progress every N frames so the run doesn't look stuck
PROGRESS_EVERY_N_FRAMES = 30


def evaluate_video(
    model: YOLO,
    video_path: Path,
    *,
    ball_class_id: int,
    save_video: bool = False,
    conf_threshold: float = 0.0,
    out_csv: Path | None = None,
    verbose: bool = True,
) -> dict:
    """Run tracking, filter to ball class, compute stats. Returns summary dict."""
    frame_count = 0
    frames_with_ball = 0
    all_confidences: list[float] = []
    all_track_ids: set[int] = set()

    if verbose:
        print(f"  Processing {video_path.name} ...", flush=True)

    # Stream so we can iterate frame-by-frame without loading all into memory
    gen = model.track(
        source=str(video_path),
        stream=True,
        save=save_video,
        tracker="bytetrack.yaml",
        persist=True,
        verbose=False,
    )

    rows_csv = []
    for result in gen:
        frame_count += 1
        if verbose and frame_count % PROGRESS_EVERY_N_FRAMES == 0:
            print(f"    frame {frame_count} ...", flush=True)
        if result.boxes is None or len(result.boxes) == 0:
            if out_csv is not None:
                rows_csv.append({"frame": frame_count, "ball_detected": 0, "confidence": "", "track_id": ""})
            continue

        # Filter to ball class (golf_ball or sports ball)
        cls_arr = result.boxes.cls.cpu().numpy()
        ball_mask = cls_arr == ball_class_id
        if not ball_mask.any():
            if out_csv is not None:
                rows_csv.append({"frame": frame_count, "ball_detected": 0, "confidence": "", "track_id": ""})
            continue

        conf = result.boxes.conf.cpu().numpy()[ball_mask]
        for c in conf:
            if c >= conf_threshold:
                all_confidences.append(float(c))
        if result.boxes.is_track:
            ids = result.boxes.id.cpu().numpy()[ball_mask]
            for i in ids:
                all_track_ids.add(int(i))

        frames_with_ball += 1
        if out_csv is not None:
            conf_str = ",".join(f"{c:.3f}" for c in conf)
            id_str = ",".join(str(int(i)) for i in (result.boxes.id.cpu().numpy()[ball_mask] if result.boxes.is_track else []))
            rows_csv.append({"frame": frame_count, "ball_detected": 1, "confidence": conf_str, "track_id": id_str})

    if verbose:
        print(f"  Done: {frame_count} frames.", flush=True)

    # Summary
    detection_rate = (frames_with_ball / frame_count * 100) if frame_count else 0.0
    avg_conf = sum(all_confidences) / len(all_confidences) if all_confidences else 0.0
    min_conf = min(all_confidences) if all_confidences else 0.0
    max_conf = max(all_confidences) if all_confidences else 0.0

    summary = {
        "video": video_path.name,
        "total_frames": frame_count,
        "frames_with_ball": frames_with_ball,
        "detection_rate_pct": round(detection_rate, 1),
        "avg_confidence": round(avg_conf, 3),
        "min_confidence": round(min_conf, 3),
        "max_confidence": round(max_conf, 3),
        "num_track_ids": len(all_track_ids),
        "total_ball_detections": len(all_confidences),
    }

    if out_csv is not None and rows_csv:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["frame", "ball_detected", "confidence", "track_id"])
            w.writeheader()
            w.writerows(rows_csv)

    return summary


def _model_display_name(model_path: str | Path) -> str:
    """Short name for reports: e.g. train2/weights/best.pt, yolov8n.pt."""
    s = str(model_path).replace("\\", "/")
    if "runs/detect/" in s:
        return s.split("runs/detect/")[-1]
    return Path(s).name


def _load_run_metrics(output_dir: Path) -> list[dict]:
    path = output_dir / RUN_METRICS_FILENAME
    if not path.exists():
        return []
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def _save_run_metrics(output_dir: Path, model_path: Path, summaries: list[dict]) -> None:
    path = output_dir / RUN_METRICS_FILENAME
    existing = _load_run_metrics(output_dir)
    model_str = str(model_path)
    for s in summaries:
        record = {"model": model_str, "video": s["video"], **{k: v for k, v in s.items() if k != "video"}}
        existing.append(record)
    with open(path, "w") as f:
        json.dump(existing, f, indent=2)


def _runs_for_video(run_metrics: list[dict], video_name: str) -> list[dict]:
    """All runs for this video; dedupe by model keeping latest run per model."""
    records = [r for r in run_metrics if r["video"] == video_name]
    latest = {}
    for r in records:
        latest[r["model"]] = r
    return list(latest.values())


def _model_summary_table(run_metrics: list[dict]) -> list[dict]:
    """One row per model: display_name, avg detection_rate_pct, avg avg_confidence, num videos."""
    by_model: dict[str, list[dict]] = {}
    for r in run_metrics:
        m = r["model"]
        by_model.setdefault(m, []).append(r)
    rows = []
    for model_path, records in by_model.items():
        dr_avg = sum(r["detection_rate_pct"] for r in records) / len(records)
        ac_avg = sum(r["avg_confidence"] for r in records) / len(records)
        videos = len(set(r["video"] for r in records))
        rows.append({
            "model": model_path,
            "display_name": _model_display_name(model_path),
            "avg_detection_rate_pct": round(dr_avg, 1),
            "avg_confidence": round(ac_avg, 3),
            "num_videos": videos,
        })
    rows.sort(key=lambda x: -x["avg_detection_rate_pct"])
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate golf ball detection accuracy in putting videos (multiple strokes per video)."
    )
    parser.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=None,
        help="Video file or folder of videos (e.g. videos/ or videos/PuttingAlleyAITest1.mp4). Omit with --compare-only.",
    )
    parser.add_argument("--model", type=Path, default=Path("runs/detect/train2/weights/best.pt"), help="YOLO model .pt path (default: custom golf ball model)")
    parser.add_argument("--save", action="store_true", help="Save annotated video(s) for visual check")
    parser.add_argument("--csv", action="store_true", help="Write per-frame CSV (frame, ball_detected, confidence, track_id)")
    parser.add_argument("--conf", type=float, default=0.0, help="Min confidence to count (default: 0)")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("evaluation"), help="Directory for report and CSVs")
    parser.add_argument("--compare-only", action="store_true", help="Only print model comparison from saved run_metrics.json (no inference)")
    args = parser.parse_args()

    if args.compare_only:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        all_metrics = _load_run_metrics(args.output_dir)
        if not all_metrics:
            print("No run history found. Run evaluation on videos first (with one or more models).")
            return
        lines = ["Model comparison (from evaluation/run_metrics.json)", "=" * 60, ""]
        summary_rows = _model_summary_table(all_metrics)
        for row in summary_rows:
            lines.append(f"  {row['display_name']}:  avg_det_rate={row['avg_detection_rate_pct']}%  avg_conf={row['avg_confidence']}  videos={row['num_videos']}")
        lines.append("")
        videos_seen = sorted(set(r["video"] for r in all_metrics))
        for video_name in videos_seen:
            lines.append(f"Video: {video_name}")
            others = _runs_for_video(all_metrics, video_name)
            others_sorted = sorted(others, key=lambda r: -r["detection_rate_pct"])
            for r in others_sorted:
                lines.append(f"    {_model_display_name(r['model'])}:  det_rate={r['detection_rate_pct']}%  avg_conf={r['avg_confidence']}  track_ids={r['num_track_ids']}")
            lines.append("")
        print("\n".join(lines))
        return

    if args.path is None:
        raise SystemExit("Provide a video or folder (e.g. videos/), or use --compare-only to view saved comparisons.")
    if not args.path.exists():
        raise FileNotFoundError(f"Path not found: {args.path}")

    model = YOLO(str(args.model))
    ball_class_id = get_ball_class_id(model)

    if args.path.is_file():
        videos = [args.path]
    else:
        videos = sorted(args.path.glob("*.mp4")) + sorted(args.path.glob("*.mov"))
    if not videos:
        raise SystemExit(f"No .mp4 or .mov files found under {args.path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict] = []

    for video_path in videos:
        out_csv = (args.output_dir / f"{video_path.stem}_ball_frames.csv") if args.csv else None
        s = evaluate_video(
            model,
            video_path,
            ball_class_id=ball_class_id,
            save_video=args.save,
            conf_threshold=args.conf,
            out_csv=out_csv,
            verbose=True,
        )
        summaries.append(s)

    # Persist this run for future comparison
    _save_run_metrics(args.output_dir, args.model, summaries)
    all_metrics = _load_run_metrics(args.output_dir)
    current_model_str = str(args.model)

    # Print report (single-video run: name report after that video and label header)
    single_video = len(videos) == 1
    if single_video:
        report_path = args.output_dir / f"{videos[0].stem}_ball_detection_report.txt"
        run_label = f"Video evaluated: {videos[0].name} only"
    else:
        report_path = args.output_dir / "ball_detection_report.txt"
        run_label = f"Videos evaluated: {len(videos)} files"
    lines = [
        "Golf ball detection evaluation",
        "=" * 60,
        f"Model: {args.model}",
        run_label,
        "",
    ]
    for s in summaries:
        lines.append(f"Video: {s['video']}")
        lines.append(f"  Frames: {s['total_frames']} total, {s['frames_with_ball']} with ball detected")
        lines.append(f"  Detection rate: {s['detection_rate_pct']}%")
        lines.append(f"  Confidence (when detected): avg={s['avg_confidence']} min={s['min_confidence']} max={s['max_confidence']}")
        lines.append(f"  Distinct track IDs: {s['num_track_ids']} (lower = more stable tracking)")
        # Comparison: all models ever run on this video (latest run per model)
        others = _runs_for_video(all_metrics, s["video"])
        if others:
            lines.append("  ---")
            lines.append("  Comparison (all models on this video, latest run per model):")
            # Sort by detection rate desc so best is first
            others_sorted = sorted(others, key=lambda r: -r["detection_rate_pct"])
            for r in others_sorted:
                tag = " (current)" if r["model"] == current_model_str else ""
                lines.append(f"    {_model_display_name(r['model'])}{tag}:  det_rate={r['detection_rate_pct']}%  avg_conf={r['avg_confidence']}  track_ids={r['num_track_ids']}")
        lines.append("")

    # Model summary: one row per model, avg metrics across all videos it was run on
    lines.append("Model summary (all models in run history, sorted by avg detection rate):")
    lines.append("-" * 60)
    summary_rows = _model_summary_table(all_metrics)
    for row in summary_rows:
        lines.append(f"  {row['display_name']}:  avg_det_rate={row['avg_detection_rate_pct']}%  avg_conf={row['avg_confidence']}  videos={row['num_videos']}")
    lines.append("")

    lines.append("How to interpret:")
    lines.append("  - High detection rate + high confidence = model sees the ball most of the time.")
    lines.append("  - Low detection rate or low confidence = ball often missed or uncertain.")
    lines.append("  - Many track IDs for one ball = ID switches; one ID per stroke is ideal.")
    lines.append("  - Use --save to write annotated videos and visually verify boxes on the ball.")
    lines.append("  - Run history: evaluation/run_metrics.json. Use the model summary above to pick the best model for your iOS app.")
    report_text = "\n".join(lines)
    print(report_text)
    report_path.write_text(report_text)
    print(f"\nReport saved to {report_path}")
    print("Metrics appended to", args.output_dir / RUN_METRICS_FILENAME)
    if args.csv:
        print("Per-frame CSVs saved to", args.output_dir)


if __name__ == "__main__":
    main()
