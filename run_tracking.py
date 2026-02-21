#!/usr/bin/env python3
"""
Run YOLO tracking on a video file.
Usage:
  python run_tracking.py path/to/video.mp4
  python run_tracking.py path/to/video.mp4 --save   # save annotated video
  python run_tracking.py path/to/video.mp4 --tracker bytetrack.yaml
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="YOLO tracking on video")
    parser.add_argument("video", type=Path, help="Path to input video (e.g. .mp4, .mov)")
    parser.add_argument("--model", type=Path, default=Path("yolov8n.pt"), help="YOLO model .pt path")
    parser.add_argument("--save", action="store_true", help="Save annotated output video")
    parser.add_argument("--show", action="store_true", help="Show live preview window")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml", help="Tracker config (e.g. bytetrack.yaml, botsort.yaml)")
    args = parser.parse_args()

    if not args.video.exists():
        raise FileNotFoundError(f"Video not found: {args.video}")

    model = YOLO(str(args.model))
    show = args.show

    results = model.track(
        source=str(args.video),
        show=show,
        save=args.save,
        tracker=args.tracker,
        persist=True,
    )
    return results


if __name__ == "__main__":
    main()
