#!/usr/bin/env python3
"""Print train2 vs train_long_video1 vs yolov8n from evaluation/run_metrics.json (latest run per model per video)."""
from __future__ import annotations

import json
from pathlib import Path


def short_model(m: str) -> str:
    if "train_long_video1" in m:
        return "train_long_video1 (long data)"
    if "train2" in m and "weights/best" in m:
        return "train2 (prior)"
    if "yolov8n" in m:
        return "yolov8n (COCO)"
    return m


def main() -> None:
    p = Path(__file__).resolve().parent / "run_metrics.json"
    rows = json.loads(p.read_text())
    # video -> model -> last record
    latest: dict[str, dict[str, dict]] = {}
    for r in rows:
        v = r["video"]
        m = r["model"]
        latest.setdefault(v, {})[m] = r

    lines = [
        "Model comparison (latest run per model per video)",
        "=" * 72,
        "",
    ]
    for video in sorted(latest.keys()):
        lines.append(f"Video: {video}")
        lm = latest[video]
        def pick(substr: str) -> dict | None:
            for mk, rec in lm.items():
                if substr in mk:
                    return rec
            return None

        order = [
            ("train2/weights/best.pt", "train2 (prior, short data)"),
            ("train_long_video1/weights/best.pt", "train_long_video1 (long data)"),
            ("yolov8n.pt", "yolov8n (COCO baseline)"),
        ]
        for substr, label in order:
            rec = pick(substr)
            if rec:
                lines.append(
                    f"  {label}:  det_rate={rec['detection_rate_pct']}%  "
                    f"avg_conf={rec['avg_confidence']}  track_ids={rec['num_track_ids']}"
                )
            else:
                lines.append(f"  {label}:  (no run in run_metrics.json yet)")
        lines.append("")

    lines.append(
        "Higher detection rate + avg_confidence on your test clips usually means a better on-video model. "
        "Compare train_long_video1 vs train2 to judge the new training."
    )
    lines.append("")
    lines.append("Re-run after new evaluations:  python evaluation/print_comparison.py")
    text = "\n".join(lines)
    print(text)
    out = Path(__file__).resolve().parent / "model_comparison_summary.txt"
    out.write_text(text)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
