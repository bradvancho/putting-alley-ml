# Putting Alley ML

Python environment for training and evaluating golf ball detection models (YOLO) for putting alley videos. Used to compare model performance and pick the best model for the iOS app.

- **Training:** CVAT export → `split_dataset.py` → YOLO train (e.g. `yolo detect train`)
- **Evaluation:** `evaluate_ball_detection.py` on videos; results and comparisons saved in `evaluation/`
- **Comparison:** All runs stored in `evaluation/run_metrics.json`; use `--compare-only` to view without re-running

See `SETUP.md` for environment setup and usage.
