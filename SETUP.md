# Python environment for YOLO tracking (putting-alley-ml)

This setup is **independent of your iOS app and Xcode**. Use it in Cursor to upload videos and run the open-source YOLO tracking model.

## 1. Open the project in Cursor

- Open the folder **putting-alley-ml** in Cursor (File → Open Folder).
- You already have a `.venv` here; we'll use it and add the YOLO stack.

## 2. Use the project's Python (virtual environment)

- **Command Palette** (`Cmd+Shift+P`) → **"Python: Select Interpreter"**.
- Choose the interpreter that points to **putting-alley-ml/.venv** (e.g. `Python 3.9.x ('.venv': venv)`).
- If it doesn't appear, click **"Enter interpreter path"** and select:
  - `putting-alley-ml/.venv/bin/python`
- The `.python-version` file in this repo hints 3.9; your existing `.venv` is 3.9, which is fine.

## 3. Create/refresh the virtual environment (if needed)

If you prefer a **new** venv instead of the existing one:

```bash
cd /Users/bradvancho/putting-alley-ml
python3 -m venv .venv
source .venv/bin/activate
```

If you keep the existing `.venv`, just activate it:

```bash
cd /Users/bradvancho/putting-alley-ml
source .venv/bin/activate
```

You should see `(.venv)` in your terminal prompt.

## 4. Install dependencies

With the venv activated:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs **ultralytics** (YOLO) and **opencv-python** (video I/O). The first run may pull PyTorch and can take a minute.

## 5. Run tracking on a video

You already have **yolov8n.pt** in this directory. To run tracking:

```bash
# Basic run (processes video, no window; use --save to write output)
python run_tracking.py path/to/your/video.mp4

# Save annotated video to default location (runs/runs/detect/predict*)
python run_tracking.py path/to/your/video.mp4 --save

# Show live preview window (only if you have a display)
python run_tracking.py path/to/your/video.mp4 --show

# Use a different tracker
python run_tracking.py path/to/your/video.mp4 --tracker botsort.yaml
```

Videos can be anywhere (e.g. a `videos/` folder you create here, or a path you paste in after uploading).

## 6. Evaluate ball detection (videos with multiple strokes)

To see how well the model identifies the **golf ball** across multiple putting strokes:

```bash
python evaluate_ball_detection.py videos/PuttingAlleyAITest1.mp4
python evaluate_ball_detection.py videos/ --save    # save annotated videos
python evaluate_ball_detection.py videos/ --csv      # per-frame CSV
```

**Report metrics:** Detection rate (% frames with ball), confidence (avg/min/max when detected), and number of track IDs (fewer = more stable tracking). The script only counts the "sports ball" class. Use `--save` to write annotated videos and visually verify boxes on the ball.

## 7. Optional: run from Cursor's terminal

- **Terminal → New Terminal** in Cursor.
- Ensure the interpreter is the project's `.venv` (step 2). Cursor often auto-activates the selected venv.
- If you don't see `(.venv)`, run:  
  `source .venv/bin/activate`
- Then run the `python run_tracking.py ...` or `python evaluate_ball_detection.py ...` commands.

## Summary

| Step | Action |
|------|--------|
| 1 | Open **putting-alley-ml** in Cursor |
| 2 | Select interpreter: **.venv** (e.g. `.venv/bin/python`) |
| 3 | Activate venv: `source .venv/bin/activate` (if needed) |
| 4 | Install deps: `pip install -r requirements.txt` |
| 5 | Run: `python run_tracking.py path/to/video.mp4 [--save] [--show]` |

No Xcode or iOS project is required for this workflow.
