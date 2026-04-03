# Using CVAT with the Long Video for More Training Data

You previously trained on the **ShortVersion** clip (small number of frames). To get a much larger dataset and capture the ball accurately across many strokes and angles, use the **long video** (e.g. **PuttingAlleyAITest1.mp4** or **PuttingAlleyAITest2.mp4**) in CVAT, then run your existing `split_dataset.py` and train again.

---

## 1. Get the long video ready

- Use **PuttingAlleyAITest1.mp4** or **PuttingAlleyAITest2.mp4** from your `videos/` folder (or both, if you want maximum data).
- CVAT accepts video uploads and will extract frames for you.

---

## 2. Create a project in CVAT

1. Log in to [CVAT](https://app.cvat.ai) (or your self-hosted instance).
2. **Projects** → **Create new project**.
3. **Name:** e.g. `PuttingAlley Long – golf ball`.
4. **Labels:** Add one label:
   - **Name:** `golf_ball`
   - **Type:** Rectangle (bounding box)
   - Save.
5. Create the project.

---

## 3. Create a task and upload the long video

1. Open the project → **Create new task**.
2. **Name:** e.g. `PuttingAlleyAITest1`.
3. **Data:**
   - **Select files** → choose **PuttingAlleyAITest1.mp4** (and optionally the other long video).
   - Under **Advanced configuration** (or **Frames**), set **Frame step**:
     - **Frame step: 5** or **10** → CVAT will keep every 5th or 10th frame so you don’t have to annotate 5000+ frames. You can start with **10** (e.g. ~525 frames for a 5246-frame video), then add more later if needed.
   - Submit.

4. Wait for the job to be created and frames to appear.

---

## 4. Annotate the golf ball

1. Open the task → open the **Job**.
2. Use the **Rectangle** tool and the **golf_ball** label.
3. For each frame where the ball is visible:
   - Draw a tight box around the ball.
   - Move to the next frame (arrow keys or slider). The ball often moves gradually, so you can copy the previous shape and nudge it.
4. **Tips for “a ton” of data:**
   - Annotate **every Nth frame** you have (e.g. every 5th or 10th, depending on frame step). You don’t need every single frame.
   - Cover **different positions** (ball on mat, on track, rolling, near hole).
   - Include **multiple strokes** so the model sees the full range of motion.
   - Frames with **no ball** are fine: they become negative samples (empty label files).
5. Save often (Ctrl/Cmd+S). Use **Save** in the menu when you’re done or pausing.

---

## 5. Export in YOLO format

1. In the **Task** (or **Project**) view, select your task.
2. **Actions** → **Export task dataset**.
3. Choose **Format:** **YOLO 1.1** or **Ultralytics YOLO** (whichever your CVAT version offers for detection).
4. Download the `.zip` file.

---

## 6. Unzip into your repo (new export folder)

Use a **new** folder so you keep the old short-video export and can compare.

1. Unzip the downloaded file (e.g. `task_putting_alley_...zip`).
2. You should see something like:
   - `images/train/` (or `obj_train_data/` in older exports)
   - `labels/train/` (or `obj_train_data/` with `.txt` files)
   - `data.yaml` and possibly `train.txt`

3. Copy/move the contents into a new CVAT export folder under your repo, e.g.:
   ```text
   putting-alley-ml/golfball_training_data/cvat_export_long/
     images/train/   ← all frame images
     labels/train/   ← one .txt per image (same base name)
   ```

If the unzipped layout uses different names (e.g. `obj_train_data`), either:
- Rename/move so you have `images/train/` and `labels/train/` under `cvat_export_long/`, or  
- Adjust the `--cvat_dir` path in the next step to match.

---

## 7. Run your split script

From the repo root (`putting-alley-ml`), point `split_dataset.py` at the **long** export and write to a new dataset (e.g. v2):

```bash
cd /Users/bradvancho/putting-alley-ml
source .venv/bin/activate

python split_dataset.py \
  --cvat_dir golfball_training_data/cvat_export_long \
  --out_dir golfball_training_data/golfball_yolo_v2 \
  --val_ratio 0.2
```

- This builds **train/val** from the long-video frames and writes **golfball_yolo_v2/data.yaml**.
- Use `--val_ratio 0.2` (or 0.15) so most data is for training.

---

## 8. Train the model

Train with the new dataset and save weights to a new run (e.g. `train3`):

```bash
yolo detect train \
  data=golfball_training_data/golfball_yolo_v2/data.yaml \
  model=yolov8n.pt \
  epochs=50 \
  imgsz=640 \
  project=runs/detect \
  name=train3
```

- Adjust **epochs** and **imgsz** if you like (e.g. more epochs for more data).
- Weights will be in **runs/detect/train3/weights/best.pt**.

---

## 9. Evaluate and compare

Run your evaluation on the same test videos and compare to the previous model:

```bash
python evaluate_ball_detection.py videos/ShortVersion.mp4 --model runs/detect/train3/weights/best.pt
python evaluate_ball_detection.py videos/PuttingAlleyAITest1.mp4 --model runs/detect/train3/weights/best.pt
```

Check **evaluation/run_metrics.json** and the printed report to see improvement over the short-video model.

---

## Quick reference

| Step | What you do |
|------|------------------|
| 1 | Have PuttingAlleyAITest1.mp4 (and/or Test2) ready |
| 2 | CVAT: New project, label `golf_ball` (Rectangle) |
| 3 | New task, upload video, set **Frame step** (e.g. 10) |
| 4 | Annotate ball in as many frames as you can; save |
| 5 | Export dataset → **YOLO / Ultralytics** → download .zip |
| 6 | Unzip into `golfball_training_data/cvat_export_long/` with `images/train/` and `labels/train/` |
| 7 | `python split_dataset.py --cvat_dir golfball_training_data/cvat_export_long --out_dir golfball_training_data/golfball_yolo_v2` |
| 8 | `yolo detect train data=.../golfball_yolo_v2/data.yaml model=yolov8n.pt ... name=train3` |
| 9 | Evaluate with `evaluate_ball_detection.py` and compare in run_metrics |

Using the long video with a reasonable frame step (e.g. 10) gives you hundreds of frames to annotate instead of a small short clip, so the model can learn the ball in many positions and lighting conditions.
