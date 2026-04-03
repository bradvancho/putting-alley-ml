# Ball detection models

Use this folder to **test multiple models** against one another.

## Folder layout

- Put each model here as its own `.mlpackage` (or `.mlmodel`), e.g.:
  - `BallDetector.mlpackage` — default
  - `BallDetector_v2.mlpackage`
  - `BallDetector_experiment.mlpackage`
- In **Xcode**: add each new `.mlpackage` under the **MLModels** group and add it to **Copy Bundle Resources** (Target → Build Phases → Copy Bundle Resources) so it ships in the app.

## Switching which model runs

1. Open **Settings** in the app.
2. Under **Ball detection model**, enter the **resource name** (the name without extension), e.g. `BallDetector` or `BallDetector_v2`.
3. Leave the field **empty** to use the default `BallDetector`.
4. **Restart the app** so the new model is loaded.

The app loads the chosen model by name from the bundle when you start a live session.

## Model interface

The app expects (see `BallDetector.swift`):

- **Input:** image (CVPixelBuffer), key `"image"`.
- **Outputs:** `ball_center_x`, `ball_center_y` (normalized 0–1), and optionally `confidence` (0–1).

If your model uses different input/output names, you can pass custom keys when creating `BallDetector` (e.g. from `CameraService` or a config).
