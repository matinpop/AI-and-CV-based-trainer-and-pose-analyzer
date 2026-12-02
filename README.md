# AI & Computer Vision Fitness Trainer and Pose Analyser

A modular, real-time Python web application combining **Computer Vision (MediaPipe Pose + OpenCV)** and **Machine Learning (`scikit-learn` classifiers & regressors)** for automated exercise recognition, repetition counting, biomechanical form accuracy scoring, and dynamic target muscle load estimation.

---

## 1. System Architecture & CV + AI/ML Pipeline

```text
Live Webcam / Video Frame (OpenCV)
        │
        ▼
[1. Computer Vision Layer — cv/pose_tracker.py]
  • MediaPipe Pose (33 anatomical landmarks in normalized 2.5D coordinates)
  • Temporal moving-average smoothing across recent frames
  • Real-time skeleton rendering + numeric joint index IDs (0, 11–16, 19–20, 23–32)
        │
        ▼
[2. Biomechanical Feature Engineering — cv/kinematics.py]
  • 20 scale- and viewpoint-invariant pose & motion features:
    - Bilateral & visibility-weighted joint angles (knee, hip, elbow, shoulder)
    - Postural alignment (torso inclination from vertical, whole-body linearity)
    - Relative limb extension ratios & spatial posture ratios
    - Frontal medial knee valgus, bilateral asymmetry, upper-arm/elbow drift
    - Smoothed angular velocities, rolling 1.45s range-of-motion (ROM), and motion jerk
        │
        ├──────────────────────────────────────────────────────┐
        ▼                                                      ▼
[3. AI / Machine Learning Layer — ai/models.py]      [4. Hysteresis State Machine — core/rep_counter.py]
  • Model 1: RandomForestClassifier                    • Per-exercise angle hysteresis:
    -> Classifies Relaxed, Squat, Push-up, Bicep Curl    START (extended) -> PEAK (flexed) -> START
    -> Outputs calibrated class probabilities (EMA)    • Dwell-frame & min-interval debounce protection
  • Model 2: GradientBoostingRegressor
    -> Predicts continuous Form Accuracy (0%–100%)
       from alignment deviations & movement smoothness
  • Model 3: Multi-Output RandomForestRegressor
    -> Simultaneously predicts activation/load (0%–100%)
       across 8 muscle groups, modeling compensatory shifts
        │                                                      │
        └──────────────────────────┬───────────────────────────┘
                                   ▼
[5. FastAPI Streaming Backend — app.py & Single-Screen UI — static/]
  • GET /video_feed   -> Multipart MJPEG skeleton & numbered-joint stream
  • WS  /ws/telemetry -> Real-time JSON telemetry (~18 Hz) + SSE (/events) fallback
```

### How Computer Vision and AI/ML Work Together
1. **Landmark Extraction & Temporal Smoothing (`cv/pose_tracker.py`):** OpenCV captures live frames and passes them to MediaPipe Pose (`PoseLandmarker` Tasks API with automatic legacy `mp.solutions.pose` compatibility). A rolling moving-average filter smooths `(x, y, z, visibility)` trajectories before rendering anti-aliased skeletal connections and numeric joint index badges (`11`, `12`, `13`, `14`, `15`, `16`, `23`, `24`, `25`, `26`, `27`, `28`, etc.) directly onto the video stream.
2. **Kinematic Feature Extraction (`cv/kinematics.py`):** Rather than relying on brittle pixel coordinates or hardcoded `if/else` rules, `KinematicsEngine` transforms the smoothed landmarks into a **20-dimensional scale-invariant biomechanical feature vector** encompassing joint flexion angles, relative limb extension ratios, trunk inclination, body linearity, medial knee valgus, elbow drift, angular velocities, rolling range-of-motion windows, and angular acceleration variability (jerk).
3. **Three-Stage `scikit-learn` Inference (`ai/models.py`):**
   - **Exercise & `Relaxed` State Classifier (`StandardScaler` + `RandomForestClassifier` + Biomechanical Feasibility Gating):** Distinguishes `Relaxed` from `Squat`, `Push-up`, `Bicep Curl`, `Shoulder Press` (standing overhead press), and `Chest Press` (supine press) using instantaneous posture, rolling temporal motion features, and soft posture/active-joint feasibility gating.
   - **Form Accuracy Regressor (`StandardScaler` + `GradientBoostingRegressor`):** Evaluates active exercise execution (`0%–100%`) against optimal biomechanical envelopes (penalizing forward trunk collapse and medial knee valgus in squats, lumbar hip sag in push-ups, and torso/anterior-deltoid momentum swinging in bicep curls). Reports `N/A` (`0%` bar) during `Relaxed` state.
   - **Target Muscle Load Estimator (`StandardScaler` + Multi-Output `RandomForestRegressor`):** Predicts simultaneous activation (`0%–100%`) across **8 muscle groups** (`Quadriceps`, `Glutes`, `Core`, `Chest`, `Triceps`, `Biceps`, `Shoulders`, `Lower Back`) conditioned on class probabilities, kinematic depth/contraction phase, and predicted form score—capturing realistic compensatory load shifts (e.g., surging `Lower Back` load during forward-leaning squats or sagging push-ups, and surging `Shoulders`/`Lower Back` load during swinging curls).
4. **Reproducible Model Artifacts:** On first launch, if `ai/artifacts/fitness_ai_bundle.pkl` is not present, `ai/models.py` synthesizes `6,720` multi-frame 3D forward-kinematic pose samples (`cv/biomechanics_sim.py`), trains all three pipelines with fixed `random_state=42`, logs held-out test metrics (`Classifier Accuracy ≈ 100%`, `Form R² ≈ 0.985`, `Muscle Load R² ≈ 0.996`), and persists the `.pkl` artifact via `joblib`.

---

## 2. Project Structure

```text
.
├── app.py                     # FastAPI server, MJPEG /video_feed, WebSocket /ws/telemetry & SSE /events
├── cv/
│   ├── pose_tracker.py        # MediaPipe Pose extraction, smoothing, skeleton & joint ID numbering
│   ├── kinematics.py          # 20D joint angle, limb ratio, alignment & motion-feature calculations
│   └── biomechanics_sim.py    # 3D forward-kinematics synthesizer (ML training + headless camera fallback)
├── ai/
│   ├── models.py              # scikit-learn training, .pkl persistence & real-time EMA inference
│   └── artifacts/             # Saved scikit-learn model bundle (fitness_ai_bundle.pkl)
├── core/
│   └── rep_counter.py         # Debounced START -> PEAK -> START hysteresis repetition state machine
├── static/
│   ├── index.html             # Clutter-free 2-column single-screen UI
│   ├── style.css              # Clinical biomechanics Vanilla CSS design system
│   └── app.js                 # Real-time WebSocket/SSE telemetry client & horizontal muscle bars
├── requirements.txt           # Python dependencies
└── README.md                  # Documentation & pipeline architecture
```

---

## 3. Setup & Running the Application

### Prerequisites
- Python 3.10+
- A webcam (optional: if running on a headless machine without `/dev/video0`, the backend automatically runs its real-time biomechanical motion-capture studio stream through the exact same smoothing, joint-numbering, kinematics, ML inference, and rep-counting pipeline).

### Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Start the Server
```bash
python app.py
```
*(Or equivalently: `uvicorn app:app --host 0.0.0.0 --port 8000`)*

Open **`http://localhost:8000`** in your web browser.

### Optional Environment Variables
- `VIDEO_SOURCE`: Primary Front View camera index (default `"0"`, laptop webcam) or path to a workout video file.
- `SECOND_CAMERA`: Optional Side View camera override for Dual-Camera Multi-View Fusion:
  - Unset / `"auto"` (default): Auto-discovers an Android phone running **IP Webcam** on port `8080` across the local Wi-Fi subnet (`http://<phone-ip>:8080/video`), automatically falling back to single-camera mode if no phone is connected and hot-plugging seamlessly once the stream starts.
  - Explicit URL or IP: e.g. `SECOND_CAMERA=http://192.168.1.42:8080/video` or `SECOND_CAMERA=192.168.1.42`.
  - Secondary USB webcam index or video file: e.g. `SECOND_CAMERA=1` or `SECOND_CAMERA=side_view.mp4`.
  - Disable dual-camera probing: `SECOND_CAMERA=off`.
- `FITNESS_SIMULATE=1`: Force the built-in 3D biomechanical studio workout cycle (simulates synchronized Front + Side dual-view fusion by default; set `SIMULATE_DUAL_CAMERA=0` for single-view simulation).
- `PORT`: HTTP port (default `8000`).

### Dual-Camera Endpoints
- `GET /video_feed` (and `/video_feed_front`): Front View MJPEG stream with MediaPipe Pose skeleton & numbered joint IDs.
- `GET /video_feed_side`: Side View (Android IP Webcam) MJPEG stream with MediaPipe Pose skeleton & numbered joint IDs.
- `WS /ws/telemetry` & `GET /api/telemetry`: Unified multi-view fused telemetry, camera connection state, and soft-voted AI predictions.

### Offline Training with Your Own Dual-Camera Data
1. **Record synchronized Front + Side samples directly** (stop `app.py` first so the webcam is free):
   ```powershell
   .\.venv\Scripts\python.exe record_dataset.py
   ```
   *(Or place labeled `.mp4` clips inside `data/videos/<Exercise>/`, pairing dual views as e.g. `set1_front.mp4` + `set1_side.mp4`.)*
2. **Retrain the AI bundle with balanced real + synthetic data**:
   ```powershell
   .\.venv\Scripts\python.exe train_offline.py
   ```
   *(Use `--reset-base` at any time to revert to the pure synthetic base model.)*
