# AI & Computer Vision Fitness Trainer and Pose Analyser

Real-time dual-camera Python web application combining **Computer Vision (MediaPipe Pose + OpenCV)** and **Machine Learning (`scikit-learn`)** for automated exercise classification, repetition counting, form accuracy scoring, optimal skeleton comparison, and muscle load estimation.

**Course:** SEN 4015 — Advanced Python Programming  
**Instructor:** Sama Habibi  
**Team:** Matin Zandi (`2478378`), Berk Can Ehlizoglu (`2201754`)

---

## Key Features

- **Dual-Camera Multi-View Fusion:** Combines the laptop Front webcam (symmetry & knee valgus) with an auto-discovered Android **IP Webcam** Side stream (sagittal depth & plank alignment) via a zero-lag socket-draining MJPEG reader, with automatic single-camera fallback.
- **6-Class Exercise Recognition:** Automatically detects `Relaxed`, `Squat`, `Push-up`, `Bicep Curl`, `Shoulder Press`, and `Chest Press` using batched 3-view soft voting (`RandomForestClassifier`), 2-category posture gating (standing vs. lying), horizontal forearm/vertical-motion separation for Push-up vs. Chest Press, and a 5-second physical stillness guard.
- **Form Accuracy & 8-Muscle Load Estimation:** Evaluates continuous form quality (`GradientBoostingRegressor` blended with live skeleton similarity) and estimates simultaneous activation (`0%–100%`) across 8 muscle groups (`Quadriceps`, `Glutes`, `Core`, `Chest`, `Triceps`, `Biceps`, `Shoulders`, `Lower Back`) with anatomical icons.
- **Live vs. Optimal Skeleton & Similarity Rate:** Side-by-side pure-black canvases comparing the user's live skeleton against a phase-synchronized optimal reference skeleton, with a human-tolerant `Similarity Rate (%)` and automatic 6-second viewpoint sliding (`Side View` ↔ `Front View`).
- **Repetition Counter & Completed Sets Table:** Hysteresis `START → PEAK → START` rep counting with exercise icons and an automatic **Completed Exercises Total** table that logs sets and total reps once each set finishes.
- **Live Coaching Tips:** Full-width top notification banner (`Tip:`) with an 8-second anti-spam cooldown and clickable YouTube proper-form tutorial links.
- **Offline Dataset Recording & Retraining:** Built-in dual-camera `.npz` recorder (`record_dataset.py`) and hybrid synthetic + real retraining script (`train_offline.py`).

---

## System Pipeline

```text
Front Webcam (Laptop) ──► PoseTracker (33 landmarks) ──┐
                                                       ├──► MultiViewKinematicsEngine (20D features)
Side IP Webcam (Phone) ─► PoseTracker (33 landmarks) ──┘              │
                                                                      ├──► FitnessAIAnalyzer (RF + GBR + Multi-RF)
                                                                      ├──► SkeletonComparisonEngine (Optimal Ref + Similarity %)
                                                                      └──► RepetitionCounter (Hysteresis + Completed Sets)
                                                                                              │
                                                                                              ▼
                                                            FastAPI (/video_feed, /video_feed_side, /ws/telemetry)
                                                                          └──► Single-Screen 3-Column Web UI (static/)
```

---

## Trained Model Summary (`v2.3.0`)

| Metric | Value |
| :--- | :--- |
| Training Data | `15,095` real dual-camera frames + `10,080` synthetic 3D frames |
| Real Hold-Out Classification Accuracy | `100.0%` (6 classes) |
| Form Accuracy Regressor (`GradientBoostingRegressor`) | `R² = 0.9873` (`MAE = 1.47%`) |
| 8-Muscle Load Regressor (`RandomForestRegressor`) | `R² = 0.9951` (`MAE = 0.98%`) |

---

## Project Structure

```text
.
├── app.py                        # FastAPI server, 3-thread VisionAIPipeline, MJPEG/WS/SSE & form tips
├── record_dataset.py             # Interactive dual-camera .npz dataset recorder
├── train_offline.py              # Hybrid real + synthetic model retraining script
├── SEN4015_Project_Report.pdf    # Formal term project technical report
├── requirements.txt              # Python dependencies
├── cv/
│   ├── camera_discovery.py       # ARP + LAN IP Webcam discovery & zero-lag MJPEG reader
│   ├── pose_tracker.py           # MediaPipe PoseLandmarker wrappers (Front, Side, Studio fallback)
│   ├── kinematics.py             # 20D scale-invariant feature engine & multi-view fusion
│   ├── biomechanics_sim.py       # 3D forward-kinematics pose synthesizer (6 classes)
│   ├── skeleton_compare.py       # Phase-synced optimal reference skeleton & Similarity Rate
│   └── models/                   # MediaPipe pose_landmarker_lite.task
├── ai/
│   ├── models.py                 # 3-stage scikit-learn inference, gating & 5s stillness guard
│   └── artifacts/                # Pre-trained fitness_ai_bundle.pkl
├── core/
│   └── rep_counter.py            # Hysteresis rep counter & finished-set session accumulator
├── data/recorded/                # Labeled dual-camera .npz workout clips
└── static/
    ├── index.html                # Single-screen 3-column dashboard & circular iris intro
    ├── style.css                 # Clinical light UI, skeleton slide & top Tip banner styles
    ├── app.js                    # WebSocket/SSE telemetry client & HiDPI skeleton renderer
    ├── bg-fitness-hd.jpg         # High-resolution intro splash artwork
    └── icons/                    # Exercise silhouettes & anatomical muscle PNG icons
```

---

## Quick Start

### 1. Setup (Python 3.10–3.12)
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open **`http://127.0.0.1:8000`** in your browser.

### 2. Optional Environment Variables
- `VIDEO_SOURCE`: Front camera index (default `"0"`) or video file path.
- `SECOND_CAMERA`: `"auto"` (default LAN Android IP Webcam discovery on port `8080`), explicit URL (`http://<ip>:8080/video`), webcam index, or `"off"`.
- `SECOND_CAMERA_ROTATE`: Manual rotation in degrees (`0`, `90`, `180`, `270`; default `0`).
- `FITNESS_SIMULATE=1`: Run the built-in 3D simulated studio without physical cameras.
- `PORT`: Server port (default `8000`).

### 3. Record & Retrain with New Clips
Stop `app.py` first so the webcam is free, then run:
```powershell
.\.venv\Scripts\python.exe record_dataset.py
.\.venv\Scripts\python.exe train_offline.py
```

### Main Endpoints
- `GET /` — Live web dashboard
- `GET /video_feed` & `GET /video_feed_side` — Front & Side MJPEG streams with skeleton overlays
- `WS /ws/telemetry` & `GET /api/telemetry` — Real-time JSON telemetry (plus `GET /events` SSE fallback)
