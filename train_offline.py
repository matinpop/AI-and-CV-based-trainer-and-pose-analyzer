r"""Offline Trainer: Extracts MediaPipe 20D features from recorded sessions & MP4 videos and retrains AI models.

Reads labeled user data from BOTH:
  1. `data/recorded/<Exercise>/*.npz`  (captured via `record_dataset.py`)
  2. `data/videos/<Exercise>/*.mp4`    (manual videos; pairs `*_front.mp4` + `*_side.mp4`
                                        automatically when present, or extracts single clips)

Blends real user samples with the multi-angle synthetic biomechanical dataset using
balanced per-class sample weights so the model adapts tightly to your body & cameras
without overfitting to a single camera height.

Usage:
    .\.venv\Scripts\python.exe train_offline.py
    .\.venv\Scripts\python.exe train_offline.py --real-weight 0.55
    .\.venv\Scripts\python.exe train_offline.py --reset-base
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ai.models import (
    DEFAULT_ARTIFACT_PATH,
    EXERCISE_CLASSES,
    train_and_save_models,
)
from cv.kinematics import FEATURE_NAMES, KinematicsEngine, MultiViewKinematicsEngine
from cv.pose_tracker import PoseTracker, compute_pose_quality

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger("train_offline")

BASE_DIR = Path(__file__).resolve().parent
RECORDED_DIR = BASE_DIR / "data" / "recorded"
VIDEOS_DIR = BASE_DIR / "data" / "videos"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

_FRONT_SUFFIX_RE = re.compile(r"^(.*?)[-_ ]?front$", re.IGNORECASE)
_SIDE_SUFFIX_RE = re.compile(r"^(.*?)[-_ ]?side$", re.IGNORECASE)


def ensure_data_folders() -> None:
    """Ensure ready-to-use per-exercise data folders exist."""
    for ex in EXERCISE_CLASSES:
        (RECORDED_DIR / ex).mkdir(parents=True, exist_ok=True)
        (VIDEOS_DIR / ex).mkdir(parents=True, exist_ok=True)


def _load_recorded_npz(exercise: str) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    ex_dir = RECORDED_DIR / exercise
    if not ex_dir.exists():
        return out
    for npz_path in sorted(ex_dir.glob("*.npz")):
        try:
            with np.load(npz_path, allow_pickle=False) as data:
                X = np.asarray(data["X"], dtype=np.float64)
                if X.ndim == 2 and X.shape[1] == len(FEATURE_NAMES) and len(X) > 0:
                    out.append(X)
                    logger.info("Loaded %d recorded samples from %s", len(X), npz_path.name)
        except Exception as exc:
            logger.warning("Skipping unreadable recording %s: %s", npz_path, exc)
    return out


def _extract_single_video(video_path: Path, is_side_view: bool = False) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning("Could not open video: %s", video_path)
        return None

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps < 5.0 or fps > 120.0:
        fps = 25.0
    dt = 1.0 / fps

    tracker = PoseTracker(smoothing_window=3, min_visibility=0.40)
    engine = KinematicsEngine(
        smoothing_window=3,
        temporal_window=34,
        z_weight=0.25 if is_side_view else 0.55,
    )

    rows: List[np.ndarray] = []
    frame_idx = 0
    ts = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            ts += dt
            lms = tracker.detect_landmarks(frame, timestamp=ts)
            if lms is not None:
                kin = engine.extract(lms, timestamp=ts)
                # Skip first 10 warmup frames so rolling ROM/velocity buffers are populated
                if frame_idx >= 10:
                    rows.append(kin.vector.copy())
            frame_idx += 1
    finally:
        cap.release()
        tracker.close()

    if not rows:
        logger.warning("No pose landmarks detected in video: %s", video_path.name)
        return None
    logger.info(
        "Extracted %d pose samples from %s (%s view)",
        len(rows),
        video_path.name,
        "side" if is_side_view else "front",
    )
    return np.vstack(rows)


def _extract_paired_videos(front_path: Path, side_path: Path) -> Optional[np.ndarray]:
    cap_f = cv2.VideoCapture(str(front_path))
    cap_s = cv2.VideoCapture(str(side_path))
    if not cap_f.isOpened() or not cap_s.isOpened():
        cap_f.release()
        cap_s.release()
        logger.warning("Could not open paired videos: %s + %s", front_path.name, side_path.name)
        return None

    fps_f = float(cap_f.get(cv2.CAP_PROP_FPS) or 25.0)
    fps = fps_f if 5.0 <= fps_f <= 120.0 else 25.0
    dt = 1.0 / fps

    f_tracker = PoseTracker(smoothing_window=3, min_visibility=0.40)
    s_tracker = PoseTracker(smoothing_window=3, min_visibility=0.40)
    mv = MultiViewKinematicsEngine(smoothing_window=3, temporal_window=34)

    rows: List[np.ndarray] = []
    frame_idx = 0
    ts = 0.0
    try:
        while True:
            ok_f, frm_f = cap_f.read()
            ok_s, frm_s = cap_s.read()
            if not ok_f and not ok_s:
                break
            ts += dt
            f_lms = f_tracker.detect_landmarks(frm_f, timestamp=ts) if (ok_f and frm_f is not None) else None
            s_lms = s_tracker.detect_landmarks(frm_s, timestamp=ts) if (ok_s and frm_s is not None) else None

            res = mv.extract_multiview(
                front_landmarks=f_lms,
                side_landmarks=s_lms,
                timestamp=ts,
                front_quality=compute_pose_quality(f_lms),
                side_quality=compute_pose_quality(s_lms),
            )
            if frame_idx >= 10 and res.fused is not None:
                rows.append(res.fused.vector.copy())
                if res.mode == "dual_fusion":
                    if res.front is not None:
                        rows.append(res.front.vector.copy())
                    if res.side is not None:
                        rows.append(res.side.vector.copy())
            frame_idx += 1
    finally:
        cap_f.release()
        cap_s.release()
        f_tracker.close()
        s_tracker.close()

    if not rows:
        logger.warning("No pose landmarks detected in pair: %s + %s", front_path.name, side_path.name)
        return None
    logger.info(
        "Extracted %d dual-view samples from pair %s + %s",
        len(rows),
        front_path.name,
        side_path.name,
    )
    return np.vstack(rows)


def _load_video_folder(exercise: str) -> List[np.ndarray]:
    ex_dir = VIDEOS_DIR / exercise
    if not ex_dir.exists():
        return []

    vids = sorted(p for p in ex_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    if not vids:
        return []

    front_by_prefix: Dict[str, Path] = {}
    side_by_prefix: Dict[str, Path] = {}
    singles: List[Path] = []

    for vp in vids:
        stem = vp.stem
        mf = _FRONT_SUFFIX_RE.match(stem)
        ms = _SIDE_SUFFIX_RE.match(stem)
        if mf:
            front_by_prefix[mf.group(1).lower()] = vp
        elif ms:
            side_by_prefix[ms.group(1).lower()] = vp
        else:
            singles.append(vp)

    out: List[np.ndarray] = []
    paired_keys = set(front_by_prefix) & set(side_by_prefix)

    for key in sorted(paired_keys):
        arr = _extract_paired_videos(front_by_prefix[key], side_by_prefix[key])
        if arr is not None:
            out.append(arr)

    # Unpaired *_front or *_side videos are still processed individually
    for key, fp in sorted(front_by_prefix.items()):
        if key not in paired_keys:
            arr = _extract_single_video(fp, is_side_view=False)
            if arr is not None:
                out.append(arr)
    for key, sp in sorted(side_by_prefix.items()):
        if key not in paired_keys:
            arr = _extract_single_video(sp, is_side_view=True)
            if arr is not None:
                out.append(arr)

    for vp in singles:
        is_side = "side" in vp.stem.lower()
        arr = _extract_single_video(vp, is_side_view=is_side)
        if arr is not None:
            out.append(arr)

    return out


def collect_all_real_data() -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Gather all labeled real samples from `data/recorded/` and `data/videos/`."""
    X_chunks: List[np.ndarray] = []
    y_chunks: List[np.ndarray] = []

    for cls_idx, exercise in enumerate(EXERCISE_CLASSES):
        chunks = _load_recorded_npz(exercise) + _load_video_folder(exercise)
        if not chunks:
            continue
        X_ex = np.vstack(chunks)
        y_ex = np.full(len(X_ex), cls_idx, dtype=np.int64)
        X_chunks.append(X_ex)
        y_chunks.append(y_ex)

    if not X_chunks:
        return None, None

    return np.vstack(X_chunks), np.concatenate(y_chunks)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrain Fitness AI models using recorded dual-camera sessions and/or MP4 videos."
    )
    parser.add_argument(
        "--real-weight",
        type=float,
        default=0.50,
        help="Target effective weight share for real user data per class (0.15-0.75, default: 0.50).",
    )
    parser.add_argument(
        "--reset-base",
        action="store_true",
        help="Ignore real data and rebuild pure synthetic base model.",
    )
    args = parser.parse_args()

    ensure_data_folders()

    if args.reset_base:
        logger.info("Rebuilding pure base synthetic model (--reset-base)...")
        bundle = train_and_save_models(artifact_path=DEFAULT_ARTIFACT_PATH)
    else:
        real_X, real_y = collect_all_real_data()
        if real_X is None or real_y is None:
            print("\nNo real recordings or MP4 videos found yet!")
            print(f"  Option A (recommended): run  .\\.venv\\Scripts\\python.exe record_dataset.py")
            print(f"  Option B (MP4 videos):  place clips inside  {VIDEOS_DIR}\\<Exercise>\\")
            print("    (Tip: pair dual-view clips as e.g. set1_front.mp4 and set1_side.mp4)")
            return

        print(f"\nFound {len(real_X)} total real pose samples across exercises. Training adapted model...")
        bundle = train_and_save_models(
            artifact_path=DEFAULT_ARTIFACT_PATH,
            real_X=real_X,
            real_y=real_y,
            real_weight_ratio=args.real_weight,
        )

    m = bundle["metrics"]
    print("\n=== Offline Training Complete ===")
    print(f"  Saved bundle:              {DEFAULT_ARTIFACT_PATH}")
    print(f"  Synthetic base samples:    {m.get('dataset_samples')}")
    print(f"  Real user samples blended: {m.get('real_samples', 0)}")
    if m.get("real_counts_by_class"):
        print(f"  Real samples per class:    {m['real_counts_by_class']}")
    print(f"  Base Classifier Accuracy:  {m.get('classifier_accuracy', 0) * 100:.2f}%")
    if m.get("real_classifier_accuracy") is not None:
        print(f"  Real Hold-out Accuracy:    {m['real_classifier_accuracy'] * 100:.2f}%")
    print(f"  Form Regressor R² / MAE:   {m.get('form_r2')} / {m.get('form_mae')}%")
    print(f"  Muscle Regressor R² / MAE: {m.get('muscle_r2')} / {m.get('muscle_mae')}%")
    print("\nRestart app.py to use your newly trained model!")


if __name__ == "__main__":
    main()
