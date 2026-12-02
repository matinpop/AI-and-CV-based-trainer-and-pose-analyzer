r"""Interactive Dual-Camera Offline Dataset Recorder (Laptop Front + Android IP Webcam Side).

Records synchronized 20D MediaPipe kinematic feature vectors (`fused`, `front`, and `side`)
directly into `data/recorded/<Exercise>/<timestamp>.npz` for offline model fine-tuning
via `train_offline.py`.

Usage:
    .\.venv\Scripts\python.exe record_dataset.py
    .\.venv\Scripts\python.exe record_dataset.py --exercise "Chest Press" --duration 15 --prep 5
    .\.venv\Scripts\python.exe record_dataset.py --all --duration 15 --prep 5
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from ai.models import EXERCISE_CLASSES
from cv.kinematics import FEATURE_NAMES, MultiViewKinematicsEngine
from cv.pose_tracker import PoseTracker, PoseVideoSource, SecondaryPoseVideoSource, TrackedFrame

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger("record_dataset")

BASE_DIR = Path(__file__).resolve().parent
RECORDED_DIR = BASE_DIR / "data" / "recorded"
VIDEOS_DIR = BASE_DIR / "data" / "videos"

EXERCISE_TIPS: Dict[str, str] = {
    "Relaxed": "Stand naturally & relaxed (small natural sway is fine).",
    "Squat": "Perform 5-7 normal squats at your natural depth & speed.",
    "Push-up": "Perform 5-7 push-ups on the floor (full down & up).",
    "Bicep Curl": "Stand upright & perform 5-8 bicep curls (legs still).",
    "Shoulder Press": "Stand upright & press hands straight overhead 5-7 times.",
    "Chest Press": "Lie flat (bench or floor), body still, press hands up & down 5-7 times.",
}


class DualCameraCaptureRig:
    """Runs Front (laptop) and Side (IP Webcam) PoseTrackers concurrently for synchronized capture."""

    def __init__(self) -> None:
        self.front_tracker = PoseTracker(smoothing_window=3, min_visibility=0.40)
        self.side_tracker = PoseTracker(smoothing_window=3, min_visibility=0.40)
        self.front_source = PoseVideoSource(tracker=self.front_tracker)
        self.side_source = SecondaryPoseVideoSource(tracker=self.side_tracker)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._front_frame: Optional[TrackedFrame] = None
        self._side_frame: Optional[TrackedFrame] = None
        self._front_seq = 0
        self._side_seq = 0

        self._t_front = threading.Thread(target=self._front_loop, daemon=True)
        self._t_side = threading.Thread(target=self._side_loop, daemon=True)

    def start(self) -> None:
        self._stop.clear()
        self._t_front.start()
        self._t_side.start()
        # Give auto-discovery up to ~2.5s to find the Android IP Webcam if running
        logger.info("Connecting cameras (Front laptop webcam + auto-discovering Side IP Webcam)...")
        t0 = time.monotonic()
        while (time.monotonic() - t0) < 2.8:
            with self._lock:
                has_front = self._front_frame is not None
                has_side = self._side_frame is not None
            if has_front and has_side:
                break
            time.sleep(0.1)

        with self._lock:
            side_ok = self._side_frame is not None
        if side_ok:
            logger.info("Dual-Camera Ready: Front (%s) + Side (%s)", self.front_source.source_mode, self.side_source.active_url)
        else:
            logger.info("Single-Camera Ready: Front (%s). Side IP Webcam will hot-plug automatically if started.", self.front_source.source_mode)

    def _front_loop(self) -> None:
        while not self._stop.is_set():
            try:
                tf = self.front_source.read_tracked_frame()
                with self._lock:
                    self._front_frame = tf
                    self._front_seq += 1
            except Exception as exc:
                logger.warning("Front capture error: %s", exc)
                self._stop.wait(0.05)

    def _side_loop(self) -> None:
        while not self._stop.is_set():
            try:
                tf = self.side_source.read_tracked_frame(stop_event=self._stop)
                if tf is None:
                    with self._lock:
                        if not self.side_source.is_connected:
                            self._side_frame = None
                    self._stop.wait(0.25)
                    continue
                with self._lock:
                    self._side_frame = tf
                    self._side_seq += 1
            except Exception as exc:
                logger.warning("Side capture error: %s", exc)
                self._stop.wait(0.3)

    def get_latest(self) -> tuple[Optional[TrackedFrame], Optional[TrackedFrame], int, int]:
        with self._lock:
            return self._front_frame, self._side_frame, self._front_seq, self._side_seq

    def stop(self) -> None:
        self._stop.set()
        self._t_front.join(timeout=2.0)
        self._t_side.join(timeout=2.0)
        self.front_source.release()
        self.side_source.release()


def _compose_preview(
    front_tf: Optional[TrackedFrame],
    side_tf: Optional[TrackedFrame],
    banner_text: str,
    sub_text: str,
    banner_bgr: tuple[int, int, int],
) -> np.ndarray:
    target_h = 360
    panels: List[np.ndarray] = []

    for label, tf in (("FRONT (LAPTOP)", front_tf), ("SIDE (PHONE)", side_tf)):
        if tf is not None and tf.annotated_bgr is not None:
            img = tf.annotated_bgr
            h, w = img.shape[:2]
            scale = target_h / float(max(h, 1))
            resized = cv2.resize(img, (max(2, int(round(w * scale))), target_h))
        else:
            resized = np.full((target_h, 480, 3), (28, 25, 22), dtype=np.uint8)
            cv2.putText(
                resized,
                f"{label} - NOT CONNECTED",
                (70, target_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (160, 170, 180),
                1,
                cv2.LINE_AA,
            )
        cv2.rectangle(resized, (8, 8), (195, 34), (20, 24, 30), -1)
        cv2.putText(
            resized,
            label,
            (16, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 245, 255),
            1,
            cv2.LINE_AA,
        )
        panels.append(resized)

    body = np.hstack(panels)
    bar_h = 74
    header = np.full((bar_h, body.shape[1], 3), banner_bgr, dtype=np.uint8)
    cv2.putText(
        header,
        banner_text,
        (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        header,
        sub_text,
        (18, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([header, body])


def _beep(freq: int = 880, duration_ms: int = 120) -> None:
    """Play a brief audio cue on Windows so the user can hear countdown/start from afar."""
    try:
        import winsound

        winsound.Beep(freq, duration_ms)
    except Exception:
        pass


def record_single_exercise(
    rig: DualCameraCaptureRig,
    exercise: str,
    prep_seconds: float = 10.0,
    duration_seconds: float = 15.0,
) -> Optional[Path]:
    """Run 10s countdown + synchronized dual-camera recording for one labeled exercise."""
    if exercise not in EXERCISE_CLASSES:
        raise ValueError(f"Unknown exercise: {exercise}. Choose from {EXERCISE_CLASSES}")

    cls_idx = EXERCISE_CLASSES.index(exercise)
    mv = MultiViewKinematicsEngine(smoothing_window=3, temporal_window=34)
    vectors: List[np.ndarray] = []
    view_tags: List[str] = []
    knee_angles: List[float] = []
    elbow_angles: List[float] = []
    used_dual = False

    win_name = "Fitness Trainer - Offline Dataset Recorder (ESC to cancel)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    # Phase 1: 10-second preparation countdown (also warms up rolling kinematics buffers)
    t_prep_start = time.monotonic()
    last_beep_sec = 4
    while True:
        now = time.monotonic()
        rem = prep_seconds - (now - t_prep_start)
        if rem <= 0.0:
            break
        rem_int = int(np.ceil(rem))
        if rem_int in (3, 2, 1) and rem_int < last_beep_sec:
            last_beep_sec = rem_int
            threading.Thread(target=_beep, args=(700, 90), daemon=True).start()

        front_tf, side_tf, _, _ = rig.get_latest()
        side_valid = side_tf is not None and (now - side_tf.timestamp) <= 1.2
        mv.extract_multiview(
            front_landmarks=front_tf.landmarks if front_tf else None,
            side_landmarks=side_tf.landmarks if (side_valid and side_tf) else None,
            timestamp=now,
            front_quality=front_tf.pose_quality if front_tf else 0.0,
            side_quality=side_tf.pose_quality if (side_valid and side_tf) else 0.0,
        )
        canvas = _compose_preview(
            front_tf,
            side_tf if side_valid else None,
            f"GET READY: {exercise.upper()}  |  Starting in {rem_int}s",
            EXERCISE_TIPS.get(exercise, "Get into position..."),
            banner_bgr=(28, 125, 195),  # Amber-gold (BGR)
        )
        # Draw large centered countdown digit readable from across the room
        cd_text = str(rem_int)
        (tw, th), _ = cv2.getTextSize(cd_text, cv2.FONT_HERSHEY_SIMPLEX, 3.2, 6)
        cx = (canvas.shape[1] - tw) // 2
        cy = (canvas.shape[0] + th) // 2 + 24
        cv2.putText(canvas, cd_text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (20, 24, 30), 12, cv2.LINE_AA)
        cv2.putText(canvas, cd_text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (255, 255, 255), 6, cv2.LINE_AA)

        cv2.imshow(win_name, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            cv2.destroyWindow(win_name)
            logger.info("Cancelled recording for %s.", exercise)
            return None

    # Audible start cue
    threading.Thread(target=_beep, args=(1150, 180), daemon=True).start()

    # Phase 2: Active recording
    t_rec_start = time.monotonic()
    last_seqs = (-1, -1)
    while True:
        now = time.monotonic()
        elapsed = now - t_rec_start
        rem = duration_seconds - elapsed
        if rem <= 0.0:
            break

        front_tf, side_tf, f_seq, s_seq = rig.get_latest()
        side_valid = side_tf is not None and (now - side_tf.timestamp) <= 1.2

        if (f_seq, s_seq) != last_seqs:
            last_seqs = (f_seq, s_seq)
            fusion_res = mv.extract_multiview(
                front_landmarks=front_tf.landmarks if front_tf else None,
                side_landmarks=side_tf.landmarks if (side_valid and side_tf) else None,
                timestamp=now,
                front_quality=front_tf.pose_quality if front_tf else 0.0,
                side_quality=side_tf.pose_quality if (side_valid and side_tf) else 0.0,
            )

            # Skip first 0.4s so ROM/velocity reflects steady motion
            if elapsed >= 0.4 and fusion_res.fused is not None:
                # Save fused vector + individual view vectors so soft-voting learns all 3!
                vectors.append(fusion_res.fused.vector.copy())
                view_tags.append(fusion_res.mode)
                knee_angles.append(float(fusion_res.fused.joint_angles["mean_knee"]))
                elbow_angles.append(float(fusion_res.fused.joint_angles["mean_elbow"]))

                if fusion_res.mode == "dual_fusion":
                    used_dual = True
                    if fusion_res.front is not None:
                        vectors.append(fusion_res.front.vector.copy())
                        view_tags.append("front")
                    if fusion_res.side is not None:
                        vectors.append(fusion_res.side.vector.copy())
                        view_tags.append("side")

        canvas = _compose_preview(
            front_tf,
            side_tf if side_valid else None,
            f"RECORDING: {exercise.upper()}  |  {rem:.1f}s left  |  {len(vectors)} samples",
            "Keep performing clean reps until timer ends (ESC to cancel).",
            banner_bgr=(35, 38, 185),  # Crimson red (BGR)
        )
        cv2.imshow(win_name, canvas)
        key = cv2.waitKey(25) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            cv2.destroyWindow(win_name)
            logger.info("Cancelled recording for %s.", exercise)
            return None

    # Audible completion cue
    threading.Thread(target=_beep, args=(980, 220), daemon=True).start()
    cv2.destroyWindow(win_name)

    if len(vectors) < 10:
        logger.warning("Too few pose samples captured for %s (%d); not saved.", exercise, len(vectors))
        return None

    out_dir = RECORDED_DIR / exercise
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{ts_str}.npz"

    X_arr = np.vstack(vectors).astype(np.float64)
    np.savez_compressed(
        out_path,
        X=X_arr,
        class_index=np.int64(cls_idx),
        exercise=np.array(exercise),
        feature_names=np.array(FEATURE_NAMES),
        view_tags=np.array(view_tags),
        dual_camera=np.bool_(used_dual),
        knee_range=np.array([min(knee_angles), max(knee_angles)], dtype=np.float64),
        elbow_range=np.array([min(elbow_angles), max(elbow_angles)], dtype=np.float64),
    )

    logger.info(
        "Saved %d samples for '%s' -> %s (dual=%s | knee=[%.0f..%.0f] deg | elbow=[%.0f..%.0f] deg)",
        len(X_arr),
        exercise,
        out_path,
        used_dual,
        min(knee_angles),
        max(knee_angles),
        min(elbow_angles),
        max(elbow_angles),
    )
    return out_path


def ensure_data_folders() -> None:
    """Create ready-to-use `data/recorded/<Exercise>` and `data/videos/<Exercise>` directories."""
    for ex in EXERCISE_CLASSES:
        (RECORDED_DIR / ex).mkdir(parents=True, exist_ok=True)
        (VIDEOS_DIR / ex).mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record labeled dual-camera exercise data for offline training.")
    parser.add_argument("--exercise", type=str, default=None, help="Record a single exercise name (e.g. Squat).")
    parser.add_argument("--all", action="store_true", help="Record all 6 classes sequentially.")
    parser.add_argument("--prep", type=float, default=10.0, help="Get-ready countdown seconds (default: 10).")
    parser.add_argument("--duration", type=float, default=15.0, help="Recording duration seconds per class (default: 15).")
    args = parser.parse_args()

    ensure_data_folders()
    print("\nNote: Make sure app.py is stopped (Ctrl+C) before recording so the laptop webcam is free.\n")

    rig = DualCameraCaptureRig()
    rig.start()
    try:
        if args.exercise:
            record_single_exercise(rig, args.exercise, prep_seconds=args.prep, duration_seconds=args.duration)
            return

        if args.all:
            for ex in EXERCISE_CLASSES:
                print(f"\n>>> Next up: {ex} — {EXERCISE_TIPS.get(ex, '')}")
                res = record_single_exercise(rig, ex, prep_seconds=args.prep, duration_seconds=args.duration)
                if res is None:
                    print("Stopped sequence.")
                    break
            print("\nDone! Now run: .\\.venv\\Scripts\\python.exe train_offline.py")
            return

        # Interactive menu
        while True:
            print("\n=== Offline Dual-Camera Dataset Recorder ===")
            for idx, ex in enumerate(EXERCISE_CLASSES, start=1):
                existing = len(list((RECORDED_DIR / ex).glob("*.npz")))
                print(f"  {idx}. {ex:15s} (saved clips: {existing})")
            print("  A. Record ALL 6 classes in sequence")
            print("  Q. Quit (then run train_offline.py)")

            choice = input("\nSelect option [1-6 / A / Q]: ").strip().lower()
            if choice in ("q", "quit", "exit"):
                break
            if choice == "a":
                for ex in EXERCISE_CLASSES:
                    res = record_single_exercise(rig, ex, prep_seconds=args.prep, duration_seconds=args.duration)
                    if res is None:
                        break
                continue
            if choice.isdigit() and 1 <= int(choice) <= len(EXERCISE_CLASSES):
                ex = EXERCISE_CLASSES[int(choice) - 1]
                record_single_exercise(rig, ex, prep_seconds=args.prep, duration_seconds=args.duration)
            else:
                print("Invalid selection.")
    finally:
        rig.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
