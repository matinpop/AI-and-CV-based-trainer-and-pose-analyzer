"""MediaPipe Pose landmark extraction, temporal smoothing, and numbered skeleton overlay.

Supports both modern `mediapipe.tasks.python.vision.PoseLandmarker` (MediaPipe >= 0.10.30 / 1.x)
and legacy `mp.solutions.pose.Pose` APIs, capturing live webcam video via OpenCV with a
biomechanical motion-capture fallback when running on headless machines without `/dev/video0`.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from cv.biomechanics_sim import PoseSynthesisParams, synthesize_33_landmarks
from cv.camera_discovery import (
    MJPEGStreamReader,
    discover_ip_webcam,
    parse_second_camera_config,
)
from cv.kinematics import PoseKeypoint

logger = logging.getLogger(__name__)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "pose_landmarker_lite.task"

# Anatomical skeleton edges rendered on the live video feed
SKELETON_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    # Head-to-shoulder reference
    (0, 11),
    (0, 12),
    # Torso frame
    (11, 12),
    (11, 23),
    (12, 24),
    (23, 24),
    # Left upper extremity
    (11, 13),
    (13, 15),
    (15, 19),
    # Right upper extremity
    (12, 14),
    (14, 16),
    (16, 20),
    # Left lower extremity
    (23, 25),
    (25, 27),
    (27, 29),
    (27, 31),
    (29, 31),
    # Right lower extremity
    (24, 26),
    (26, 28),
    (28, 30),
    (28, 32),
    (30, 32),
)

# Anatomical joint indices labeled numerically on the video stream
NUMBERED_JOINT_INDICES: Tuple[int, ...] = (
    0,
    11, 12,
    13, 14,
    15, 16,
    23, 24,
    25, 26,
    27, 28,
    31, 32,
)

# Primary major joints receive slightly larger rings for instant visual clarity
PRIMARY_JOINTS = frozenset({11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28})


@dataclass
class TrackedFrame:
    """Result of processing a single video frame through PoseTracker."""

    annotated_bgr: np.ndarray
    landmarks: Optional[Dict[int, PoseKeypoint]]
    timestamp: float
    source_mode: str  # "webcam" | "ip_webcam" | "video_file" | "simulation"
    pose_quality: float = 0.0
    view_role: str = "front"  # "front" | "side"


def compute_pose_quality(landmarks: Optional[Dict[int, PoseKeypoint]]) -> float:
    """Estimate pose tracking reliability in [0.0, 1.0] from major joint visibility & framing."""
    if not landmarks:
        return 0.0
    vis_scores: List[float] = []
    in_bounds = 0
    for idx in PRIMARY_JOINTS:
        pt = landmarks.get(idx)
        if pt is None:
            vis_scores.append(0.0)
            continue
        vis_scores.append(float(np.clip(pt.visibility, 0.0, 1.0)))
        if 0.01 <= pt.x <= 0.99 and 0.01 <= pt.y <= 0.99:
            in_bounds += 1
    if not vis_scores:
        return 0.0
    # Use top-8 visible joints so a true side view (where far-side joints are occluded)
    # still scores high quality when near-side sagittal joints are crisp.
    vis_scores.sort(reverse=True)
    top_vis = float(np.mean(vis_scores[:8]))
    frame_ratio = in_bounds / float(len(PRIMARY_JOINTS))
    return float(np.clip(0.75 * top_vis + 0.25 * frame_ratio, 0.0, 1.0))


def ensure_pose_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Ensure the MediaPipe PoseLandmarker `.task` bundle exists locally."""
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading MediaPipe PoseLandmarker model to %s ...", model_path)
    urllib.request.urlretrieve(MODEL_URL, str(model_path))
    return model_path


class PoseTracker:
    """Extracts MediaPipe Pose landmarks, applies temporal smoothing, and draws joint IDs."""

    def __init__(
        self,
        smoothing_window: int = 5,
        min_visibility: float = 0.40,
        model_path: Path = DEFAULT_MODEL_PATH,
    ) -> None:
        self.smoothing_window = max(1, smoothing_window)
        self.min_visibility = min_visibility
        self._landmark_buffers: Dict[int, deque[np.ndarray]] = {
            idx: deque(maxlen=self.smoothing_window) for idx in range(33)
        }
        self._last_ts_ms: int = 0

        self._use_tasks_api = hasattr(mp, "tasks") and not hasattr(mp, "solutions")
        self._landmarker = None
        self._legacy_pose = None

        if hasattr(mp, "tasks"):
            try:
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                resolved_model = ensure_pose_model(model_path)
                options = mp_vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(resolved_model)),
                    running_mode=mp_vision.RunningMode.VIDEO,
                    num_poses=1,
                    min_pose_detection_confidence=0.50,
                    min_pose_presence_confidence=0.50,
                    min_tracking_confidence=0.50,
                )
                self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)
                self._use_tasks_api = True
                logger.info("Initialized MediaPipe PoseLandmarker (Tasks Vision API).")
            except Exception as exc:
                logger.warning("Tasks PoseLandmarker init failed (%s); checking legacy API.", exc)
                self._landmarker = None

        if self._landmarker is None and hasattr(mp, "solutions"):
            self._legacy_pose = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                min_detection_confidence=0.50,
                min_tracking_confidence=0.50,
            )
            self._use_tasks_api = False
            logger.info("Initialized legacy MediaPipe mp.solutions.pose.Pose.")

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        if self._legacy_pose is not None:
            self._legacy_pose.close()
            self._legacy_pose = None

    def reset_smoothing(self) -> None:
        """Clear temporal moving-average landmark buffers."""
        for buf in self._landmark_buffers.values():
            buf.clear()

    def smooth_landmarks(self, raw_landmarks: Dict[int, PoseKeypoint]) -> Dict[int, PoseKeypoint]:
        """Apply moving-average temporal smoothing across recent frames."""
        smoothed: Dict[int, PoseKeypoint] = {}
        for idx, pt in raw_landmarks.items():
            buf = self._landmark_buffers[idx]
            buf.append(np.array([pt.x, pt.y, pt.z, pt.visibility], dtype=np.float64))
            mean_vec = np.mean(buf, axis=0)
            smoothed[idx] = PoseKeypoint(
                index=idx,
                x=float(mean_vec[0]),
                y=float(mean_vec[1]),
                z=float(mean_vec[2]),
                visibility=float(mean_vec[3]),
            )
        return smoothed

    def detect_landmarks(
        self, frame_bgr: np.ndarray, timestamp: float
    ) -> Optional[Dict[int, PoseKeypoint]]:
        """Run MediaPipe Pose inference on a BGR video frame and return smoothed keypoints."""
        # Downscale input to <= 320px longest side before MediaPipe (PoseLandmarker lite
        # internally resizes to 256x256, preserving exact portrait/landscape aspect ratio).
        h, w = frame_bgr.shape[:2]
        max_dim = max(h, w)
        if max_dim > 320:
            scale = 320.0 / float(max_dim)
            infer_bgr = cv2.resize(
                frame_bgr,
                (max(2, int(round(w * scale))), max(2, int(round(h * scale)))),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            infer_bgr = frame_bgr
        frame_rgb = cv2.cvtColor(infer_bgr, cv2.COLOR_BGR2RGB)
        raw_pts: Dict[int, PoseKeypoint] = {}

        if self._landmarker is not None:
            ts_ms = max(self._last_ts_ms + 1, int(timestamp * 1000.0))
            self._last_ts_ms = ts_ms
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
            result = self._landmarker.detect_for_video(mp_image, ts_ms)
            if not result.pose_landmarks:
                self.reset_smoothing()
                return None
            pose_lms = result.pose_landmarks[0]
            for idx, lm in enumerate(pose_lms):
                vis = float(lm.visibility) if lm.visibility is not None else 0.95
                raw_pts[idx] = PoseKeypoint(
                    index=idx,
                    x=float(lm.x),
                    y=float(lm.y),
                    z=float(lm.z),
                    visibility=vis,
                )
        elif self._legacy_pose is not None:
            result = self._legacy_pose.process(frame_rgb)
            if not result.pose_landmarks:
                self.reset_smoothing()
                return None
            for idx, lm in enumerate(result.pose_landmarks.landmark):
                raw_pts[idx] = PoseKeypoint(
                    index=idx,
                    x=float(lm.x),
                    y=float(lm.y),
                    z=float(lm.z),
                    visibility=float(lm.visibility),
                )
        else:
            return None

        return self.smooth_landmarks(raw_pts)

    def draw_skeleton_and_joints(
        self,
        frame_bgr: np.ndarray,
        landmarks: Optional[Dict[int, PoseKeypoint]],
    ) -> np.ndarray:
        """Overlay anatomical skeleton lines and clear numeric joint index IDs on the frame."""
        canvas = frame_bgr.copy()
        if not landmarks:
            return canvas

        h, w = canvas.shape[:2]

        def to_px(pt: PoseKeypoint) -> Tuple[int, int]:
            return (
                int(np.clip(round(pt.x * w), 0, w - 1)),
                int(np.clip(round(pt.y * h), 0, h - 1)),
            )

        # Compute body horizontal center to push numeric joint badges cleanly outward
        torso_indices = [idx for idx in (11, 12, 23, 24) if idx in landmarks]
        center_x = (
            float(np.mean([landmarks[i].x for i in torso_indices])) * w
            if torso_indices
            else w * 0.5
        )

        # 1. Draw anti-aliased skeleton limb segments
        for a_idx, b_idx in SKELETON_CONNECTIONS:
            pa = landmarks.get(a_idx)
            pb = landmarks.get(b_idx)
            if pa is None or pb is None:
                continue
            if pa.visibility < self.min_visibility or pb.visibility < self.min_visibility:
                continue
            p1 = to_px(pa)
            p2 = to_px(pb)
            # Subtle dark casing + crisp cyan-teal inner bone line (BGR format)
            cv2.line(canvas, p1, p2, (24, 34, 44), 5, lineType=cv2.LINE_AA)
            if a_idx in (11, 12, 23, 24) and b_idx in (11, 12, 23, 24):
                line_color = (212, 224, 235)  # Neutral silver-white torso frame
            else:
                line_color = (210, 195, 45)   # Crisp biomechanics teal-cyan (BGR)
            cv2.line(canvas, p1, p2, line_color, 2, lineType=cv2.LINE_AA)

        # 2. Draw joint markers + numeric joint index IDs next to every detected joint
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.42 if w < 800 else 0.46
        thickness = 1

        for idx in NUMBERED_JOINT_INDICES:
            pt = landmarks.get(idx)
            if pt is None or pt.visibility < self.min_visibility:
                continue
            jx, jy = to_px(pt)
            is_primary = idx in PRIMARY_JOINTS

            outer_r = 6 if is_primary else 4
            inner_r = 3 if is_primary else 2
            ring_color = (185, 220, 65) if is_primary else (180, 195, 205)
            cv2.circle(canvas, (jx, jy), outer_r, (20, 28, 36), -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (jx, jy), outer_r - 1, ring_color, 1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (jx, jy), inner_r, (250, 252, 255), -1, lineType=cv2.LINE_AA)

            label = str(idx)
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)

            # Offset label away from body midline to avoid overlapping skeleton bones
            if idx == 0:
                tx = jx - tw // 2
                ty = max(th + 6, jy - 12)
            elif jx < center_x - 4:
                tx = max(4, jx - tw - 11)
                ty = jy + th // 2
            else:
                tx = min(w - tw - 6, jx + 10)
                ty = jy + th // 2

            # Vertical stagger for foot landmarks (31, 32) cleanly below ankle badges (27, 28)
            if idx in (31, 32):
                tx = int(np.clip(jx - tw // 2, 4, w - tw - 6))
                ty = min(h - 6, jy + th + 9)

            pad_x, pad_y = 4, 3
            x1 = max(0, tx - pad_x)
            y1 = max(0, ty - th - pad_y)
            x2 = min(w, tx + tw + pad_x)
            y2 = min(h, ty + pad_y)

            if x2 > x1 and y2 > y1:
                roi = canvas[y1:y2, x1:x2]
                dark_plate = np.full_like(roi, (18, 24, 32))
                cv2.addWeighted(dark_plate, 0.78, roi, 0.22, 0.0, dst=roi)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (72, 92, 108), 1, lineType=cv2.LINE_AA)

            cv2.putText(
                canvas,
                label,
                (tx, ty),
                font,
                font_scale,
                (242, 248, 255),
                thickness,
                lineType=cv2.LINE_AA,
            )

        return canvas


class HeadlessBiomechanicsStudio:
    """Renders an articulated studio subject when no physical webcam is attached."""

    # Choreography loop showcasing Relaxed + all 5 exercises (both optimal & compensatory form)
    SEQUENCE: Tuple[Tuple[float, str, str], ...] = (
        (3.5, "Relaxed", "idle"),
        (8.5, "Squat", "optimal"),
        (6.5, "Squat", "compensatory"),
        (3.0, "Relaxed", "idle"),
        (8.5, "Bicep Curl", "optimal"),
        (6.0, "Bicep Curl", "compensatory"),
        (3.0, "Relaxed", "idle"),
        (8.5, "Shoulder Press", "optimal"),
        (6.0, "Shoulder Press", "compensatory"),
        (3.0, "Relaxed", "idle"),
        (8.5, "Push-up", "optimal"),
        (6.5, "Push-up", "compensatory"),
        (3.0, "Relaxed", "idle"),
        (8.5, "Chest Press", "optimal"),
        (6.5, "Chest Press", "compensatory"),
    )

    def __init__(
        self,
        width: int = 800,
        height: int = 600,
        view_mode: str = "default",  # "default" | "front" | "side"
        shared_start_time: Optional[float] = None,
        seed: int = 7,
    ) -> None:
        self.width = width
        self.height = height
        self.view_mode = view_mode
        self._rng = np.random.default_rng(seed)
        self._start_time = shared_start_time if shared_start_time is not None else time.monotonic()
        self._total_cycle = sum(seg[0] for seg in self.SEQUENCE)
        self._backdrop = self._build_studio_backdrop()

    def _resolve_yaw(self, default_yaw: float) -> float:
        if self.view_mode == "front":
            return 8.0
        if self.view_mode == "side":
            return 84.0
        return default_yaw

    def _build_studio_backdrop(self) -> np.ndarray:
        """Pre-render subtle gradient motion-capture studio room canvas."""
        y_grad = np.linspace(0.0, 1.0, self.height, dtype=np.float32)[:, None]
        bg = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        # Matte charcoal-slate studio wall + subtle floor plane
        bg[:, :, 0] = np.clip(28 + 14 * (1.0 - y_grad), 0, 255).astype(np.uint8)
        bg[:, :, 1] = np.clip(25 + 12 * (1.0 - y_grad), 0, 255).astype(np.uint8)
        bg[:, :, 2] = np.clip(22 + 10 * (1.0 - y_grad), 0, 255).astype(np.uint8)

        floor_y = int(self.height * 0.85)
        bg[floor_y:, :, 0] = 24
        bg[floor_y:, :, 1] = 21
        bg[floor_y:, :, 2] = 19
        cv2.line(bg, (0, floor_y), (self.width, floor_y), (54, 60, 66), 1, lineType=cv2.LINE_AA)
        return bg

    def sample_landmarks(self, timestamp: float) -> Dict[int, PoseKeypoint]:
        """Generate noisy 33-point landmarks for current choreography time."""
        elapsed = (timestamp - self._start_time) % self._total_cycle
        seg_start = 0.0
        exercise = "Relaxed"
        quality = "idle"
        seg_t = 0.0

        for duration, ex_name, qual in self.SEQUENCE:
            if elapsed < seg_start + duration:
                exercise = ex_name
                quality = qual
                seg_t = elapsed - seg_start
                break
            seg_start += duration

        if exercise == "Relaxed":
            sway = 1.6 * math.sin(2.0 * math.pi * 0.28 * seg_t)
            params = PoseSynthesisParams(
                exercise="Relaxed",
                phase=0.0,
                camera_yaw_deg=self._resolve_yaw(16.0),
                scale=0.86,
                trunk_lean_excess_deg=sway,
                landmark_noise_std=0.0018,
            )
        elif exercise == "Squat":
            freq = 0.44
            phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * freq * seg_t))
            is_bad = quality == "compensatory"
            params = PoseSynthesisParams(
                exercise="Squat",
                phase=phase,
                camera_yaw_deg=self._resolve_yaw(34.0),
                scale=0.86,
                trunk_lean_excess_deg=26.0 if is_bad else 1.5,
                knee_valgus_amount=0.55 if is_bad else 0.03,
                bilateral_asymmetry_deg=8.0 if is_bad else 1.0,
                landmark_noise_std=0.0020,
            )
        elif exercise == "Bicep Curl":
            freq = 0.50
            phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * freq * seg_t))
            is_bad = quality == "compensatory"
            params = PoseSynthesisParams(
                exercise="Bicep Curl",
                phase=phase,
                camera_yaw_deg=self._resolve_yaw(22.0),
                scale=0.86,
                trunk_lean_excess_deg=19.0 if is_bad else 1.0,
                shoulder_swing_deg=34.0 if is_bad else 3.0,
                bilateral_asymmetry_deg=7.0 if is_bad else 1.0,
                landmark_noise_std=0.0020,
            )
        elif exercise == "Shoulder Press":
            freq = 0.48
            phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * freq * seg_t))
            is_bad = quality == "compensatory"
            params = PoseSynthesisParams(
                exercise="Shoulder Press",
                phase=phase,
                camera_yaw_deg=self._resolve_yaw(20.0),
                scale=0.86,
                trunk_lean_excess_deg=20.0 if is_bad else 1.5,
                shoulder_swing_deg=24.0 if is_bad else 2.0,
                bilateral_asymmetry_deg=9.0 if is_bad else 1.0,
                landmark_noise_std=0.0020,
            )
        elif exercise == "Chest Press":
            freq = 0.48
            phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * freq * seg_t))
            is_bad = quality == "compensatory"
            params = PoseSynthesisParams(
                exercise="Chest Press",
                phase=phase,
                camera_yaw_deg=self._resolve_yaw(72.0),
                scale=0.88,
                hip_sag_amount=0.095 if is_bad else 0.005,
                shoulder_swing_deg=36.0 if is_bad else 4.0,
                bilateral_asymmetry_deg=9.0 if is_bad else 1.0,
                bent_knees=True,
                landmark_noise_std=0.0020,
            )
        else:  # Push-up
            freq = 0.46
            phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * freq * seg_t))
            is_bad = quality == "compensatory"
            params = PoseSynthesisParams(
                exercise="Push-up",
                phase=phase,
                camera_yaw_deg=self._resolve_yaw(68.0),
                scale=0.88,
                hip_sag_amount=0.105 if is_bad else 0.005,
                bilateral_asymmetry_deg=8.0 if is_bad else 1.0,
                landmark_noise_std=0.0020,
            )

        return synthesize_33_landmarks(params, rng=self._rng)

    def render_subject_silhouette(self, lms: Dict[int, PoseKeypoint]) -> np.ndarray:
        """Render a clean volumetric human silhouette underneath the skeleton overlay."""
        canvas = self._backdrop.copy()
        h, w = self.height, self.width

        def px(idx: int) -> Tuple[int, int]:
            p = lms[idx]
            return int(p.x * w), int(p.y * h)

        body_fill = (62, 68, 76)
        limb_fill = (56, 62, 70)

        # Torso polygon
        torso_poly = np.array([px(11), px(12), px(24), px(23)], dtype=np.int32)
        cv2.fillConvexPoly(canvas, torso_poly, body_fill, lineType=cv2.LINE_AA)

        # Volumetric capsules for limbs
        for a, b, thickness in (
            (23, 25, 22),
            (24, 26, 22),
            (25, 27, 17),
            (26, 28, 17),
            (11, 13, 16),
            (12, 14, 16),
            (13, 15, 13),
            (14, 16, 13),
        ):
            cv2.line(canvas, px(a), px(b), limb_fill, thickness, lineType=cv2.LINE_AA)

        # Head silhouette aligned directly with smoothed nose & shoulder midpoint
        sh_mid = (
            (px(11)[0] + px(12)[0]) // 2,
            (px(11)[1] + px(12)[1]) // 2,
        )
        nose_px = px(0)
        cv2.line(canvas, sh_mid, nose_px, limb_fill, 12, lineType=cv2.LINE_AA)
        cv2.circle(canvas, nose_px, 20, body_fill, -1, lineType=cv2.LINE_AA)

        return canvas


class PoseVideoSource:
    """Manages primary Front View webcam / video capture and runs PoseTracker on every frame."""

    def __init__(
        self,
        tracker: PoseTracker,
        video_source: Optional[str] = None,
        target_width: int = 640,
        target_height: int = 480,
        studio_view_mode: str = "default",
        shared_start_time: Optional[float] = None,
    ) -> None:
        self.tracker = tracker
        self.target_width = target_width
        self.target_height = target_height
        self._cap: Optional[cv2.VideoCapture] = None
        self._source_mode: str = "webcam"
        self._studio = HeadlessBiomechanicsStudio(
            width=target_width,
            height=target_height,
            view_mode=studio_view_mode,
            shared_start_time=shared_start_time,
            seed=7,
        )

        force_sim = os.environ.get("FITNESS_SIMULATE", "0").strip() == "1"
        configured_src = video_source if video_source is not None else os.environ.get("VIDEO_SOURCE", "0")

        if force_sim:
            self._source_mode = "simulation"
            logger.info("FITNESS_SIMULATE=1 enabled; using HeadlessBiomechanicsStudio (front).")
        else:
            self._init_capture(configured_src)

    @property
    def source_mode(self) -> str:
        return self._source_mode

    def _init_capture(self, src_str: str) -> None:
        src: int | str = int(src_str) if src_str.isdigit() else src_str
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if (isinstance(src, int) and os.name == "nt") else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(src, backend) if backend != cv2.CAP_ANY else cv2.VideoCapture(src)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
                if isinstance(src, int):
                    cap.set(cv2.CAP_PROP_FPS, 30)
                # Read up to 4 warmup frames and ensure image isn't a dead black DirectShow frame
                valid_frame = False
                for _ in range(4):
                    ok, test_frame = cap.read()
                    if ok and test_frame is not None and test_frame.size > 0:
                        if backend != cv2.CAP_DSHOW or float(np.mean(test_frame)) > 1.5:
                            valid_frame = True
                            break
                if valid_frame:
                    self._cap = cap
                    self._source_mode = "webcam" if isinstance(src, int) else "video_file"
                    logger.info("Opened primary Front View capture source=%s (%s).", src, self._source_mode)
                    return
                cap.release()

        logger.warning(
            "No physical webcam detected on source=%s; falling back to live biomechanical studio stream.",
            src_str,
        )
        self._cap = None
        self._source_mode = "simulation"

    def release(self) -> None:
        """Release camera handle and MediaPipe detector."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.tracker.close()

    def read_tracked_frame(self) -> TrackedFrame:
        """Capture next frame, extract/smooth landmarks, and render numbered skeleton."""
        now = time.monotonic()

        if self._cap is not None:
            ok, frame_bgr = self._cap.read()
            if not ok or frame_bgr is None:
                if self._source_mode == "video_file":
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame_bgr = self._cap.read()
                if not ok or frame_bgr is None:
                    self._cap.release()
                    self._cap = None
                    self._source_mode = "simulation"

        if self._cap is not None:
            h, w = frame_bgr.shape[:2]
            if w > self.target_width and w > 0:
                scale = self.target_width / float(w)
                frame_bgr = cv2.resize(
                    frame_bgr,
                    (self.target_width, max(2, int(round(h * scale)))),
                    interpolation=cv2.INTER_LINEAR,
                )
            # Mirror live front-facing laptop webcam horizontally so movement feels natural
            if self._source_mode == "webcam":
                frame_bgr = cv2.flip(frame_bgr, 1)
            landmarks = self.tracker.detect_landmarks(frame_bgr, timestamp=now)
            annotated = self.tracker.draw_skeleton_and_joints(frame_bgr, landmarks)
            return TrackedFrame(
                annotated_bgr=annotated,
                landmarks=landmarks,
                timestamp=now,
                source_mode=self._source_mode,
                pose_quality=compute_pose_quality(landmarks),
                view_role="front",
            )

        # Headless biomechanical studio stream (runs identical smoothing + joint ID renderer)
        raw_landmarks = self._studio.sample_landmarks(timestamp=now)
        smoothed = self.tracker.smooth_landmarks(raw_landmarks)
        sim_frame = self._studio.render_subject_silhouette(smoothed)
        annotated = self.tracker.draw_skeleton_and_joints(sim_frame, smoothed)
        return TrackedFrame(
            annotated_bgr=annotated,
            landmarks=smoothed,
            timestamp=now,
            source_mode="simulation",
            pose_quality=compute_pose_quality(smoothed),
            view_role="front",
        )


class SecondaryPoseVideoSource:
    """Manages optional Side View camera (Android IP Webcam over Wi-Fi or SECOND_CAMERA override).

    Automatically discovers port 8080 on the local subnet when `SECOND_CAMERA` is unset,
    gracefully disconnects on network loss so the pipeline falls back to single-camera mode,
    and periodically re-probes to hot-plug seamlessly when the phone stream comes online.
    """

    def __init__(
        self,
        tracker: PoseTracker,
        second_camera_override: Optional[str] = None,
        target_width: int = 640,
        target_height: int = 480,
        reconnect_interval_sec: float = 6.0,
        shared_start_time: Optional[float] = None,
    ) -> None:
        self.tracker = tracker
        self.target_width = target_width
        self.target_height = target_height
        self.reconnect_interval_sec = max(2.0, reconnect_interval_sec)

        mode, target = parse_second_camera_config(second_camera_override)
        # When FITNESS_SIMULATE=1 and SECOND_CAMERA isn't explicitly overridden/disabled,
        # simulate the side view alongside the front view unless SIMULATE_DUAL_CAMERA=0.
        force_sim = os.environ.get("FITNESS_SIMULATE", "0").strip() == "1"
        sim_dual = os.environ.get("SIMULATE_DUAL_CAMERA", "1").strip() != "0"
        if mode == "auto" and force_sim and sim_dual:
            mode = "simulate"
            target = None

        self._config_mode: str = mode
        self._config_target: Optional[str | int] = target
        self._active_url: Optional[str] = None
        self._source_mode: str = "disconnected"
        self._connected: bool = False
        self._mjpeg: Optional[MJPEGStreamReader] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._last_probe_ts: float = -1e9
        self._consecutive_failures: int = 0

        # Optional explicit fixed rotation only if user sets SECOND_CAMERA_ROTATE=90/180/270 (never auto-spins)
        rot_env = os.environ.get("SECOND_CAMERA_ROTATE", "0").strip()
        self._rotation_deg: int = int(rot_env) if rot_env in ("0", "90", "180", "270") else 0

        self._studio = HeadlessBiomechanicsStudio(
            width=target_width,
            height=target_height,
            view_mode="side",
            shared_start_time=shared_start_time,
            seed=19,
        )

        logger.info(
            "Secondary Side View camera configured: mode=%s target=%s",
            self._config_mode,
            self._config_target,
        )

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def source_mode(self) -> str:
        return self._source_mode

    @property
    def active_url(self) -> Optional[str]:
        return self._active_url

    @property
    def config_mode(self) -> str:
        return self._config_mode

    def _disconnect(self, reason: str = "") -> None:
        was_connected = self._connected
        self._connected = False
        self._source_mode = "disconnected"
        self._consecutive_failures = 0
        if self._mjpeg is not None:
            self._mjpeg.close()
            self._mjpeg = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.tracker.reset_smoothing()
        if was_connected:
            logger.warning(
                "Secondary Side View camera disconnected (%s); falling back to single-camera mode.",
                reason or "stream ended",
            )

    def _open_http_url(self, url: str, silent: bool = False) -> bool:
        reader = MJPEGStreamReader(url, timeout=5.0, max_width=self.target_width)
        if reader.open():
            ok, test_frame = reader.read()
            if ok and test_frame is not None and test_frame.size > 0:
                if self._mjpeg is not None:
                    self._mjpeg.close()
                if self._cap is not None:
                    self._cap.release()
                    self._cap = None
                self._mjpeg = reader
                self._active_url = url
                self._source_mode = "ip_webcam"
                self._connected = True
                if not silent:
                    logger.info("Connected Side View Android IP Webcam (MJPEG): %s", url)
                return True
            reader.close()

        if silent:
            return False

        # Fallback to OpenCV VideoCapture in case stream is non-standard HTTP video
        cap = cv2.VideoCapture(url)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, test_frame = cap.read()
            if ok and test_frame is not None and test_frame.size > 0:
                if self._mjpeg is not None:
                    self._mjpeg.close()
                    self._mjpeg = None
                if self._cap is not None:
                    self._cap.release()
                self._cap = cap
                self._active_url = url
                self._source_mode = "ip_webcam"
                self._connected = True
                if not silent:
                    logger.info("Connected Side View IP camera (OpenCV): %s", url)
                return True
            cap.release()
        return False

    def _open_opencv_source(self, target: str | int, mode_label: str) -> bool:
        cap = cv2.VideoCapture(target)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
            ok, test_frame = cap.read()
            if ok and test_frame is not None and test_frame.size > 0:
                self._cap = cap
                self._active_url = str(target)
                self._source_mode = mode_label
                self._connected = True
                logger.info("Connected Side View secondary source=%s (%s).", target, mode_label)
                return True
            cap.release()
        return False

    def ensure_connected(self, stop_event: Optional[threading.Event] = None) -> bool:
        """Attempt to connect/discover the secondary camera respecting retry cooldown."""
        if self._config_mode == "disabled":
            return False
        if self._connected:
            return True
        if self._config_mode == "simulate":
            self._connected = True
            self._source_mode = "simulation"
            self._active_url = "simulated://side_view"
            return True

        now = time.monotonic()
        if (now - self._last_probe_ts) < self.reconnect_interval_sec:
            return False
        self._last_probe_ts = now

        if self._config_mode == "url" and isinstance(self._config_target, str):
            return self._open_http_url(self._config_target)

        if self._config_mode == "device" and isinstance(self._config_target, int):
            return self._open_opencv_source(self._config_target, "webcam")

        if self._config_mode == "capture" and isinstance(self._config_target, str):
            label = "ip_webcam" if self._config_target.lower().startswith("rtsp") else "video_file"
            return self._open_opencv_source(self._config_target, label)

        # Auto-discover Android IP Webcam on port 8080 across local Wi-Fi subnet
        # First quickly retry previously known URL if we had one
        if self._active_url and self._active_url.startswith("http"):
            if self._open_http_url(self._active_url):
                return True

        discovered_url = discover_ip_webcam(stop_event=stop_event)
        if discovered_url:
            return self._open_http_url(discovered_url)
        return False

    @property
    def rotation_deg(self) -> int:
        return self._rotation_deg

    @staticmethod
    def _apply_rotation(frame: np.ndarray, deg: int) -> np.ndarray:
        if deg == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if deg == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        if deg == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def _resize_frame(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        max_dim = max(h, w)
        if max_dim > self.target_width and max_dim > 0:
            scale = self.target_width / float(max_dim)
            new_w = max(2, int(round(w * scale)))
            new_h = max(2, int(round(h * scale)))
            return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        return frame

    def read_tracked_frame(
        self,
        stop_event: Optional[threading.Event] = None,
    ) -> Optional[TrackedFrame]:
        """Read next Side View frame & run MediaPipe Pose; returns None if disconnected."""
        if not self.ensure_connected(stop_event=stop_event):
            return None

        now = time.monotonic()

        if self._config_mode == "simulate":
            raw_landmarks = self._studio.sample_landmarks(timestamp=now)
            smoothed = self.tracker.smooth_landmarks(raw_landmarks)
            sim_frame = self._studio.render_subject_silhouette(smoothed)
            annotated = self.tracker.draw_skeleton_and_joints(sim_frame, smoothed)
            return TrackedFrame(
                annotated_bgr=annotated,
                landmarks=smoothed,
                timestamp=now,
                source_mode="simulation",
                pose_quality=compute_pose_quality(smoothed),
                view_role="side",
            )

        ok = False
        frame_bgr: Optional[np.ndarray] = None

        if self._mjpeg is not None:
            ok, frame_bgr = self._mjpeg.read()
        elif self._cap is not None:
            ok, frame_bgr = self._cap.read()
            if (not ok or frame_bgr is None) and self._source_mode == "video_file":
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame_bgr = self._cap.read()

        if not ok or frame_bgr is None:
            # Attempt silent seamless reconnect on the same IP Webcam URL before ever disconnecting,
            # so brief Wi-Fi hiccups never cause the side camera panel to flicker off/on.
            if self._mjpeg is not None and self._active_url and (stop_event is None or not stop_event.is_set()):
                for attempt in range(2):
                    if stop_event is not None and stop_event.is_set():
                        break
                    logger.debug(
                        "Side IP Webcam transient read hiccup; silent reconnect attempt %d/2...",
                        attempt + 1,
                    )
                    if self._open_http_url(self._active_url, silent=True):
                        if self._mjpeg is not None:
                            ok, frame_bgr = self._mjpeg.read()
                        elif self._cap is not None:
                            ok, frame_bgr = self._cap.read()
                        if ok and frame_bgr is not None:
                            break
                    if stop_event is not None:
                        stop_event.wait(0.25)
                    else:
                        time.sleep(0.25)

        if not ok or frame_bgr is None:
            self._consecutive_failures += 1
            if self._consecutive_failures >= 3 or self._mjpeg is not None:
                self._disconnect("camera stream stopped or unreachable")
            return None

        self._consecutive_failures = 0
        if self._rotation_deg != 0:
            frame_bgr = self._apply_rotation(frame_bgr, self._rotation_deg)
        frame_bgr = self._resize_frame(frame_bgr)
        # Side view is NOT mirrored so true anatomical sagittal direction is preserved
        landmarks = self.tracker.detect_landmarks(frame_bgr, timestamp=now)
        annotated = self.tracker.draw_skeleton_and_joints(frame_bgr, landmarks)
        return TrackedFrame(
            annotated_bgr=annotated,
            landmarks=landmarks,
            timestamp=now,
            source_mode=self._source_mode,
            pose_quality=compute_pose_quality(landmarks),
            view_role="side",
        )

    def release(self) -> None:
        """Close secondary camera stream and release MediaPipe resources."""
        self._disconnect("shutdown")
        self.tracker.close()
