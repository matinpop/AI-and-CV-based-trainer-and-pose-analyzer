"""Biomechanical kinematics and motion-feature engineering from 2D/3D pose landmarks.

Computes scale-invariant joint angles, relative limb lengths/extension ratios,
postural alignment metrics, angular velocities, rolling range-of-motion (ROM),
and movement smoothness (jerk) as structured inputs for the AI/ML layer.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# MediaPipe Pose anatomical landmark indices (BlazePose 33-keypoint topology)
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_INDEX = 19
RIGHT_INDEX = 20
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_HEEL = 29
RIGHT_HEEL = 30
LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32

# Ordered 20-dimensional biomechanical feature vector shared with ai/models.py
FEATURE_NAMES: Tuple[str, ...] = (
    "mean_knee_angle",
    "mean_hip_angle",
    "mean_elbow_angle",
    "mean_shoulder_angle",
    "torso_inclination_deg",
    "body_linearity_angle",
    "leg_extension_ratio",
    "arm_extension_ratio",
    "hip_to_knee_height_ratio",
    "wrist_to_shoulder_height_ratio",
    "ankle_to_hip_horiz_ratio",
    "knee_symmetry_diff",
    "elbow_symmetry_diff",
    "knee_valgus_ratio",
    "elbow_drift_ratio",
    "knee_angular_velocity",
    "elbow_angular_velocity",
    "knee_rom_window",
    "elbow_rom_window",
    "motion_smoothness_jerk",
)


@dataclass(frozen=True)
class PoseKeypoint:
    """Normalized landmark representation in image & relative depth coordinates."""

    index: int
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0

    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float64)

    def xyz(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)


@dataclass
class KinematicFeatures:
    """Structured output of single-frame + temporal kinematic analysis."""

    vector: np.ndarray  # Shape (20,) matching FEATURE_NAMES
    feature_map: Dict[str, float]
    joint_angles: Dict[str, float]
    limb_ratios: Dict[str, float]
    # Auxiliary horizontal-only geometric cues (never alter the 20-feature ML vector):
    # forearm vertical direction & shoulder-vs-wrist vertical ROM for Push-up vs Chest Press
    horizontal_cues: Dict[str, float] = field(default_factory=dict)


def compute_interior_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute interior joint angle ABC (in degrees, [0, 180]) at vertex B."""
    ba = a - b
    bc = c - b
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 180.0
    cos_angle = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_angle)))


def visibility_weighted_mean(
    left_val: float,
    right_val: float,
    left_vis: float,
    right_vis: float,
) -> float:
    """Blend bilateral measurements weighted by landmark confidence/visibility."""
    w_l = max(0.05, float(left_vis) ** 2)
    w_r = max(0.05, float(right_vis) ** 2)
    return (w_l * left_val + w_r * right_val) / (w_l + w_r)


class KinematicsEngine:
    """Extracts smoothed joint angles, limb ratios, and temporal motion features."""

    def __init__(
        self,
        smoothing_window: int = 5,
        temporal_window: int = 36,
        z_weight: float = 0.55,
    ) -> None:
        self.smoothing_window = max(2, smoothing_window)
        self.temporal_window = max(10, temporal_window)  # ~1.2-1.5s at 25-30 FPS
        self.z_weight = float(np.clip(z_weight, 0.0, 1.0))

        self._angle_smooth_buffers: Dict[str, deque[float]] = {}
        self._knee_history: deque[Tuple[float, float]] = deque(maxlen=self.temporal_window)
        self._elbow_history: deque[Tuple[float, float]] = deque(maxlen=self.temporal_window)
        self._shoulder_y_history: deque[Tuple[float, float]] = deque(maxlen=self.temporal_window)
        self._wrist_y_history: deque[Tuple[float, float]] = deque(maxlen=self.temporal_window)
        self._knee_vel_history: deque[float] = deque(maxlen=8)
        self._elbow_vel_history: deque[float] = deque(maxlen=8)
        self._prev_timestamp: float | None = None
        self._prev_knee_angle: float | None = None
        self._prev_elbow_angle: float | None = None

    def reset(self) -> None:
        """Clear temporal buffers."""
        self._angle_smooth_buffers.clear()
        self._knee_history.clear()
        self._elbow_history.clear()
        self._shoulder_y_history.clear()
        self._wrist_y_history.clear()
        self._knee_vel_history.clear()
        self._elbow_vel_history.clear()
        self._prev_timestamp = None
        self._prev_knee_angle = None
        self._prev_elbow_angle = None

    def _smooth_scalar(self, key: str, value: float) -> float:
        buf = self._angle_smooth_buffers.get(key)
        if buf is None:
            buf = deque(maxlen=self.smoothing_window)
            self._angle_smooth_buffers[key] = buf
        buf.append(float(value))
        return float(np.mean(buf))

    def extract(
        self,
        landmarks: Mapping[int, PoseKeypoint] | Sequence[PoseKeypoint],
        timestamp: float,
    ) -> KinematicFeatures:
        """Compute the 20-element biomechanical feature vector for a frame."""
        if isinstance(landmarks, Mapping):
            pts: Dict[int, PoseKeypoint] = dict(landmarks)
        else:
            pts = {lm.index: lm for lm in landmarks}

        l_sh, r_sh = pts[LEFT_SHOULDER], pts[RIGHT_SHOULDER]
        l_el, r_el = pts[LEFT_ELBOW], pts[RIGHT_ELBOW]
        l_wr, r_wr = pts[LEFT_WRIST], pts[RIGHT_WRIST]
        l_hp, r_hp = pts[LEFT_HIP], pts[RIGHT_HIP]
        l_kn, r_kn = pts[LEFT_KNEE], pts[RIGHT_KNEE]
        l_an, r_an = pts[LEFT_ANKLE], pts[RIGHT_ANKLE]

        z_w = self.z_weight

        def pt3(lm: PoseKeypoint) -> np.ndarray:
            return np.array([lm.x, lm.y, z_w * lm.z], dtype=np.float64)

        # 1. Bilateral anatomical joint angles (depth-aware 2.5D for frontal + side camera invariance)
        raw_l_knee = compute_interior_angle(pt3(l_hp), pt3(l_kn), pt3(l_an))
        raw_r_knee = compute_interior_angle(pt3(r_hp), pt3(r_kn), pt3(r_an))
        raw_l_hip = compute_interior_angle(pt3(l_sh), pt3(l_hp), pt3(l_kn))
        raw_r_hip = compute_interior_angle(pt3(r_sh), pt3(r_hp), pt3(r_kn))
        raw_l_elbow = compute_interior_angle(pt3(l_sh), pt3(l_el), pt3(l_wr))
        raw_r_elbow = compute_interior_angle(pt3(r_sh), pt3(r_el), pt3(r_wr))
        raw_l_shoulder = compute_interior_angle(pt3(l_hp), pt3(l_sh), pt3(l_el))
        raw_r_shoulder = compute_interior_angle(pt3(r_hp), pt3(r_sh), pt3(r_el))

        l_knee = self._smooth_scalar("l_knee", raw_l_knee)
        r_knee = self._smooth_scalar("r_knee", raw_r_knee)
        l_hip = self._smooth_scalar("l_hip", raw_l_hip)
        r_hip = self._smooth_scalar("r_hip", raw_r_hip)
        l_elbow = self._smooth_scalar("l_elbow", raw_l_elbow)
        r_elbow = self._smooth_scalar("r_elbow", raw_r_elbow)
        l_shoulder = self._smooth_scalar("l_shoulder", raw_l_shoulder)
        r_shoulder = self._smooth_scalar("r_shoulder", raw_r_shoulder)

        vis_l_leg = min(l_hp.visibility, l_kn.visibility, l_an.visibility)
        vis_r_leg = min(r_hp.visibility, r_kn.visibility, r_an.visibility)
        vis_l_arm = min(l_sh.visibility, l_el.visibility, l_wr.visibility)
        vis_r_arm = min(r_sh.visibility, r_el.visibility, r_wr.visibility)

        mean_knee = visibility_weighted_mean(l_knee, r_knee, vis_l_leg, vis_r_leg)
        mean_hip = visibility_weighted_mean(l_hip, r_hip, vis_l_leg, vis_r_leg)
        mean_elbow = visibility_weighted_mean(l_elbow, r_elbow, vis_l_arm, vis_r_arm)
        mean_shoulder = visibility_weighted_mean(l_shoulder, r_shoulder, vis_l_arm, vis_r_arm)

        # 2. Midline reference vectors & torso length normalization
        mid_shoulder = 0.5 * (l_sh.xy() + r_sh.xy())
        mid_hip = 0.5 * (l_hp.xy() + r_hp.xy())
        mid_knee = 0.5 * (l_kn.xy() + r_kn.xy())
        mid_ankle = 0.5 * (l_an.xy() + r_an.xy())
        mid_wrist = 0.5 * (l_wr.xy() + r_wr.xy())

        mid_shoulder_3d = 0.5 * (pt3(l_sh) + pt3(r_sh))
        mid_hip_3d = 0.5 * (pt3(l_hp) + pt3(r_hp))
        mid_ankle_3d = 0.5 * (pt3(l_an) + pt3(r_an))

        torso_vec_3d = mid_shoulder_3d - mid_hip_3d  # Upright standing => points upward (0, -L, 0)
        torso_len = max(float(np.linalg.norm(torso_vec_3d)), 0.06)

        # Angle from vertical upward vector (0, -1, 0): 0 deg = vertical, 90 deg = horizontal
        vertical_up_3d = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        cos_torso = float(np.dot(torso_vec_3d, vertical_up_3d) / torso_len)
        torso_inclination = self._smooth_scalar(
            "torso_inc",
            float(np.degrees(np.arccos(np.clip(cos_torso, -1.0, 1.0)))),
        )

        # Whole-body alignment (shoulder - hip - ankle): ~180 deg in standing or rigid plank
        body_linearity = self._smooth_scalar(
            "body_lin",
            compute_interior_angle(mid_shoulder_3d, mid_hip_3d, mid_ankle_3d),
        )

        # 3. Relative limb lengths & extension ratios (camera-distance & viewpoint invariant)
        l_thigh = float(np.linalg.norm(pt3(l_hp) - pt3(l_kn)))
        l_shank = float(np.linalg.norm(pt3(l_kn) - pt3(l_an)))
        r_thigh = float(np.linalg.norm(pt3(r_hp) - pt3(r_kn)))
        r_shank = float(np.linalg.norm(pt3(r_kn) - pt3(r_an)))

        l_leg_ext = float(np.linalg.norm(pt3(l_hp) - pt3(l_an))) / max(l_thigh + l_shank, 1e-4)
        r_leg_ext = float(np.linalg.norm(pt3(r_hp) - pt3(r_an))) / max(r_thigh + r_shank, 1e-4)
        leg_extension_ratio = self._smooth_scalar(
            "leg_ext",
            float(np.clip(visibility_weighted_mean(l_leg_ext, r_leg_ext, vis_l_leg, vis_r_leg), 0.25, 1.0)),
        )

        l_upper_arm = float(np.linalg.norm(pt3(l_sh) - pt3(l_el)))
        l_forearm = float(np.linalg.norm(pt3(l_el) - pt3(l_wr)))
        r_upper_arm = float(np.linalg.norm(pt3(r_sh) - pt3(r_el)))
        r_forearm = float(np.linalg.norm(pt3(r_el) - pt3(r_wr)))

        l_arm_ext = float(np.linalg.norm(pt3(l_sh) - pt3(l_wr))) / max(l_upper_arm + l_forearm, 1e-4)
        r_arm_ext = float(np.linalg.norm(pt3(r_sh) - pt3(r_wr))) / max(r_upper_arm + r_forearm, 1e-4)
        arm_extension_ratio = self._smooth_scalar(
            "arm_ext",
            float(np.clip(visibility_weighted_mean(l_arm_ext, r_arm_ext, vis_l_arm, vis_r_arm), 0.20, 1.0)),
        )

        thigh_to_shank_ratio = 0.5 * (
            l_thigh / max(l_shank, 1e-4) + r_thigh / max(r_shank, 1e-4)
        )
        upper_to_forearm_ratio = 0.5 * (
            l_upper_arm / max(l_forearm, 1e-4) + r_upper_arm / max(r_forearm, 1e-4)
        )

        # Normalized spatial posture ratios (image y increases downward)
        hip_to_knee_height = self._smooth_scalar(
            "hip_knee_y",
            float(np.clip((mid_knee[1] - mid_hip[1]) / torso_len, -0.5, 1.5)),
        )
        wrist_to_shoulder_height = self._smooth_scalar(
            "wrist_sh_y",
            float(np.clip((mid_wrist[1] - mid_shoulder[1]) / torso_len, -0.8, 1.6)),
        )
        ankle_to_hip_horiz = self._smooth_scalar(
            "ankle_hip_x",
            float(np.clip(abs(mid_ankle[0] - mid_hip[0]) / torso_len, 0.0, 2.5)),
        )

        # 4. Alignment & symmetry indicators (weighted by bilateral visibility)
        bilateral_leg_conf = min(vis_l_leg, vis_r_leg)
        bilateral_arm_conf = min(vis_l_arm, vis_r_arm)
        knee_symmetry_diff = abs(l_knee - r_knee) * bilateral_leg_conf
        elbow_symmetry_diff = abs(l_elbow - r_elbow) * bilateral_arm_conf

        # Medial knee valgus collapse: knee horizontal span collapsing inward relative to ankle stance span
        ankle_span_x = abs(l_an.x - r_an.x)
        knee_span_x = abs(l_kn.x - r_kn.x)
        if ankle_span_x > 0.20 * torso_len:
            raw_valgus = max(0.0, (0.94 * ankle_span_x - knee_span_x) / torso_len)
        else:
            raw_valgus = 0.0
        knee_valgus_ratio = self._smooth_scalar(
            "valgus",
            float(np.clip(raw_valgus * bilateral_leg_conf, 0.0, 0.8)),
        )

        # Upper-arm / elbow horizontal + anterior drift away from plumb line beneath shoulder
        l_drift = float(np.hypot(l_el.x - l_sh.x, 0.55 * (l_el.z - l_sh.z)))
        r_drift = float(np.hypot(r_el.x - r_sh.x, 0.55 * (r_el.z - r_sh.z)))
        raw_elbow_drift = 0.5 * (l_drift + r_drift) / torso_len
        elbow_drift_ratio = self._smooth_scalar(
            "elbow_drift",
            float(np.clip(raw_elbow_drift, 0.0, 1.2)),
        )

        # 5. Temporal angular velocities, rolling ROM, and movement smoothness (jerk)
        dt = 1.0 / 30.0
        if self._prev_timestamp is not None:
            dt = float(np.clip(timestamp - self._prev_timestamp, 1.0 / 120.0, 0.5))

        if self._prev_knee_angle is None:
            inst_knee_vel = 0.0
            inst_elbow_vel = 0.0
        else:
            inst_knee_vel = abs(mean_knee - self._prev_knee_angle) / dt
            inst_elbow_vel = abs(mean_elbow - self._prev_elbow_angle) / dt

        self._prev_timestamp = timestamp
        self._prev_knee_angle = mean_knee
        self._prev_elbow_angle = mean_elbow

        self._knee_vel_history.append(float(np.clip(inst_knee_vel, 0.0, 360.0)))
        self._elbow_vel_history.append(float(np.clip(inst_elbow_vel, 0.0, 420.0)))
        self._knee_history.append((timestamp, mean_knee))
        self._elbow_history.append((timestamp, mean_elbow))

        # Horizontal-only cues (visibility-weighted so near-side arm leads in Side View):
        # 1. Forearm vertical direction: + => wrist below elbow (Push-up), - => wrist above elbow (Chest Press)
        raw_wrist_below_elbow = visibility_weighted_mean(
            l_wr.y - l_el.y, r_wr.y - r_el.y, vis_l_arm, vis_r_arm
        ) / torso_len
        wrist_below_elbow_norm = self._smooth_scalar(
            "wrist_below_elbow",
            float(np.clip(raw_wrist_below_elbow, -1.2, 1.2)),
        )
        # 2. Rolling vertical excursion of shoulders vs wrists (normalized by torso_len)
        vis_sh_y = self._smooth_scalar(
            "vis_sh_y",
            visibility_weighted_mean(l_sh.y, r_sh.y, vis_l_arm, vis_r_arm),
        )
        vis_wr_y = self._smooth_scalar(
            "vis_wr_y",
            visibility_weighted_mean(l_wr.y, r_wr.y, vis_l_arm, vis_r_arm),
        )
        self._shoulder_y_history.append((timestamp, vis_sh_y))
        self._wrist_y_history.append((timestamp, vis_wr_y))

        # Prune rolling histories older than 1.45 seconds so ROM reflects recent active motion
        cutoff = timestamp - 1.45
        while len(self._knee_history) > 2 and self._knee_history[0][0] < cutoff:
            self._knee_history.popleft()
        while len(self._elbow_history) > 2 and self._elbow_history[0][0] < cutoff:
            self._elbow_history.popleft()
        while len(self._shoulder_y_history) > 2 and self._shoulder_y_history[0][0] < cutoff:
            self._shoulder_y_history.popleft()
        while len(self._wrist_y_history) > 2 and self._wrist_y_history[0][0] < cutoff:
            self._wrist_y_history.popleft()

        knee_angular_velocity = float(np.mean(self._knee_vel_history))
        elbow_angular_velocity = float(np.mean(self._elbow_vel_history))

        knee_vals = [v for _, v in self._knee_history]
        elbow_vals = [v for _, v in self._elbow_history]
        sh_y_vals = [v for _, v in self._shoulder_y_history]
        wr_y_vals = [v for _, v in self._wrist_y_history]
        knee_rom_window = float(max(knee_vals) - min(knee_vals)) if len(knee_vals) >= 2 else 0.0
        elbow_rom_window = float(max(elbow_vals) - min(elbow_vals)) if len(elbow_vals) >= 2 else 0.0
        shoulder_vert_rom = (
            float(np.clip((max(sh_y_vals) - min(sh_y_vals)) / torso_len, 0.0, 2.0))
            if len(sh_y_vals) >= 2
            else 0.0
        )
        wrist_vert_rom = (
            float(np.clip((max(wr_y_vals) - min(wr_y_vals)) / torso_len, 0.0, 2.0))
            if len(wr_y_vals) >= 2
            else 0.0
        )

        # Normalized angular velocity variability (proxy for jerky momentum vs smooth tempo)
        if len(self._knee_vel_history) >= 3:
            knee_jerk = float(np.std(np.diff(list(self._knee_vel_history)))) / 120.0
            elbow_jerk = float(np.std(np.diff(list(self._elbow_vel_history)))) / 140.0
            motion_smoothness_jerk = float(np.clip(max(knee_jerk, elbow_jerk), 0.0, 1.5))
        else:
            motion_smoothness_jerk = 0.0

        values = [
            mean_knee,
            mean_hip,
            mean_elbow,
            mean_shoulder,
            torso_inclination,
            body_linearity,
            leg_extension_ratio,
            arm_extension_ratio,
            hip_to_knee_height,
            wrist_to_shoulder_height,
            ankle_to_hip_horiz,
            knee_symmetry_diff,
            elbow_symmetry_diff,
            knee_valgus_ratio,
            elbow_drift_ratio,
            knee_angular_velocity,
            elbow_angular_velocity,
            knee_rom_window,
            elbow_rom_window,
            motion_smoothness_jerk,
        ]

        vector = np.array(values, dtype=np.float64)
        feature_map = {name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, values)}

        joint_angles = {
            "left_knee": round(l_knee, 1),
            "right_knee": round(r_knee, 1),
            "mean_knee": round(mean_knee, 1),
            "left_hip": round(l_hip, 1),
            "right_hip": round(r_hip, 1),
            "mean_hip": round(mean_hip, 1),
            "left_elbow": round(l_elbow, 1),
            "right_elbow": round(r_elbow, 1),
            "mean_elbow": round(mean_elbow, 1),
            "torso_inclination": round(torso_inclination, 1),
            "body_linearity": round(body_linearity, 1),
        }

        limb_ratios = {
            "leg_extension_ratio": round(leg_extension_ratio, 3),
            "arm_extension_ratio": round(arm_extension_ratio, 3),
            "thigh_to_shank_ratio": round(float(np.clip(thigh_to_shank_ratio, 0.4, 2.2)), 3),
            "upper_to_forearm_ratio": round(float(np.clip(upper_to_forearm_ratio, 0.4, 2.2)), 3),
        }

        horizontal_cues = {
            "wrist_below_elbow_norm": round(float(wrist_below_elbow_norm), 4),
            "shoulder_vert_rom": round(float(shoulder_vert_rom), 4),
            "wrist_vert_rom": round(float(wrist_vert_rom), 4),
        }

        return KinematicFeatures(
            vector=vector,
            feature_map=feature_map,
            joint_angles=joint_angles,
            limb_ratios=limb_ratios,
            horizontal_cues=horizontal_cues,
        )


# Domain-grounded prior weights (front_weight, side_weight) for static spatial features:
# - Frontal view (laptop source 0): authoritative for medial knee valgus & bilateral symmetry
# - Sagittal view (Android IP Webcam): authoritative for knee/hip/trunk/plank flexion & span
MULTIVIEW_FEATURE_PRIORS: Dict[str, Tuple[float, float]] = {
    # Sagittal-dominant flexion, posture, and plank alignment
    "mean_knee_angle": (0.15, 0.85),
    "mean_hip_angle": (0.12, 0.88),
    "mean_elbow_angle": (0.20, 0.80),
    "mean_shoulder_angle": (0.15, 0.85),
    "torso_inclination_deg": (0.10, 0.90),
    "body_linearity_angle": (0.10, 0.90),
    "leg_extension_ratio": (0.18, 0.82),
    "arm_extension_ratio": (0.22, 0.78),
    "ankle_to_hip_horiz_ratio": (0.08, 0.92),
    # Vertical & combined drift features (Side view strongly weighted to avoid frontal perspective foreshortening)
    "hip_to_knee_height_ratio": (0.25, 0.75),
    "wrist_to_shoulder_height_ratio": (0.25, 0.75),
    "elbow_drift_ratio": (0.35, 0.65),
    # Frontal-dominant bilateral symmetry & medial knee valgus
    "knee_symmetry_diff": (0.90, 0.10),
    "elbow_symmetry_diff": (0.90, 0.10),
    "knee_valgus_ratio": (0.95, 0.05),
}


@dataclass
class MultiViewFusionResult:
    """Output of dual-camera frontal + sagittal biomechanical kinematics fusion."""

    fused: Optional[KinematicFeatures]
    front: Optional[KinematicFeatures]
    side: Optional[KinematicFeatures]
    mode: str  # "dual_fusion" | "front_only" | "side_only" | "none"
    front_quality: float = 0.0
    side_quality: float = 0.0
    summary: Dict[str, Any] = field(default_factory=dict)


class MultiViewKinematicsEngine:
    """Fuses Front View (symmetry/valgus) with Side View (sagittal angles) into one 20D vector."""

    def __init__(self, smoothing_window: int = 5, temporal_window: int = 34) -> None:
        self.temporal_window = max(10, temporal_window)
        # Front view keeps 2.5D depth awareness; Side view uses low z_weight so clean
        # sagittal 2D (x, y) knee/hip/trunk/plank angles aren't distorted by depth jitter.
        self.front_engine = KinematicsEngine(
            smoothing_window=smoothing_window,
            temporal_window=temporal_window,
            z_weight=0.55,
        )
        self.side_engine = KinematicsEngine(
            smoothing_window=smoothing_window,
            temporal_window=temporal_window,
            z_weight=0.25,
        )

        # Fused temporal buffers for consistent angular velocity, rolling ROM, and jerk
        self._knee_history: deque[Tuple[float, float]] = deque(maxlen=self.temporal_window)
        self._elbow_history: deque[Tuple[float, float]] = deque(maxlen=self.temporal_window)
        self._knee_vel_history: deque[float] = deque(maxlen=8)
        self._elbow_vel_history: deque[float] = deque(maxlen=8)
        self._prev_timestamp: Optional[float] = None
        self._prev_knee_angle: Optional[float] = None
        self._prev_elbow_angle: Optional[float] = None

    def reset(self) -> None:
        """Reset all per-view and fused temporal buffers."""
        self.front_engine.reset()
        self.side_engine.reset()
        self.reset_fused_temporal()

    def reset_side(self) -> None:
        """Clear Side View buffers when secondary IP Webcam disconnects."""
        self.side_engine.reset()

    def reset_fused_temporal(self) -> None:
        self._knee_history.clear()
        self._elbow_history.clear()
        self._knee_vel_history.clear()
        self._elbow_vel_history.clear()
        self._prev_timestamp = None
        self._prev_knee_angle = None
        self._prev_elbow_angle = None

    def _blend_scalar(
        self,
        front_val: float,
        side_val: float,
        front_prior: float,
        side_prior: float,
        q_front: float,
        q_side: float,
    ) -> float:
        wf = front_prior * max(0.20, q_front)
        ws = side_prior * max(0.20, q_side)
        denom = max(wf + ws, 1e-6)
        return (wf * front_val + ws * side_val) / denom

    def _update_fused_temporal(
        self,
        mean_knee: float,
        mean_elbow: float,
        timestamp: float,
    ) -> Tuple[float, float, float, float, float]:
        dt = 1.0 / 30.0
        if self._prev_timestamp is not None:
            dt = float(np.clip(timestamp - self._prev_timestamp, 1.0 / 120.0, 0.5))

        if self._prev_knee_angle is None:
            inst_knee_vel = 0.0
            inst_elbow_vel = 0.0
        else:
            inst_knee_vel = abs(mean_knee - self._prev_knee_angle) / dt
            inst_elbow_vel = abs(mean_elbow - self._prev_elbow_angle) / dt

        self._prev_timestamp = timestamp
        self._prev_knee_angle = mean_knee
        self._prev_elbow_angle = mean_elbow

        self._knee_vel_history.append(float(np.clip(inst_knee_vel, 0.0, 360.0)))
        self._elbow_vel_history.append(float(np.clip(inst_elbow_vel, 0.0, 420.0)))
        self._knee_history.append((timestamp, mean_knee))
        self._elbow_history.append((timestamp, mean_elbow))

        cutoff = timestamp - 1.45
        while len(self._knee_history) > 2 and self._knee_history[0][0] < cutoff:
            self._knee_history.popleft()
        while len(self._elbow_history) > 2 and self._elbow_history[0][0] < cutoff:
            self._elbow_history.popleft()

        knee_vel = float(np.mean(self._knee_vel_history))
        elbow_vel = float(np.mean(self._elbow_vel_history))

        knee_vals = [v for _, v in self._knee_history]
        elbow_vals = [v for _, v in self._elbow_history]
        knee_rom = float(max(knee_vals) - min(knee_vals)) if len(knee_vals) >= 2 else 0.0
        elbow_rom = float(max(elbow_vals) - min(elbow_vals)) if len(elbow_vals) >= 2 else 0.0

        if len(self._knee_vel_history) >= 3:
            knee_jerk = float(np.std(np.diff(list(self._knee_vel_history)))) / 120.0
            elbow_jerk = float(np.std(np.diff(list(self._elbow_vel_history)))) / 140.0
            jerk = float(np.clip(max(knee_jerk, elbow_jerk), 0.0, 1.5))
        else:
            jerk = 0.0

        return knee_vel, elbow_vel, knee_rom, elbow_rom, jerk

    def extract_multiview(
        self,
        front_landmarks: Optional[Mapping[int, PoseKeypoint]],
        side_landmarks: Optional[Mapping[int, PoseKeypoint]],
        timestamp: float,
        front_quality: float = 1.0,
        side_quality: float = 0.0,
    ) -> MultiViewFusionResult:
        """Extract single-view features and fuse frontal + sagittal cues when both views exist."""
        front_kin = (
            self.front_engine.extract(front_landmarks, timestamp=timestamp)
            if front_landmarks is not None
            else None
        )
        side_kin = (
            self.side_engine.extract(side_landmarks, timestamp=timestamp)
            if side_landmarks is not None
            else None
        )

        if front_kin is None and side_kin is None:
            return MultiViewFusionResult(
                fused=None,
                front=None,
                side=None,
                mode="none",
                front_quality=0.0,
                side_quality=0.0,
                summary={"active": False, "mode": "none"},
            )

        if front_kin is not None and side_kin is None:
            # Keep fused temporal buffers warm for seamless hot-plug promotion
            self._update_fused_temporal(
                front_kin.feature_map["mean_knee_angle"],
                front_kin.feature_map["mean_elbow_angle"],
                timestamp,
            )
            return MultiViewFusionResult(
                fused=front_kin,
                front=front_kin,
                side=None,
                mode="front_only",
                front_quality=round(front_quality, 3),
                side_quality=0.0,
                summary={
                    "active": False,
                    "mode": "front_only",
                    "front_weight": 1.0,
                    "side_weight": 0.0,
                },
            )

        if side_kin is not None and front_kin is None:
            self._update_fused_temporal(
                side_kin.feature_map["mean_knee_angle"],
                side_kin.feature_map["mean_elbow_angle"],
                timestamp,
            )
            return MultiViewFusionResult(
                fused=side_kin,
                front=None,
                side=side_kin,
                mode="side_only",
                front_quality=0.0,
                side_quality=round(side_quality, 3),
                summary={
                    "active": False,
                    "mode": "side_only",
                    "front_weight": 0.0,
                    "side_weight": 1.0,
                },
            )

        # Dual-Camera Multi-View Fusion: both Front and Side kinematics are valid
        assert front_kin is not None and side_kin is not None
        qf = float(np.clip(front_quality, 0.15, 1.0))
        qs = float(np.clip(side_quality, 0.15, 1.0))

        fused_map: Dict[str, float] = {}
        for feat_name, (fp, sp) in MULTIVIEW_FEATURE_PRIORS.items():
            fused_map[feat_name] = self._blend_scalar(
                front_kin.feature_map[feat_name],
                side_kin.feature_map[feat_name],
                fp,
                sp,
                qf,
                qs,
            )

        knee_vel, elbow_vel, knee_rom, elbow_rom, jerk = self._update_fused_temporal(
            fused_map["mean_knee_angle"],
            fused_map["mean_elbow_angle"],
            timestamp,
        )
        fused_map["knee_angular_velocity"] = knee_vel
        fused_map["elbow_angular_velocity"] = elbow_vel
        fused_map["knee_rom_window"] = knee_rom
        fused_map["elbow_rom_window"] = elbow_rom
        fused_map["motion_smoothness_jerk"] = jerk

        values = [float(fused_map[name]) for name in FEATURE_NAMES]
        vector = np.array(values, dtype=np.float64)
        rounded_map = {name: round(val, 4) for name, val in zip(FEATURE_NAMES, values)}

        joint_angles = {
            # Left/right individual joints stay anchored to Front View (no self-occlusion)
            "left_knee": front_kin.joint_angles["left_knee"],
            "right_knee": front_kin.joint_angles["right_knee"],
            "mean_knee": round(fused_map["mean_knee_angle"], 1),
            "left_hip": front_kin.joint_angles["left_hip"],
            "right_hip": front_kin.joint_angles["right_hip"],
            "mean_hip": round(fused_map["mean_hip_angle"], 1),
            "left_elbow": front_kin.joint_angles["left_elbow"],
            "right_elbow": front_kin.joint_angles["right_elbow"],
            "mean_elbow": round(fused_map["mean_elbow_angle"], 1),
            "torso_inclination": round(fused_map["torso_inclination_deg"], 1),
            "body_linearity": round(fused_map["body_linearity_angle"], 1),
        }

        limb_ratios = {
            "leg_extension_ratio": round(fused_map["leg_extension_ratio"], 3),
            "arm_extension_ratio": round(fused_map["arm_extension_ratio"], 3),
            "thigh_to_shank_ratio": side_kin.limb_ratios["thigh_to_shank_ratio"],
            "upper_to_forearm_ratio": side_kin.limb_ratios["upper_to_forearm_ratio"],
        }

        fused_kin = KinematicFeatures(
            vector=vector,
            feature_map=rounded_map,
            joint_angles=joint_angles,
            limb_ratios=limb_ratios,
            # Prioritize Side View vertical geometry for lying Push-up vs Chest Press cues
            horizontal_cues=dict(side_kin.horizontal_cues),
        )

        # Effective overall blend ratio for telemetry transparency
        total_q = max(qf + qs, 1e-6)
        summary = {
            "active": True,
            "mode": "dual_fusion",
            "front_weight": round(qf / total_q, 2),
            "side_weight": round(qs / total_q, 2),
            "frontal_valgus": round(front_kin.feature_map["knee_valgus_ratio"], 3),
            "frontal_knee_symmetry": round(front_kin.feature_map["knee_symmetry_diff"], 1),
            "sagittal_knee_deg": round(side_kin.feature_map["mean_knee_angle"], 1),
            "sagittal_hip_deg": round(side_kin.feature_map["mean_hip_angle"], 1),
            "sagittal_torso_deg": round(side_kin.feature_map["torso_inclination_deg"], 1),
            "sagittal_plank_deg": round(side_kin.feature_map["body_linearity_angle"], 1),
        }

        return MultiViewFusionResult(
            fused=fused_kin,
            front=front_kin,
            side=side_kin,
            mode="dual_fusion",
            front_quality=round(qf, 3),
            side_quality=round(qs, 3),
            summary=summary,
        )
