"""Real-time Live vs. Optimal Reference Skeleton Comparison & Biomechanical Similarity Engine.

Generates a phase-synchronized, viewpoint-aligned optimal 33-landmark reference skeleton
for the currently detected exercise and computes a scale- and translation-invariant
Similarity Rate (0%–100%) comparing the user's live skeleton against textbook biomechanics.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from cv.biomechanics_sim import PoseSynthesisParams, synthesize_33_landmarks
from cv.kinematics import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_FOOT_INDEX,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    PoseKeypoint,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_FOOT_INDEX,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    compute_interior_angle,
)

# Clean anatomical landmark subset streamed to the browser canvas (compact payload)
CANVAS_JOINT_IDS: Tuple[int, ...] = (
    NOSE,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
    LEFT_FOOT_INDEX,
    RIGHT_FOOT_INDEX,
)

# Limb bone segments grouped by anatomical region: (joint_a, joint_b, region)
# Regions: "torso", "cross", "arm", "leg"
SIMILARITY_BONES: Tuple[Tuple[int, int, str], ...] = (
    # Torso & posture
    (LEFT_HIP, LEFT_SHOULDER, "torso"),
    (RIGHT_HIP, RIGHT_SHOULDER, "torso"),
    # Cross-body vectors (meaningful in Front View only; collapse to ~0 length in Side View!)
    (LEFT_SHOULDER, RIGHT_SHOULDER, "cross"),
    (LEFT_HIP, RIGHT_HIP, "cross"),
    # Upper limbs
    (LEFT_SHOULDER, LEFT_ELBOW, "arm"),
    (LEFT_ELBOW, LEFT_WRIST, "arm"),
    (RIGHT_SHOULDER, RIGHT_ELBOW, "arm"),
    (RIGHT_ELBOW, RIGHT_WRIST, "arm"),
    # Lower limbs
    (LEFT_HIP, LEFT_KNEE, "leg"),
    (LEFT_KNEE, LEFT_ANKLE, "leg"),
    (RIGHT_HIP, RIGHT_KNEE, "leg"),
    (RIGHT_KNEE, RIGHT_ANKLE, "leg"),
)

# Exercise-specific region weights so non-essential limbs never unfairly penalize good human form
# (e.g., keeping hands on hips or crossed during Squat, or mat vs bench ankle angle during Chest Press).
EXERCISE_REGION_WEIGHTS: Dict[str, Dict[str, float]] = {
    "Squat": {"torso": 1.8, "leg": 1.8, "arm": 0.15, "cross": 0.7},
    "Push-up": {"torso": 1.7, "arm": 1.5, "leg": 1.3, "cross": 0.6},
    "Bicep Curl": {"torso": 1.4, "arm": 1.8, "leg": 0.35, "cross": 0.6},
    "Shoulder Press": {"torso": 1.4, "arm": 1.8, "leg": 0.35, "cross": 0.6},
    "Chest Press": {"torso": 1.4, "arm": 1.8, "leg": 0.25, "cross": 0.5},
    "Relaxed": {"torso": 1.4, "arm": 0.8, "leg": 1.0, "cross": 0.6},
}

# Joint-angle triplets tagged by anatomical region: (a, b, c, region)
SIMILARITY_ANGLES: Tuple[Tuple[int, int, int, str], ...] = (
    (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE, "leg"),
    (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE, "leg"),
    (LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE, "torso"),
    (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE, "torso"),
    (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, "arm"),
    (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, "arm"),
    (LEFT_HIP, LEFT_SHOULDER, LEFT_ELBOW, "arm"),
    (RIGHT_HIP, RIGHT_SHOULDER, RIGHT_ELBOW, "arm"),
)


def _interp_phase(angle: float, a0: float, a_mid: float, a1: float) -> float:
    """Piecewise-linear inverse map from primary joint angle to normalized phase [0.0, 1.0]."""
    if angle >= a0:
        return 0.0
    if angle <= a1:
        return 1.0
    if angle >= a_mid:
        return float(0.5 * (a0 - angle) / max(a0 - a_mid, 1e-3))
    return float(0.5 + 0.5 * (a_mid - angle) / max(a_mid - a1, 1e-3))


def estimate_exercise_phase(
    exercise: str,
    joint_angles: Mapping[str, float],
    view_used: str = "side",
) -> float:
    """Map current live primary joint angle into normalized movement phase [0.0, 1.0].

    Calibrated directly against the projected MediaPipe angles of `synthesize_33_landmarks`
    for both Side View and Front View fallback:
      0.0 = START (extended)
      0.5 = MID-RANGE
      1.0 = PEAK (flexed / deepest point)
    """
    if exercise == "Relaxed":
        return 0.0
    is_front = view_used == "front"
    if exercise == "Squat":
        knee = float(joint_angles.get("mean_knee", 174.0))
        return _interp_phase(knee, 172.4, 154.6, 119.5) if is_front else _interp_phase(knee, 174.5, 139.1, 97.0)
    if exercise == "Push-up":
        elbow = float(joint_angles.get("mean_elbow", 160.0))
        return _interp_phase(elbow, 161.9, 113.0, 66.3) if is_front else _interp_phase(elbow, 158.5, 102.7, 57.3)
    if exercise == "Bicep Curl":
        elbow = float(joint_angles.get("mean_elbow", 169.0))
        return _interp_phase(elbow, 169.5, 114.8, 23.9) if is_front else _interp_phase(elbow, 168.9, 108.0, 39.0)
    if exercise == "Shoulder Press":
        elbow = float(joint_angles.get("mean_elbow", 165.0))
        return _interp_phase(elbow, 158.5, 124.0, 86.4) if is_front else _interp_phase(elbow, 171.5, 143.3, 88.1)
    if exercise == "Chest Press":
        elbow = float(joint_angles.get("mean_elbow", 169.0))
        return _interp_phase(elbow, 169.0, 122.5, 78.7) if is_front else _interp_phase(elbow, 168.9, 121.3, 77.1)
    return 0.0


def _detect_side_facing_sign(landmarks: Mapping[int, PoseKeypoint]) -> float:
    """Detect whether the subject in Side View faces right (+1.0) or left (-1.0)."""
    votes: List[float] = []
    if NOSE in landmarks and LEFT_SHOULDER in landmarks and RIGHT_SHOULDER in landmarks:
        sh_x = 0.5 * (landmarks[LEFT_SHOULDER].x + landmarks[RIGHT_SHOULDER].x)
        dx = landmarks[NOSE].x - sh_x
        if abs(dx) > 0.015:
            votes.append(1.0 if dx > 0 else -1.0)
    if LEFT_ANKLE in landmarks and LEFT_FOOT_INDEX in landmarks:
        dx = landmarks[LEFT_FOOT_INDEX].x - landmarks[LEFT_ANKLE].x
        if abs(dx) > 0.012:
            votes.append(1.0 if dx > 0 else -1.0)
    if RIGHT_ANKLE in landmarks and RIGHT_FOOT_INDEX in landmarks:
        dx = landmarks[RIGHT_FOOT_INDEX].x - landmarks[RIGHT_ANKLE].x
        if abs(dx) > 0.012:
            votes.append(1.0 if dx > 0 else -1.0)
    if not votes:
        return 1.0
    return 1.0 if sum(votes) >= 0.0 else -1.0


def _normalize_skeleton_for_canvas(
    landmarks: Mapping[int, PoseKeypoint],
    min_vis: float = 0.30,
) -> Dict[str, List[float]]:
    """Center and scale skeleton keypoints uniformly inside [0.10..0.90] canvas box.

    Preserves exact aspect ratio so both Live and Optimal skeletons appear identically
    sized, centered, and easy to compare side by side on pure black canvases.
    """
    visible_pts = [
        landmarks[idx]
        for idx in CANVAS_JOINT_IDS
        if idx in landmarks and landmarks[idx].visibility >= min_vis
    ]
    if len(visible_pts) < 4:
        return {}

    xs = [p.x for p in visible_pts]
    ys = [p.y for p in visible_pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    span_x = max(max_x - min_x, 1e-4)
    span_y = max(max_y - min_y, 1e-4)
    span = max(span_x, span_y)

    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    target_span = 0.78  # Clean margin inside [0..1] square canvas

    out: Dict[str, List[float]] = {}
    for idx in CANVAS_JOINT_IDS:
        pt = landmarks.get(idx)
        if pt is None:
            continue
        nx = 0.5 + ((pt.x - cx) / span) * target_span
        ny = 0.5 + ((pt.y - cy) / span) * target_span
        out[str(idx)] = [
            round(float(np.clip(nx, 0.04, 0.96)), 4),
            round(float(np.clip(ny, 0.04, 0.96)), 4),
            round(float(np.clip(pt.visibility, 0.0, 1.0)), 2),
        ]
    return out


def _compute_2d_angle(
    lms: Mapping[int, PoseKeypoint], a: int, b: int, c: int
) -> Optional[float]:
    if a not in lms or b not in lms or c not in lms:
        return None
    if min(lms[a].visibility, lms[b].visibility, lms[c].visibility) < 0.35:
        return None
    return compute_interior_angle(lms[a].xy(), lms[b].xy(), lms[c].xy())


def _human_tolerant_score(err_deg: float, deadzone_deg: float, max_excess_deg: float) -> float:
    """Map angular error (deg) into [0, 1] with a natural human-variance deadzone.

    Errors within `deadzone_deg` (normal human anatomy differences & MediaPipe jitter)
    score 1.0 (100%); deviations beyond the deadzone decay smoothly without harsh jumps.
    """
    excess = max(0.0, float(err_deg) - deadzone_deg)
    if excess <= 0.0:
        return 1.0
    ratio = min(1.0, excess / max(max_excess_deg, 1e-3))
    return float(max(0.0, 1.0 - (ratio ** 1.15)))


def _compute_raw_similarity(
    live_lms: Mapping[int, PoseKeypoint],
    opt_lms: Mapping[int, PoseKeypoint],
    exercise: str = "Relaxed",
    view_used: str = "side",
) -> float:
    """Compute human-tolerant 0–100% biomechanical similarity between live and optimal poses."""
    region_w = EXERCISE_REGION_WEIGHTS.get(exercise, EXERCISE_REGION_WEIGHTS["Relaxed"])
    min_vis_threshold = 0.42 if view_used == "side" else 0.35

    # 1. Exercise-weighted 2D bone-direction similarity with human deadzone (12 deg)
    bone_sim_sum = 0.0
    bone_w_sum = 0.0
    for a, b, region in SIMILARITY_BONES:
        if region == "cross" and view_used == "side":
            # Shoulder-to-shoulder & hip-to-hip collapse in profile view and only inject noise
            continue
        base_w = region_w.get(region, 1.0)
        if base_w <= 0.0:
            continue
        pa_l, pb_l = live_lms.get(a), live_lms.get(b)
        pa_o, pb_o = opt_lms.get(a), opt_lms.get(b)
        if pa_l is None or pb_l is None or pa_o is None or pb_o is None:
            continue
        vis = min(pa_l.visibility, pb_l.visibility)
        if vis < min_vis_threshold:
            continue
        v_live = pb_l.xy() - pa_l.xy()
        v_opt = pb_o.xy() - pa_o.xy()
        n_l = float(np.linalg.norm(v_live))
        n_o = float(np.linalg.norm(v_opt))
        if n_l < 0.015 or n_o < 0.015:
            continue
        cos_sim = float(np.clip(np.dot(v_live, v_opt) / (n_l * n_o), -1.0, 1.0))
        angle_err_deg = math.degrees(math.acos(cos_sim))
        seg_score = _human_tolerant_score(angle_err_deg, deadzone_deg=8.0, max_excess_deg=52.0)
        # Prioritize crisp near-side landmarks in Side View via squared visibility
        vis_weight = (vis ** 2) if view_used == "side" else (0.4 + 0.6 * vis)
        w = base_w * vis_weight
        bone_sim_sum += w * seg_score
        bone_w_sum += w

    bone_score = (bone_sim_sum / bone_w_sum) if bone_w_sum > 1e-5 else 0.0

    # 2. Exercise-weighted anatomical joint-angle alignment with human deadzone (9 deg)
    ang_sim_sum = 0.0
    ang_w_sum = 0.0
    for a, b, c, region in SIMILARITY_ANGLES:
        base_w = region_w.get(region, 1.0)
        if base_w <= 0.0:
            continue
        if a not in live_lms or b not in live_lms or c not in live_lms:
            continue
        vis = min(live_lms[a].visibility, live_lms[b].visibility, live_lms[c].visibility)
        if vis < min_vis_threshold:
            continue
        ang_l = _compute_2d_angle(live_lms, a, b, c)
        ang_o = _compute_2d_angle(opt_lms, a, b, c)
        if ang_l is not None and ang_o is not None:
            diff = abs(ang_l - ang_o)
            score = _human_tolerant_score(diff, deadzone_deg=9.0, max_excess_deg=48.0)
            vis_weight = (vis ** 2) if view_used == "side" else (0.4 + 0.6 * vis)
            w = base_w * vis_weight
            ang_sim_sum += w * score
            ang_w_sum += w

    angle_score = (ang_sim_sum / ang_w_sum) if ang_w_sum > 1e-5 else bone_score

    # Combine directional posture alignment + joint flexion accuracy
    combined = 100.0 * (0.55 * bone_score + 0.45 * angle_score)
    return float(np.clip(combined, 0.0, 100.0))


def _rotate_landmarks_yaw(
    landmarks: Mapping[int, PoseKeypoint],
    delta_yaw_deg: float,
) -> Dict[int, PoseKeypoint]:
    """Create a subtle 3D yaw-shifted projection from 2.5D MediaPipe landmarks (single-cam fallback)."""
    if LEFT_HIP in landmarks and RIGHT_HIP in landmarks:
        cx = 0.5 * (landmarks[LEFT_HIP].x + landmarks[RIGHT_HIP].x)
        cz = 0.5 * (landmarks[LEFT_HIP].z + landmarks[RIGHT_HIP].z)
    else:
        xs = [p.x for p in landmarks.values()]
        zs = [p.z for p in landmarks.values()]
        cx = float(np.mean(xs)) if xs else 0.5
        cz = float(np.mean(zs)) if zs else 0.0

    rad = math.radians(delta_yaw_deg)
    cos_t = math.cos(rad)
    sin_t = math.sin(rad)

    rotated: Dict[int, PoseKeypoint] = {}
    for idx, pt in landmarks.items():
        dx = pt.x - cx
        dz = (pt.z - cz) * 0.45
        nx = cx + dx * cos_t - dz * sin_t
        nz = cz + dx * sin_t + dz * cos_t
        rotated[idx] = PoseKeypoint(
            index=pt.index,
            x=float(np.clip(nx, 0.02, 0.98)),
            y=pt.y,
            z=float(nz),
            visibility=pt.visibility,
        )
    return rotated


class SkeletonComparisonEngine:
    """Produces synchronized live + optimal skeletons and smoothed Similarity Rate."""

    def __init__(self, ema_alpha: float = 0.25) -> None:
        self.ema_alpha = ema_alpha
        self._ema_similarity: Optional[float] = None
        self._last_facing_sign: float = 1.0

    def reset(self) -> None:
        self._ema_similarity = None

    def compute(
        self,
        exercise: str,
        joint_angles: Mapping[str, float],
        front_landmarks: Optional[Mapping[int, PoseKeypoint]],
        side_landmarks: Optional[Mapping[int, PoseKeypoint]],
    ) -> Dict[str, Any]:
        """Build JSON-ready live skeleton, optimal reference skeleton, and similarity score."""
        # Prefer Side View when available (clearest sagittal biomechanics for all exercises),
        # falling back seamlessly to Front View in single-camera mode.
        if side_landmarks is not None:
            live_lms = side_landmarks
            view_used = "side"
            self._last_facing_sign = _detect_side_facing_sign(side_landmarks)
            ref_yaw = self._last_facing_sign * 82.0
        elif front_landmarks is not None:
            live_lms = front_landmarks
            view_used = "front"
            ref_yaw = 48.0 if exercise in ("Push-up", "Chest Press") else 8.0
        else:
            self._ema_similarity = None
            return {
                "active": False,
                "view": "none",
                "exercise": exercise,
                "phase": 0.0,
                "similarity_rate": None,
                "live_joints": {},
                "optimal_joints": {},
                "views": {},
            }

        phase = estimate_exercise_phase(exercise, joint_angles, view_used=view_used)

        # Match Chest Press bent-knee vs straight-leg stance to user's knees so comparison is fair
        bent_knees = True
        if exercise == "Chest Press":
            knee_deg = float(joint_angles.get("mean_knee", 100.0))
            bent_knees = knee_deg < 145.0

        opt_params = PoseSynthesisParams(
            exercise=exercise,
            phase=phase,
            camera_yaw_deg=ref_yaw,
            scale=0.92,
            trunk_lean_excess_deg=0.0,
            knee_valgus_amount=0.0,
            hip_sag_amount=0.0,
            shoulder_swing_deg=0.0,
            bilateral_asymmetry_deg=0.0,
            bent_knees=bent_knees,
            landmark_noise_std=0.0,
        )
        opt_lms = synthesize_33_landmarks(opt_params, rng=None)

        # For side view, test both +yaw and -yaw and pick whichever matches user's horizontal orientation
        # best (especially helpful during Chest Press where nose-to-shoulder dx can be small).
        raw_sim = _compute_raw_similarity(live_lms, opt_lms, exercise=exercise, view_used=view_used)
        if view_used == "side":
            alt_params = PoseSynthesisParams(
                exercise=exercise,
                phase=phase,
                camera_yaw_deg=-ref_yaw,
                scale=0.92,
                bent_knees=bent_knees,
                landmark_noise_std=0.0,
            )
            alt_lms = synthesize_33_landmarks(alt_params, rng=None)
            alt_sim = _compute_raw_similarity(live_lms, alt_lms, exercise=exercise, view_used=view_used)
            if alt_sim > raw_sim + 4.0:
                opt_lms = alt_lms
                raw_sim = alt_sim
                self._last_facing_sign = -self._last_facing_sign

        if self._ema_similarity is None:
            self._ema_similarity = raw_sim
        else:
            self._ema_similarity = (
                self.ema_alpha * raw_sim + (1.0 - self.ema_alpha) * self._ema_similarity
            )

        live_primary_norm = _normalize_skeleton_for_canvas(live_lms)
        opt_primary_norm = _normalize_skeleton_for_canvas(opt_lms)

        # Build multi-angle visual views (never alters authoritative similarity_rate above)
        views: Dict[str, Dict[str, Any]] = {}
        if side_landmarks is not None:
            views["side"] = {
                "label": "Side View",
                "live_joints": live_primary_norm,
                "optimal_joints": opt_primary_norm,
            }

        if front_landmarks is not None:
            if view_used == "front":
                views["front"] = {
                    "label": "Front View",
                    "live_joints": live_primary_norm,
                    "optimal_joints": opt_primary_norm,
                }
            else:
                front_yaw = 48.0 if exercise in ("Push-up", "Chest Press") else 8.0
                opt_front_lms = synthesize_33_landmarks(
                    PoseSynthesisParams(
                        exercise=exercise,
                        phase=phase,
                        camera_yaw_deg=front_yaw,
                        scale=0.92,
                        bent_knees=bent_knees,
                        landmark_noise_std=0.0,
                    ),
                    rng=None,
                )
                if exercise in ("Push-up", "Chest Press"):
                    sim_f = _compute_raw_similarity(front_landmarks, opt_front_lms, exercise=exercise, view_used="front")
                    opt_front_alt = synthesize_33_landmarks(
                        PoseSynthesisParams(
                            exercise=exercise,
                            phase=phase,
                            camera_yaw_deg=-front_yaw,
                            scale=0.92,
                            bent_knees=bent_knees,
                            landmark_noise_std=0.0,
                        ),
                        rng=None,
                    )
                    if _compute_raw_similarity(front_landmarks, opt_front_alt, exercise=exercise, view_used="front") > sim_f + 4.0:
                        opt_front_lms = opt_front_alt
                views["front"] = {
                    "label": "Front View",
                    "live_joints": _normalize_skeleton_for_canvas(front_landmarks),
                    "optimal_joints": _normalize_skeleton_for_canvas(opt_front_lms),
                }

        # Single-camera fallback: provide a second 3D oblique view so slide cycling works even with 1 camera
        if len(views) == 1:
            oblique_delta = -26.0 if view_used == "side" else 28.0
            rot_live = _rotate_landmarks_yaw(live_lms, oblique_delta)
            eff_yaw = (self._last_facing_sign * 82.0) if view_used == "side" else ref_yaw
            rot_opt = synthesize_33_landmarks(
                PoseSynthesisParams(
                    exercise=exercise,
                    phase=phase,
                    camera_yaw_deg=eff_yaw + oblique_delta,
                    scale=0.92,
                    bent_knees=bent_knees,
                    landmark_noise_std=0.0,
                ),
                rng=None,
            )
            views["angled"] = {
                "label": "3D Angled View",
                "live_joints": _normalize_skeleton_for_canvas(rot_live),
                "optimal_joints": _normalize_skeleton_for_canvas(rot_opt),
            }

        return {
            "active": True,
            "view": view_used,
            "exercise": exercise,
            "phase": round(phase, 3),
            "similarity_rate": round(float(np.clip(self._ema_similarity, 0.0, 100.0)), 1),
            "live_joints": live_primary_norm,
            "optimal_joints": opt_primary_norm,
            "views": views,
        }
