"""Machine Learning pipeline for exercise classification, form scoring, and muscle load estimation.

Integrates three reproducible scikit-learn models persisted to `.pkl` artifacts:
1. `exercise_classifier` (`RandomForestClassifier`): Classifies `Relaxed`, `Squat`,
   `Push-up`, or `Bicep Curl` from 20 pose & temporal motion features.
2. `form_regressor` (`GradientBoostingRegressor`): Predicts continuous Form Accuracy
   (0%–100%) from joint angles, alignment deviations, and movement smoothness.
3. `muscle_regressor` (Multi-output `RandomForestRegressor`): Estimates dynamic
   activation/load (0%–100%) across 8 muscle groups, capturing prime-mover recruitment
   and compensatory load shifts (e.g., increased Lower Back / Shoulders load when form degrades).
"""

from __future__ import annotations

import logging
import math
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cv.biomechanics_sim import PoseSynthesisParams, synthesize_33_landmarks
from cv.kinematics import (
    FEATURE_NAMES,
    KinematicFeatures,
    KinematicsEngine,
    MultiViewFusionResult,
    MultiViewKinematicsEngine,
)

logger = logging.getLogger(__name__)

MODEL_SCHEMA_VERSION = "2.3.0"
DEFAULT_ARTIFACT_PATH = Path(__file__).resolve().parent / "artifacts" / "fitness_ai_bundle.pkl"

EXERCISE_CLASSES: Tuple[str, ...] = (
    "Relaxed",
    "Squat",
    "Push-up",
    "Bicep Curl",
    "Shoulder Press",
    "Chest Press",
)

ACTIVE_EXERCISES: Tuple[str, ...] = (
    "Squat",
    "Push-up",
    "Bicep Curl",
    "Shoulder Press",
    "Chest Press",
)

MUSCLE_GROUPS: Tuple[str, ...] = (
    "Quadriceps",
    "Glutes",
    "Core",
    "Chest",
    "Triceps",
    "Biceps",
    "Shoulders",
    "Lower Back",
)


@dataclass
class AIPrediction:
    """Real-time inference result produced by the AI/ML layer."""

    exercise: str
    confidence: float
    class_probabilities: Dict[str, float]
    is_relaxed: bool
    form_accuracy: float | None  # None in Relaxed state (UI renders N/A / 0%)
    form_accuracy_numeric: float
    muscle_load: Dict[str, float]
    posture_regime: str = "standing"  # "standing" | "horizontal" | "transition" | "none"
    feasibility_gates: Dict[str, float] = field(default_factory=dict)


def _smooth_ramp(value: float, low: float, high: float) -> float:
    """Linearly ramp from 0.0 at `value <= low` to 1.0 at `value >= high`."""
    if high <= low:
        return 1.0 if value >= high else 0.0
    if value <= low:
        return 0.0
    if value >= high:
        return 1.0
    return (value - low) / (high - low)


def _inv_ramp(value: float, low: float, high: float) -> float:
    """Inverse linear ramp: 1.0 at `value <= low` down to 0.0 at `value >= high`."""
    return 1.0 - _smooth_ramp(value, low, high)


def compute_biomechanical_feasibility_gates(
    fmap: Dict[str, float],
    side_fmap: Dict[str, float] | None = None,
    horizontal_cues: Dict[str, float] | None = None,
) -> Tuple[np.ndarray, str, Dict[str, float]]:
    """Compute strict 2-category (Standing vs. Lying) + active-joint feasibility gates.

    Two mutually exclusive posture categories:
      1. Lying / Horizontal (`horizontal`):
         -> Eliminates ALL standing exercises (`Squat`, `Bicep Curl`, `Shoulder Press` = 0.0).
         -> Keeps ONLY `Push-up` (hands below shoulders) & `Chest Press` (hands above chest).
         -> When Dual-Camera Side View is present, Side View leads orientation detection so a
            foreshortened Front laptop view during Chest Press can never misdetect as Squat.
      2. Standing (`standing`):
         -> Eliminates ALL lying exercises (`Push-up`, `Chest Press` = 0.0).
         -> Keeps ONLY `Squat`, `Bicep Curl`, `Shoulder Press`, and `Relaxed`.
         -> Eliminates `Squat` whenever legs are not bending or moving enough.
    """
    # Use Side View as authoritative reference for lying vs standing/squatting when available
    orient = side_fmap if side_fmap is not None else fmap
    torso_inc = float(orient.get("torso_inclination_deg", fmap.get("torso_inclination_deg", 0.0)))
    ank_h = float(orient.get("ankle_to_hip_horiz_ratio", fmap.get("ankle_to_hip_horiz_ratio", 0.0)))
    hk_y_orient = float(orient.get("hip_to_knee_height_ratio", fmap.get("hip_to_knee_height_ratio", 0.8)))
    wr_y = float(orient.get("wrist_to_shoulder_height_ratio", fmap.get("wrist_to_shoulder_height_ratio", 0.7)))
    knee_orient = float(orient.get("mean_knee_angle", fmap.get("mean_knee_angle", 175.0)))

    hk_y = float(fmap.get("hip_to_knee_height_ratio", 0.8))
    mean_knee = float(fmap.get("mean_knee_angle", 175.0))
    mean_elbow = float(fmap.get("mean_elbow_angle", 170.0))
    mean_shoulder = float(fmap.get("mean_shoulder_angle", 10.0))
    knee_rom = float(fmap.get("knee_rom_window", 0.0))
    elbow_rom = float(fmap.get("elbow_rom_window", 0.0))

    # 1. Posture Regime Scores (Standing / Squatting vs. Lying / Horizontal)
    # Note: Do NOT gate upright_score on hip_to_knee height, because in a deep squat the hips
    # drop level with or below the knees (hk_y <= 0.15) while the person is still upright!
    upright_score = (
        _inv_ramp(ank_h, 0.56, 0.74)
        * _inv_ramp(torso_inc, 58.0, 70.0)
    )

    # Lying / Horizontal requires genuinely horizontal body geometry:
    # - Legs stretched horizontally behind hips (Side/Dual Push-up & floor Chest Press)
    # - OR truly flat horizontal torso (>= 64 deg, including bench Chest Press & Push-up)
    # - OR prone angled torso with straight legs (single-camera front Push-up, never bent-knee deep Squat!)
    horiz_leg_cue = _smooth_ramp(ank_h, 0.58, 0.78)
    flat_torso_cue = _smooth_ramp(torso_inc, 64.0, 76.0)
    prone_straight_leg_cue = (
        _smooth_ramp(torso_inc, 48.0, 62.0)
        * _inv_ramp(hk_y_orient, 0.25, 0.40)
        * _smooth_ramp(knee_orient, 138.0, 152.0)
    )
    front_only_sag_cue = (
        (1.0 if side_fmap is None else 0.0)
        * _smooth_ramp(torso_inc, 32.0, 42.0)
        * _inv_ramp(hk_y_orient, 0.14, 0.24)
        * _smooth_ramp(wr_y, 0.45, 0.75)
        * _smooth_ramp(knee_orient, 122.0, 138.0)
    )
    floor_score = max(horiz_leg_cue, flat_torso_cue, prone_straight_leg_cue, front_only_sag_cue)

    # Enforce strict 2-category mutual exclusion once clearly in Lying or Standing/Squatting regime
    if floor_score >= 0.60:
        posture_regime = "horizontal"
        upright_score = 0.0
        floor_score = 1.0
    elif upright_score >= 0.60:
        posture_regime = "standing"
        floor_score = 0.0
        upright_score = 1.0
    else:
        posture_regime = "transition"

    # 2. Active-Joint & Arm-Elevation Engagement Cues
    # Standing Squat: strictly eliminated when legs are straight & not moving enough
    knee_flex_cue = _inv_ramp(mean_knee, 150.0, 160.0)
    knee_rom_cue = _smooth_ramp(knee_rom, 15.0, 26.0)
    hip_drop_cue = _inv_ramp(hk_y, 0.50, 0.64)
    legs_active_cue = max(knee_flex_cue, knee_rom_cue, hip_drop_cue)

    straight_legs_cue = _smooth_ramp(mean_knee, 130.0, 146.0)
    elbow_flex_cue = _inv_ramp(mean_elbow, 140.0, 156.0)
    elbow_rom_cue = _smooth_ramp(elbow_rom, 14.0, 28.0)
    arms_active_cue = max(elbow_flex_cue, elbow_rom_cue)

    # Standing arm orientation: Shoulder Press (hands up overhead) vs Bicep Curl (hands down)
    overhead_cue = max(
        _inv_ramp(wr_y, -0.02, 0.22),
        _smooth_ramp(mean_shoulder, 54.0, 70.0),
    )
    non_overhead_cue = _smooth_ramp(wr_y, -0.15, 0.08) * _inv_ramp(mean_shoulder, 52.0, 68.0)

    # Horizontal arm orientation: Push-up vs Chest Press ONLY (applied strictly when floor_score > 0;
    # zero impact on standing exercises Relaxed / Squat / Bicep Curl / Shoulder Press)
    hands_below_shoulders = _smooth_ramp(wr_y, 0.08, 0.22)
    hands_above_shoulders = _inv_ramp(wr_y, -0.05, 0.16)

    if floor_score > 0.0 and horizontal_cues and "wrist_below_elbow_norm" in horizontal_cues:
        # Cue #1: Forearm vertical direction (+ => wrist below elbow [Push-up]; - => wrist above elbow [Chest Press])
        forearm_y = float(horizontal_cues["wrist_below_elbow_norm"])
        forearm_down_cue = _smooth_ramp(forearm_y, 0.04, 0.16)
        forearm_up_cue = _inv_ramp(forearm_y, -0.14, -0.02)

        pushup_orient = 0.70 * forearm_down_cue + 0.30 * hands_below_shoulders
        chest_orient = 0.70 * forearm_up_cue + 0.30 * hands_above_shoulders

        # Contradiction guard: wrists clearly above elbows cannot be Push-up; wrists clearly below elbows cannot be Chest Press
        if forearm_up_cue >= 0.85:
            pushup_orient *= 0.08
        elif forearm_down_cue >= 0.85:
            chest_orient *= 0.08

        # Cue #2: Vertical motion dominance — Push-up moves shoulders (wrists pinned), Chest Press moves wrists (shoulders pinned)
        sh_rom = float(horizontal_cues.get("shoulder_vert_rom", 0.0))
        wr_rom = float(horizontal_cues.get("wrist_vert_rom", 0.0))
        if max(sh_rom, wr_rom) >= 0.10:
            motion_diff = sh_rom - wr_rom
            motion_pushup = 0.12 + 0.88 * _smooth_ramp(motion_diff, -0.07, 0.05)
            motion_chest = 0.12 + 0.88 * _inv_ramp(motion_diff, -0.05, 0.07)
            pushup_orient *= motion_pushup
            chest_orient *= motion_chest
    else:
        pushup_orient = hands_below_shoulders
        chest_orient = hands_above_shoulders

    press_elbow_flex = _inv_ramp(mean_elbow, 146.0, 164.0)
    press_elbow_rom = _smooth_ramp(elbow_rom, 12.0, 24.0)
    horiz_onset_floor = 0.35 if floor_score >= 0.50 else 0.0
    pushup_arms_cue = max(horiz_onset_floor, press_elbow_flex, press_elbow_rom)
    chest_press_arms_cue = max(horiz_onset_floor, press_elbow_flex, press_elbow_rom)
    shoulder_press_arms_cue = max(0.30 if overhead_cue >= 0.70 else 0.0, press_elbow_flex, press_elbow_rom)

    # 3. Final per-class feasibility gates aligned with EXERCISE_CLASSES
    # Order: ("Relaxed", "Squat", "Push-up", "Bicep Curl", "Shoulder Press", "Chest Press")
    g_relaxed = max(0.25, upright_score)
    g_squat = upright_score * legs_active_cue
    g_pushup = floor_score * pushup_orient * pushup_arms_cue
    g_curl = upright_score * straight_legs_cue * non_overhead_cue * arms_active_cue
    g_shoulder_press = upright_score * straight_legs_cue * overhead_cue * shoulder_press_arms_cue
    g_chest_press = floor_score * chest_orient * chest_press_arms_cue

    gate_vec = np.array(
        [g_relaxed, g_squat, g_pushup, g_curl, g_shoulder_press, g_chest_press],
        dtype=np.float64,
    )
    gate_map = {
        name: round(float(val), 3)
        for name, val in zip(EXERCISE_CLASSES, gate_vec)
    }
    return gate_vec, posture_regime, gate_map


def apply_biomechanical_gating(
    raw_probs: np.ndarray,
    fmap: Dict[str, float],
    side_fmap: Dict[str, float] | None = None,
    horizontal_cues: Dict[str, float] | None = None,
) -> Tuple[np.ndarray, str, Dict[str, float]]:
    """Mask ML class probabilities by 2-category posture & active-joint feasibility."""
    gate_vec, posture_regime, gate_map = compute_biomechanical_feasibility_gates(
        fmap, side_fmap=side_fmap, horizontal_cues=horizontal_cues
    )
    gated = np.asarray(raw_probs, dtype=np.float64) * gate_vec
    total = float(np.sum(gated))
    if total < 0.02:
        # Fallback within the active posture regime if ML was confused by camera foreshortening
        if posture_regime == "horizontal":
            if gate_vec[5] > gate_vec[2] and gate_vec[5] >= 0.35:
                gated = np.zeros(len(EXERCISE_CLASSES), dtype=np.float64)
                gated[5] = 0.85
                gated[0] = 0.15
            elif gate_vec[2] >= 0.35:
                gated = np.zeros(len(EXERCISE_CLASSES), dtype=np.float64)
                gated[2] = 0.85
                gated[0] = 0.15
            else:
                gated = np.zeros(len(EXERCISE_CLASSES), dtype=np.float64)
                gated[0] = 1.0
        else:
            gated = np.zeros(len(EXERCISE_CLASSES), dtype=np.float64)
            gated[0] = 1.0
    else:
        gated = gated / total
    return gated, posture_regime, gate_map


def _compute_biomechanical_targets(
    exercise: str,
    fmap: Dict[str, float],
    rng: np.random.Generator,
) -> Tuple[float, np.ndarray]:
    """Compute biomechanically grounded Form Accuracy (%) and 8-muscle load (%) targets."""
    if exercise == "Relaxed":
        # Minimal tonic postural baseline (~1-4%) during idle standing/resting
        loads = np.array([
            2.5 + rng.uniform(-1.0, 1.2),  # Quadriceps
            2.0 + rng.uniform(-0.8, 1.0),  # Glutes
            3.5 + rng.uniform(-1.0, 1.5),  # Core
            1.0 + rng.uniform(-0.5, 0.8),  # Chest
            1.0 + rng.uniform(-0.5, 0.8),  # Triceps
            1.2 + rng.uniform(-0.5, 0.8),  # Biceps
            1.5 + rng.uniform(-0.5, 1.0),  # Shoulders
            3.0 + rng.uniform(-1.0, 1.2),  # Lower Back
        ], dtype=np.float64)
        return 0.0, np.clip(loads, 0.0, 100.0)

    knee_deg = fmap["mean_knee_angle"]
    elbow_deg = fmap["mean_elbow_angle"]
    shoulder_deg = fmap["mean_shoulder_angle"]
    torso_inc = fmap["torso_inclination_deg"]
    body_lin = fmap["body_linearity_angle"]
    knee_sym = fmap["knee_symmetry_diff"]
    elbow_sym = fmap["elbow_symmetry_diff"]
    valgus = fmap["knee_valgus_ratio"]
    elbow_drift = fmap["elbow_drift_ratio"]
    jerk = fmap["motion_smoothness_jerk"]

    if exercise == "Squat":
        # Optimal Squat: controlled trunk inclination (~10-21 deg in 2.5D), symmetric knees, minimal valgus
        lean_excess = max(0.0, torso_inc - 20.5)
        valgus_excess = max(0.0, valgus - 0.025)
        asym_excess = max(0.0, knee_sym - 4.5)
        jerk_penalty = max(0.0, jerk - 0.14) * 22.0

        form_score = (
            96.5
            - 1.95 * lean_excess
            - 195.0 * valgus_excess
            - 1.25 * asym_excess
            - jerk_penalty
            + rng.normal(0.0, 1.3)
        )
        form_score = float(np.clip(form_score, 18.0, 99.0))
        form_eff = 0.45 + 0.55 * (form_score / 100.0)
        comp = 1.0 - (form_score / 100.0)

        # Phase intensity scales with knee flexion depth
        depth = float(np.clip((172.0 - knee_deg) / 86.0, 0.18, 1.0))

        quads = (30.0 + 62.0 * depth) * form_eff
        glutes = (24.0 + 60.0 * depth) * form_eff
        core = 26.0 + 34.0 * depth * form_eff - 12.0 * comp
        # Forward trunk collapse shifts shear moment strongly onto the lumbar erectors
        lower_back = 16.0 + 18.0 * depth + 56.0 * comp + 1.15 * lean_excess
        shoulders = 5.0 + 6.0 * depth
        chest = 3.5 + 3.0 * depth
        triceps = 3.0 + 2.5 * depth
        biceps = 4.0 + 3.5 * depth

        loads = np.array([quads, glutes, core, chest, triceps, biceps, shoulders, lower_back])

    elif exercise == "Push-up":
        # Optimal Push-up: rigid straight plank (body_linearity ~ 172-180 deg), horizontal trunk, symmetric elbows
        plank_dev = max(0.0, 170.0 - body_lin)
        asym_excess = max(0.0, elbow_sym - 5.0)
        jerk_penalty = max(0.0, jerk - 0.14) * 22.0

        form_score = (
            96.5
            - 1.75 * plank_dev
            - 1.25 * asym_excess
            - jerk_penalty
            + rng.normal(0.0, 1.3)
        )
        form_score = float(np.clip(form_score, 18.0, 99.0))
        form_eff = 0.45 + 0.55 * (form_score / 100.0)
        comp = 1.0 - (form_score / 100.0)

        depth = float(np.clip((168.0 - elbow_deg) / 84.0, 0.20, 1.0))

        chest = (32.0 + 60.0 * depth) * form_eff
        triceps = (26.0 + 54.0 * depth) * form_eff
        shoulders = 24.0 + 40.0 * depth + 22.0 * comp
        # Core disengages when hips sag while lumbar spine bears hyperextension load
        core = max(12.0, (48.0 + 28.0 * depth) * form_eff - 26.0 * comp)
        lower_back = 12.0 + 10.0 * depth + 58.0 * comp + 0.70 * plank_dev
        quads = 15.0 + 8.0 * form_eff
        glutes = 16.0 + 10.0 * form_eff
        biceps = 7.0 + 5.0 * depth

        loads = np.array([quads, glutes, core, chest, triceps, biceps, shoulders, lower_back])

    elif exercise == "Bicep Curl":
        # Optimal Curl: vertical torso (torso_inc < 5 deg), pinned upper arms (low shoulder angle & elbow drift)
        swing_lean = max(0.0, torso_inc - 5.0)
        sh_swing = max(0.0, shoulder_deg - 13.0)
        drift_excess = max(0.0, elbow_drift - 0.11)
        asym_excess = max(0.0, elbow_sym - 5.5)
        jerk_penalty = max(0.0, jerk - 0.14) * 24.0

        form_score = (
            96.8
            - 2.40 * swing_lean
            - 1.65 * sh_swing
            - 155.0 * drift_excess
            - 1.15 * asym_excess
            - jerk_penalty
            + rng.normal(0.0, 1.3)
        )
        form_score = float(np.clip(form_score, 18.0, 99.0))
        form_eff = 0.42 + 0.58 * (form_score / 100.0)
        comp = 1.0 - (form_score / 100.0)

        contraction = float(np.clip((166.0 - elbow_deg) / 116.0, 0.18, 1.0))

        biceps = (30.0 + 64.0 * contraction) * form_eff
        # Momentum swinging recruits anterior deltoids and lumbar erectors instead of isolating biceps
        shoulders = 10.0 + 10.0 * contraction + 52.0 * comp + 0.90 * sh_swing
        lower_back = 8.0 + 6.0 * contraction + 48.0 * comp + 1.35 * swing_lean
        core = 16.0 + 18.0 * contraction + 10.0 * comp
        triceps = 6.0 + 6.0 * contraction
        chest = 5.0 + 4.0 * contraction
        quads = 6.0 + 3.0 * comp
        glutes = 6.0 + 4.0 * comp

        loads = np.array([quads, glutes, core, chest, triceps, biceps, shoulders, lower_back])

    elif exercise == "Shoulder Press":
        # Optimal Standing Shoulder Press: upright braced torso (low back-arch), symmetric overhead lockout
        arch_lean = max(0.0, torso_inc - 5.5)
        asym_excess = max(0.0, elbow_sym - 5.5)
        jerk_penalty = max(0.0, jerk - 0.14) * 22.0

        form_score = (
            96.5
            - 2.85 * arch_lean
            - 1.55 * asym_excess
            - jerk_penalty
            + rng.normal(0.0, 1.3)
        )
        form_score = float(np.clip(form_score, 18.0, 99.0))
        form_eff = 0.45 + 0.55 * (form_score / 100.0)
        comp = 1.0 - (form_score / 100.0)

        # Peak shoulder/tricep drive scales with overhead elevation & extension
        drive = float(np.clip((elbow_deg - 72.0) / 92.0, 0.22, 1.0))

        shoulders = (36.0 + 58.0 * drive) * form_eff
        triceps = (24.0 + 52.0 * drive) * form_eff
        core = max(14.0, (34.0 + 26.0 * drive) * form_eff - 14.0 * comp)
        # Excessive backward lumbar arch transfers shear stress directly onto lower back
        lower_back = 12.0 + 10.0 * drive + 54.0 * comp + 1.55 * arch_lean
        chest = 12.0 + 14.0 * drive
        biceps = 8.0 + 6.0 * drive
        quads = 10.0 + 6.0 * drive
        glutes = 12.0 + 8.0 * drive

        loads = np.array([quads, glutes, core, chest, triceps, biceps, shoulders, lower_back])

    else:  # Chest Press
        # Optimal Supine Chest Press: flat stable torso (~90 deg), symmetric press, controlled elbows
        arch_dev = max(0.0, abs(torso_inc - 90.0) - 6.0)
        asym_excess = max(0.0, elbow_sym - 5.5)
        jerk_penalty = max(0.0, jerk - 0.14) * 22.0

        form_score = (
            96.5
            - 1.85 * arch_dev
            - 1.50 * asym_excess
            - jerk_penalty
            + rng.normal(0.0, 1.3)
        )
        form_score = float(np.clip(form_score, 18.0, 99.0))
        form_eff = 0.45 + 0.55 * (form_score / 100.0)
        comp = 1.0 - (form_score / 100.0)

        # Peak pectoral stretch & pressing effort across elbow flexion/extension
        press_load = float(np.clip((168.0 - elbow_deg) / 90.0, 0.24, 1.0))

        chest = (36.0 + 58.0 * press_load) * form_eff
        triceps = (26.0 + 50.0 * (1.0 - 0.35 * press_load)) * form_eff
        shoulders = 24.0 + 34.0 * press_load + 20.0 * comp
        core = 18.0 + 14.0 * form_eff
        lower_back = 10.0 + 8.0 * press_load + 52.0 * comp + 1.05 * arch_dev
        biceps = 8.0 + 5.0 * press_load
        quads = 8.0 + 4.0 * form_eff
        glutes = 10.0 + 5.0 * form_eff

        loads = np.array([quads, glutes, core, chest, triceps, biceps, shoulders, lower_back])

    noisy_loads = loads + rng.normal(0.0, 1.1, size=loads.shape)
    return form_score, np.clip(noisy_loads, 0.0, 100.0)


def generate_biomechanical_dataset(
    bouts_per_class: int = 65,
    frames_per_bout: int = 24,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize multi-frame pose bouts and extract exact 20D kinematic trajectories.

    Returns:
        X_features: shape (N, 20)
        y_class: shape (N,) integer indices into EXERCISE_CLASSES
        y_form: shape (N,) continuous form accuracy [0, 100]
        y_muscle: shape (N, 8) continuous muscle load [0, 100]
    """
    rng = np.random.default_rng(seed)
    X_rows: List[np.ndarray] = []
    y_cls_rows: List[int] = []
    y_form_rows: List[float] = []
    y_muscle_rows: List[np.ndarray] = []

    dt = 1.0 / 20.0  # 20 Hz simulated capture cadence

    for cls_idx, exercise in enumerate(EXERCISE_CLASSES):
        for bout in range(bouts_per_class):
            # ~30% of bouts are fused dual-camera (Front + Side) trajectories so models
            # excel equally on Front-only, Side-only, and Dual-Camera Fused vectors.
            is_dual_bout = (bout % 10) in (2, 6, 9)
            mv_engine = MultiViewKinematicsEngine(smoothing_window=4, temporal_window=28)
            scale = float(rng.uniform(0.86, 1.14))
            noise_std = float(rng.uniform(0.0015, 0.0055))

            if is_dual_bout:
                front_yaw = float(rng.uniform(-22.0, 22.0))
                side_sign = -1.0 if (bout % 2 == 0) else 1.0
                side_yaw = side_sign * float(rng.uniform(66.0, 90.0))
                camera_yaw = front_yaw
                engine = mv_engine.front_engine
            else:
                # Full frontal-to-sagittal coverage across all 6 classes
                if exercise in ("Push-up", "Chest Press"):
                    if bout % 5 == 0:
                        camera_yaw = float(rng.uniform(-35.0, 35.0))
                    else:
                        yaw_sign = -1.0 if (bout % 2 == 0) else 1.0
                        camera_yaw = yaw_sign * float(rng.uniform(38.0, 90.0))
                elif exercise == "Squat":
                    camera_yaw = float(rng.uniform(-90.0, 90.0))
                else:
                    # Cover both frontal/oblique AND full side-view (62-90 deg) for Standing upper-body & Relaxed
                    if bout % 3 == 0:
                        yaw_sign = -1.0 if (bout % 2 == 0) else 1.0
                        camera_yaw = yaw_sign * float(rng.uniform(62.0, 90.0))
                    else:
                        camera_yaw = float(rng.uniform(-62.0, 62.0))
                z_w = 0.25 if abs(camera_yaw) >= 62.0 else 0.55
                engine = KinematicsEngine(smoothing_window=4, temporal_window=28, z_weight=z_w)

            # Sample form quality tier: ~55% optimal/good, ~45% degraded/compensatory
            degraded = (bout % 10) >= 5
            bent_knees = (bout % 3) != 0  # Mix bench/floor feet-planted (67%) and legs-extended (33%) Chest Press
            trunk_excess = 0.0
            valgus_amt = 0.0
            hip_sag_amt = 0.0
            sh_swing_deg = 0.0
            asym_deg = float(rng.uniform(-3.0, 3.0))
            freq_hz = float(rng.uniform(0.38, 0.78))
            phase_offset = float(rng.uniform(0.0, 2.0 * math.pi))
            jerk_amp = 0.0

            if exercise == "Relaxed":
                trunk_excess = float(rng.uniform(-3.0, 5.0))
                asym_deg = float(rng.uniform(-4.0, 4.0))
            elif degraded:
                asym_deg = float(rng.uniform(-14.0, 14.0))
                jerk_amp = float(rng.uniform(0.05, 0.22))
                if exercise == "Squat":
                    trunk_excess = float(rng.uniform(12.0, 32.0))
                    valgus_amt = float(rng.uniform(0.15, 0.75))
                elif exercise == "Push-up":
                    hip_sag_amt = float(rng.choice([1.0, 1.0, -0.8])) * float(rng.uniform(0.05, 0.13))
                elif exercise == "Bicep Curl":
                    trunk_excess = float(rng.uniform(9.0, 24.0))
                    sh_swing_deg = float(rng.uniform(16.0, 42.0))
                elif exercise == "Shoulder Press":
                    trunk_excess = float(rng.uniform(10.0, 24.0))
                    sh_swing_deg = float(rng.uniform(14.0, 34.0))
                elif exercise == "Chest Press":
                    hip_sag_amt = float(rng.uniform(0.05, 0.12))
                    sh_swing_deg = float(rng.uniform(18.0, 42.0))
            else:
                # Subtle natural human variance within good-form envelope
                if exercise == "Squat":
                    trunk_excess = float(rng.uniform(-3.0, 6.0))
                    valgus_amt = float(rng.uniform(0.0, 0.10))
                elif exercise == "Push-up":
                    hip_sag_amt = float(rng.uniform(-0.015, 0.02))
                elif exercise == "Bicep Curl":
                    trunk_excess = float(rng.uniform(0.0, 4.5))
                    sh_swing_deg = float(rng.uniform(0.0, 8.0))
                elif exercise == "Shoulder Press":
                    trunk_excess = float(rng.uniform(0.0, 4.5))
                    sh_swing_deg = float(rng.uniform(0.0, 6.0))
                elif exercise == "Chest Press":
                    hip_sag_amt = float(rng.uniform(0.0, 0.018))
                    sh_swing_deg = float(rng.uniform(0.0, 8.0))

            # Warmup frames so rolling ROM & velocity buffers reflect steady-state motion
            total_steps = frames_per_bout + 14
            peak_depth = float(rng.uniform(0.72, 1.0))
            for step in range(total_steps):
                t = step * dt
                if exercise == "Relaxed":
                    # Subtle idle postural sway only
                    phase = 0.0
                    sway = 2.0 * math.sin(2.0 * math.pi * 0.25 * t + phase_offset)
                    cur_trunk = trunk_excess + sway * 0.4
                else:
                    raw_wave = 0.5 * (1.0 - math.cos(2.0 * math.pi * freq_hz * t + phase_offset))
                    if jerk_amp > 0.0:
                        raw_wave += jerk_amp * math.sin(6.0 * math.pi * freq_hz * t)
                    phase = float(np.clip(raw_wave * peak_depth, 0.0, 1.0))
                    cur_trunk = trunk_excess

                if is_dual_bout:
                    f_params = PoseSynthesisParams(
                        exercise=exercise,
                        phase=phase,
                        camera_yaw_deg=front_yaw,
                        scale=scale,
                        trunk_lean_excess_deg=cur_trunk,
                        knee_valgus_amount=valgus_amt,
                        hip_sag_amount=hip_sag_amt,
                        shoulder_swing_deg=sh_swing_deg,
                        bilateral_asymmetry_deg=asym_deg,
                        bent_knees=bent_knees,
                        landmark_noise_std=noise_std,
                    )
                    s_params = PoseSynthesisParams(
                        exercise=exercise,
                        phase=phase,
                        camera_yaw_deg=side_yaw,
                        scale=scale,
                        trunk_lean_excess_deg=cur_trunk,
                        knee_valgus_amount=valgus_amt,
                        hip_sag_amount=hip_sag_amt,
                        shoulder_swing_deg=sh_swing_deg,
                        bilateral_asymmetry_deg=asym_deg,
                        bent_knees=bent_knees,
                        landmark_noise_std=noise_std,
                    )
                    f_lms = synthesize_33_landmarks(f_params, rng=rng)
                    s_lms = synthesize_33_landmarks(s_params, rng=rng)
                    mv_res = mv_engine.extract_multiview(
                        front_landmarks=f_lms,
                        side_landmarks=s_lms,
                        timestamp=t,
                        front_quality=0.95,
                        side_quality=0.92,
                    )
                    assert mv_res.fused is not None
                    kin = mv_res.fused
                else:
                    params = PoseSynthesisParams(
                        exercise=exercise,
                        phase=phase,
                        camera_yaw_deg=camera_yaw,
                        scale=scale,
                        trunk_lean_excess_deg=cur_trunk,
                        knee_valgus_amount=valgus_amt,
                        hip_sag_amount=hip_sag_amt,
                        shoulder_swing_deg=sh_swing_deg,
                        bilateral_asymmetry_deg=asym_deg,
                        bent_knees=bent_knees,
                        landmark_noise_std=noise_std,
                    )
                    landmarks = synthesize_33_landmarks(params, rng=rng)
                    kin = engine.extract(landmarks, timestamp=t)

                if step >= 14:
                    form_target, muscle_target = _compute_biomechanical_targets(
                        exercise, kin.feature_map, rng
                    )
                    X_rows.append(kin.vector)
                    y_cls_rows.append(cls_idx)
                    y_form_rows.append(form_target)
                    y_muscle_rows.append(muscle_target)

    return (
        np.vstack(X_rows),
        np.array(y_cls_rows, dtype=np.int64),
        np.array(y_form_rows, dtype=np.float64),
        np.vstack(y_muscle_rows),
    )


def _encode_active_exercise_onehot(exercises: np.ndarray | int) -> np.ndarray:
    """Encode active exercise class index (1..N_ACTIVE) as one-hot vector."""
    arr = np.atleast_1d(exercises)
    n_active = len(ACTIVE_EXERCISES)
    out = np.zeros((len(arr), n_active), dtype=np.float64)
    for i, cls_idx in enumerate(arr):
        if 1 <= int(cls_idx) <= n_active:
            out[i, int(cls_idx) - 1] = 1.0
    return out


def train_and_save_models(
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    seed: int = 42,
    real_X: np.ndarray | None = None,
    real_y: np.ndarray | None = None,
    real_weight_ratio: float = 0.50,
) -> Dict[str, Any]:
    """Train the 3 scikit-learn models (optionally blending real user video/recorded samples)."""
    logger.info("Synthesizing biomechanical pose-kinematic dataset for ML training...")
    X, y_cls, y_form, y_muscle = generate_biomechanical_dataset(
        bouts_per_class=70,
        frames_per_bout=24,
        seed=seed,
    )

    indices = np.arange(len(X))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.20, random_state=seed, stratify=y_cls
    )

    X_clf_train = X[train_idx]
    y_clf_train = y_cls[train_idx]
    sample_weights = np.ones(len(y_clf_train), dtype=np.float64)

    real_samples_count = 0
    real_val_acc: float | None = None
    real_per_class_counts: Dict[str, int] = {}

    if real_X is not None and real_y is not None and len(real_X) > 0:
        real_X_arr = np.asarray(real_X, dtype=np.float64)
        real_y_arr = np.asarray(real_y, dtype=np.int64)
        real_samples_count = int(len(real_y_arr))
        for c_idx, c_name in enumerate(EXERCISE_CLASSES):
            cnt = int(np.sum(real_y_arr == c_idx))
            if cnt > 0:
                real_per_class_counts[c_name] = cnt

        # Hold out 20% of real samples for honest real-world validation accuracy
        unique_real, counts_real = np.unique(real_y_arr, return_counts=True)
        can_stratify = len(unique_real) >= 2 and int(np.min(counts_real)) >= 5
        if real_samples_count >= 15:
            r_idx = np.arange(real_samples_count)
            r_tr, r_te = train_test_split(
                r_idx,
                test_size=0.20,
                random_state=seed,
                stratify=real_y_arr if can_stratify else None,
            )
            X_r_tr, y_r_tr = real_X_arr[r_tr], real_y_arr[r_tr]
            X_r_te, y_r_te = real_X_arr[r_te], real_y_arr[r_te]
        else:
            X_r_tr, y_r_tr = real_X_arr, real_y_arr
            X_r_te, y_r_te = None, None

        # Balance per-class real weight against synthetic base so real form strongly guides
        # predictions without overfitting to a single camera height/distance.
        ratio = float(np.clip(real_weight_ratio, 0.15, 0.75))
        target_mult = ratio / max(1.0 - ratio, 0.1)
        real_weights = np.ones(len(y_r_tr), dtype=np.float64)
        for c_idx in np.unique(y_r_tr):
            n_syn_c = int(np.sum(y_clf_train == c_idx))
            n_real_c = int(np.sum(y_r_tr == c_idx))
            if n_real_c > 0 and n_syn_c > 0:
                per_sample_w = float(np.clip((n_syn_c * target_mult) / float(n_real_c), 1.5, 10.0))
                real_weights[y_r_tr == c_idx] = per_sample_w

        X_clf_train = np.vstack([X_clf_train, X_r_tr])
        y_clf_train = np.concatenate([y_clf_train, y_r_tr])
        sample_weights = np.concatenate([sample_weights, real_weights])
        logger.info(
            "Blending %d real user samples into classifier training (counts=%s).",
            real_samples_count,
            real_per_class_counts,
        )
    else:
        X_r_te, y_r_te = None, None

    # 1. Exercise & Relaxed State Classifier
    clf_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=160,
                max_depth=16,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
        ),
    ])
    clf_pipeline.fit(X_clf_train, y_clf_train, classifier__sample_weight=sample_weights)
    cls_preds = clf_pipeline.predict(X[test_idx])
    cls_acc = float(accuracy_score(y_cls[test_idx], cls_preds))
    if X_r_te is not None and y_r_te is not None and len(y_r_te) > 0:
        real_val_acc = float(accuracy_score(y_r_te, clf_pipeline.predict(X_r_te)))

    # 2. Form Accuracy Regressor (trained on active exercise samples)
    active_train = train_idx[y_cls[train_idx] != 0]
    active_test = test_idx[y_cls[test_idx] != 0]

    X_form_train = np.hstack([_encode_active_exercise_onehot(y_cls[active_train]), X[active_train]])
    X_form_test = np.hstack([_encode_active_exercise_onehot(y_cls[active_test]), X[active_test]])

    form_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "regressor",
            GradientBoostingRegressor(
                n_estimators=180,
                max_depth=5,
                learning_rate=0.06,
                subsample=0.85,
                random_state=seed,
            ),
        ),
    ])
    form_pipeline.fit(X_form_train, y_form[active_train])
    form_preds = np.clip(form_pipeline.predict(X_form_test), 0.0, 100.0)
    form_r2 = float(r2_score(y_form[active_test], form_preds))
    form_mae = float(mean_absolute_error(y_form[active_test], form_preds))

    # 3. Multi-Output Target Muscle Load Regressor (8 simultaneous muscle channels)
    probs_train = clf_pipeline.predict_proba(X[train_idx])
    probs_test = clf_pipeline.predict_proba(X[test_idx])

    # Include normalized form score feature (0 in Relaxed, predicted form/100 in active states)
    est_form_train = np.zeros((len(train_idx), 1), dtype=np.float64)
    active_mask_tr = y_cls[train_idx] != 0
    est_form_train[active_mask_tr, 0] = (
        np.clip(
            form_pipeline.predict(
                np.hstack([_encode_active_exercise_onehot(y_cls[train_idx][active_mask_tr]), X[train_idx][active_mask_tr]])
            ),
            0.0,
            100.0,
        )
        / 100.0
    )

    est_form_test = np.zeros((len(test_idx), 1), dtype=np.float64)
    active_mask_te = y_cls[test_idx] != 0
    est_form_test[active_mask_te, 0] = (
        np.clip(
            form_pipeline.predict(
                np.hstack([_encode_active_exercise_onehot(y_cls[test_idx][active_mask_te]), X[test_idx][active_mask_te]])
            ),
            0.0,
            100.0,
        )
        / 100.0
    )

    X_muscle_train = np.hstack([probs_train, X[train_idx], est_form_train])
    X_muscle_test = np.hstack([probs_test, X[test_idx], est_form_test])

    muscle_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=130,
                max_depth=15,
                min_samples_leaf=2,
                random_state=seed,
                n_jobs=-1,
            ),
        ),
    ])
    muscle_pipeline.fit(X_muscle_train, y_muscle[train_idx])
    muscle_preds = np.clip(muscle_pipeline.predict(X_muscle_test), 0.0, 100.0)
    muscle_r2 = float(r2_score(y_muscle[test_idx], muscle_preds))
    muscle_mae = float(mean_absolute_error(y_muscle[test_idx], muscle_preds))

    clf_pipeline.named_steps["classifier"].n_jobs = 1
    muscle_pipeline.named_steps["regressor"].n_jobs = 1

    bundle: Dict[str, Any] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "sklearn_version": sklearn.__version__,
        "feature_names": FEATURE_NAMES,
        "exercise_classes": EXERCISE_CLASSES,
        "muscle_groups": MUSCLE_GROUPS,
        "exercise_classifier": clf_pipeline,
        "form_regressor": form_pipeline,
        "muscle_regressor": muscle_pipeline,
        "metrics": {
            "dataset_samples": int(len(X)),
            "real_samples": real_samples_count,
            "real_counts_by_class": real_per_class_counts,
            "classifier_accuracy": round(cls_acc, 4),
            "real_classifier_accuracy": round(real_val_acc, 4) if real_val_acc is not None else None,
            "form_r2": round(form_r2, 4),
            "form_mae": round(form_mae, 2),
            "muscle_r2": round(muscle_r2, 4),
            "muscle_mae": round(muscle_mae, 2),
        },
    }

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, artifact_path, compress=3)
    logger.info("Saved trained Fitness AI models to %s | metrics=%s", artifact_path, bundle["metrics"])
    return bundle


class FitnessAIAnalyzer:
    """Stateful real-time ML inference engine with temporal EMA smoothing."""

    def __init__(
        self,
        artifact_path: Path = DEFAULT_ARTIFACT_PATH,
        prob_alpha: float = 0.28,
        form_alpha: float = 0.25,
        muscle_alpha: float = 0.26,
        stillness_timeout_sec: float = 5.0,
        stillness_angle_delta_deg: float = 10.5,
    ) -> None:
        self.artifact_path = artifact_path
        self.prob_alpha = prob_alpha
        self.form_alpha = form_alpha
        self.muscle_alpha = muscle_alpha
        self.stillness_timeout_sec = max(1.0, float(stillness_timeout_sec))
        self.stillness_angle_delta_deg = max(3.0, float(stillness_angle_delta_deg))

        self._bundle = self._load_or_train()
        self._clf: Pipeline = self._bundle["exercise_classifier"]
        self._form_reg: Pipeline = self._bundle["form_regressor"]
        self._muscle_reg: Pipeline = self._bundle["muscle_regressor"]
        # Disable multi-process dispatch overhead during single-sample (1x20) 30-FPS inference
        if "classifier" in self._clf.named_steps:
            self._clf.named_steps["classifier"].n_jobs = 1
        if "regressor" in self._muscle_reg.named_steps:
            self._muscle_reg.named_steps["regressor"].n_jobs = 1
        self.metrics: Dict[str, Any] = self._bundle.get("metrics", {})

        self._ema_probs: np.ndarray | None = None
        self._ema_form: float | None = None
        self._ema_blended_form: float | None = None
        self._ema_muscles: np.ndarray | None = None
        self._stable_cls_idx: int = 0
        self._candidate_cls_idx: int | None = None
        self._candidate_streak: int = 0
        self._still_anchor_angles: Tuple[float, ...] | None = None
        self._still_anchor_ts: float | None = None
        self._was_still_relaxed: bool = False

    def _load_or_train(self) -> Dict[str, Any]:
        if self.artifact_path.exists():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    bundle = joblib.load(self.artifact_path)
                if (
                    bundle.get("schema_version") == MODEL_SCHEMA_VERSION
                    and bundle.get("sklearn_version") == sklearn.__version__
                    and tuple(bundle.get("feature_names", ())) == FEATURE_NAMES
                ):
                    logger.info("Loaded pre-trained AI bundle from %s", self.artifact_path)
                    return bundle
                logger.info(
                    "Local scikit-learn (%s) or schema differs from cached bundle (%s); retraining cleanly...",
                    sklearn.__version__,
                    bundle.get("schema_version"),
                )
            except Exception as exc:
                logger.warning("Rebuilding AI bundle after load warning: %s", exc)
        return train_and_save_models(self.artifact_path)

    def reset_smoothing(self) -> None:
        """Reset temporal smoothing, state-switch guard, and stillness timer."""
        self._ema_probs = None
        self._ema_form = None
        self._ema_blended_form = None
        self._ema_muscles = None
        self._stable_cls_idx = 0
        self._candidate_cls_idx = None
        self._candidate_streak = 0
        self._still_anchor_angles = None
        self._still_anchor_ts = None
        self._was_still_relaxed = False
        self._ema_blended_form = None

    def _update_stillness_guard(
        self,
        feature_map: Dict[str, float],
        timestamp: float | None,
    ) -> Tuple[bool, bool]:
        """Track continuous physical stillness without altering underlying ML weights.

        Returns `(is_still_relaxed, just_woke_up)`:
          - `is_still_relaxed=True` once all primary joint angles stay within
            `stillness_angle_delta_deg` of their anchor for >= `stillness_timeout_sec` (5s).
          - `just_woke_up=True` on the first frame real motion resumes, allowing instant
            re-entry into the active exercise without EMA lag.
        """
        now = time.monotonic() if timestamp is None else float(timestamp)
        cur_angles = (
            float(feature_map.get("mean_knee_angle", 170.0)),
            float(feature_map.get("mean_hip_angle", 170.0)),
            float(feature_map.get("mean_elbow_angle", 160.0)),
            float(feature_map.get("mean_shoulder_angle", 18.0)),
            float(feature_map.get("torso_inclination", 6.0)),
        )

        if self._still_anchor_angles is None or self._still_anchor_ts is None or now < self._still_anchor_ts:
            self._still_anchor_angles = cur_angles
            self._still_anchor_ts = now
            was_still = self._was_still_relaxed
            self._was_still_relaxed = False
            return False, was_still

        max_drift = max(abs(c - a) for c, a in zip(cur_angles, self._still_anchor_angles))
        if max_drift >= self.stillness_angle_delta_deg:
            # Significant joint motion resumed — reset stillness anchor immediately
            self._still_anchor_angles = cur_angles
            self._still_anchor_ts = now
            just_woke = self._was_still_relaxed
            self._was_still_relaxed = False
            return False, just_woke

        still_elapsed = now - self._still_anchor_ts
        if still_elapsed >= self.stillness_timeout_sec:
            self._was_still_relaxed = True
            return True, False

        return False, False

    def _resolve_stable_class(self, probs: np.ndarray) -> int:
        """Apply light confirmation hysteresis to prevent 1-2 frame misdetection flickers."""
        proposed = int(np.argmax(probs))
        proposed_prob = float(probs[proposed])

        if proposed == self._stable_cls_idx:
            self._candidate_cls_idx = None
            self._candidate_streak = 0
            return self._stable_cls_idx

        # Strong dominance switches immediately for crisp responsiveness
        if proposed_prob >= 0.72:
            self._stable_cls_idx = proposed
            self._candidate_cls_idx = None
            self._candidate_streak = 0
            return self._stable_cls_idx

        if self._candidate_cls_idx == proposed:
            self._candidate_streak += 1
        else:
            self._candidate_cls_idx = proposed
            self._candidate_streak = 1

        required_frames = 2 if proposed_prob >= 0.52 else 3
        if self._candidate_streak >= required_frames:
            self._stable_cls_idx = proposed
            self._candidate_cls_idx = None
            self._candidate_streak = 0

        return self._stable_cls_idx

    def predict_no_person(self) -> AIPrediction:
        """Return safe Relaxed telemetry when no subject is currently visible in frame."""
        self._stable_cls_idx = 0
        self._candidate_cls_idx = None
        self._candidate_streak = 0
        self._still_anchor_angles = None
        self._still_anchor_ts = None
        self._was_still_relaxed = False
        self._ema_blended_form = None
        target_muscles = np.zeros(len(MUSCLE_GROUPS), dtype=np.float64)
        if self._ema_muscles is None:
            self._ema_muscles = target_muscles
        else:
            self._ema_muscles = 0.65 * self._ema_muscles

        return AIPrediction(
            exercise="Relaxed",
            confidence=1.0,
            class_probabilities={
                name: (1.0 if name == "Relaxed" else 0.0) for name in EXERCISE_CLASSES
            },
            is_relaxed=True,
            form_accuracy=None,
            form_accuracy_numeric=0.0,
            muscle_load={
                name: round(float(val), 1)
                for name, val in zip(MUSCLE_GROUPS, self._ema_muscles)
            },
            posture_regime="none",
            feasibility_gates={name: 0.0 for name in EXERCISE_CLASSES},
        )

    def _run_stages_from_probs(
        self,
        raw_probs: np.ndarray,
        kinematics: KinematicFeatures,
        side_fmap: Dict[str, float] | None = None,
        timestamp: float | None = None,
    ) -> AIPrediction:
        """Shared biomechanical gating, EMA smoothing, stillness guard, form & muscle inference."""
        x_vec = kinematics.vector.reshape(1, -1)

        # Stage 1b: Apply 2-category posture-regime & active-joint feasibility gating
        gated_probs, posture_regime, gate_map = apply_biomechanical_gating(
            raw_probs,
            kinematics.feature_map,
            side_fmap=side_fmap,
            horizontal_cues=kinematics.horizontal_cues,
        )

        # Post-processing 5-second stillness guard (keeps ML model weights untouched)
        is_still_relaxed, just_woke_up = self._update_stillness_guard(
            kinematics.feature_map, timestamp=timestamp
        )

        if self._ema_probs is None or just_woke_up:
            self._ema_probs = gated_probs.copy()
        else:
            self._ema_probs = (
                self.prob_alpha * gated_probs + (1.0 - self.prob_alpha) * self._ema_probs
            )
            self._ema_probs /= max(float(np.sum(self._ema_probs)), 1e-8)

        if is_still_relaxed:
            self._stable_cls_idx = 0
            self._candidate_cls_idx = None
            self._candidate_streak = 0
            cls_idx = 0
            detected_exercise = "Relaxed"
            display_probs = np.zeros(len(EXERCISE_CLASSES), dtype=np.float64)
            display_probs[0] = 1.0
            confidence = 1.0
        else:
            cls_idx = self._resolve_stable_class(self._ema_probs)
            detected_exercise = EXERCISE_CLASSES[cls_idx]
            display_probs = self._ema_probs
            confidence = float(display_probs[cls_idx])

        # Stage 2: Form Accuracy regression (0% - 100%)
        is_relaxed = detected_exercise == "Relaxed"
        if is_relaxed:
            form_accuracy: float | None = None
            form_numeric = 0.0
            form_norm_for_muscle = 0.0
            self._ema_form = None
            self._ema_blended_form = None
        else:
            ex_onehot = _encode_active_exercise_onehot(cls_idx)
            x_form = np.hstack([ex_onehot, x_vec])
            raw_form = float(np.clip(self._form_reg.predict(x_form)[0], 0.0, 100.0))
            if self._ema_form is None:
                self._ema_form = raw_form
            else:
                self._ema_form = (
                    self.form_alpha * raw_form + (1.0 - self.form_alpha) * self._ema_form
                )
            form_numeric = round(float(np.clip(self._ema_form, 0.0, 100.0)), 1)
            form_accuracy = form_numeric
            form_norm_for_muscle = form_numeric / 100.0

        # Stage 3: Multi-output target muscle load estimation (0% - 100% across 8 muscles)
        x_muscle = np.hstack([
            display_probs.reshape(1, -1),
            x_vec,
            np.array([[form_norm_for_muscle]], dtype=np.float64),
        ])
        raw_muscles = np.clip(self._muscle_reg.predict(x_muscle)[0], 0.0, 100.0)
        eff_alpha = 0.48 if is_relaxed else self.muscle_alpha
        if is_relaxed:
            # Ensure idle postural state smoothly settles near 0%
            raw_muscles = np.minimum(raw_muscles, 3.5)

        if self._ema_muscles is None:
            self._ema_muscles = raw_muscles.copy()
        else:
            self._ema_muscles = (
                eff_alpha * raw_muscles + (1.0 - eff_alpha) * self._ema_muscles
            )

        muscle_dict = {
            name: round(float(np.clip(val, 0.0, 100.0)), 1)
            for name, val in zip(MUSCLE_GROUPS, self._ema_muscles)
        }
        prob_dict = {
            name: round(float(prob), 4)
            for name, prob in zip(EXERCISE_CLASSES, display_probs)
        }

        return AIPrediction(
            exercise=detected_exercise,
            confidence=round(confidence, 4),
            class_probabilities=prob_dict,
            is_relaxed=is_relaxed,
            form_accuracy=form_accuracy,
            form_accuracy_numeric=form_numeric,
            muscle_load=muscle_dict,
            posture_regime=posture_regime,
            feasibility_gates=gate_map,
        )

    def blend_form_with_similarity(
        self,
        pred: AIPrediction,
        similarity_rate: float | None,
        similarity_weight: float = 0.38,
    ) -> AIPrediction:
        """Fuse ML-predicted Form Accuracy with live Optimal-Skeleton Similarity Rate.

        Keeps the ML regressor's biomechanical fault detection (valgus, symmetry, smoothness)
        while anchoring Form Accuracy consistently to the full-body optimal skeleton alignment.
        Leaves `Relaxed` unchanged (`form_accuracy = None`).
        """
        if pred.is_relaxed or pred.form_accuracy is None:
            self._ema_blended_form = None
            return pred
        if similarity_rate is None:
            return pred

        w_sim = float(np.clip(similarity_weight, 0.0, 0.70))
        sim_clamped = float(np.clip(similarity_rate, 0.0, 100.0))
        combined = (1.0 - w_sim) * float(pred.form_accuracy) + w_sim * sim_clamped

        # Prevent implausible divergence (e.g., Form 96% while skeleton alignment is genuinely poor)
        max_consistent = min(100.0, sim_clamped + 18.0)
        combined = min(combined, max_consistent)

        if self._ema_blended_form is None:
            self._ema_blended_form = combined
        else:
            self._ema_blended_form = (
                self.form_alpha * combined + (1.0 - self.form_alpha) * self._ema_blended_form
            )

        final_form = round(float(np.clip(self._ema_blended_form, 0.0, 100.0)), 1)
        pred.form_accuracy = final_form
        pred.form_accuracy_numeric = final_form
        return pred

    def analyze(
        self,
        kinematics: KinematicFeatures,
        timestamp: float | None = None,
    ) -> AIPrediction:
        """Run single-view 3-stage ML inference on a kinematic feature vector."""
        raw_probs = self._clf.predict_proba(kinematics.vector.reshape(1, -1))[0]
        return self._run_stages_from_probs(raw_probs, kinematics, timestamp=timestamp)

    def analyze_multiview(
        self,
        fusion: MultiViewFusionResult,
        timestamp: float | None = None,
    ) -> AIPrediction:
        """Run multi-view soft-voting AI classification + fused form & muscle load inference.

        When both Front View and Side View landmarks are available, combines three calibrated
        probability distributions via certainty- and quality-weighted soft voting:
          - Fused frontal+sagittal kinematic vector (50% base weight)
          - Side sagittal view classifier vote (30% base weight * quality * certainty)
          - Front symmetry/valgus view classifier vote (20% base weight * quality * certainty)
        Falls back seamlessly to single-view inference when only one camera sees the user.
        """
        if fusion.fused is None:
            return self.predict_no_person()

        if (
            fusion.mode == "dual_fusion"
            and fusion.front is not None
            and fusion.side is not None
        ):
            # Single batched predict_proba across (fused, front, side) avoids 3x sklearn overhead
            x_batch = np.vstack([
                fusion.fused.vector,
                fusion.front.vector,
                fusion.side.vector,
            ])
            probs_batch = self._clf.predict_proba(x_batch)
            p_fused, p_front, p_side = probs_batch[0], probs_batch[1], probs_batch[2]

            cert_front = 0.45 + 0.55 * float(np.max(p_front))
            cert_side = 0.45 + 0.55 * float(np.max(p_side))

            # Prioritize Side View (mobile camera) whenever the user is lying down OR actively
            # flexing/moving their legs (Squat depth & sitting vs. lying are clearest from the side;
            # Front laptop view assists with symmetry/valgus).
            side_fmap = fusion.side.feature_map
            _, side_regime, _ = compute_biomechanical_feasibility_gates(side_fmap)
            side_legs_moving = (
                float(side_fmap.get("mean_knee_angle", 175.0)) < 152.0
                or float(side_fmap.get("knee_rom_window", 0.0)) >= 14.0
            )

            if side_regime == "horizontal":
                w_fused = 0.54
                w_side = 0.42 * max(0.25, fusion.side_quality) * cert_side
                w_front = 0.04 * max(0.25, fusion.front_quality) * cert_front
            elif side_legs_moving:
                w_fused = 0.52
                w_side = 0.38 * max(0.25, fusion.side_quality) * cert_side
                w_front = 0.10 * max(0.25, fusion.front_quality) * cert_front
            else:
                w_fused = 0.50
                w_side = 0.32 * max(0.25, fusion.side_quality) * cert_side
                w_front = 0.18 * max(0.25, fusion.front_quality) * cert_front

            w_total = max(w_fused + w_side + w_front, 1e-6)
            soft_voted_probs = (w_fused * p_fused + w_side * p_side + w_front * p_front) / w_total
            return self._run_stages_from_probs(
                soft_voted_probs,
                fusion.fused,
                side_fmap=fusion.side.feature_map,
                timestamp=timestamp,
            )

        raw_probs = self._clf.predict_proba(fusion.fused.vector.reshape(1, -1))[0]
        side_fmap = fusion.side.feature_map if fusion.side is not None else None
        return self._run_stages_from_probs(
            raw_probs, fusion.fused, side_fmap=side_fmap, timestamp=timestamp
        )
