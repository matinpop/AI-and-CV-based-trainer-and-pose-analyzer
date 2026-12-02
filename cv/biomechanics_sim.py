"""3D biomechanical forward-kinematics pose synthesizer.

Provides anatomically accurate 33-landmark pose trajectories across `Relaxed`,
`Squat`, `Push-up`, and `Bicep Curl` (spanning optimal form and realistic
biomechanical compensations across frontal, oblique, and sagittal camera views).

Used for:
1. Generating reproducible, physically consistent pose-feature training data
   for the scikit-learn models in `ai/models.py`.
2. Providing a live fallback skeletal video feed in `cv/pose_tracker.py` when
   running in headless environments without a physical `/dev/video0` webcam.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np

from cv.kinematics import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_FOOT_INDEX,
    LEFT_HEEL,
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    PoseKeypoint,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_FOOT_INDEX,
    RIGHT_HEEL,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)


@dataclass
class PoseSynthesisParams:
    """Biomechanical posture and camera parameters for a single pose frame."""

    exercise: str = "Relaxed"       # "Relaxed" | "Squat" | "Push-up" | "Bicep Curl" | "Shoulder Press" | "Chest Press"
    phase: float = 0.0              # 0.0 = START (extended), 1.0 = PEAK (flexed)
    camera_yaw_deg: float = 28.0    # 0 = frontal, 90 = side profile
    # Anthropometric scale
    scale: float = 1.0
    # Form deviation parameters (0.0 = textbook optimal biomechanics)
    trunk_lean_excess_deg: float = 0.0
    knee_valgus_amount: float = 0.0
    hip_sag_amount: float = 0.0     # Positive = lumbar sag/arch, negative = hip pike
    shoulder_swing_deg: float = 0.0 # Forward arm swing (Curl) or excessive elbow flare (Chest Press)
    bilateral_asymmetry_deg: float = 0.0
    bent_knees: bool = True         # Chest Press lower-body stance (feet planted vs legs extended)
    landmark_noise_std: float = 0.0025


def synthesize_33_landmarks(
    params: PoseSynthesisParams,
    rng: np.random.Generator | None = None,
) -> Dict[int, PoseKeypoint]:
    """Synthesize all MediaPipe Pose landmarks using 3D forward kinematics."""
    s = params.scale
    p = float(np.clip(params.phase, 0.0, 1.0))

    # Standard normalized human segment lengths
    l_shank = 0.185 * s
    l_thigh = 0.195 * s
    l_torso = 0.235 * s
    l_upper_arm = 0.138 * s
    l_forearm = 0.128 * s
    w_hip = 0.056 * s
    w_shoulder = 0.084 * s

    # 3D local coordinates: +X = athlete left, +Y = up from floor, +Z = athlete forward
    pts_3d: Dict[int, np.ndarray] = {}

    ex = params.exercise
    asym = math.radians(params.bilateral_asymmetry_deg)

    if ex in ("Relaxed", "Squat", "Bicep Curl", "Shoulder Press"):
        stance_w = w_hip * (1.28 if ex == "Squat" else 1.08)
        ankle_y = 0.0

        pts_3d[LEFT_ANKLE] = np.array([+stance_w, ankle_y, 0.0])
        pts_3d[RIGHT_ANKLE] = np.array([-stance_w, ankle_y, 0.0])

        if ex == "Squat":
            target_knee_deg = 174.0 - p * 86.0  # 174 deg -> 88 deg
            l_knee_rad = math.radians(target_knee_deg)
            r_knee_rad = math.radians(target_knee_deg + params.bilateral_asymmetry_deg)
            shin_rad = math.radians(3.0 + 21.0 * p)

            knee_out_x = stance_w * (1.10 - 0.55 * params.knee_valgus_amount * p)
            l_kn_y = ankle_y + l_shank * math.cos(shin_rad)
            l_kn_z = l_shank * math.sin(shin_rad)
            r_kn_y = ankle_y + l_shank * math.cos(shin_rad)
            r_kn_z = l_shank * math.sin(shin_rad)

            pts_3d[LEFT_KNEE] = np.array([+knee_out_x, l_kn_y, l_kn_z])
            pts_3d[RIGHT_KNEE] = np.array([-knee_out_x, r_kn_y, r_kn_z])

            l_thigh_rad = math.pi - l_knee_rad - shin_rad
            r_thigh_rad = math.pi - r_knee_rad - shin_rad

            pts_3d[LEFT_HIP] = np.array([
                +w_hip,
                l_kn_y + l_thigh * math.cos(l_thigh_rad),
                l_kn_z - l_thigh * math.sin(l_thigh_rad),
            ])
            pts_3d[RIGHT_HIP] = np.array([
                -w_hip,
                r_kn_y + l_thigh * math.cos(r_thigh_rad),
                r_kn_z - l_thigh * math.sin(r_thigh_rad),
            ])

            torso_lean_rad = math.radians(4.0 + (20.0 + params.trunk_lean_excess_deg) * p)
        else:
            # Upright lower body for Relaxed and Bicep Curl
            shin_rad = math.radians(2.5)
            thigh_rad = math.radians(2.5)
            kn_y = ankle_y + l_shank * math.cos(shin_rad)
            kn_z = l_shank * math.sin(shin_rad)
            hp_y = kn_y + l_thigh * math.cos(thigh_rad)
            hp_z = kn_z - l_thigh * math.sin(thigh_rad)

            pts_3d[LEFT_KNEE] = np.array([+stance_w * 0.96, kn_y, kn_z])
            pts_3d[RIGHT_KNEE] = np.array([-stance_w * 0.96, kn_y, kn_z])
            pts_3d[LEFT_HIP] = np.array([+w_hip, hp_y, hp_z])
            pts_3d[RIGHT_HIP] = np.array([-w_hip, hp_y, hp_z])

            if ex in ("Bicep Curl", "Shoulder Press"):
                # Positive trunk_lean_excess_deg represents backward lumbar cheat lean/arch
                torso_lean_rad = math.radians(2.5 - params.trunk_lean_excess_deg * (0.35 + 0.65 * (1.0 - p if ex == "Shoulder Press" else p)))
            else:
                torso_lean_rad = math.radians(2.5 + params.trunk_lean_excess_deg)

        mid_hip_3d = 0.5 * (pts_3d[LEFT_HIP] + pts_3d[RIGHT_HIP])
        sh_center = mid_hip_3d + np.array([
            0.0,
            l_torso * math.cos(torso_lean_rad),
            l_torso * math.sin(torso_lean_rad),
        ])
        pts_3d[LEFT_SHOULDER] = sh_center + np.array([+w_shoulder, 0.0, 0.0])
        pts_3d[RIGHT_SHOULDER] = sh_center + np.array([-w_shoulder, 0.0, 0.0])
        pts_3d[NOSE] = sh_center + np.array([
            0.0,
            0.105 * s * math.cos(torso_lean_rad * 0.5),
            0.105 * s * math.sin(torso_lean_rad * 0.5) + 0.025 * s,
        ])

        # Upper-extremity placement
        if ex == "Shoulder Press":
            # Standing Overhead Press: stationary upright body, hands press vertically overhead
            # p=0.0 -> extended top overhead lockout, p=1.0 -> flexed rack position near shoulders/ears
            for side_sign, sh_idx, el_idx, wr_idx, hd_idx, asym_deg in (
                (+1.0, LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, 0.0),
                (-1.0, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX, params.bilateral_asymmetry_deg),
            ):
                sh_pt = pts_3d[sh_idx]
                p_side = float(np.clip(p + (asym_deg / 90.0) * 0.25, 0.0, 1.0))
                # Upper arm sweeps from steep overhead (164 deg from downward) to scapular rack (82 deg)
                elev = math.radians(164.0 - p_side * 82.0)
                # Mostly lateral in coronal plane + slight anterior scapular angle (30 deg)
                upper_dir = np.array([
                    side_sign * math.sin(elev) * 0.86,
                    -math.cos(elev),
                    math.sin(elev) * 0.51,
                ])
                upper_dir /= max(float(np.linalg.norm(upper_dir)), 1e-6)
                el_pt = sh_pt + l_upper_arm * upper_dir

                # Forearm stays nearly vertical upward throughout the press
                forearm_inward = -side_sign * (0.12 * (1.0 - p_side) - 0.05 * p_side)
                forearm_fwd = 0.06 + 0.14 * p_side + math.radians(params.shoulder_swing_deg) * 0.18
                forearm_dir = np.array([forearm_inward, 1.0, forearm_fwd])
                forearm_dir /= max(float(np.linalg.norm(forearm_dir)), 1e-6)
                wr_pt = el_pt + l_forearm * forearm_dir

                pts_3d[el_idx] = el_pt
                pts_3d[wr_idx] = wr_pt
                pts_3d[hd_idx] = wr_pt + 0.18 * (wr_pt - el_pt)
        else:
            if ex == "Relaxed":
                sh_flex = math.radians(4.0)
                el_flex_l = math.radians(10.0)
                el_flex_r = math.radians(10.0) + asym * 0.5
                arm_flare = 0.015 * s
            elif ex == "Squat":
                # Counterbalance arms raised smoothly in front of torso during descent
                sh_flex = math.radians(8.0 + 54.0 * p)
                el_flex_l = math.radians(18.0 + 58.0 * p)
                el_flex_r = el_flex_l
                arm_flare = 0.012 * s
            else:  # Bicep Curl
                sh_flex = math.radians(5.0 + params.shoulder_swing_deg * (0.25 + 0.75 * p))
                target_elbow_deg = 166.0 - p * 120.0  # 166 deg -> 46 deg
                el_flex_l = math.radians(180.0 - target_elbow_deg)
                el_flex_r = math.radians(180.0 - (target_elbow_deg + params.bilateral_asymmetry_deg))
                arm_flare = 0.018 * s

            for side_sign, sh_idx, el_idx, wr_idx, hd_idx, el_flex in (
                (+1.0, LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, el_flex_l),
                (-1.0, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX, el_flex_r),
            ):
                sh_pt = pts_3d[sh_idx]
                el_pt = sh_pt + np.array([
                    side_sign * arm_flare,
                    -l_upper_arm * math.cos(sh_flex),
                    +l_upper_arm * math.sin(sh_flex),
                ])
                forearm_pitch = sh_flex + el_flex
                wr_pt = el_pt + np.array([
                    -side_sign * 0.006 * s,
                    -l_forearm * math.cos(forearm_pitch),
                    +l_forearm * math.sin(forearm_pitch),
                ])
                pts_3d[el_idx] = el_pt
                pts_3d[wr_idx] = wr_pt
                pts_3d[hd_idx] = wr_pt + 0.18 * (wr_pt - el_pt)

        # Feet landmarks
        for side_sign, an_idx, hl_idx, ft_idx in (
            (+1.0, LEFT_ANKLE, LEFT_HEEL, LEFT_FOOT_INDEX),
            (-1.0, RIGHT_ANKLE, RIGHT_HEEL, RIGHT_FOOT_INDEX),
        ):
            an_pt = pts_3d[an_idx]
            pts_3d[hl_idx] = an_pt + np.array([0.0, -0.02 * s, -0.03 * s])
            pts_3d[ft_idx] = an_pt + np.array([side_sign * 0.015 * s, -0.02 * s, +0.075 * s])

    elif ex == "Chest Press":
        # Supine Chest Press (bench or floor): stationary horizontal body, arms press UP & DOWN above chest
        bench_y = 0.16 * s if params.bent_knees else 0.03 * s
        hip_z = -0.04 * s
        sh_z = hip_z + l_torso

        # Stationary torso lying flat on back (slight lumbar arch perturbation for compensatory form)
        arch_y = abs(params.hip_sag_amount) * s * 0.75
        sh_mid = np.array([0.0, bench_y + 0.03 * s, sh_z])
        hip_mid = np.array([0.0, bench_y + 0.03 * s + arch_y, hip_z])

        pts_3d[LEFT_SHOULDER] = sh_mid + np.array([+w_shoulder, 0.0, 0.0])
        pts_3d[RIGHT_SHOULDER] = sh_mid + np.array([-w_shoulder, 0.0, 0.0])
        pts_3d[LEFT_HIP] = hip_mid + np.array([+w_hip, 0.0, 0.0])
        pts_3d[RIGHT_HIP] = hip_mid + np.array([-w_hip, 0.0, 0.0])

        # Stationary lower body: either feet planted on floor/bench (bent knees) or extended on floor
        if params.bent_knees:
            knee_y = bench_y + 0.04 * s
            knee_z = hip_z - l_thigh * 0.94
            ankle_y = 0.01 * s
            ankle_z = knee_z - 0.045 * s
        else:
            knee_y = bench_y + 0.025 * s
            knee_z = hip_z - l_thigh * 0.99
            ankle_y = bench_y + 0.02 * s
            ankle_z = knee_z - l_shank * 0.99

        pts_3d[LEFT_KNEE] = np.array([+w_hip * 1.05, knee_y, knee_z])
        pts_3d[RIGHT_KNEE] = np.array([-w_hip * 1.05, knee_y, knee_z])
        pts_3d[LEFT_ANKLE] = np.array([+w_hip * 1.08, ankle_y, ankle_z])
        pts_3d[RIGHT_ANKLE] = np.array([-w_hip * 1.08, ankle_y, ankle_z])

        # Head resting flat on bench/mat
        pts_3d[NOSE] = sh_mid + np.array([0.0, +0.055 * s, +0.105 * s])

        # Wrists press straight UP (+Y) from chest (p=1.0) to full vertical lockout (p=0.0)
        wr_top_y = sh_mid[1] + (l_upper_arm + l_forearm) * 0.985
        wr_bot_y = sh_mid[1] + 0.110 * s
        flare_factor = float(np.clip(params.shoulder_swing_deg / 45.0, 0.0, 1.0))

        for side_sign, sh_idx, el_idx, wr_idx, hd_idx, asym_deg in (
            (+1.0, LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, 0.0),
            (-1.0, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX, params.bilateral_asymmetry_deg),
        ):
            sh_pt = pts_3d[sh_idx]
            p_side = float(np.clip(p + (asym_deg / 90.0) * 0.22, 0.0, 1.0))
            wr_y = wr_top_y - p_side * (wr_top_y - wr_bot_y)
            wr_x = side_sign * (w_shoulder * (1.02 + 0.28 * p_side))
            wr_z = sh_z - 0.03 * s * p_side
            wr_pt = np.array([wr_x, wr_y, wr_z])

            # Analytical two-segment IK for elbow moving down/outward cleanly
            vec = wr_pt - sh_pt
            dist = float(np.linalg.norm(vec))
            max_reach = (l_upper_arm + l_forearm) * 0.992
            if dist > max_reach:
                vec = vec * (max_reach / dist)
                dist = max_reach
            cos_alpha = np.clip(
                (l_upper_arm**2 + dist**2 - l_forearm**2) / max(2.0 * l_upper_arm * dist, 1e-6),
                -1.0,
                1.0,
            )
            sin_alpha = math.sqrt(max(0.0, 1.0 - float(cos_alpha) ** 2))
            u_axis = vec / max(dist, 1e-6)
            # Optimal press tucks elbows ~45 deg caudally (-Z); bad flare pushes them wide laterally
            bend_dir = np.array([
                side_sign * (0.68 + 0.30 * flare_factor),
                -0.25,
                -(0.68 - 0.42 * flare_factor),
            ])
            bend_dir = bend_dir - np.dot(bend_dir, u_axis) * u_axis
            bend_norm = float(np.linalg.norm(bend_dir))
            if bend_norm > 1e-6:
                bend_dir = bend_dir / bend_norm
            el_pt = sh_pt + u_axis * (l_upper_arm * float(cos_alpha)) + bend_dir * (l_upper_arm * sin_alpha)

            pts_3d[el_idx] = el_pt
            pts_3d[wr_idx] = wr_pt
            pts_3d[hd_idx] = wr_pt + np.array([0.0, +0.035 * s, 0.0])

        for side_sign, an_idx, hl_idx, ft_idx in (
            (+1.0, LEFT_ANKLE, LEFT_HEEL, LEFT_FOOT_INDEX),
            (-1.0, RIGHT_ANKLE, RIGHT_HEEL, RIGHT_FOOT_INDEX),
        ):
            an_pt = pts_3d[an_idx]
            pts_3d[hl_idx] = an_pt + np.array([0.0, -0.015 * s, +0.025 * s])
            pts_3d[ft_idx] = an_pt + np.array([side_sign * 0.01 * s, +0.015 * s, -0.065 * s])

    else:
        # Push-up horizontal prone plank mechanics (+Z = headward/forward along floor)
        ankle_z = -0.31 * s
        wrist_z = +0.21 * s
        floor_y = 0.0

        pts_3d[LEFT_ANKLE] = np.array([+w_hip, floor_y + 0.03 * s, ankle_z])
        pts_3d[RIGHT_ANKLE] = np.array([-w_hip, floor_y + 0.03 * s, ankle_z])
        pts_3d[LEFT_WRIST] = np.array([+w_shoulder * 1.12, floor_y, wrist_z])
        pts_3d[RIGHT_WRIST] = np.array([-w_shoulder * 1.12, floor_y, wrist_z])

        # Shoulder height descends from extended plank (~0.26*s) to bottom (~0.10*s)
        sh_top_y = (l_upper_arm + l_forearm) * 0.965
        sh_bot_y = 0.095 * s
        sh_y = sh_top_y - p * (sh_top_y - sh_bot_y)
        sh_z = wrist_z + 0.025 * s * p

        pts_3d[LEFT_SHOULDER] = np.array([+w_shoulder, sh_y, sh_z])
        pts_3d[RIGHT_SHOULDER] = np.array([-w_shoulder, sh_y, sh_z])

        # Plank line from ankle to shoulder, perturbed by hip sag or pike
        ankle_mid = 0.5 * (pts_3d[LEFT_ANKLE] + pts_3d[RIGHT_ANKLE])
        sh_mid = 0.5 * (pts_3d[LEFT_SHOULDER] + pts_3d[RIGHT_SHOULDER])

        hip_frac = 0.54  # Hip position between ankles (0) and shoulders (1)
        ideal_hip = ankle_mid + hip_frac * (sh_mid - ankle_mid)
        hip_sag_y = -params.hip_sag_amount * s * (0.55 + 0.45 * p)
        hip_mid = ideal_hip + np.array([0.0, hip_sag_y, 0.0])

        pts_3d[LEFT_HIP] = hip_mid + np.array([+w_hip, 0.0, 0.0])
        pts_3d[RIGHT_HIP] = hip_mid + np.array([-w_hip, 0.0, 0.0])

        knee_mid = 0.5 * (ankle_mid + hip_mid) + np.array([0.0, 0.35 * hip_sag_y, 0.0])
        pts_3d[LEFT_KNEE] = knee_mid + np.array([+w_hip * 0.98, 0.0, 0.0])
        pts_3d[RIGHT_KNEE] = knee_mid + np.array([-w_hip * 0.98, 0.0, 0.0])

        # Solve elbow position via two-segment IK in (Y, Z, X-flare) so limb lengths stay exact
        for side_sign, sh_idx, el_idx, wr_idx, hd_idx, asym_offset in (
            (+1.0, LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, 0.0),
            (-1.0, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX, asym * 0.04),
        ):
            sh_pt = pts_3d[sh_idx]
            wr_pt = pts_3d[wr_idx]
            vec = wr_pt - sh_pt
            dist = float(np.linalg.norm(vec))
            max_reach = (l_upper_arm + l_forearm) * 0.992
            if dist > max_reach:
                vec = vec * (max_reach / dist)
                dist = max_reach
            # Law of cosines for elbow offset backward (-Z) and slightly lateral
            cos_alpha = np.clip(
                (l_upper_arm**2 + dist**2 - l_forearm**2) / max(2.0 * l_upper_arm * dist, 1e-6),
                -1.0,
                1.0,
            )
            sin_alpha = math.sqrt(max(0.0, 1.0 - float(cos_alpha) ** 2))
            u_axis = vec / max(dist, 1e-6)
            # Elbow bends caudally (-Z) and slightly outward (+side_sign * X)
            bend_dir = np.array([side_sign * (0.42 + asym_offset), 0.18, -0.89])
            bend_dir = bend_dir - np.dot(bend_dir, u_axis) * u_axis
            bend_norm = float(np.linalg.norm(bend_dir))
            if bend_norm > 1e-6:
                bend_dir = bend_dir / bend_norm
            el_pt = sh_pt + u_axis * (l_upper_arm * float(cos_alpha)) + bend_dir * (l_upper_arm * sin_alpha)
            pts_3d[el_idx] = el_pt
            pts_3d[hd_idx] = wr_pt + np.array([0.0, 0.0, +0.04 * s])

        plank_unit = (sh_mid - ankle_mid) / max(float(np.linalg.norm(sh_mid - ankle_mid)), 1e-5)
        pts_3d[NOSE] = sh_mid + plank_unit * (0.105 * s) + np.array([0.0, -0.015 * s, 0.0])

        for side_sign, an_idx, hl_idx, ft_idx in (
            (+1.0, LEFT_ANKLE, LEFT_HEEL, LEFT_FOOT_INDEX),
            (-1.0, RIGHT_ANKLE, RIGHT_HEEL, RIGHT_FOOT_INDEX),
        ):
            an_pt = pts_3d[an_idx]
            pts_3d[hl_idx] = an_pt + np.array([0.0, +0.035 * s, -0.03 * s])
            pts_3d[ft_idx] = an_pt + np.array([0.0, -0.03 * s, +0.02 * s])

    # Project 3D coordinates into normalized MediaPipe camera space
    yaw = math.radians(params.camera_yaw_deg)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)

    # Center horizontally and anchor floor nicely inside viewport (extra headroom for Overhead Press)
    if ex in ("Push-up", "Chest Press"):
        floor_screen_y = 0.80
        aspect_y_scale = 1.24
    elif ex == "Shoulder Press":
        floor_screen_y = 0.91
        aspect_y_scale = 0.96
    else:
        floor_screen_y = 0.85
        aspect_y_scale = 1.24

    landmarks: Dict[int, PoseKeypoint] = {}
    for idx in range(33):
        if idx in pts_3d:
            p3 = pts_3d[idx]
        else:
            # Populate minor facial/finger landmarks around nose/wrists for full 33-point completeness
            if idx <= 10:
                p3 = pts_3d[NOSE] + np.array([(idx - 5) * 0.004 * s, 0.01 * s, -0.01 * s])
            elif idx in (17, 21):
                p3 = pts_3d[LEFT_INDEX]
            else:
                p3 = pts_3d[RIGHT_INDEX]

        x_cam = p3[0] * cos_y + p3[2] * sin_y
        z_cam = -p3[0] * sin_y + p3[2] * cos_y

        nx = 0.50 + x_cam
        ny = floor_screen_y - p3[1] * aspect_y_scale
        nz = -z_cam  # MediaPipe z < 0 is closer to camera

        if rng is not None and params.landmark_noise_std > 0.0:
            nx += float(rng.normal(0.0, params.landmark_noise_std))
            ny += float(rng.normal(0.0, params.landmark_noise_std))
            nz += float(rng.normal(0.0, params.landmark_noise_std * 1.4))

        # Side-view self-occlusion visibility realism
        vis = 0.96
        if abs(sin_y) > 0.72:
            # Far-side joints have lower visibility in near-90-deg profile view
            is_left = idx in (11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)
            is_right = idx in (12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32)
            if (sin_y > 0 and is_right) or (sin_y < 0 and is_left):
                vis = 0.62

        landmarks[idx] = PoseKeypoint(
            index=idx,
            x=float(np.clip(nx, 0.02, 0.98)),
            y=float(np.clip(ny, 0.02, 0.98)),
            z=float(nz),
            visibility=vis,
        )

    return landmarks
