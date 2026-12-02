"""Hysteresis state machine for clean, debounce-protected exercise repetition counting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class ExerciseHysteresisSpec:
    """Biomechanical angle thresholds defining START -> PEAK -> START rep cycles."""

    primary_angle_key: str
    start_threshold_deg: float  # Angle >= this means extended START posture
    peak_threshold_deg: float   # Angle <= this means flexed PEAK contraction/depth
    min_dwell_frames: int = 1
    min_rep_interval_sec: float = 0.50


EXERCISE_SPECS: Dict[str, ExerciseHysteresisSpec] = {
    "Squat": ExerciseHysteresisSpec(
        primary_angle_key="mean_knee",
        start_threshold_deg=146.0,
        peak_threshold_deg=125.0,
        min_dwell_frames=1,
        min_rep_interval_sec=0.50,
    ),
    "Push-up": ExerciseHysteresisSpec(
        primary_angle_key="mean_elbow",
        start_threshold_deg=136.0,
        peak_threshold_deg=114.0,
        min_dwell_frames=1,
        min_rep_interval_sec=0.50,
    ),
    "Bicep Curl": ExerciseHysteresisSpec(
        primary_angle_key="mean_elbow",
        start_threshold_deg=130.0,
        peak_threshold_deg=96.0,
        min_dwell_frames=1,
        min_rep_interval_sec=0.45,
    ),
    "Shoulder Press": ExerciseHysteresisSpec(
        primary_angle_key="mean_elbow",
        start_threshold_deg=132.0,
        peak_threshold_deg=114.0,
        min_dwell_frames=1,
        min_rep_interval_sec=0.50,
    ),
    "Chest Press": ExerciseHysteresisSpec(
        primary_angle_key="mean_elbow",
        start_threshold_deg=130.0,
        peak_threshold_deg=108.0,
        min_dwell_frames=1,
        min_rep_interval_sec=0.50,
    ),
}


@dataclass
class PerExerciseState:
    """Internal state for a single exercise's hysteresis cycle."""

    stage: str = "UNPRIMED"  # "UNPRIMED" | "START" | "PEAK"
    reps: int = 0
    dwell_frames: int = 0
    last_rep_timestamp: float = -10.0
    last_peak_timestamp: float = -10.0


@dataclass
class RepCounterSnapshot:
    """Current repetition count, phase, and cumulative completed-set totals."""

    displayed_reps: int
    stage: str
    active_exercise: str
    counts_by_exercise: Dict[str, int] = field(default_factory=dict)
    session_totals: Dict[str, int] = field(default_factory=dict)
    session_sets: Dict[str, int] = field(default_factory=dict)


class RepetitionCounter:
    """Tracks clean START -> PEAK -> START exercise repetitions with hysteresis.

    Handles real-world workout transitions smoothly:
    - Completes an in-progress `PEAK -> START` rep even if the classifier returns to
      `Relaxed` at top lockout (so performing even 1 single rep counts immediately).
    - Requires 4 consecutive frames of a different exercise (or a full rest break)
      before switching sets, preventing brief 1-2 frame misdetections from zeroing reps.
    - Commits each finished set's repetition count into persistent `session_totals`
      and `session_sets` exactly once when the set concludes (by rest or exercise switch).
    """

    def __init__(self, rest_reset_seconds: float = 3.5) -> None:
        self.rest_reset_seconds = rest_reset_seconds
        self._states: Dict[str, PerExerciseState] = {
            name: PerExerciseState(stage="UNPRIMED") for name in EXERCISE_SPECS
        }
        self._session_totals: Dict[str, int] = {name: 0 for name in EXERCISE_SPECS}
        self._session_sets: Dict[str, int] = {name: 0 for name in EXERCISE_SPECS}
        self._current_set_exercise: str | None = None
        self._current_set_committed: bool = False
        self._displayed_reps: int = 0
        self._relaxed_since: float | None = None
        self._set_concluded_by_rest: bool = False
        self._switch_candidate: str | None = None
        self._switch_streak: int = 0

    def reset(self) -> None:
        """Reset all exercise counters, phase states, and cumulative session totals."""
        for name in self._states:
            self._states[name] = PerExerciseState(stage="UNPRIMED")
            self._session_totals[name] = 0
            self._session_sets[name] = 0
        self._current_set_exercise = None
        self._current_set_committed = False
        self._displayed_reps = 0
        self._relaxed_since = None
        self._set_concluded_by_rest = False
        self._switch_candidate = None
        self._switch_streak = 0

    def _commit_current_set(self) -> None:
        """Add finished set reps to cumulative session totals exactly once."""
        ex = self._current_set_exercise
        if ex is None or ex not in EXERCISE_SPECS or self._current_set_committed:
            return
        reps = self._states[ex].reps
        if reps > 0:
            self._session_totals[ex] += reps
            self._session_sets[ex] += 1
        self._current_set_committed = True

    def _try_complete_peak_on_relax(
        self,
        joint_angles: Dict[str, float],
        timestamp: float,
    ) -> None:
        """Finish an in-progress rep if user returned to extended START while entering Relaxed."""
        ex = self._current_set_exercise
        if ex is None or ex not in EXERCISE_SPECS or not joint_angles:
            return
        state = self._states[ex]
        if state.stage != "PEAK":
            return
        if (timestamp - state.last_peak_timestamp) > 2.5:
            return
        spec = EXERCISE_SPECS[ex]
        if spec.primary_angle_key not in joint_angles:
            return
        angle = float(joint_angles[spec.primary_angle_key])
        if angle >= spec.start_threshold_deg:
            if (timestamp - state.last_rep_timestamp) >= spec.min_rep_interval_sec:
                state.reps += 1
                state.last_rep_timestamp = timestamp
                self._displayed_reps = state.reps
            state.stage = "START"
            state.dwell_frames = 0

    def update(
        self,
        detected_exercise: str,
        joint_angles: Dict[str, float],
        timestamp: float,
    ) -> RepCounterSnapshot:
        """Advance hysteresis state machine for the active exercise."""
        if detected_exercise == "Relaxed" or detected_exercise not in EXERCISE_SPECS:
            # If user just finished extending out of PEAK into Relaxed, credit that completed rep!
            self._try_complete_peak_on_relax(joint_angles, timestamp)
            self._switch_candidate = None
            self._switch_streak = 0

            if self._relaxed_since is None:
                self._relaxed_since = timestamp
            elif (timestamp - self._relaxed_since) >= self.rest_reset_seconds:
                if not self._set_concluded_by_rest:
                    self._commit_current_set()
                    if self._current_set_exercise in self._states:
                        self._states[self._current_set_exercise].reps = 0
                    self._displayed_reps = 0
                self._set_concluded_by_rest = True

            return RepCounterSnapshot(
                displayed_reps=self._displayed_reps,
                stage="IDLE",
                active_exercise="Relaxed",
                counts_by_exercise={k: v.reps for k, v in self._states.items()},
                session_totals=dict(self._session_totals),
                session_sets=dict(self._session_sets),
            )

        # Active exercise detected
        self._relaxed_since = None

        # Start a fresh set cleanly when first starting, resuming after full rest, or switching after 4 stable frames
        if self._current_set_exercise is None or self._set_concluded_by_rest:
            self._commit_current_set()
            self._current_set_exercise = detected_exercise
            self._current_set_committed = False
            self._set_concluded_by_rest = False
            self._switch_candidate = None
            self._switch_streak = 0
            self._states[detected_exercise] = PerExerciseState(stage="UNPRIMED", reps=0)
        elif self._current_set_exercise != detected_exercise:
            if self._switch_candidate == detected_exercise:
                self._switch_streak += 1
            else:
                self._switch_candidate = detected_exercise
                self._switch_streak = 1

            if self._switch_streak >= 4:
                self._commit_current_set()
                self._current_set_exercise = detected_exercise
                self._current_set_committed = False
                self._switch_candidate = None
                self._switch_streak = 0
                self._states[detected_exercise] = PerExerciseState(stage="UNPRIMED", reps=0)
            else:
                # Ignore transient 1-3 frame exercise flicker without losing current set count
                active_ex = self._current_set_exercise
                return RepCounterSnapshot(
                    displayed_reps=self._displayed_reps,
                    stage=self._states[active_ex].stage,
                    active_exercise=active_ex,
                    counts_by_exercise={k: v.reps for k, v in self._states.items()},
                    session_totals=dict(self._session_totals),
                    session_sets=dict(self._session_sets),
                )
        else:
            self._switch_candidate = None
            self._switch_streak = 0

        spec = EXERCISE_SPECS[detected_exercise]
        state = self._states[detected_exercise]
        angle = float(joint_angles.get(spec.primary_angle_key, 180.0))

        if state.stage == "UNPRIMED":
            if angle <= spec.peak_threshold_deg:
                # User entered mid-rep / flexed; prime directly into PEAK so extending completes rep 1
                state.dwell_frames += 1
                if state.dwell_frames >= spec.min_dwell_frames:
                    state.stage = "PEAK"
                    state.last_peak_timestamp = timestamp
                    state.dwell_frames = 0
            elif angle >= spec.start_threshold_deg:
                state.dwell_frames += 1
                if state.dwell_frames >= spec.min_dwell_frames:
                    state.stage = "START"
                    state.dwell_frames = 0
            else:
                state.dwell_frames = 0

        elif state.stage == "START":
            if angle <= spec.peak_threshold_deg:
                state.dwell_frames += 1
                if state.dwell_frames >= spec.min_dwell_frames:
                    state.stage = "PEAK"
                    state.last_peak_timestamp = timestamp
                    state.dwell_frames = 0
            else:
                state.dwell_frames = 0

        elif state.stage == "PEAK":
            state.last_peak_timestamp = timestamp
            if angle >= spec.start_threshold_deg:
                state.dwell_frames += 1
                if state.dwell_frames >= spec.min_dwell_frames:
                    if (timestamp - state.last_rep_timestamp) >= spec.min_rep_interval_sec:
                        state.reps += 1
                        state.last_rep_timestamp = timestamp
                    state.stage = "START"
                    state.dwell_frames = 0
            else:
                state.dwell_frames = 0

        self._displayed_reps = state.reps
        return RepCounterSnapshot(
            displayed_reps=self._displayed_reps,
            stage=state.stage,
            active_exercise=detected_exercise,
            counts_by_exercise={k: v.reps for k, v in self._states.items()},
            session_totals=dict(self._session_totals),
            session_sets=dict(self._session_sets),
        )
