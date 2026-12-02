"""FastAPI application for the Dual-Camera AI & Computer Vision Fitness Trainer.

Runs MediaPipe Pose + numbered joint IDs in parallel across:
  - Front View (Laptop Webcam source 0) -> `/video_feed` (and `/video_feed_front`)
  - Side View (Android 'IP Webcam' auto-discovered on port 8080 or `SECOND_CAMERA`) -> `/video_feed_side`

Automatically falls back to single-camera mode when the phone is not connected,
and fuses frontal symmetry/valgus features with side sagittal knee/hip/trunk/plank
angles + soft-voting AI classification when both cameras are active.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ai.models import MUSCLE_GROUPS, FitnessAIAnalyzer
from core.rep_counter import RepetitionCounter
from cv.kinematics import MultiViewKinematicsEngine
from cv.pose_tracker import (
    PoseTracker,
    PoseVideoSource,
    SecondaryPoseVideoSource,
    TrackedFrame,
)
from cv.skeleton_compare import SkeletonComparisonEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("fitness_trainer")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def _build_standby_jpeg(width: int = 640, height: int = 360) -> bytes:
    """Create a dark neutral JPEG placeholder frame if `/video_feed_side` is opened while offline."""
    canvas = np.full((height, width, 3), (28, 25, 22), dtype=np.uint8)
    cv2.putText(
        canvas,
        "SIDE VIEW STANDBY (IP WEBCAM :8080)",
        (width // 2 - 178, height // 2 + 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (165, 178, 190),
        1,
        lineType=cv2.LINE_AA,
    )
    ok, enc = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    return enc.tobytes() if ok else b""


EXERCISE_YOUTUBE_TUTORIALS: Dict[str, str] = {
    "Squat": "https://www.youtube.com/watch?v=5alpa1IikQM",
    "Push-up": "https://www.youtube.com/shorts/DU2xiXoRnnY",
    "Bicep Curl": "https://www.youtube.com/shorts/b0pZWf3vfRk",
    "Shoulder Press": "https://www.youtube.com/watch?v=F3QY5vMz_6I",
    "Chest Press": "https://www.youtube.com/watch?v=hLtO-UOr8xs",
}


def _build_form_cue(
    exercise: str,
    is_relaxed: bool,
    form_accuracy: Optional[float],
    feature_map: Optional[Dict[str, float]],
) -> Optional[Dict[str, str]]:
    """Build a single concise biomechanical coaching cue + tutorial link without altering ML outputs."""
    if is_relaxed or form_accuracy is None or not feature_map:
        return None

    yt_url = EXERCISE_YOUTUBE_TUTORIALS.get(exercise, "")

    def _cue(text: str, tone: str) -> Dict[str, str]:
        out: Dict[str, str] = {"text": text, "tone": tone}
        if yt_url:
            out["youtube_url"] = yt_url
        return out

    if form_accuracy >= 84.0:
        return _cue(f"{exercise}: Great form — keep a steady tempo", "optimal")

    torso_inc = float(feature_map.get("torso_inclination_deg", 0.0))
    body_lin = float(feature_map.get("body_linearity_angle", 180.0))
    valgus = float(feature_map.get("knee_valgus_ratio", 0.0))
    knee_sym = float(feature_map.get("knee_symmetry_diff", 0.0))
    elbow_sym = float(feature_map.get("elbow_symmetry_diff", 0.0))
    elbow_drift = float(feature_map.get("elbow_drift_ratio", 0.0))
    jerk = float(feature_map.get("motion_smoothness_jerk", 0.0))

    if exercise == "Squat":
        if torso_inc > 26.0:
            return _cue(
                "Squat: Keep your chest up — reduce forward trunk lean",
                "strain" if torso_inc > 36.0 else "warning",
            )
        if valgus > 0.08:
            return _cue("Squat: Push knees slightly outward over toes", "warning")
        if knee_sym > 10.0:
            return _cue("Squat: Balance weight evenly across both legs", "warning")
        if jerk > 0.25:
            return _cue("Squat: Slow down — control the descent smoothly", "warning")
        return _cue("Squat: Align knees and torso smoothly", "warning")

    if exercise == "Push-up":
        if body_lin < 164.0:
            return _cue(
                "Push-up: Brace your core — keep hips in a straight plank",
                "strain" if body_lin < 152.0 else "warning",
            )
        if elbow_sym > 10.0:
            return _cue("Push-up: Lower and press both arms evenly", "warning")
        if jerk > 0.25:
            return _cue("Push-up: Control your tempo smoothly", "warning")
        return _cue("Push-up: Keep body straight and elbows controlled", "warning")

    if exercise == "Bicep Curl":
        if torso_inc > 14.0:
            return _cue(
                "Bicep Curl: Avoid leaning back — stabilize your torso",
                "strain" if torso_inc > 22.0 else "warning",
            )
        if elbow_drift > 0.28:
            return _cue("Bicep Curl: Keep elbows pinned close to your sides", "warning")
        if elbow_sym > 10.0:
            return _cue("Bicep Curl: Curl both arms evenly", "warning")
        if jerk > 0.25:
            return _cue("Bicep Curl: Slow down — avoid swinging momentum", "warning")
        return _cue("Bicep Curl: Keep upper arms steady through the curl", "warning")

    if exercise == "Shoulder Press":
        if torso_inc > 14.0:
            return _cue(
                "Shoulder Press: Brace core — avoid arching your lower back",
                "strain" if torso_inc > 22.0 else "warning",
            )
        if elbow_sym > 10.0:
            return _cue("Shoulder Press: Press both arms overhead evenly", "warning")
        if jerk > 0.25:
            return _cue("Shoulder Press: Control the lowering phase smoothly", "warning")
        return _cue("Shoulder Press: Press straight up with a stable trunk", "warning")

    if exercise == "Chest Press":
        if elbow_sym > 10.0:
            return _cue("Chest Press: Press both arms evenly above chest", "warning")
        if elbow_drift > 0.36:
            return _cue("Chest Press: Tuck elbows slightly (~45 deg) while pressing", "warning")
        if jerk > 0.25:
            return _cue("Chest Press: Slow down — control the lowering phase", "warning")
        return _cue("Chest Press: Keep shoulders flat and press smoothly", "warning")

    return None


class VisionAIPipeline:
    """Parallel dual-camera CV + multi-view AI fusion pipeline shared across HTTP/WS clients."""

    def __init__(self, target_fps: float = 28.0) -> None:
        self.target_fps = target_fps
        shared_clock = time.monotonic()

        # Two independent MediaPipe Pose trackers (one per video stream for VIDEO mode safety)
        self.front_tracker = PoseTracker(smoothing_window=3, min_visibility=0.40)
        self.side_tracker = PoseTracker(smoothing_window=3, min_visibility=0.40)

        # Configure studio front view yaw if running in dual-camera simulation mode
        force_sim = os.environ.get("FITNESS_SIMULATE", "0").strip() == "1"
        sim_dual = os.environ.get("SIMULATE_DUAL_CAMERA", "1").strip() != "0"
        second_env = os.environ.get("SECOND_CAMERA", "").strip().lower()
        dual_sim_active = force_sim and sim_dual and second_env not in ("off", "none", "disabled", "false")

        self.front_source = PoseVideoSource(
            tracker=self.front_tracker,
            studio_view_mode="front" if dual_sim_active else "default",
            shared_start_time=shared_clock,
        )
        self.side_source = SecondaryPoseVideoSource(
            tracker=self.side_tracker,
            shared_start_time=shared_clock,
        )

        self.kinematics = MultiViewKinematicsEngine(smoothing_window=3, temporal_window=34)
        self.ai_analyzer = FitnessAIAnalyzer()
        self.rep_counter = RepetitionCounter(rest_reset_seconds=6.0)
        self.skeleton_compare = SkeletonComparisonEngine(ema_alpha=0.25)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._running = False
        self._front_thread: Optional[threading.Thread] = None
        self._side_thread: Optional[threading.Thread] = None
        self._fusion_thread: Optional[threading.Thread] = None

        # Front stream state
        self._front_seq: int = 0
        self._front_jpeg: Optional[bytes] = None
        self._front_tracked: Optional[TrackedFrame] = None
        self._front_fps: float = 0.0

        # Side stream state
        self._side_seq: int = 0
        self._side_jpeg: Optional[bytes] = None
        self._side_tracked: Optional[TrackedFrame] = None
        self._side_fps: float = 0.0
        self._side_connected: bool = False
        self._standby_side_jpeg: bytes = _build_standby_jpeg()

        self._latest_telemetry: Dict[str, Any] = {
            "exercise": "Relaxed",
            "confidence": 1.0,
            "is_relaxed": True,
            "posture_regime": "none",
            "feasibility_gates": {},
            "reps": 0,
            "rep_stage": "IDLE",
            "session_totals": {
                "Squat": 0,
                "Push-up": 0,
                "Bicep Curl": 0,
                "Shoulder Press": 0,
                "Chest Press": 0,
            },
            "session_sets": {
                "Squat": 0,
                "Push-up": 0,
                "Bicep Curl": 0,
                "Shoulder Press": 0,
                "Chest Press": 0,
            },
            "form_accuracy": None,
            "form_accuracy_numeric": 0.0,
            "form_cue": None,
            "muscle_load": {m: 0.0 for m in MUSCLE_GROUPS},
            "joint_angles": {},
            "source_mode": "initializing",
            "camera_mode": "single",
            "cameras": {
                "front": {
                    "connected": True,
                    "source_mode": self.front_source.source_mode,
                    "fps": 0.0,
                    "pose_detected": False,
                    "quality": 0.0,
                },
                "side": {
                    "connected": False,
                    "source_mode": "disconnected",
                    "url": None,
                    "fps": 0.0,
                    "pose_detected": False,
                    "quality": 0.0,
                },
            },
            "fusion": {
                "active": False,
                "mode": "none",
                "front_weight": 1.0,
                "side_weight": 0.0,
            },
            "skeleton_comparison": {
                "active": False,
                "view": "none",
                "exercise": "Relaxed",
                "phase": 0.0,
                "similarity_rate": None,
                "live_joints": {},
                "optimal_joints": {},
            },
            "fps": 0.0,
            "model_metrics": self.ai_analyzer.metrics,
        }

    def start(self) -> None:
        """Start parallel Front CV, Side IP-Webcam CV, and AI Fusion worker threads."""
        if self._running:
            return
        self._running = True
        self._stop_event.clear()

        self._front_thread = threading.Thread(
            target=self._front_worker_loop,
            name="cv-front-worker",
            daemon=True,
        )
        self._side_thread = threading.Thread(
            target=self._side_worker_loop,
            name="cv-side-worker",
            daemon=True,
        )
        self._fusion_thread = threading.Thread(
            target=self._fusion_loop,
            name="ai-fusion-worker",
            daemon=True,
        )

        self._front_thread.start()
        self._side_thread.start()
        self._fusion_thread.start()
        logger.info(
            "Started Dual-Camera VisionAIPipeline workers (target_fps=%.1f).",
            self.target_fps,
        )

    def stop(self) -> None:
        """Stop all worker threads and release cameras & MediaPipe detectors."""
        self._running = False
        self._stop_event.set()
        for t in (self._fusion_thread, self._front_thread, self._side_thread):
            if t is not None:
                t.join(timeout=3.0)
        self._fusion_thread = None
        self._front_thread = None
        self._side_thread = None
        self.front_source.release()
        self.side_source.release()
        logger.info("Stopped Dual-Camera VisionAIPipeline workers.")

    def get_latest_frame(self, view: str = "front") -> tuple[int, Optional[bytes]]:
        with self._lock:
            if view == "side":
                if self._side_connected and self._side_jpeg is not None:
                    return self._side_seq, self._side_jpeg
                return 0, self._standby_side_jpeg
            return self._front_seq, self._front_jpeg

    def is_side_connected(self) -> bool:
        with self._lock:
            return self._side_connected

    def get_latest_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._latest_telemetry)

    def _front_worker_loop(self) -> None:
        """Dedicated Front View capture + MediaPipe Pose + numbered joint rendering thread."""
        frame_interval = 1.0 / max(self.target_fps, 5.0)
        fps_ema = self.target_fps
        prev_ts = time.monotonic()

        while self._running and not self._stop_event.is_set():
            t0 = time.monotonic()
            dt = max(t0 - prev_ts, 1e-4)
            prev_ts = t0
            fps_ema = 0.88 * fps_ema + 0.12 * (1.0 / dt)

            try:
                tracked = self.front_source.read_tracked_frame()
                ok, encoded = cv2.imencode(
                    ".jpg",
                    tracked.annotated_bgr,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 74],
                )
                jpeg_bytes = encoded.tobytes() if ok else None

                with self._lock:
                    self._front_tracked = tracked
                    self._front_fps = fps_ema
                    if jpeg_bytes is not None:
                        self._front_jpeg = jpeg_bytes
                        self._front_seq += 1
            except Exception as exc:
                logger.exception("Front CV worker error: %s", exc)
                self._stop_event.wait(0.05)

            elapsed = time.monotonic() - t0
            sleep_for = frame_interval - elapsed
            if sleep_for > 0.001:
                self._stop_event.wait(sleep_for)

    def _side_worker_loop(self) -> None:
        """Dedicated Side View (Android IP Webcam) discovery + MediaPipe Pose thread."""
        frame_interval = 1.0 / max(self.target_fps, 5.0)
        fps_ema = 20.0
        prev_ts = time.monotonic()

        while self._running and not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                tracked = self.side_source.read_tracked_frame(stop_event=self._stop_event)
                if tracked is None:
                    still_connected = self.side_source.is_connected
                    with self._lock:
                        if not still_connected:
                            self._side_connected = False
                            self._side_tracked = None
                            self._side_fps = 0.0
                    # Idle quietly between discovery retries (zero impact on front webcam)
                    self._stop_event.wait(0.30 if not still_connected else 0.05)
                    prev_ts = time.monotonic()
                    continue

                dt = max(t0 - prev_ts, 1e-4)
                prev_ts = t0
                fps_ema = 0.88 * fps_ema + 0.12 * min(60.0, 1.0 / dt)

                ok, encoded = cv2.imencode(
                    ".jpg",
                    tracked.annotated_bgr,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 72],
                )
                jpeg_bytes = encoded.tobytes() if ok else None

                with self._lock:
                    self._side_connected = True
                    self._side_tracked = tracked
                    self._side_fps = fps_ema
                    if jpeg_bytes is not None:
                        self._side_jpeg = jpeg_bytes
                        self._side_seq += 1
            except Exception as exc:
                logger.exception("Side CV worker error: %s", exc)
                with self._lock:
                    self._side_connected = False
                    self._side_tracked = None
                    self._side_fps = 0.0
                self._stop_event.wait(0.40)

            elapsed = time.monotonic() - t0
            sleep_for = frame_interval - elapsed
            if sleep_for > 0.001:
                self._stop_event.wait(sleep_for)

    def _fusion_loop(self) -> None:
        """Synchronized Multi-View Kinematic Fusion + Soft-Voting AI + Rep Counter loop."""
        # Cap ML inference cadence to ~16 Hz (leaving ample CPU/GIL headroom for both camera threads)
        frame_interval = 1.0 / min(max(self.target_fps, 5.0), 16.0)
        was_side_active = False
        last_processed_seqs = (-1, -1)

        while self._running and not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                with self._lock:
                    front_frame = self._front_tracked
                    side_frame = self._side_tracked
                    front_seq = self._front_seq
                    side_seq = self._side_seq
                    side_connected = self._side_connected
                    front_fps = self._front_fps
                    side_fps = self._side_fps
                    side_url = self.side_source.active_url
                    side_src_mode = self.side_source.source_mode

                # Skip redundant RandomForest inference if neither camera delivered a new frame
                cur_seqs = (front_seq, side_seq)
                if cur_seqs == last_processed_seqs and (front_seq > 0 or side_seq > 0):
                    self._stop_event.wait(0.02)
                    continue
                last_processed_seqs = cur_seqs

                now = time.monotonic()

                # Guard against stale frames while keeping UI connection sticky across brief Wi-Fi jitter
                front_fresh = (
                    front_frame is not None and (now - front_frame.timestamp) <= 1.5
                )
                side_age = (now - side_frame.timestamp) if side_frame is not None else 1e9
                # UI stays rock-solid while phone is connected (drops only when stream truly stops)
                side_ui_connected = side_connected and side_frame is not None and side_age <= 6.5
                # AI fusion uses side landmarks whenever reasonably fresh (<= 1.6s)
                side_pose_fresh = side_ui_connected and side_age <= 1.6

                if was_side_active and not side_pose_fresh:
                    self.kinematics.reset_side()
                was_side_active = side_pose_fresh

                front_lms = front_frame.landmarks if front_fresh and front_frame else None
                side_lms = side_frame.landmarks if side_pose_fresh and side_frame else None
                front_q = front_frame.pose_quality if front_fresh and front_frame else 0.0
                side_q = side_frame.pose_quality if side_pose_fresh and side_frame else 0.0

                fusion_res = self.kinematics.extract_multiview(
                    front_landmarks=front_lms,
                    side_landmarks=side_lms,
                    timestamp=now,
                    front_quality=front_q,
                    side_quality=side_q,
                )

                if fusion_res.fused is not None:
                    ai_pred = self.ai_analyzer.analyze_multiview(fusion_res, timestamp=now)
                    joint_angles = fusion_res.fused.joint_angles
                    rep_snap = self.rep_counter.update(
                        detected_exercise=ai_pred.exercise,
                        joint_angles=joint_angles,
                        timestamp=now,
                    )
                else:
                    ai_pred = self.ai_analyzer.predict_no_person()
                    joint_angles = {}
                    rep_snap = self.rep_counter.update(
                        detected_exercise="Relaxed",
                        joint_angles={},
                        timestamp=now,
                    )

                skeleton_cmp = self.skeleton_compare.compute(
                    exercise=ai_pred.exercise,
                    joint_angles=joint_angles,
                    front_landmarks=front_lms,
                    side_landmarks=side_lms,
                )
                if not ai_pred.is_relaxed and skeleton_cmp.get("active"):
                    ai_pred = self.ai_analyzer.blend_form_with_similarity(
                        ai_pred, skeleton_cmp.get("similarity_rate")
                    )

                form_cue = _build_form_cue(
                    exercise=ai_pred.exercise,
                    is_relaxed=ai_pred.is_relaxed,
                    form_accuracy=ai_pred.form_accuracy,
                    feature_map=fusion_res.fused.feature_map if fusion_res.fused is not None else None,
                )

                front_mode = front_frame.source_mode if front_frame else self.front_source.source_mode
                camera_mode = "dual" if side_ui_connected else "single"
                combined_source_mode = (
                    "dual_camera" if side_ui_connected else front_mode
                )

                telemetry = {
                    "exercise": ai_pred.exercise,
                    "confidence": ai_pred.confidence,
                    "class_probabilities": ai_pred.class_probabilities,
                    "is_relaxed": ai_pred.is_relaxed,
                    "posture_regime": ai_pred.posture_regime,
                    "feasibility_gates": ai_pred.feasibility_gates,
                    "reps": rep_snap.displayed_reps,
                    "rep_stage": rep_snap.stage,
                    "counts_by_exercise": rep_snap.counts_by_exercise,
                    "session_totals": rep_snap.session_totals,
                    "session_sets": rep_snap.session_sets,
                    "form_accuracy": ai_pred.form_accuracy,
                    "form_accuracy_numeric": ai_pred.form_accuracy_numeric,
                    "form_cue": form_cue,
                    "muscle_load": ai_pred.muscle_load,
                    "joint_angles": joint_angles,
                    "source_mode": combined_source_mode,
                    "camera_mode": camera_mode,
                    "cameras": {
                        "front": {
                            "connected": front_fresh,
                            "source_mode": front_mode,
                            "fps": round(front_fps, 1),
                            "pose_detected": front_lms is not None,
                            "quality": round(front_q, 3),
                        },
                        "side": {
                            "connected": side_ui_connected,
                            "source_mode": side_src_mode if side_ui_connected else "disconnected",
                            "url": side_url if side_ui_connected else None,
                            "rotation_deg": self.side_source.rotation_deg if side_ui_connected else 0,
                            "fps": round(side_fps, 1) if side_ui_connected else 0.0,
                            "pose_detected": side_lms is not None,
                            "quality": round(side_q, 3) if side_pose_fresh else 0.0,
                        },
                    },
                    "fusion": fusion_res.summary,
                    "skeleton_comparison": skeleton_cmp,
                    "fps": round(front_fps, 1),
                    "timestamp": round(time.time(), 3),
                }

                with self._lock:
                    self._latest_telemetry = telemetry
            except Exception as exc:
                logger.exception("Fusion/AI loop error in VisionAIPipeline: %s", exc)
                self._stop_event.wait(0.05)

            elapsed = time.monotonic() - t0
            sleep_for = frame_interval - elapsed
            if sleep_for > 0.001:
                self._stop_event.wait(sleep_for)


pipeline: Optional[VisionAIPipeline] = None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    global pipeline
    pipeline = VisionAIPipeline(target_fps=28.0)
    pipeline.start()
    try:
        yield
    finally:
        if pipeline is not None:
            pipeline.stop()
            pipeline = None


app = FastAPI(
    title="AI & Computer Vision Fitness Trainer and Pose Analyser",
    description="Dual-Camera Multi-View MediaPipe Pose biomechanics & scikit-learn AI fusion.",
    version="2.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=FileResponse)
async def serve_index() -> FileResponse:
    """Serve the single-screen web interface."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/telemetry", response_class=JSONResponse)
async def get_telemetry_snapshot() -> JSONResponse:
    """Return latest real-time AI & multi-view kinematic telemetry snapshot."""
    if pipeline is None:
        return JSONResponse({"status": "starting"}, status_code=503)
    return JSONResponse(pipeline.get_latest_telemetry())


async def _mjpeg_generator(view: str = "front") -> AsyncGenerator[bytes, None]:
    last_seq = -1
    last_standby_push = 0.0
    while pipeline is not None:
        seq, jpeg_bytes = pipeline.get_latest_frame(view=view)
        now = time.monotonic()
        if jpeg_bytes is not None:
            if seq != last_seq or (view == "side" and seq == 0 and (now - last_standby_push) >= 0.75):
                last_seq = seq
                if seq == 0:
                    last_standby_push = now
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
                )
        await asyncio.sleep(0.02)


@app.get("/video_feed")
@app.get("/video_feed_front")
async def video_feed_front() -> StreamingResponse:
    """Stream real-time Front View MJPEG video with MediaPipe skeleton & numbered joint IDs."""
    return StreamingResponse(
        _mjpeg_generator(view="front"),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.get("/video_feed_side")
async def video_feed_side() -> StreamingResponse:
    """Stream real-time Side View (Android IP Webcam) MJPEG video with MediaPipe skeleton & joint IDs."""
    return StreamingResponse(
        _mjpeg_generator(view="side"),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket) -> None:
    """Stream real-time JSON telemetry over WebSocket at ~18 Hz."""
    await websocket.accept()
    try:
        while True:
            if pipeline is not None:
                await websocket.send_json(pipeline.get_latest_telemetry())
            await asyncio.sleep(0.055)
    except WebSocketDisconnect:
        return
    except Exception:
        return


@app.get("/events")
async def sse_telemetry() -> StreamingResponse:
    """Server-Sent Events fallback stream for real-time telemetry."""

    async def event_stream() -> AsyncGenerator[str, None]:
        while pipeline is not None:
            payload = json.dumps(pipeline.get_latest_telemetry())
            yield f"data: {payload}\n\n"
            await asyncio.sleep(0.065)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
