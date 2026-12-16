"""MediaPipe hand-landmark tracker with temporal smoothing.

Responsibilities
----------------
* Wrap ``mediapipe.tasks.python.vision.HandLandmarker`` in a lightweight,
  reusable class (MediaPipe >= 1.0 Tasks API).
* Convert normalised landmark coordinates to pixel space.
* Apply exponential-moving-average smoothing per-hand to kill jitter.
* Derive higher-level descriptors: palm centre, wrist, fingertips,
  finger-extension flags, thumb angle and hand orientation.

The model file ``assets/hand_landmarker.task`` is bundled with the project
so the app runs fully offline after installation.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    _MP_AVAILABLE = True
except Exception as exc:  # pragma: no cover - environment dependent
    mp = None
    _MP_AVAILABLE = False
    _MP_IMPORT_ERROR = exc

from holo.geometry import (
    Point,
    angle_at_vertex,
    centroid,
    distance,
    midpoint,
    vector_angle_deg,
)

import config

# ---------------------------------------------------------------------------
# MediaPipe landmark indices (0..20)
# ---------------------------------------------------------------------------
WRIST = 0

THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERTIP_IDS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
FINGER_PIP_IDS = [THUMB_IP, INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP]
FINGER_MCP_IDS = [THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]

# Skeleton connections used for the glowing hand skeleton.
HAND_CONNECTIONS = [
    (WRIST, THUMB_CMC), (THUMB_CMC, THUMB_MCP), (THUMB_MCP, THUMB_IP), (THUMB_IP, THUMB_TIP),
    (WRIST, INDEX_MCP), (INDEX_MCP, INDEX_PIP), (INDEX_PIP, INDEX_DIP), (INDEX_DIP, INDEX_TIP),
    (INDEX_MCP, MIDDLE_MCP), (MIDDLE_MCP, MIDDLE_PIP), (MIDDLE_PIP, MIDDLE_DIP),
    (MIDDLE_DIP, MIDDLE_TIP),
    (MIDDLE_MCP, RING_MCP), (RING_MCP, RING_PIP), (RING_PIP, RING_DIP), (RING_DIP, RING_TIP),
    (RING_MCP, PINKY_MCP), (PINKY_MCP, PINKY_PIP), (PINKY_PIP, PINKY_DIP),
    (PINKY_DIP, PINKY_TIP),
    (WRIST, PINKY_MCP),
]

FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]


@dataclass
class HandData:
    """All derived information about a single tracked hand."""

    landmarks: List[Point]            # 21 smoothed pixel points
    landmarks_raw: List[Point]        # 21 unsmoothed pixel points (for diagnostics)
    landmarks_z: List[float]          # 21 relative z-depth values (negative = closer)
    handedness: str                   # "Left" or "Right" (user perspective)
    confidence: float                 # MediaPipe classification score
    palm_center: Point
    wrist: Point
    thumb_tip: Point
    fingertips: List[Point]           # 5 fingertip points
    thumb_angle: float                # degrees (vector wrist->thumb_tip)
    hand_orientation: float           # degrees (vector wrist->middle_mcp)
    finger_extended: List[bool]       # 5 booleans, thumb first
    palm_size: float                  # wrist->middle_mcp distance, scale ref
    spread: float                     # avg pairwise fingertip distance / palm_size
    depth: float                      # mean z-depth of the hand (for 3D effects)


def mediapipe_available() -> bool:
    """Return True if MediaPipe imported successfully."""
    return _MP_AVAILABLE


def mediapipe_import_error() -> Optional[Exception]:
    """Return the exception raised when importing MediaPipe, if any."""
    return None if _MP_AVAILABLE else _MP_IMPORT_ERROR


def model_available() -> bool:
    """Return True if the bundled hand landmarker model file exists."""
    return os.path.isfile(config.HAND_MODEL_PATH)


class HandTracker:
    """Thin, reusable wrapper around the MediaPipe Tasks HandLandmarker."""

    def __init__(self, width: int, height: int) -> None:
        if not _MP_AVAILABLE:
            raise RuntimeError(
                "MediaPipe is not available. Install it with: pip install mediapipe"
            )
        if not model_available():
            raise RuntimeError(
                f"Hand model not found at {config.HAND_MODEL_PATH}. "
                "Download it from "
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/1/hand_landmarker.task and place it in assets/."
            )
        self.width = width
        self.height = height
        self._smoothing = config.LANDMARK_SMOOTHING
        self._prev: Dict[str, List[Point]] = {}
        self._ts_ms: int = 0

        base_options = mp_python.BaseOptions(
            model_asset_path=config.HAND_MODEL_PATH,
            delegate=mp_python.BaseOptions.Delegate.CPU,
        )
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=config.MAX_NUM_HANDS,
            min_hand_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.MIN_TRACKING_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )
        self._detector = mp_vision.HandLandmarker.create_from_options(options)

    # -- public API ---------------------------------------------------------

    def process(self, frame_bgr: np.ndarray):
        """Run the hand landmarker on a BGR frame; return the result object."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # Monotonically increasing timestamp in milliseconds.
        now_ms = int(time.monotonic() * 1000)
        if now_ms <= self._ts_ms:
            now_ms = self._ts_ms + 1
        self._ts_ms = now_ms
        return self._detector.detect_for_video(mp_image, now_ms)

    def extract(self, results) -> List[HandData]:
        """Convert MediaPipe results into a list of :class:`HandData`."""
        if results is None or not results.hand_landmarks:
            # No hands this frame -> drop smoothing history so the next
            # detection starts fresh (avoids a stale ghost on re-entry).
            self._prev.clear()
            return []

        hands: List[HandData] = []
        for lms, handed_list in zip(results.hand_landmarks, results.handedness):
            raw = [(lm.x * self.width, lm.y * self.height) for lm in lms]
            z_vals = [float(lm.z) for lm in lms]
            cat = handed_list[0]
            label = cat.category_name  # "Left" / "Right"
            score = float(cat.score)
            smoothed = self._smooth(raw, label)
            hands.append(self._build(smoothed, raw, z_vals, label, score))
        return hands

    def close(self) -> None:
        """Release MediaPipe resources."""
        try:
            self._detector.close()
        except Exception:
            pass

    # -- internals ----------------------------------------------------------

    def _smooth(self, raw: List[Point], key: str) -> List[Point]:
        prev = self._prev.get(key)
        if prev is None or len(prev) != len(raw) or self._smoothing >= 1.0:
            out = list(raw)
        else:
            a = self._smoothing
            out = [
                (a * p[0] + (1.0 - a) * r[0], a * p[1] + (1.0 - a) * r[1])
                for p, r in zip(prev, raw)
            ]
        self._prev[key] = out
        return out

    @staticmethod
    def _build(
        smoothed: List[Point],
        raw: List[Point],
        z_vals: List[float],
        handedness: str,
        confidence: float,
    ) -> HandData:
        wrist = smoothed[WRIST]
        palm_center = centroid([
            smoothed[WRIST],
            smoothed[INDEX_MCP],
            smoothed[MIDDLE_MCP],
            smoothed[PINKY_MCP],
        ])
        thumb_tip = smoothed[THUMB_TIP]
        fingertips = [smoothed[i] for i in FINGERTIP_IDS]

        palm_size = distance(wrist, smoothed[MIDDLE_MCP])
        palm_size = max(palm_size, 1.0)  # avoid /0

        finger_extended = _compute_fingers_extended(smoothed, palm_size)

        # Thumb angle: vector wrist -> thumb tip, 0 deg = right.
        thumb_angle = vector_angle_deg(wrist, thumb_tip)
        hand_orientation = vector_angle_deg(wrist, smoothed[MIDDLE_MCP])

        spread = _fingertip_spread(fingertips, palm_size)

        # Mean z-depth of the hand (more negative = closer to camera).
        z_safe = z_vals if z_vals else [0.0] * len(smoothed)
        depth = sum(z_safe) / len(z_safe) if z_safe else 0.0

        return HandData(
            landmarks=smoothed,
            landmarks_raw=raw,
            landmarks_z=z_safe,
            handedness=handedness,
            confidence=confidence,
            palm_center=palm_center,
            wrist=wrist,
            thumb_tip=thumb_tip,
            fingertips=fingertips,
            thumb_angle=thumb_angle,
            hand_orientation=hand_orientation,
            finger_extended=finger_extended,
            palm_size=palm_size,
            spread=spread,
            depth=depth,
        )


# ---------------------------------------------------------------------------
# Finger-state helpers (module-level so they can be reused / tested)
# ---------------------------------------------------------------------------

def _compute_fingers_extended(lm: List[Point], palm_size: float) -> List[bool]:
    """Return 5 booleans (thumb, index, middle, ring, pinky) marking
    which fingers are extended.

    The thumb uses a lateral distance test against the index MCP; the
    other four fingers use a "tip farther from wrist than the PIP joint"
    test which is robust to hand rotation.
    """
    extended = [False] * 5

    # Thumb: folded across the palm when close to the index/pinky MCP line.
    thumb_tip_to_index_mcp = distance(lm[THUMB_TIP], lm[INDEX_MCP])
    extended[0] = thumb_tip_to_index_mcp > palm_size * 0.62

    finger_triplets = [
        (INDEX_MCP, INDEX_PIP, INDEX_TIP),
        (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
        (RING_MCP, RING_PIP, RING_TIP),
        (PINKY_MCP, PINKY_PIP, PINKY_TIP),
    ]
    wrist = lm[WRIST]
    for i, (_mcp, pip, tip) in enumerate(finger_triplets):
        d_tip = distance(wrist, lm[tip])
        d_pip = distance(wrist, lm[pip])
        # A straight finger pushes the tip well past the PIP joint.
        straight = d_tip > d_pip * 1.12
        # Extra guard: the PIP joint angle should be open (>150 deg).
        joint_angle = angle_at_vertex(lm[_mcp], lm[pip], lm[tip])
        extended[i + 1] = straight and joint_angle > 150.0
    return extended


def _fingertip_spread(fingertips: List[Point], palm_size: float) -> float:
    """Average pairwise fingertip distance, normalised by palm size."""
    n = len(fingertips)
    if n < 2 or palm_size <= 0:
        return 0.0
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += distance(fingertips[i], fingertips[j])
            count += 1
    return (total / count) / palm_size if count else 0.0
