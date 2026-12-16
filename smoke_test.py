"""End-to-end smoke test for HOLO-X without a webcam.

Builds synthetic HandData (as if MediaPipe had detected a hand), runs it
through the gesture recogniser, holographic effects and HUD, then saves a
rendered demo frame to assets/holox_demo.png for the README.

Also exercises the geometry helpers and gesture classifier directly.
"""

from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from holo.geometry import angle_at_vertex, distance, midpoint, vector_angle_deg
from holo.tracker import (
    HandData,
    HandTracker,
    INDEX_MCP, INDEX_PIP, INDEX_TIP,
    MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP,
    PINKY_MCP, PINKY_PIP, PINKY_TIP,
    RING_MCP, RING_PIP, RING_TIP,
    THUMB_IP, THUMB_MCP, THUMB_TIP,
    WRIST,
    mediapipe_available,
)
from holo.gestures import (
    GestureRecognizer,
    GESTURE_OPEN_PALM, GESTURE_FIST, GESTURE_PEACE, GESTURE_THUMBS_UP,
    GESTURE_POINT, GESTURE_PINCH, GESTURE_OK, GESTURE_THREE_FINGER, GESTURE_NONE,
)
from holo.effects import HoloEffects
from holo.hud import HUD
from holo.display import Display


# Landmark index constants (mirroring tracker.py for readability)
DIP_INDEX, DIP_MIDDLE, DIP_RING, DIP_PINKY = 7, 11, 15, 19


def _build_open_palm_landmarks(cx: float, cy: float, scale: float):
    """Return 21 synthetic landmarks for an open right palm centred at (cx,cy)."""
    pts = [(0.0, 0.0)] * 21
    pts[WRIST] = (cx, cy + scale * 1.6)

    # Thumb (splayed to the left)
    pts[1] = (cx - scale * 0.5, cy + scale * 1.1)
    pts[THUMB_MCP] = (cx - scale * 0.9, cy + scale * 0.7)
    pts[THUMB_IP] = (cx - scale * 1.2, cy + scale * 0.2)
    pts[THUMB_TIP] = (cx - scale * 1.4, cy - scale * 0.3)

    # Index
    pts[INDEX_MCP] = (cx - scale * 0.4, cy + scale * 0.5)
    pts[INDEX_PIP] = (cx - scale * 0.45, cy - scale * 0.2)
    pts[DIP_INDEX] = (cx - scale * 0.5, cy - scale * 0.8)
    pts[INDEX_TIP] = (cx - scale * 0.55, cy - scale * 1.4)

    # Middle
    pts[MIDDLE_MCP] = (cx, cy + scale * 0.5)
    pts[MIDDLE_PIP] = (cx, cy - scale * 0.25)
    pts[DIP_MIDDLE] = (cx, cy - scale * 0.9)
    pts[MIDDLE_TIP] = (cx, cy - scale * 1.6)

    # Ring
    pts[RING_MCP] = (cx + scale * 0.4, cy + scale * 0.5)
    pts[RING_PIP] = (cx + scale * 0.45, cy - scale * 0.2)
    pts[DIP_RING] = (cx + scale * 0.5, cy - scale * 0.8)
    pts[RING_TIP] = (cx + scale * 0.55, cy - scale * 1.4)

    # Pinky
    pts[PINKY_MCP] = (cx + scale * 0.75, cy + scale * 0.6)
    pts[PINKY_PIP] = (cx + scale * 0.85, cy - scale * 0.1)
    pts[DIP_PINKY] = (cx + scale * 0.9, cy - scale * 0.6)
    pts[PINKY_TIP] = (cx + scale * 0.95, cy - scale * 1.1)

    return pts


def _build_fist_landmarks(cx, cy, scale):
    pts = _build_open_palm_landmarks(cx, cy, scale)
    pts[INDEX_TIP] = (pts[INDEX_MCP][0] - scale * 0.1, pts[INDEX_MCP][1] - scale * 0.1)
    pts[MIDDLE_TIP] = (pts[MIDDLE_MCP][0], pts[MIDDLE_MCP][1] - scale * 0.1)
    pts[RING_TIP] = (pts[RING_MCP][0] + scale * 0.1, pts[RING_MCP][1] - scale * 0.1)
    pts[PINKY_TIP] = (pts[PINKY_MCP][0] + scale * 0.1, pts[PINKY_MCP][1] - scale * 0.05)
    pts[THUMB_TIP] = (pts[INDEX_MCP][0] + scale * 0.05, pts[INDEX_MCP][1])
    return pts


def _build_peace_landmarks(cx, cy, scale):
    pts = _build_open_palm_landmarks(cx, cy, scale)
    pts[RING_TIP] = (pts[RING_MCP][0] + scale * 0.05, pts[RING_MCP][1] - scale * 0.1)
    pts[PINKY_TIP] = (pts[PINKY_MCP][0] + scale * 0.05, pts[PINKY_MCP][1] - scale * 0.05)
    return pts


def _build_thumbs_up_landmarks(cx, cy, scale):
    pts = _build_open_palm_landmarks(cx, cy, scale)
    pts[INDEX_TIP] = (pts[INDEX_MCP][0], pts[INDEX_MCP][1] - scale * 0.1)
    pts[MIDDLE_TIP] = (pts[MIDDLE_MCP][0], pts[MIDDLE_MCP][1] - scale * 0.1)
    pts[RING_TIP] = (pts[RING_MCP][0], pts[RING_MCP][1] - scale * 0.1)
    pts[PINKY_TIP] = (pts[PINKY_MCP][0], pts[PINKY_MCP][1] - scale * 0.05)
    pts[THUMB_TIP] = (pts[WRIST][0] - scale * 0.2, pts[WRIST][1] - scale * 2.2)
    return pts


def _build_point_landmarks(cx, cy, scale):
    pts = _build_open_palm_landmarks(cx, cy, scale)
    pts[MIDDLE_TIP] = (pts[MIDDLE_MCP][0], pts[MIDDLE_MCP][1] - scale * 0.1)
    pts[RING_TIP] = (pts[RING_MCP][0], pts[RING_MCP][1] - scale * 0.1)
    pts[PINKY_TIP] = (pts[PINKY_MCP][0], pts[PINKY_MCP][1] - scale * 0.05)
    pts[THUMB_TIP] = (pts[INDEX_MCP][0] + scale * 0.1, pts[INDEX_MCP][1])
    return pts


def _build_pinch_landmarks(cx, cy, scale):
    pts = _build_open_palm_landmarks(cx, cy, scale)
    mid = midpoint(pts[THUMB_TIP], pts[INDEX_TIP])
    pts[THUMB_TIP] = mid
    pts[INDEX_TIP] = mid
    pts[MIDDLE_TIP] = (pts[MIDDLE_MCP][0], pts[MIDDLE_MCP][1] - scale * 0.1)
    pts[RING_TIP] = (pts[RING_MCP][0], pts[RING_MCP][1] - scale * 0.1)
    pts[PINKY_TIP] = (pts[PINKY_MCP][0], pts[PINKY_MCP][1] - scale * 0.05)
    return pts


def _build_three_finger_landmarks(cx, cy, scale):
    pts = _build_open_palm_landmarks(cx, cy, scale)
    pts[PINKY_TIP] = (pts[PINKY_MCP][0] + scale * 0.05, pts[PINKY_MCP][1] - scale * 0.05)
    return pts


def _build_ok_landmarks(cx, cy, scale):
    pts = _build_open_palm_landmarks(cx, cy, scale)
    mid = midpoint(pts[THUMB_TIP], pts[INDEX_TIP])
    pts[THUMB_TIP] = mid
    pts[INDEX_TIP] = mid
    return pts


def _make_hand(landmarks, handedness="Right", confidence=0.95):
    z_vals = [-0.05 - 0.02 * (i % 5) for i in range(len(landmarks))]
    return HandTracker._build(landmarks, landmarks, z_vals, handedness, confidence)


def test_geometry():
    print("[geometry] running assertions...")
    assert abs(distance((0, 0), (3, 4)) - 5.0) < 1e-6
    assert midpoint((0, 0), (10, 10)) == (5.0, 5.0)
    a = angle_at_vertex((1, 0), (0, 0), (0, 1))
    assert abs(a - 90.0) < 1e-3, a
    v = vector_angle_deg((0, 0), (1, 0))
    assert abs(v - 0.0) < 1e-3, v
    print("[geometry] OK")


def test_gestures():
    print("[gestures] classifying synthetic hands...")
    cx, cy, scale = 320, 280, 40
    cases = [
        (_build_open_palm_landmarks(cx, cy, scale), GESTURE_OPEN_PALM),
        (_build_fist_landmarks(cx, cy, scale), GESTURE_FIST),
        (_build_peace_landmarks(cx, cy, scale), GESTURE_PEACE),
        (_build_thumbs_up_landmarks(cx, cy, scale), GESTURE_THUMBS_UP),
        (_build_point_landmarks(cx, cy, scale), GESTURE_POINT),
        (_build_pinch_landmarks(cx, cy, scale), GESTURE_PINCH),
        (_build_three_finger_landmarks(cx, cy, scale), GESTURE_THREE_FINGER),
        (_build_ok_landmarks(cx, cy, scale), GESTURE_OK),
    ]
    rec = GestureRecognizer()
    passed = 0
    for i, (lm, expected) in enumerate(cases):
        hand = _make_hand(lm)
        result = None
        for _ in range(config.GESTURE_VOTE_WINDOW + 2):
            result = rec.recognize(hand, hand_id=f"test_{i}")
        ok = result.name == expected
        if ok:
            passed += 1
        status = "OK" if ok else "MISMATCH"
        print(f"  case {i+1}: expected={expected:14s} got={result.name:14s} [{status}] conf={result.confidence:.2f}")
        if not ok:
            print(f"    fingers_extended={hand.finger_extended}")
            print(f"    spread={hand.spread:.3f} palm_size={hand.palm_size:.1f}")
    print(f"[gestures] {passed}/{len(cases)} passed")


def test_render_demo():
    print("[render] generating demo frame...")
    width, height = config.FRAME_WIDTH, config.FRAME_HEIGHT
    frame = np.full((height, width, 3), config.COLOR_DARK, dtype=np.uint8)
    for y in range(height):
        shade = int(18 + (y / height) * 12)
        cv2.line(frame, (0, y), (width, y), (shade, shade // 2, shade // 3))

    cx, cy, scale = 320, 260, 42
    lm = _build_open_palm_landmarks(cx, cy, scale)
    hand = _make_hand(lm, handedness="Right", confidence=0.96)

    rec = GestureRecognizer()
    gesture_name = GESTURE_NONE
    for _ in range(config.GESTURE_VOTE_WINDOW + 2):
        gesture_name = rec.recognize(hand, "demo").name
    gesture_result = rec.recognize(hand, "demo")

    effects = HoloEffects(width, height)
    hud = HUD(width, height)
    display = Display()

    for _ in range(20):
        effects.tick()
    display.apply_background_tint(frame)
    effects.render(frame, [hand], [gesture_name], joints=True)
    hud.render(
        frame, [hand], [gesture_result],
        fps=29.7,
        tracking_active=True,
        gesture_detection_on=True,
        effects_on=True,
        joints_on=True,
        mirror=True,
    )
    out_path = os.path.join("assets", "holox_demo.png")
    cv2.imwrite(out_path, frame)
    print(f"[render] saved {out_path}  ({os.path.getsize(out_path)} bytes)")


def test_mediapipe_import():
    print("[mediapipe] available:", mediapipe_available())
    if mediapipe_available():
        try:
            t = HandTracker(config.FRAME_WIDTH, config.FRAME_HEIGHT)
            t.close()
            print("[mediapipe] HandTracker init OK")
        except Exception as exc:
            print("[mediapipe] HandTracker init FAILED:", exc)


if __name__ == "__main__":
    test_mediapipe_import()
    test_geometry()
    test_gestures()
    test_render_demo()
    print("\nALL TESTS COMPLETE")
