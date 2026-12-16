"""Generate a montage of HOLO-X across several gestures for the README."""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from holo.tracker import HandTracker
from holo.gestures import GestureRecognizer
from holo.effects import HoloEffects
from holo.hud import HUD
from holo.display import Display
from smoke_test import (
    _build_open_palm_landmarks, _build_peace_landmarks,
    _build_thumbs_up_landmarks, _build_pinch_landmarks, _build_point_landmarks,
    _make_hand, _build_fist_landmarks,
)


def _render_one(lm, label, handedness="Right"):
    width, height = config.FRAME_WIDTH, config.FRAME_HEIGHT
    frame = np.full((height, width, 3), config.COLOR_DARK, dtype=np.uint8)
    for y in range(height):
        shade = int(18 + (y / height) * 12)
        cv2.line(frame, (0, y), (width, y), (shade, shade // 2, shade // 3))

    hand = _make_hand(lm, handedness=handedness, confidence=0.96)
    rec = GestureRecognizer()
    gesture_name = "None"
    for _ in range(config.GESTURE_VOTE_WINDOW + 2):
        gesture_name = rec.recognize(hand, label).name
    gr = rec.recognize(hand, label)

    effects = HoloEffects(width, height)
    hud = HUD(width, height)
    display = Display()
    for _ in range(20):
        effects.tick()
    display.apply_background_tint(frame)
    effects.render(frame, [hand], [gesture_name], joints=True)
    hud.render(
        frame, [hand], [gr],
        fps=29.7, tracking_active=True, gesture_detection_on=True,
        effects_on=True, joints_on=True, mirror=True,
    )
    return frame


def main():
    cx, cy, scale = 320, 260, 42
    tiles = [
        (_build_open_palm_landmarks(cx, cy, scale), "Open Palm"),
        (_build_peace_landmarks(cx, cy, scale), "Peace"),
        (_build_point_landmarks(cx, cy, scale), "Pointing"),
        (_build_thumbs_up_landmarks(cx, cy, scale), "Thumbs Up"),
    ]
    frames = [_render_one(lm, lbl) for lm, lbl in tiles]
    # 2x2 montage with thin cyan separators
    h, w = frames[0].shape[:2]
    pad = 4
    montage = np.full((h * 2 + pad * 3, w * 2 + pad * 3, 3), config.COLOR_DARK, dtype=np.uint8)
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for f, (row, col) in zip(frames, positions):
        y = pad + row * (h + pad)
        x = pad + col * (w + pad)
        montage[y:y + h, x:x + w] = f
    out = os.path.join("assets", "holox_montage.png")
    cv2.imwrite(out, montage)
    print(f"saved {out} ({os.path.getsize(out)} bytes)")

    # Also save individual fist demo
    fist = _render_one(_build_fist_landmarks(cx, cy, scale), "Fist")
    cv2.imwrite(os.path.join("assets", "holox_demo_fist.png"), fist)
    print("saved assets/holox_demo_fist.png")


if __name__ == "__main__":
    main()
