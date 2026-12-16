"""On-screen HUD: branding, status panels, coordinates and gesture readout.

The HUD is drawn directly on the frame (no glow) so it stays crisp and
legible. Semi-transparent backing panels keep text readable over any
camera background.
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from holo.geometry import to_int_point
from holo.gestures import GestureResult
from holo.tracker import HandData, FINGER_NAMES

import config

C_CYAN = config.COLOR_CYAN
C_BLUE = config.COLOR_BLUE
C_ORANGE = config.COLOR_ORANGE
C_WHITE = config.COLOR_WHITE
C_DARK = config.COLOR_DARK
C_DIM = config.COLOR_DIM
C_GREEN = config.COLOR_GREEN
C_RED = config.COLOR_RED


class HUD:
    """Draws all textual / panel overlays on top of the frame."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._font = cv2.FONT_HERSHEY_DUPLEX
        self._mono = cv2.FONT_HERSHEY_PLAIN
        self._panel_alpha = 0.55

    # --------------------------------------------------------------- render

    def render(
        self,
        frame: np.ndarray,
        hands: List[HandData],
        gestures: List[GestureResult],
        *,
        fps: float,
        tracking_active: bool,
        gesture_detection_on: bool,
        effects_on: bool,
        joints_on: bool,
        mirror: bool,
        show_hint: Optional[Tuple[str, float]] = None,
    ) -> None:
        self._draw_branding(frame)
        self._draw_status_bar(
            frame,
            fps=fps,
            tracking_active=tracking_active,
            gesture_detection_on=gesture_detection_on,
            effects_on=effects_on,
            joints_on=joints_on,
            mirror=mirror,
        )
        self._draw_hand_panels(frame, hands, gestures)
        self._draw_shortcut_legend(frame)
        if show_hint is not None:
            self._draw_hint(frame, show_hint)

    # ------------------------------------------------------------- branding

    def _draw_branding(self, frame: np.ndarray) -> None:
        # Top-left brand block.
        title = "HOLO-X"
        subtitle = "HOLOGRAPHIC HAND TRACKING HUD"
        x, y = 14, 22
        # Backing panel
        self._panel(frame, x - 6, y - 18, 230, 46)
        cv2.putText(frame, title, (x, y), self._font, 0.9, C_CYAN, 2, cv2.LINE_AA)
        cv2.putText(frame, subtitle, (x, y + 18), self._mono, 0.9, C_BLUE, 1, cv2.LINE_AA)
        # Accent underline
        cv2.line(frame, (x, y + 26), (x + 200, y + 26), C_CYAN, 1, cv2.LINE_AA)

    # ----------------------------------------------------------- status bar

    def _draw_status_bar(
        self,
        frame: np.ndarray,
        *,
        fps: float,
        tracking_active: bool,
        gesture_detection_on: bool,
        effects_on: bool,
        joints_on: bool,
        mirror: bool,
    ) -> None:
        # Top-right telemetry cluster.
        lines = [
            ("FPS", f"{fps:5.1f}"),
            ("TRACK", "ACTIVE" if tracking_active else "NO HAND"),
            ("GEST", "ON" if gesture_detection_on else "OFF"),
            ("FX", "ON" if effects_on else "OFF"),
            ("JOINTS", "ON" if joints_on else "OFF"),
            ("MIRROR", "ON" if mirror else "OFF"),
        ]
        x = self.width - 170
        y = 18
        panel_h = 18 * len(lines) + 14
        self._panel(frame, x - 8, y - 6, 168, panel_h)
        for i, (k, v) in enumerate(lines):
            yy = y + i * 18
            cv2.putText(frame, k, (x, yy), self._mono, 0.9, C_BLUE, 1, cv2.LINE_AA)
            color = C_WHITE
            if k == "TRACK":
                color = C_GREEN if tracking_active else C_RED
            cv2.putText(frame, v, (x + 60, yy), self._mono, 0.9, color, 1, cv2.LINE_AA)

    # --------------------------------------------------------- hand panels

    def _draw_hand_panels(
        self,
        frame: np.ndarray,
        hands: List[HandData],
        gestures: List[GestureResult],
    ) -> None:
        # One compact panel per hand, stacked on the bottom-left.
        base_x = 14
        base_y = self.height - 24
        for idx, (hand, gest) in enumerate(zip(hands, gestures)):
            panel_h = 96
            panel_w = 250
            y = base_y - panel_h - idx * (panel_h + 8)
            self._panel(frame, base_x, y, panel_w, panel_h)
            title = f"HAND {idx + 1}  |  {hand.handedness.upper()}"
            cv2.putText(frame, title, (base_x + 8, y + 16), self._mono, 0.9,
                        C_CYAN, 1, cv2.LINE_AA)
            # Divider
            cv2.line(frame, (base_x + 8, y + 22), (base_x + panel_w - 8, y + 22),
                     C_DIM, 1, cv2.LINE_AA)

            gesture_color = C_ORANGE if gest.name != "None" else C_DIM
            rows = [
                ("GESTURE", gest.name, gesture_color),
                ("THUMB", f"{hand.thumb_angle:5.1f} deg", C_WHITE),
                ("ORIENT", f"{hand.hand_orientation:5.1f} deg", C_WHITE),
                ("CONF", f"{hand.confidence * 100:4.0f}%", C_WHITE),
            ]
            for r, (k, v, col) in enumerate(rows):
                yy = y + 36 + r * 14
                cv2.putText(frame, k, (base_x + 8, yy), self._mono, 0.8,
                            C_BLUE, 1, cv2.LINE_AA)
                cv2.putText(frame, v, (base_x + 64, yy), self._mono, 0.8,
                            col, 1, cv2.LINE_AA)

            # Finger extension mini-bar
            bar_y = y + panel_h - 10
            cv2.putText(frame, "FINGERS", (base_x + 8, bar_y), self._mono, 0.7,
                        C_BLUE, 1, cv2.LINE_AA)
            bx = base_x + 64
            for fi, ext in enumerate(hand.finger_extended):
                col = C_ORANGE if ext else C_DIM
                cv2.rectangle(frame, (bx + fi * 26, bar_y - 8), (bx + fi * 26 + 22, bar_y - 2),
                              col, -1, cv2.LINE_AA)

        # Bottom-right: live palm coordinate readout for the first hand.
        if hands:
            hand = hands[0]
            pc = hand.palm_center
            wr = hand.wrist
            x = self.width - 200
            y = self.height - 64
            self._panel(frame, x - 8, y - 6, 192, 58)
            cv2.putText(frame, "COORDINATES", (x, y), self._mono, 0.8,
                        C_CYAN, 1, cv2.LINE_AA)
            cv2.putText(frame, f"PALM  {pc[0]:6.1f},{pc[1]:6.1f}", (x, y + 16),
                        self._mono, 0.8, C_WHITE, 1, cv2.LINE_AA)
            cv2.putText(frame, f"WRIST {wr[0]:6.1f},{wr[1]:6.1f}", (x, y + 32),
                        self._mono, 0.8, C_WHITE, 1, cv2.LINE_AA)

    # ------------------------------------------------------- shortcut legend

    def _draw_shortcut_legend(self, frame: np.ndarray) -> None:
        keys = [
            ("H", "HUD"),
            ("G", "Gesture"),
            ("J", "Joints"),
            ("E", "Effects"),
            ("M", "Mirror"),
            ("S", "Shot"),
            ("Q", "Quit"),
        ]
        # Compact horizontal strip along the very bottom.
        x0 = 14
        y = self.height - 14
        total_w = sum(54 for _ in keys) + 8
        # No backing panel here to keep it light; just faint text.
        x = x0
        for k, label in keys:
            cv2.putText(frame, k, (x, y), self._mono, 0.8, C_ORANGE, 1, cv2.LINE_AA)
            cv2.putText(frame, label, (x + 12, y), self._mono, 0.7, C_DIM, 1, cv2.LINE_AA)
            x += 54

    # ----------------------------------------------------------------- hint

    def _draw_hint(self, frame: np.ndarray, hint: Tuple[str, float]) -> None:
        text, expire_at = hint
        now = time.monotonic()
        if now > expire_at:
            return
        # Centered, fading.
        (tw, th), _ = cv2.getTextSize(text, self._font, 0.7, 2)
        cx = (self.width - tw) // 2
        cy = self.height - 60
        self._panel(frame, cx - 12, cy - th - 6, tw + 24, th + 14)
        cv2.putText(frame, text, (cx, cy), self._font, 0.7, C_CYAN, 2, cv2.LINE_AA)

    # --------------------------------------------------------------- helper

    def _panel(self, frame: np.ndarray, x: int, y: int, w: int, h: int) -> None:
        """Semi-transparent dark panel with a cyan border."""
        x = max(0, x)
        y = max(0, y)
        w = max(1, w)
        h = max(1, h)
        if x + w > self.width:
            w = self.width - x
        if y + h > self.height:
            h = self.height - y
        overlay = frame[y:y + h, x:x + w]
        dark = np.full_like(overlay, C_DARK, dtype=np.uint8)
        cv2.addWeighted(dark, self._panel_alpha, overlay, 1.0 - self._panel_alpha, 0, overlay)
        cv2.rectangle(frame, (x, y), (x + w, y + h), C_CYAN, 1, cv2.LINE_AA)
