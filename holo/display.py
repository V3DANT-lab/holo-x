"""Display utilities: background tint, screenshots and error overlays."""

from __future__ import annotations

import os
import time
from typing import List

import cv2
import numpy as np

import config

C_DARK = config.COLOR_DARK
C_CYAN = config.COLOR_CYAN
C_RED = config.COLOR_RED
C_WHITE = config.COLOR_WHITE
C_BLUE = config.COLOR_BLUE


class Display:
    """Handles final frame cosmetics, screenshot capture and error banners."""

    def __init__(self, capture_dir: str = config.CAPTURE_DIR) -> None:
        self.capture_dir = capture_dir
        os.makedirs(self.capture_dir, exist_ok=True)

    # ------------------------------------------------------- background tint

    @staticmethod
    def apply_background_tint(frame: np.ndarray) -> None:
        """Blend a subtle dark holographic tint into the camera frame.

        In-place operation. Gives the whole scene the dark, premium
        holographic look without hiding the user's hand.
        """
        dark = np.full_like(frame, C_DARK, dtype=np.uint8)
        cv2.addWeighted(dark, 0.28, frame, 0.72, 0, frame)

    # --------------------------------------------------------------- capture

    def screenshot(self, frame: np.ndarray) -> str:
        """Save *frame* to the captures directory; return the file path."""
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = f"holox_{ts}.png"
        path = os.path.join(self.capture_dir, filename)
        cv2.imwrite(path, frame)
        return path

    # ------------------------------------------------------------- messages

    @staticmethod
    def draw_message(
        frame: np.ndarray,
        title: str,
        body: List[str],
        *,
        color=None,
    ) -> None:
        """Draw a centred message card with a title and body lines."""
        if color is None:
            color = C_CYAN
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_DUPLEX
        mono = cv2.FONT_HERSHEY_PLAIN
        # Measure
        (tw, th), _ = cv2.getTextSize(title, font, 0.9, 2)
        body_lines = body or []
        max_bw = 0
        for line in body_lines:
            (bw, _), _ = cv2.getTextSize(line, mono, 1.0, 1)
            max_bw = max(max_bw, bw)
        box_w = max(tw, max_bw) + 60
        box_h = th + len(body_lines) * 22 + 50
        x = (w - box_w) // 2
        y = (h - box_h) // 2
        # Backing
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + box_w, y + box_h), C_DARK, -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
        # Border
        cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), color, 2, cv2.LINE_AA)
        # Title
        cv2.putText(frame, title, (x + 30, y + th + 12), font, 0.9, color, 2, cv2.LINE_AA)
        cv2.line(frame, (x + 30, y + th + 22), (x + box_w - 30, y + th + 22),
                 C_BLUE, 1, cv2.LINE_AA)
        # Body
        for i, line in enumerate(body_lines):
            cv2.putText(frame, line, (x + 30, y + th + 48 + i * 22),
                        mono, 1.0, C_WHITE, 1, cv2.LINE_AA)

    @staticmethod
    def draw_no_hand(frame: np.ndarray) -> None:
        """Lightweight 'searching for hand' banner, bottom-centre."""
        h, w = frame.shape[:2]
        text = "SCANNING FOR HAND..."
        font = cv2.FONT_HERSHEY_DUPLEX
        (tw, th), _ = cv2.getTextSize(text, font, 0.6, 1)
        x = (w - tw) // 2
        y = h - 40
        overlay = frame[y - 16:y + 6, x - 16:x + tw + 16]
        if overlay.size:
            dark = np.full_like(overlay, C_DARK, dtype=np.uint8)
            cv2.addWeighted(dark, 0.6, overlay, 0.4, 0, overlay)
        cv2.rectangle(frame, (x - 16, y - 16), (x + tw + 16, y + 6), C_BLUE, 1, cv2.LINE_AA)
        cv2.putText(frame, text, (x, y), font, 0.6, C_CYAN, 1, cv2.LINE_AA)
        # Blinking dot
        blink = int(0.5 + 0.5 * (time.time() % 1.0 > 0.5))
        if blink:
            cv2.circle(frame, (x - 28, y - 6), 4, C_CYAN, -1, cv2.LINE_AA)
