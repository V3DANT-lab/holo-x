"""HOLO-X main entry point.

Wires together the webcam pipeline, hand tracker, gesture recogniser,
holographic effects, HUD and display modules. Handles keyboard
shortcuts and all recoverable error conditions without crashing.
"""

from __future__ import annotations

import os
import sys
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config
from holo import tracker as tracker_mod
from holo.tracker import HandData, HandTracker
from holo.gestures import GestureRecognizer, GESTURE_NONE, GestureResult
from holo.effects import HoloEffects
from holo.hud import HUD
from holo.display import Display


# ---------------------------------------------------------------------------
# FPS helper
# ---------------------------------------------------------------------------
class FPSCounter:
    """Exponentially smoothed FPS counter."""

    def __init__(self, smoothing: float = config.FPS_SMOOTHING) -> None:
        self._smoothing = smoothing
        self._value = 0.0
        self._last: Optional[float] = None

    @property
    def value(self) -> float:
        return self._value

    def tick(self) -> float:
        now = time.monotonic()
        if self._last is None:
            dt = 0.0
        else:
            dt = now - self._last
        self._last = now
        if dt <= 0.0:
            return self._value
        instant = 1.0 / dt
        if self._value <= 0.0:
            self._value = instant
        else:
            self._value = self._value * (1 - self._smoothing) + instant * self._smoothing
        return self._value


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
class HoloXApp:
    def __init__(self, camera_index: int = config.CAMERA_INDEX) -> None:
        self.camera_index = camera_index
        self.width = config.FRAME_WIDTH
        self.height = config.FRAME_HEIGHT

        # Feature toggles
        self.hud_on = True
        self.gestures_on = True
        self.joints_on = True
        self.effects_on = True
        self.mirror = True

        # Hint banner (text, expire_at)
        self.hint: Optional[Tuple[str, float]] = None

        # Will be initialised in run()
        self.tracker: Optional[HandTracker] = None
        self.gesture_rec = GestureRecognizer()
        self.effects: Optional[HoloEffects] = None
        self.hud: Optional[HUD] = None
        self.display = Display()
        self.fps = FPSCounter()
        self._hand_counter = 0  # used to refresh gesture histories

    # ------------------------------------------------------------- run loop

    def run(self) -> int:
        # --- dependency check -------------------------------------------------
        if not tracker_mod.mediapipe_available():
            err = tracker_mod.mediapipe_import_error()
            self._fatal(
                "MEDIAPIPE NOT AVAILABLE",
                [
                    "MediaPipe could not be imported.",
                    f"Reason: {err}",
                    "",
                    "Install dependencies with:",
                    "  pip install -r requirements.txt",
                ],
            )
            return 1

        # --- camera open ------------------------------------------------------
        cap = self._open_camera()
        if cap is None or not cap.isOpened():
            self._fatal(
                "CAMERA UNAVAILABLE",
                [
                    f"Could not open camera index {self.camera_index}.",
                    "",
                    "Troubleshooting:",
                    " * Check the camera is connected and not in use.",
                    " * Confirm permissions: sudo usermod -aG video $USER",
                    " * Try another index: python main.py --camera 1",
                    " * On Linux set export OPENCV_CAMERA_BACKEND=V4L2",
                ],
            )
            return 2

        # --- subsystem init ---------------------------------------------------
        try:
            self.tracker = HandTracker(self.width, self.height)
        except Exception as exc:
            self._fatal("TRACKER INIT FAILED", [str(exc), "", "Reinstall mediapipe: pip install mediapipe"])
            return 3

        self.effects = HoloEffects(self.width, self.height)
        self.hud = HUD(self.width, self.height)

        try:
            cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        except cv2.error as exc:
            print(
                f"HOLO-X: OpenCV has no GUI backend "
                f"({config.WINDOW_NAME} window cannot be created).",
                file=sys.stderr,
            )
            print(f"        Reason: {exc}", file=sys.stderr)
            print(
                "        Install a GUI-capable OpenCV build (GTK/HighGUI support).",
                file=sys.stderr,
            )
            if self.tracker is not None:
                self.tracker.close()
            return 4
        self._show_hint("HOLO-X ONLINE")

        # --- main loop --------------------------------------------------------
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    self._show_hint("CAMERA FRAME DROPPED")
                    continue

                # Resize to our working resolution for predictable CPU load.
                if frame.shape[1] != self.width or frame.shape[0] != self.height:
                    frame = cv2.resize(frame, (self.width, self.height),
                                       interpolation=cv2.INTER_AREA)

                if self.mirror:
                    frame = cv2.flip(frame, 1)

                # Dark holographic tint applied early so effects blend well.
                self.display.apply_background_tint(frame)

                # --- tracking ------------------------------------------------
                hands: List[HandData] = []
                gestures: List[GestureResult] = []
                try:
                    results = self.tracker.process(frame)
                    hands = self.tracker.extract(results)
                except Exception as exc:
                    # A transient MediaPipe error should not kill the app.
                    self._show_hint(f"TRACK ERR: {exc}")

                # --- gestures ------------------------------------------------
                if hands:
                    # Assign stable-ish per-frame IDs based on handedness.
                    for idx, hand in enumerate(hands):
                        hid = f"{hand.handedness}_{idx}"
                        if self.gestures_on:
                            gestures.append(self.gesture_rec.recognize(hand, hid))
                        else:
                            gestures.append(GestureResult(
                                name=GESTURE_NONE, raw=GESTURE_NONE,
                                confidence=0.0, last_change=time.monotonic(),
                            ))
                else:
                    # No hand: reset histories so stale gestures don't linger.
                    self.gesture_rec.reset()

                # --- effects --------------------------------------------------
                self.effects.tick()
                if self.effects_on and hands:
                    gesture_names = [g.name for g in gestures]
                    self.effects.render(
                        frame, hands, gesture_names,
                        joints=self.joints_on,
                    )

                # --- HUD ------------------------------------------------------
                if self.hud_on:
                    self.hud.render(
                        frame, hands, gestures,
                        fps=self.fps.value,
                        tracking_active=bool(hands),
                        gesture_detection_on=self.gestures_on,
                        effects_on=self.effects_on,
                        joints_on=self.joints_on,
                        mirror=self.mirror,
                        show_hint=self.hint,
                    )

                if not hands and self.hud_on:
                    self.display.draw_no_hand(frame)

                self.fps.tick()

                # --- present --------------------------------------------------
                cv2.imshow(config.WINDOW_NAME, frame)

                # --- keyboard -------------------------------------------------
                key = cv2.waitKey(1) & 0xFF
                if key == 0xFF:
                    continue
                if self._handle_key(key, frame):
                    break
        except KeyboardInterrupt:
            pass
        finally:
            if self.tracker is not None:
                self.tracker.close()
            cap.release()
            cv2.destroyAllWindows()
        return 0

    # ----------------------------------------------------------- camera open

    def _open_camera(self) -> Optional[cv2.VideoCapture]:
        backend = config.CAMERA_BACKEND
        if backend is None:
            cap = cv2.VideoCapture(self.camera_index)
        else:
            cap = cv2.VideoCapture(self.camera_index, backend)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        # Drop FPS hint; some low-end webcams ignore this.
        cap.set(cv2.CAP_PROP_FPS, 30)
        # Warm-up read so the auto-exposure settles.
        for _ in range(3):
            cap.read()
        return cap

    # ----------------------------------------------------------- key handling

    def _handle_key(self, key: int, frame: np.ndarray) -> bool:
        """Return True to quit the app."""
        key_l = chr(key).lower() if 0 <= key < 256 else ""
        if key == 27 or key_l == "q":           # ESC / Q
            self._show_hint("SHUTTING DOWN")
            return True
        elif key_l == "h":
            self.hud_on = not self.hud_on
            self._show_hint("HUD " + ("ON" if self.hud_on else "OFF"))
        elif key_l == "g":
            self.gestures_on = not self.gestures_on
            self.gesture_rec.reset()
            self._show_hint("GESTURES " + ("ON" if self.gestures_on else "OFF"))
        elif key_l == "j":
            self.joints_on = not self.joints_on
            self._show_hint("JOINTS " + ("ON" if self.joints_on else "OFF"))
        elif key_l == "e":
            self.effects_on = not self.effects_on
            self._show_hint("EFFECTS " + ("ON" if self.effects_on else "OFF"))
        elif key_l == "m":
            self.mirror = not self.mirror
            self._show_hint("MIRROR " + ("ON" if self.mirror else "OFF"))
        elif key_l == "s":
            try:
                path = self.display.screenshot(frame)
                self._show_hint(f"SHOT: {os.path.basename(path)}")
            except Exception as exc:
                self._show_hint(f"SHOT ERR: {exc}")
        return False

    # ------------------------------------------------------------- utilities

    def _show_hint(self, text: str, duration: float = 1.6) -> None:
        self.hint = (text, time.monotonic() + duration)

    def _fatal(self, title: str, body: List[str]) -> None:
        """Show a fatal error card in a window then exit."""
        blank = np.full((self.height, self.width, 3), config.COLOR_DARK, dtype=np.uint8)
        Display.draw_message(blank, title, body, color=config.COLOR_RED)
        cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.imshow(config.WINDOW_NAME, blank)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args(argv: List[str]):
    camera = config.CAMERA_INDEX
    i = 1
    while i < len(argv):
        a = argv[i]
        if a in ("-c", "--camera"):
            if i + 1 < len(argv):
                camera = int(argv[i + 1])
                i += 2
                continue
        elif a in ("-h", "--help"):
            print("HOLO-X usage: python main.py [--camera INDEX]")
            print("  -c, --camera INDEX   webcam index (default 0)")
            print("  -h, --help           show this help")
            sys.exit(0)
        i += 1
    return camera


def main() -> int:
    camera = _parse_args(sys.argv)
    app = HoloXApp(camera_index=camera)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
