"""HOLO-X configuration constants.

Central place for tunable parameters so the rest of the codebase stays
free of magic numbers. All colour values are stored in BGR order because
OpenCV draws in BGR.
"""

import os

# ---------------------------------------------------------------------------
# Window / camera
# ---------------------------------------------------------------------------
WINDOW_NAME = "HOLO-X"
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAMERA_INDEX = 0
CAMERA_BACKEND = None  # None = auto; set to cv2.CAP_V4L2 on Linux if needed

# ---------------------------------------------------------------------------
# Colour palette (BGR tuples, derived from the required hex codes)
#   Electric cyan : #00E5FF -> (255, 229, 0)
#   Neon blue     : #007BFF -> (255, 123, 0)
#   Plasma orange : #FF7900 -> (0, 121, 255)
#   White         : #FFFFFF -> (255, 255, 255)
#   Dark bg       : #050A12 -> (18, 10, 5)
# ---------------------------------------------------------------------------
COLOR_CYAN = (255, 229, 0)
COLOR_BLUE = (255, 123, 0)
COLOR_ORANGE = (0, 121, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_DARK = (18, 10, 5)
COLOR_DIM = (40, 40, 50)
COLOR_RED = (0, 0, 200)
COLOR_GREEN = (0, 200, 120)

# ---------------------------------------------------------------------------
# MediaPipe Hands settings (tuned for low-end CPU)
# ---------------------------------------------------------------------------
MAX_NUM_HANDS = 2
MIN_DETECTION_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.5
MODEL_COMPLEXITY = 0  # 0 = lite, fastest on CPU

# ---------------------------------------------------------------------------
# Smoothing / temporal filtering
# ---------------------------------------------------------------------------
LANDMARK_SMOOTHING = 0.45   # EMA factor (0..1); higher = smoother but laggier
GESTURE_COOLDOWN = 0.45     # seconds before a new gesture can be reported
GESTURE_VOTE_WINDOW = 5     # frames of history used for majority voting
FPS_SMOOTHING = 0.15        # EMA factor for the FPS readout

# ---------------------------------------------------------------------------
# Glow / visual settings
# ---------------------------------------------------------------------------
GLOW_BLUR = 21              # Gaussian kernel size (odd)
GLOW_INTENSITY = 0.9        # blend weight of the glow layer
SKELETON_THICKNESS = 2
JOINT_RADIUS = 4
HUD_FONT = "monospace"      # cv2 font family for the HUD text
HUD_SCALE = 0.45
HUD_THICKNESS = 1

# ---------------------------------------------------------------------------
# File system
# ---------------------------------------------------------------------------
CAPTURE_DIR = "captures"
ASSET_DIR = "assets"
HAND_MODEL_PATH = os.path.join(ASSET_DIR, "hand_landmarker.task")
