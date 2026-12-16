# HOLO-X

**Real-Time Holographic Hand Tracking HUD**

HOLO-X turns your webcam into a futuristic holographic interface. It detects
your hand in real time using MediaPipe, recognises eight gestures, and renders
a premium, animated holographic HUD — concentric palm rings, rotating arc
segments, a glowing finger skeleton, orange energy paths, a plasma orb and
corner brackets — all with pure OpenCV drawing on the CPU.

The **3D-styled** renderer goes further: it uses MediaPipe's real
per-landmark z-depth to shade the skeleton, and draws a true-rotating
wireframe icosahedron, a 3D gyroscope, and a perspective floor grid around
your hand — all perspective-projected from 3-space to the screen.

![HOLO-X montage](assets/holox_montage.png)

*Top-left: Open Palm · Top-right: Peace · Bottom-left: Pointing · Bottom-right: Thumbs Up*

---

## Features

- **21-landmark hand tracking** via MediaPipe Tasks (CPU delegate, lite model),
  including the real **z-depth coordinate** for each landmark.
- **Temporal smoothing** — per-hand exponential moving average kills jitter.
- **8 recognised gestures**: Open Palm, Fist, Thumbs Up, Peace, Pointing,
  OK Sign, Pinch, Three Finger — each with cooldown + majority-vote smoothing.
- **3D-styled holographic effects**:
  - **3D gyroscope** — three orthogonal great-circle rings, true-rotated in
    3-space and perspective-projected, tumbling around the palm.
  - **Rotating wireframe icosahedron** (12 vertices / 30 edges) around the
    hand, with front-facing edges and vertices glowing brighter.
  - **Perspective floor grid** that recedes below the hand (Tron-style).
  - **Depth-shaded skeleton** — segment thickness, brightness and colour
    shift follow the real per-landmark z (atmospheric perspective: distant
    points fade toward blue).
  - **3D plasma orb** — radial-gradient sphere with an off-centre specular
    highlight so it reads as a solid ball, not a flat disc.
  - **3D corner brackets** with skew and a depth-offset back rectangle.
  - Concentric palm rings, orange energy paths, floating data ticks.
- **Gesture-triggered effects**: full rings on open palm, interface collapse
  on fist, energy orb on pinch, expanding elliptical ring burst on peace,
  confirmation pulse on thumbs up, tapered targeting beam on point.
- **Sophisticated colour palette**: electric cyan `#00E5FF`, neon blue
  `#007BFF`, plasma orange `#FF7900`, white `#FFFFFF`, dark `#050A12`.
- **Glow rendering** via GaussianBlur scratch buffer + additive blending.
- **Full HUD**: HOLO-X branding, live FPS, tracking status, active gesture,
  handedness, thumb angle, hand orientation, confidence, finger-extension bar,
  palm/wrist coordinates, and a keyboard-shortcut legend.
- **Designed for low-end hardware** — AMD E2 / 4 GB RAM / integrated graphics.
  640×480 frames, lite model, CPU-only, reusable draw buffers, all effects
  individually toggleable. The 3D maths touch only ~50 vertices/frame, so the
  cost is negligible versus the MediaPipe inference.
- **Robust error handling** — camera unavailable, missing model, missing
  dependencies, dropped frames: all surfaced as readable on-screen messages
  instead of crashes.

---

## Project structure

```
HOLO-X/
├── main.py                 # Entry point: webcam loop + keyboard shortcuts
├── config.py               # All tunable constants (colours, model path, etc.)
├── requirements.txt
├── run.sh                  # One-command launch (creates venv, installs, runs)
├── smoke_test.py           # Offline test: geometry, gestures, demo render
├── generate_readme_assets.py
├── README.md
│
├── holo/
│   ├── __init__.py
│   ├── geometry.py         # Pure-math helpers: distance, angles, bounding box
│   ├── tracker.py          # MediaPipe Tasks wrapper + smoothing + HandData
│   ├── gestures.py         # 8-gesture classifier with voting + cooldown
│   ├── effects.py          # All holographic visuals + glow pipeline
│   ├── hud.py              # Text/panel HUD overlay
│   └── display.py          # Background tint, screenshots, error cards
│
├── assets/
│   ├── hand_landmarker.task   # Bundled MediaPipe model (offline use)
│   ├── holox_demo.png         # Single-hand screenshot
│   ├── holox_demo_fist.png    # Fist (collapsed interface) screenshot
│   ├── holox_montage.png      # 4-gesture montage (used above)
│   └── README.md
│
└── captures/              # Screenshots saved with the S key land here
```

Each module has a single, clearly defined responsibility and a docstring
explaining it.

---

## Requirements

- **Python 3.10 – 3.12** (MediaPipe 1.x does not yet support 3.13)
- **Linux** (tested on Debian/Ubuntu). Also works on macOS/Windows with the
  same dependencies; on Linux you need `libegl1` and `libglib2.0-0` installed
  system-wide (they ship with every desktop Linux).
- A webcam (built-in or USB)
- No GPU, no internet connection after install

### Python dependencies

```
opencv-python>=4.8.0
mediapipe>=0.10.9
numpy>=1.24.0
```

---

## Installation (Linux)

```bash
# 1. Clone or copy the HOLO-X folder, then enter it
cd HOLO-X

# 2. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Make sure your user can access the webcam
sudo usermod -aG video $USER
# log out and back in (or reboot) for the group change to take effect

# 5. Run
python main.py
```

### One-command launch

```bash
chmod +x run.sh
./run.sh
```

`run.sh` creates the venv, installs dependencies, prints the shortcut legend
and launches the app. Extra arguments are forwarded to `main.py`, e.g.
`./run.sh --camera 1`.

---

## Camera troubleshooting

| Symptom | Fix |
|---|---|
| `CAMERA UNAVAILABLE` card on startup | Camera is in use by another app (browser, Zoom, Cheese). Close it and retry. |
| Black frame / no tracking | Try another index: `python main.py --camera 1` or `--camera 2`. |
| `libEGL.so.1: cannot open shared object file` | Install Mesa EGL: `sudo apt install libegl1 libgles2` |
| Permission denied opening `/dev/video0` | `sudo usermod -aG video $USER` then re-login. |
| MediaPipe import error | Reinstall: `pip install --force-reinstall mediapipe` |
| Lag on a very weak CPU | Press `E` to toggle effects off, `J` to hide joints. Drop `MAX_NUM_HANDS` to 1 in `config.py`. |

If you have multiple cameras and the wrong one opens, pass its index:

```bash
python main.py --camera 0
python main.py --camera 1
```

---

## Keyboard shortcuts

| Key | Action |
|---|---|
| **H** | Toggle the HUD overlay |
| **G** | Toggle gesture detection |
| **J** | Toggle joint markers |
| **E** | Toggle holographic effects |
| **M** | Toggle camera mirror |
| **S** | Capture a screenshot to `captures/` |
| **Q** / **ESC** | Exit the application |

A brief confirmation hint flashes at the bottom-centre for every toggle.

---

## How it works

### Tracking pipeline

1. OpenCV reads a 640×480 BGR frame from the webcam.
2. If mirror is on, the frame is flipped horizontally (so handedness matches
   the user's perspective).
3. A dark holographic tint is blended in for the premium look.
4. MediaPipe's `HandLandmarker` (VIDEO mode, CPU delegate, lite model) runs on
   the frame and returns up to 2 hands × 21 normalised landmarks.
5. Landmarks are converted to pixel space and smoothed per-hand with an
   exponential moving average (`LANDMARK_SMOOTHING = 0.45`).
6. Higher-level descriptors are derived: palm centre, wrist, fingertips, thumb
   angle, hand orientation, finger-extension flags, palm size (scale reference),
   and fingertip spread.

### Gesture recognition

Each finger's extension is decided by two tests combined:

- **Non-thumb fingers**: the tip is farther from the wrist than the PIP joint,
  **and** the PIP joint angle exceeds 150° (open joint).
- **Thumb**: the tip-to-index-MCP distance exceeds 62 % of the palm size.

The raw per-frame gesture is pushed into a rolling window of 5 frames and the
majority vote wins. A gesture only "commits" after the cooldown
(`GESTURE_COOLDOWN = 0.45 s`) elapses, preventing flicker between similar
gestures. A true pinch is distinguished from a tightly-curled fist by checking
that the thumb-index meeting point sits well away from the wrist.

### Holographic effects (3D-styled)

All glowing elements are drawn onto a reusable black scratch buffer
(`_scratch`), blurred once with `GaussianBlur(21×21)`, then additively blended
onto the live frame. Crisp core lines are drawn directly on the frame afterward
for sharpness. This confines the expensive blur to a single operation per
frame and keeps memory allocations minimal.

The **3D look** is produced by four mechanisms:

1. **Real depth from MediaPipe** — every landmark carries a `z` value
   (relative depth, wrist ≈ 0, fingertips typically −0.05..−0.15). The
   skeleton, energy paths, joint markers and data ticks all modulate their
   thickness, brightness and colour by this z. Distant points are dimmed and
   shifted toward blue (atmospheric perspective); near points are brighter
   and whiter.

2. **3D projection** — `holo.geometry.project_perspective` applies a pinhole
   camera model (`cam_dist`, `focal`) to abstract 3D points. The gyroscope
   rings, icosahedron and octahedron are defined as true 3D vertex sets,
   rotated by `rotate_xyz` each frame, then projected to 2D. Front-facing
   edges/vertices glow brighter because their projection scale is larger.

3. **Radial-gradient shading** — the plasma orb is built from ~10 concentric
   circles stepping from a dark blue rim through orange to a white core, plus
   an off-centre specular highlight. This makes it read as a lit 3D sphere.

4. **Perspective floor grid** — longitudinal lines converge to a vanishing
   point above the hand and latitudinal lines scroll toward it, producing a
   Tron-style receding plane.

Effects driven by the internal clock (`HoloEffects.tick`):

- 3D gyroscope: 3 orthogonal rings, true-rotated, perspective-projected
- Rotating wireframe icosahedron (12 verts / 30 edges) with depth-glowing vertices
- Perspective floor grid (Tron-style, animated scroll)
- Concentric palm rings (3 layers, pulsing)
- Depth-shaded glowing skeleton along all 21 connections
- Orange energy paths along the four non-thumb fingers with pulsing tip dots
- 3D plasma orb (radial-gradient sphere + specular highlight)
- 3D corner brackets with skew + depth-offset back rectangle
- Depth-modulated joint markers at all 21 landmarks
- Floating crosshair data ticks + mini depth bars next to each fingertip
- Per-gesture special effects (elliptical ring burst, confirmation pulse,
  tapered targeting beam…)

All effects are individually toggleable at runtime for performance tuning.

---

## Performance notes

HOLO-X is designed for an **AMD E2 / 4 GB RAM / integrated Radeon** class
machine. Design choices that keep it fast on CPU:

- MediaPipe **model complexity 0** (lite) and **CPU delegate** — no GPU path.
- Frame size fixed at **640×480**; larger frames are down-scaled.
- A single reusable scratch buffer for all glow drawing — no per-frame
  allocation.
- One `GaussianBlur` per frame, not per element.
- All visual subsystems (HUD, effects, joints, gestures) are independently
  toggleable so you can shed work on weaker hardware.
- `MAX_NUM_HANDS` defaults to 2 but can be set to 1 in `config.py` for a
  measurable speed-up.

The on-screen FPS counter reflects real measured throughput; HOLO-X does not
promise a fixed frame rate because it depends on the webcam, CPU load and
lighting.

---

## Screenshots

| Open Palm (full rings) | Fist (collapsed interface) |
|---|---|
| ![open palm](assets/holox_demo.png) | ![fist](assets/holox_demo_fist.png) |

---

## Testing without a webcam

An offline smoke test exercises the geometry helpers, all eight gesture
classifiers and the full effects+HUD render pipeline using synthetic hand
data — no camera or GPU needed:

```bash
python smoke_test.py
```

Expected output: `8/8 passed` gestures and a regenerated `assets/holox_demo.png`.

---

## Configuration

All tunables live in [`config.py`](config.py):

- Camera index, frame size, window name
- Colour palette (BGR tuples)
- MediaPipe: `MAX_NUM_HANDS`, confidences, `MODEL_COMPLEXITY`
- Smoothing: `LANDMARK_SMOOTHING`, `GESTURE_COOLDOWN`, `GESTURE_VOTE_WINDOW`
- Glow: `GLOW_BLUR`, `GLOW_INTENSITY`, line thicknesses
- Model path: `assets/hand_landmarker.task`

---

## License

Original implementation. Use it, learn from it, modify it. The bundled
`hand_landmarker.task` model is Google's MediaPipe model distributed under the
Apache 2.0 license.
