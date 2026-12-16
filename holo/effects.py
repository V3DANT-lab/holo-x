"""3D-styled holographic visual effects rendered with pure OpenCV drawing.

Enhanced holographic renderer.  Every glow element is drawn onto a
reusable black scratch buffer, blurred once, and additively blended onto
the live frame.  The 3D look comes from:

* A **3D gyroscope** — three orthogonal great-circle rings, true-rotated
  in 3-space and perspective-projected, that tumble around the palm.
* A **rotating wireframe icosahedron** around the palm — vertices glow
  brighter when they face the camera (atmospheric perspective).
* A **perspective floor grid** that recedes below the hand (Tron-style).
* A **depth-shaded skeleton** whose segment thickness, brightness and
  colour shift follow MediaPipe's real per-landmark z-coordinate.
* A **radial-gradient plasma orb** with an off-centre specular highlight
  so it reads as a 3D sphere, not a flat disc.
* **3D corner brackets** with skew and depth-faded inner edges.
* **Floating 3D data panels** drawn with a slight perspective skew.

All 3D maths (rotation, projection, colour lerp) lives in
``holo.geometry`` so this module stays about drawing, not arithmetic.
"""

from __future__ import annotations

import math
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from holo.geometry import (
    Point,
    Point3D,
    bounding_box,
    circle_points_3d,
    clamp,
    lerp_color,
    project_perspective,
    rotate_xyz,
    scale_color,
    to_int_point,
)
from holo.gestures import (
    GESTURE_FIST,
    GESTURE_NONE,
    GESTURE_OK,
    GESTURE_OPEN_PALM,
    GESTURE_PEACE,
    GESTURE_PINCH,
    GESTURE_POINT,
    GESTURE_THREE_FINGER,
    GESTURE_THUMBS_UP,
)
from holo.tracker import HAND_CONNECTIONS, HandData

import config

# Re-exported colours for convenience.
C_CYAN = config.COLOR_CYAN
C_BLUE = config.COLOR_BLUE
C_ORANGE = config.COLOR_ORANGE
C_WHITE = config.COLOR_WHITE
C_DARK = config.COLOR_DARK

# ---------------------------------------------------------------------------
# Icosahedron definition (12 vertices, 30 edges)
# ---------------------------------------------------------------------------
_PHI = (1.0 + math.sqrt(5.0)) / 2.0  # golden ratio
_ICOSA_VERTS: List[Point3D] = [
    (-1,  _PHI, 0), ( 1,  _PHI, 0), (-1, -_PHI, 0), ( 1, -_PHI, 0),
    (0, -1,  _PHI), (0,  1,  _PHI), (0, -1, -_PHI), (0,  1, -_PHI),
    ( _PHI, 0, -1), ( _PHI, 0,  1), (-_PHI, 0, -1), (-_PHI, 0,  1),
]
_ICOSA_EDGES = [
    (0,1),(0,5),(0,7),(0,10),(0,11),
    (1,5),(1,7),(1,8),(1,9),
    (2,3),(2,4),(2,6),(2,10),(2,11),
    (3,4),(3,6),(3,8),(3,9),
    (4,5),(4,9),(4,11),
    (5,9),(5,11),
    (6,7),(6,8),(6,10),
    (7,8),(7,10),
    (8,9),
    (10,11),
]

# Octahedron (6 vertices, 12 edges) — a lighter secondary polyhedron.
_OCTA_VERTS: List[Point3D] = [
    (1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1),
]
_OCTA_EDGES = [
    (0,2),(0,3),(0,4),(0,5),(1,2),(1,3),(1,4),(1,5),
    (2,4),(2,5),(3,4),(3,5),
]

# 3D projection camera constants (abstract units; *unit* maps to pixels).
_CAM_DIST = 3.2
_FOCAL = 420.0


class HoloEffects:
    """Renders all 3D-styled holographic elements for the tracked hands."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.time = 0.0
        self._last_ts: Optional[float] = None
        self._scratch = np.zeros((height, width, 3), dtype=np.uint8)
        # Particle system: list of (x, y, vx, vy, life, max_life, color)
        self._particles: List[Tuple[float, float, float, float, float, float, Tuple[int, int, int]]] = []
        # Trail history for motion blur effect
        self._trail_history: List[List[Tuple[float, float]]] = []
        self._max_trail_length = 8

    # ------------------------------------------------------------------ tick

    def tick(self) -> float:
        """Advance the internal clock. Returns elapsed dt in seconds."""
        now = time.monotonic()
        if self._last_ts is None:
            dt = 0.0
        else:
            dt = now - self._last_ts
        self._last_ts = now
        dt = clamp(dt, 0.0, 0.1)
        self.time += dt
        return dt

    @property
    def pulse(self) -> float:
        """0..1 breathing value driven by a slow sine wave."""
        return 0.5 + 0.5 * math.sin(self.time * 2.4)

    @property
    def rainbow(self) -> Tuple[int, int, int]:
        """Cycling rainbow color based on time."""
        hue = (self.time * 0.5) % 1.0
        return self._hsv_to_bgr(hue, 1.0, 1.0)

    @staticmethod
    def _hsv_to_bgr(h: float, s: float, v: float) -> Tuple[int, int, int]:
        """Convert HSV (0-1) to BGR tuple."""
        import colorsys
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        return (int(b * 255), int(g * 255), int(r * 255))

    def _update_particles(self, dt: float) -> None:
        """Update particle positions and remove dead particles."""
        alive = []
        for x, y, vx, vy, life, max_life, color in self._particles:
            x += vx * dt * 60
            y += vy * dt * 60
            life -= dt
            if life > 0:
                alive.append((x, y, vx, vy, life, max_life, color))
        self._particles = alive

    def _emit_particles(self, center: Tuple[float, float], count: int,
                       speed: float, color: Tuple[int, int, int],
                       spread: float = 1.0) -> None:
        """Emit particles from a center point."""
        for _ in range(count):
            angle = np.random.uniform(0, 2 * math.pi)
            vel = np.random.uniform(speed * 0.5, speed * 1.5) * spread
            vx = math.cos(angle) * vel
            vy = math.sin(angle) * vel
            life = np.random.uniform(0.3, 0.8)
            self._particles.append((center[0], center[1], vx, vy, life, life, color))

    def _draw_particles(self, buf) -> None:
        """Draw all active particles."""
        for x, y, vx, vy, life, max_life, color in self._particles:
            alpha = life / max_life
            size = max(1, int(3 * alpha))
            faded_color = scale_color(color, alpha)
            cv2.circle(buf, (int(x), int(y)), size, faded_color, -1, cv2.LINE_AA)

    # --------------------------------------------------------------- render

    def render(
        self,
        frame: np.ndarray,
        hands: List[HandData],
        gestures: List[str],
        *,
        joints: bool = True,
    ) -> None:
        dt = self.tick()
        self._update_particles(dt)

        if not hands:
            return

        self._scratch.fill(0)

        # Update trail history
        self._update_trails(hands)

        for hand, gesture in zip(hands, gestures):
            self._draw_hand(self._scratch, hand, gesture, joints=joints)

        # Draw particles
        self._draw_particles(self._scratch)

        blurred = cv2.GaussianBlur(self._scratch, (config.GLOW_BLUR, config.GLOW_BLUR), 0)
        cv2.addWeighted(blurred, config.GLOW_INTENSITY, frame, 1.0, 0, frame)

        # Crisp core lines / sharp dots drawn directly on the frame.
        for hand, gesture in zip(hands, gestures):
            self._draw_cores(frame, hand, gesture, joints=joints)

        # Draw inter-hand connections if multiple hands
        if len(hands) >= 2:
            self._draw_hand_connections(frame, hands)

    # --------------------------------------------------------- per-hand draw

    def _update_trails(self, hands: List[HandData]) -> None:
        """Update motion trail history for hands."""
        while len(self._trail_history) < len(hands):
            self._trail_history.append([])
        while len(self._trail_history) > len(hands):
            self._trail_history.pop()

        for i, hand in enumerate(hands):
            self._trail_history[i].append(hand.palm_center)
            if len(self._trail_history[i]) > self._max_trail_length:
                self._trail_history[i].pop(0)

    def _draw_hand_connections(self, frame, hands: List[HandData]) -> None:
        """Draw connecting energy beams between multiple hands."""
        if len(hands) < 2:
            return

        for i in range(len(hands)):
            for j in range(i + 1, len(hands)):
                p1 = to_int_point(hands[i].palm_center)
                p2 = to_int_point(hands[j].palm_center)
                dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])

                # Animated connection line
                pulse_phase = (self.time * 3.0 + i * 0.5) % 1.0
                segments = 10
                for k in range(segments):
                    t1 = k / segments
                    t2 = (k + 1) / segments
                    x1 = p1[0] + (p2[0] - p1[0]) * t1
                    y1 = p1[1] + (p2[1] - p1[1]) * t1
                    x2 = p1[0] + (p2[0] - p1[0]) * t2
                    y2 = p1[1] + (p2[1] - p1[1]) * t2

                    # Wave offset
                    wave = math.sin(t1 * math.pi * 4 + self.time * 5.0) * 10
                    perp_x = -(p2[1] - p1[1]) / dist * wave
                    perp_y = (p2[0] - p1[0]) / dist * wave

                    seg_alpha = 1.0 - abs(t1 - 0.5 - pulse_phase * 0.5) * 2.0
                    seg_alpha = max(0.2, seg_alpha)
                    color = lerp_color(C_BLUE, self.rainbow, seg_alpha)
                    cv2.line(frame, (int(x1 + perp_x), int(y1 + perp_y)),
                            (int(x2 + perp_x), int(y2 + perp_y)),
                            scale_color(color, seg_alpha), 2, cv2.LINE_AA)

    def _draw_hand(self, buf, hand: HandData, gesture: str, *, joints: bool) -> None:
        collapsed = gesture == GESTURE_FIST
        ring_intensity = 1.0 if gesture == GESTURE_OPEN_PALM else 0.55
        if collapsed:
            ring_intensity = 0.15

        self._draw_perspective_grid(buf, hand, collapsed)
        self._draw_gyroscope(buf, hand, ring_intensity)
        self._draw_icosahedron(buf, hand, collapsed)
        self._draw_torus(buf, hand, collapsed)
        self._draw_palm_rings(buf, hand, ring_intensity)
        self._draw_depth_skeleton(buf, hand, collapsed)
        self._draw_energy_paths(buf, hand, gesture)
        self._draw_plasma_orb_3d(buf, hand, gesture)
        self._draw_brackets_3d(buf, hand, collapsed)
        self._draw_scanner_effect(buf, hand)
        self._draw_motion_trails(buf, hand)
        if joints:
            self._draw_joint_markers_3d(buf, hand)
        self._draw_floating_data(buf, hand)
        self._draw_gesture_fx(buf, hand, gesture)

    def _draw_cores(self, frame, hand: HandData, gesture: str, *, joints: bool) -> None:
        # Sharp skeleton cores with mild depth-based colour.
        for a, b in HAND_CONNECTIONS:
            za = hand.landmarks_z[a] if a < len(hand.landmarks_z) else 0.0
            zb = hand.landmarks_z[b] if b < len(hand.landmarks_z) else 0.0
            depth_factor = self._depth_brightness((za + zb) * 0.5)
            cv2.line(
                frame,
                to_int_point(hand.landmarks[a]),
                to_int_point(hand.landmarks[b]),
                scale_color(C_CYAN, 0.5 + 0.5 * depth_factor),
                1,
                cv2.LINE_AA,
            )
        if joints:
            for i, p in enumerate(hand.landmarks):
                z = hand.landmarks_z[i] if i < len(hand.landmarks_z) else 0.0
                df = self._depth_brightness(z)
                cv2.circle(frame, to_int_point(p), 2,
                           scale_color(C_WHITE, 0.6 + 0.4 * df), -1, cv2.LINE_AA)
        # Plasma orb core highlight
        orb_r = max(3, int(hand.palm_size * 0.09))
        cv2.circle(frame, to_int_point(hand.palm_center), orb_r, C_ORANGE, -1, cv2.LINE_AA)

    # ------------------------------------------------------- depth utilities

    @staticmethod
    def _depth_brightness(z: float) -> float:
        """Map a MediaPipe z value to a 0..1 brightness factor.

        More-negative z = closer to camera = brighter.  Typical hand z
        values range from about -0.1 (fingertips near camera) to 0.0
        (wrist).  We map [-0.15, 0.0] -> [1.0, 0.45].
        """
        return clamp(1.0 - (z + 0.15) * 3.0, 0.45, 1.0)

    def _depth_color(self, base, z: float):
        """Atmospheric perspective: distant points shift toward blue & dim."""
        df = self._depth_brightness(z)
        return lerp_color(scale_color(C_BLUE, 0.4), base, df)

    # ------------------------------------------------- 3D gyroscope (rings)

    def _draw_gyroscope(self, buf, hand: HandData, intensity: float) -> None:
        center = hand.palm_center
        radius = hand.palm_size * 1.6
        unit = radius / 1.0  # 1 abstract unit = radius pixels
        t = self.time
        ax = math.radians(20.0 + 15.0 * math.sin(t * 0.7))
        ay = math.radians(30.0 + 12.0 * math.cos(t * 0.5))
        az = t * 0.6
        # Use rainbow colors for gyroscope rings
        for idx, axis in enumerate(("x", "y", "z")):
            pts3d = circle_points_3d(1.0, 56, axis=axis)
            rotated = [rotate_xyz(p, ax, ay, az) for p in pts3d]
            projected = []
            for p in rotated:
                sp, sc = project_perspective(p, center, _CAM_DIST, _FOCAL, unit)
                projected.append((sp, sc))
            # Rainbow color based on ring index and time
            hue = (idx * 0.33 + self.time * 0.1) % 1.0
            color = self._hsv_to_bgr(hue, 0.9, 1.0)
            for i in range(len(projected) - 1):
                (pa, sa), (pb, sb) = projected[i], projected[i + 1]
                avg_sc = (sa + sb) * 0.5
                # Depth-based thickness & brightness along the ring.
                thick = max(1, int(2 * avg_sc * intensity))
                col = scale_color(color, clamp(avg_sc * intensity, 0.3, 1.0))
                cv2.line(buf, to_int_point(pa), to_int_point(pb), col, thick, cv2.LINE_AA)

    # ----------------------------------------------- rotating icosahedron

    def _draw_icosahedron(self, buf, hand: HandData, collapsed: float) -> None:
        center = hand.palm_center
        size = hand.palm_size * 1.9
        if collapsed:
            size *= 0.55
        unit = size / 2.0  # vertices are at radius ~2 in abstract units
        t = self.time
        ax = t * 0.55
        ay = t * 0.8
        az = t * 0.33
        proj = []
        for v in _ICOSA_VERTS:
            rv = rotate_xyz(v, ax, ay, az)
            sp, sc = project_perspective(rv, center, _CAM_DIST, _FOCAL, unit)
            proj.append((sp, sc))
        for a, b in _ICOSA_EDGES:
            (pa, sa), (pb, sb) = proj[a], proj[b]
            avg_sc = (sa + sb) * 0.5
            df = clamp((avg_sc - 0.7) * 2.0, 0.3, 1.0)  # front edges brighter
            thick = 1 if df < 0.6 else 2
            col = lerp_color(scale_color(C_BLUE, 0.4), C_CYAN, df)
            cv2.line(buf, to_int_point(pa), to_int_point(pb), col, thick, cv2.LINE_AA)
        # Vertex glow dots (brighter when facing camera)
        for (sp, sc) in proj:
            df = clamp((sc - 0.7) * 2.0, 0.3, 1.0)
            r = max(1, int(2 * sc))
            cv2.circle(buf, to_int_point(sp), r, scale_color(C_WHITE, df), -1, cv2.LINE_AA)

    # ----------------------------------------------- rotating torus (donut)

    def _draw_torus(self, buf, hand: HandData, collapsed: bool) -> None:
        """Draw a rotating torus/donut shape around the hand."""
        center = hand.palm_center
        size = hand.palm_size * 2.2
        if collapsed:
            size *= 0.6
        unit = size / 3.0
        t = self.time
        ax = t * 0.4
        ay = t * 0.6
        az = t * 0.3

        # Generate torus points
        major_r = 1.5
        minor_r = 0.5
        torus_points = []
        n_major = 16
        n_minor = 8

        for i in range(n_major):
            theta = (i / n_major) * 2 * math.pi
            for j in range(n_minor):
                phi = (j / n_minor) * 2 * math.pi
                # Torus parametric equation
                x = (major_r + minor_r * math.cos(phi)) * math.cos(theta)
                y = (major_r + minor_r * math.cos(phi)) * math.sin(theta)
                z = minor_r * math.sin(phi)
                torus_points.append((x, y, z))

        # Rotate and project
        proj = []
        for p in torus_points:
            rv = rotate_xyz(p, ax, ay, az)
            sp, sc = project_perspective(rv, center, _CAM_DIST, _FOCAL, unit)
            proj.append((sp, sc))

        # Draw edges (connect neighboring points)
        for i in range(n_major):
            for j in range(n_minor):
                idx = i * n_minor + j
                # Connect to next in minor ring
                next_j = (j + 1) % n_minor
                idx_minor = i * n_minor + next_j
                # Connect to next in major ring
                next_i = (i + 1) % n_major
                idx_major = next_i * n_minor + j

                for target_idx in [idx_minor, idx_major]:
                    (pa, sa), (pb, sb) = proj[idx], proj[target_idx]
                    avg_sc = (sa + sb) * 0.5
                    df = clamp((avg_sc - 0.6) * 2.0, 0.2, 1.0)
                    col = lerp_color(scale_color(C_BLUE, 0.3), self.rainbow, df)
                    thick = 1 if df < 0.5 else 2
                    cv2.line(buf, to_int_point(pa), to_int_point(pb), col, thick, cv2.LINE_AA)

    # ----------------------------------------------- perspective floor grid

    def _draw_perspective_grid(self, buf, hand: HandData, collapsed: bool) -> None:
        if collapsed:
            return
        center = hand.palm_center
        ps = hand.palm_size
        floor_y = center[1] + ps * 1.8
        grid_w = ps * 3.5
        n_lines = 6
        scroll = (self.time * 0.6) % 1.0
        vanish_x = center[0]
        vanish_y = floor_y - ps * 1.2
        # Longitudinal lines converging to vanishing point with rainbow gradient
        for i in range(-n_lines, n_lines + 1):
            x_bottom = center[0] + (i / n_lines) * grid_w
            hue = ((i + n_lines) / (2 * n_lines) + self.time * 0.05) % 1.0
            color = self._hsv_to_bgr(hue, 0.7, 0.8)
            cv2.line(buf, (int(x_bottom), int(floor_y)),
                     (int(vanish_x), int(vanish_y)),
                     scale_color(color, 0.35), 1, cv2.LINE_AA)
        # Latitudinal lines receding (animated scroll forward).
        for j in range(n_lines):
            t_row = (j + scroll) / n_lines
            t_row = clamp(t_row, 0.0, 1.0)
            y_row = floor_y - (floor_y - vanish_y) * t_row
            half_w = grid_w * (1.0 - t_row * 0.92)
            alpha = 1.0 - t_row * 0.7
            hue = (j / n_lines + self.time * 0.08) % 1.0
            color = self._hsv_to_bgr(hue, 0.8, 0.9)
            cv2.line(buf, (int(center[0] - half_w), int(y_row)),
                     (int(center[0] + half_w), int(y_row)),
                     scale_color(color, 0.2 * alpha), 1, cv2.LINE_AA)

    # ------------------------------------------------- concentric palm rings

    def _draw_palm_rings(self, buf, hand: HandData, intensity: float) -> None:
        center = to_int_point(hand.palm_center)
        base = hand.palm_size
        pulse = self.pulse
        for k, mult in enumerate((0.55, 0.85, 1.15, 1.45)):
            r = int(base * mult * (0.92 + 0.08 * pulse))
            r = max(4, r)
            # Use rainbow gradient for rings
            hue = (k * 0.25 + self.time * 0.1) % 1.0
            color = self._hsv_to_bgr(hue, 0.8, 1.0)
            thickness = 2 if k < 2 else 1
            cv2.circle(buf, center, r, scale_color(color, intensity), thickness, cv2.LINE_AA)

    # ----------------------------------------------- depth-shaded skeleton

    def _draw_depth_skeleton(self, buf, hand: HandData, collapsed: float) -> None:
        zl = hand.landmarks_z
        for a, b in HAND_CONNECTIONS:
            za = zl[a] if a < len(zl) else 0.0
            zb = zl[b] if b < len(zl) else 0.0
            zmid = (za + zb) * 0.5
            df = self._depth_brightness(zmid)
            thick = max(2, int(3 * df))
            col = self._depth_color(C_CYAN, zmid)
            cv2.line(
                buf,
                to_int_point(hand.landmarks[a]),
                to_int_point(hand.landmarks[b]),
                col, thick, cv2.LINE_AA,
            )

    # ------------------------------------------------------- energy paths

    def _draw_energy_paths(self, buf, hand: HandData, gesture: str) -> None:
        finger_chains = [
            [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20],
        ]
        pulse = self.pulse
        zl = hand.landmarks_z
        for chain_idx, chain in enumerate(finger_chains):
            # Different color for each finger
            hue = (chain_idx * 0.2 + self.time * 0.15) % 1.0
            finger_color = self._hsv_to_bgr(hue, 0.9, 1.0)

            for i in range(len(chain) - 1):
                idx_a, idx_b = chain[i], chain[i + 1]
                za = zl[idx_a] if idx_a < len(zl) else 0.0
                zb = zl[idx_b] if idx_b < len(zl) else 0.0
                zmid = (za + zb) * 0.5
                df = self._depth_brightness(zmid)
                thickness = max(2, int(3 * df))
                cv2.line(buf,
                         to_int_point(hand.landmarks[idx_a]),
                         to_int_point(hand.landmarks[idx_b]),
                         scale_color(finger_color, df), thickness, cv2.LINE_AA)
            tip_idx = chain[-1]
            zt = zl[tip_idx] if tip_idx < len(zl) else 0.0
            df = self._depth_brightness(zt)
            tip = to_int_point(hand.landmarks[tip_idx])
            # Glowing fingertip with pulse
            glow_r = 3 + int(2 * pulse)
            cv2.circle(buf, tip, glow_r, scale_color(finger_color, df), -1, cv2.LINE_AA)
            cv2.circle(buf, tip, glow_r + 2, scale_color(C_WHITE, df * 0.5), 1, cv2.LINE_AA)

    # ----------------------------------------------- 3D plasma orb (sphere)

    def _draw_plasma_orb_3d(self, buf, hand: HandData, gesture: str) -> None:
        if gesture == GESTURE_PINCH:
            mid = (
                (hand.thumb_tip[0] + hand.fingertips[1][0]) * 0.5,
                (hand.thumb_tip[1] + hand.fingertips[1][1]) * 0.5,
            )
            center = mid
            base_r = max(5, int(hand.palm_size * 0.14 * (1.0 + 0.25 * self.pulse)))
        elif gesture == GESTURE_FIST:
            center = hand.palm_center
            base_r = max(3, int(hand.palm_size * 0.06))
        else:
            center = hand.palm_center
            base_r = max(5, int(hand.palm_size * 0.12 * (0.9 + 0.12 * self.pulse)))

        ci = to_int_point(center)
        # Use rainbow colors for the orb
        orb_hue = (self.time * 0.3) % 1.0
        # Radial gradient: dark rim -> bright core (3D sphere shading).
        rim_color = self._hsv_to_bgr(orb_hue, 0.6, 0.4)
        mid_color = self._hsv_to_bgr((orb_hue + 0.1) % 1.0, 0.9, 0.9)
        core_color = scale_color(C_WHITE, 0.95)
        steps = max(6, base_r)
        for i in range(steps, 0, -1):
            t = i / steps
            if t > 0.6:
                col = lerp_color(mid_color, rim_color, (t - 0.6) / 0.4)
            else:
                col = lerp_color(core_color, mid_color, t / 0.6)
            r = max(1, int(base_r * t))
            cv2.circle(buf, ci, r, col, -1, cv2.LINE_AA)
        # Specular highlight (off-centre, upper-left) -> 3D ball look.
        hl_r = max(2, int(base_r * 0.32))
        hl_c = (ci[0] - int(base_r * 0.32), ci[1] - int(base_r * 0.32))
        cv2.circle(buf, hl_c, hl_r, scale_color(C_WHITE, 0.85), -1, cv2.LINE_AA)
        cv2.circle(buf, hl_c, max(1, hl_r // 2), C_WHITE, -1, cv2.LINE_AA)
        # Outer atmospheric halo with rainbow color
        halo_hue = (orb_hue + 0.2) % 1.0
        halo = buf.copy()
        cv2.circle(halo, ci, int(base_r * 2.2), self._hsv_to_bgr(halo_hue, 0.5, 0.5), -1, cv2.LINE_AA)
        cv2.addWeighted(halo, 0.18, buf, 1.0, 0, buf)

    # ----------------------------------------------- 3D corner brackets

    def _draw_brackets_3d(self, buf, hand: HandData, collapsed: bool) -> None:
        pad = 18 if not collapsed else 10
        x, y, w, h = bounding_box(hand.landmarks, pad=pad)
        if w <= 0 or h <= 0:
            return
        blen = max(10, min(w, h) // 4)
        skew = 6  # perspective skew offset for a 3D feel
        color = C_CYAN
        # Outer brackets (cyan)
        self._bracket_corners(buf, x, y, w, h, blen, color, skew)
        # Inner echo brackets (dim blue, offset) for depth illusion.
        ix, iy, iw, ih = x + 6, y + 6, w - 12, h - 12
        if iw > 0 and ih > 0:
            self._bracket_corners(buf, ix, iy, iw, ih, blen - 4,
                                  scale_color(C_BLUE, 0.5), skew // 2)

    @staticmethod
    def _bracket_corners(buf, x, y, w, h, blen, color, skew):
        # Top-left (with skew suggesting receding depth)
        cv2.line(buf, (x, y), (x + blen, y), color, 2, cv2.LINE_AA)
        cv2.line(buf, (x, y), (x, y + blen), color, 2, cv2.LINE_AA)
        # Top-right
        cv2.line(buf, (x + w, y), (x + w - blen, y), color, 2, cv2.LINE_AA)
        cv2.line(buf, (x + w, y), (x + w, y + blen), color, 2, cv2.LINE_AA)
        # Bottom-left
        cv2.line(buf, (x, y + h), (x + blen, y + h), color, 2, cv2.LINE_AA)
        cv2.line(buf, (x, y + h), (x, y + h - blen), color, 2, cv2.LINE_AA)
        # Bottom-right
        cv2.line(buf, (x + w, y + h), (x + w - blen, y + h), color, 2, cv2.LINE_AA)
        cv2.line(buf, (x + w, y + h), (x + w, y + h - blen), color, 2, cv2.LINE_AA)
        # Depth-connectors to an offset "back" rectangle for 3D box illusion.
        bx, by = x + skew, y - skew
        cv2.line(buf, (x, y), (bx, by), scale_color(color, 0.5), 1, cv2.LINE_AA)
        cv2.line(buf, (x + w, y), (bx + w, by), scale_color(color, 0.5), 1, cv2.LINE_AA)

    # ----------------------------------------------- 3D joint markers

    def _draw_joint_markers_3d(self, buf, hand: HandData) -> None:
        pulse = self.pulse
        zl = hand.landmarks_z
        for i, p in enumerate(hand.landmarks):
            z = zl[i] if i < len(zl) else 0.0
            df = self._depth_brightness(z)
            r = max(2, int((3 if i in (0, 5, 9, 13, 17) else 2) + pulse))
            r = int(r * df)
            r = max(2, r)
            col = self._depth_color(C_CYAN, z)
            cv2.circle(buf, to_int_point(p), r, col, -1, cv2.LINE_AA)
            cv2.circle(buf, to_int_point(p), r + 2,
                       scale_color(C_BLUE, 0.5 * df), 1, cv2.LINE_AA)

    # ----------------------------------------------- floating 3D data ticks

    def _draw_floating_data(self, buf, hand: HandData) -> None:
        zl = hand.landmarks_z
        for i, tip in enumerate(hand.fingertips):
            z = zl[i] if i < len(zl) else 0.0
            df = self._depth_brightness(z)
            offset = (tip[0] + 8, tip[1] - 14)
            cv2.line(buf, to_int_point(tip), to_int_point(offset),
                     scale_color(C_BLUE, 0.6 * df), 1, cv2.LINE_AA)
            cv2.circle(buf, to_int_point(offset), 2,
                       scale_color(C_CYAN, df), -1, cv2.LINE_AA)
            # Mini depth readout bar
            bar_len = int(10 * df)
            cv2.line(buf, to_int_point(offset),
                     (int(offset[0] + bar_len), int(offset[1])),
                     scale_color(C_ORANGE, df), 1, cv2.LINE_AA)

    # ----------------------------------------------- scanner effect

    def _draw_scanner_effect(self, buf, hand: HandData) -> None:
        """Draw a horizontal scanning line sweeping across the hand."""
        center = hand.palm_center
        ps = hand.palm_size
        scan_y = center[1] + math.sin(self.time * 2.0) * ps * 0.8
        scan_width = ps * 2.5

        # Scan line with gradient fade
        for i in range(20):
            offset = (i - 10) * 2
            alpha = 1.0 - abs(i - 10) / 10.0
            y = int(scan_y + offset)
            if 0 <= y < self.height:
                x_start = int(center[0] - scan_width)
                x_end = int(center[0] + scan_width)
                color = lerp_color(C_CYAN, self.rainbow, alpha * 0.5)
                cv2.line(buf, (x_start, y), (x_end, y),
                        scale_color(color, alpha * 0.4), 1, cv2.LINE_AA)

        # Bright center scan line
        cv2.line(buf, (int(center[0] - scan_width), int(scan_y)),
                (int(center[0] + scan_width), int(scan_y)),
                C_WHITE, 2, cv2.LINE_AA)

    # ----------------------------------------------- motion trails

    def _draw_motion_trails(self, buf, hand: HandData) -> None:
        """Draw motion trails from hand movement history."""
        hand_idx = 0  # For now, assume single hand
        if hand_idx >= len(self._trail_history):
            return

        trail = self._trail_history[hand_idx]
        if len(trail) < 2:
            return

        for i in range(len(trail) - 1):
            p1 = to_int_point(trail[i])
            p2 = to_int_point(trail[i + 1])
            alpha = (i + 1) / len(trail)
            color = lerp_color(C_BLUE, C_CYAN, alpha)
            cv2.line(buf, p1, p2, scale_color(color, alpha * 0.5),
                    max(1, int(3 * alpha)), cv2.LINE_AA)

    # ----------------------------------------------- gesture-triggered FX

    def _draw_gesture_fx(self, buf, hand: HandData, gesture: str) -> None:
        center = to_int_point(hand.palm_center)

        # Emit particles for various gestures
        if gesture == GESTURE_PEACE:
            # Emit particles from fingertips
            for tip in hand.fingertips[1:3]:  # Index and middle fingers
                if np.random.random() < 0.3:
                    self._emit_particles(tip, 2, 2.0, C_CYAN, 0.5)
            # Expanding 3D ring burst (elliptical for perspective).
            r = int((self.time * 120.0) % (hand.palm_size * 2.5))
            self._ellipse3d(buf, hand.palm_center, max(2, r), C_CYAN, 2)
            r2 = int((self.time * 120.0 + hand.palm_size) % (hand.palm_size * 2.5))
            self._ellipse3d(buf, hand.palm_center, max(2, r2), C_BLUE, 1)
        elif gesture == GESTURE_THUMBS_UP:
            tc = to_int_point(hand.thumb_tip)
            # Emit particles from thumb tip
            if np.random.random() < 0.2:
                self._emit_particles(hand.thumb_tip, 3, 1.5, C_ORANGE, 0.3)
            for k, mult in enumerate((1.2, 1.8, 2.4)):
                r = int(hand.palm_size * 0.2 * mult * (0.8 + 0.2 * self.pulse))
                self._ellipse3d(buf, hand.thumb_tip, max(2, r),
                                C_ORANGE if k == 0 else C_CYAN, 1)
        elif gesture == GESTURE_POINT:
            from holo.tracker import INDEX_PIP, INDEX_TIP
            pip = hand.landmarks[INDEX_PIP]
            tip = hand.landmarks[INDEX_TIP]
            dx = tip[0] - pip[0]
            dy = tip[1] - pip[1]
            mag = math.hypot(dx, dy) or 1.0
            dx, dy = dx / mag, dy / mag
            far = (tip[0] + dx * hand.palm_size * 2.5, tip[1] + dy * hand.palm_size * 2.5)
            # Animated beam with rainbow gradient
            beam_color = self.rainbow
            cv2.line(buf, to_int_point(tip), to_int_point(far), beam_color, 2, cv2.LINE_AA)
            cv2.line(buf, to_int_point(tip), to_int_point(far), C_WHITE, 1, cv2.LINE_AA)
            # Emit particles along beam
            if np.random.random() < 0.4:
                t = np.random.uniform(0.3, 1.0)
                px = tip[0] + dx * hand.palm_size * 2.5 * t
                py = tip[1] + dy * hand.palm_size * 2.5 * t
                self._emit_particles((px, py), 1, 1.0, beam_color, 0.2)
            # Tapered beam: narrower rings along the path.
            for s in (0.4, 0.7, 1.0):
                px = tip[0] + dx * hand.palm_size * 2.5 * s
                py = tip[1] + dy * hand.palm_size * 2.5 * s
                rr = max(2, int(hand.palm_size * 0.08 * (1.0 - s * 0.5)))
                cv2.circle(buf, (int(px), int(py)), rr, beam_color, 1, cv2.LINE_AA)
        elif gesture == GESTURE_OK:
            mid = (
                (hand.thumb_tip[0] + hand.fingertips[1][0]) * 0.5,
                (hand.thumb_tip[1] + hand.fingertips[1][1]) * 0.5,
            )
            # Emit particles from pinch point
            if np.random.random() < 0.3:
                self._emit_particles(mid, 3, 2.0, C_ORANGE, 0.6)
            r = int(hand.palm_size * 0.2 * (0.9 + 0.1 * self.pulse))
            self._ellipse3d(buf, mid, max(2, r), C_ORANGE, 2)
            # Additional expanding rings
            r2 = int((self.time * 80.0) % (hand.palm_size * 1.5))
            self._ellipse3d(buf, mid, max(2, r2), C_CYAN, 1)
        elif gesture == GESTURE_THREE_FINGER:
            # Emit particles from all three fingertips
            for tip in hand.fingertips[:3]:
                if np.random.random() < 0.2:
                    self._emit_particles(tip, 1, 1.5, C_BLUE, 0.4)
            for k in range(3):
                r = int((self.time * 80.0 + k * hand.palm_size * 0.4) % (hand.palm_size * 2.0))
                color = lerp_color(C_BLUE, self.rainbow, k / 3.0)
                self._ellipse3d(buf, hand.palm_center, max(2, r), color, 1)
        elif gesture == GESTURE_FIST:
            # Emit particles from palm center
            if np.random.random() < 0.2:
                self._emit_particles(hand.palm_center, 4, 1.0, C_ORANGE, 0.8)
            # Concentric energy rings
            for k in range(3):
                r = int((self.time * 60.0 + k * hand.palm_size * 0.3) % (hand.palm_size * 1.5))
                self._ellipse3d(buf, hand.palm_center, max(2, r), C_ORANGE, 1)
        elif gesture == GESTURE_OPEN_PALM:
            # Gentle particle emission from palm
            if np.random.random() < 0.1:
                self._emit_particles(hand.palm_center, 2, 0.8, C_CYAN, 0.5)
            # Gentle pulse rings
            r = int(hand.palm_size * (0.8 + 0.2 * self.pulse))
            self._ellipse3d(buf, hand.palm_center, max(2, r), scale_color(C_CYAN, 0.5), 1)

    @staticmethod
    def _ellipse3d(buf, center, radius, color, thickness):
        """Draw a perspective-tilted ellipse (gives 3D ring look)."""
        c = to_int_point(center)
        r = max(2, radius)
        cv2.ellipse(buf, c, (r, int(r * 0.42)), 0, 0, 360, color, thickness, cv2.LINE_AA)
