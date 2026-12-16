"""Pure-math geometry helpers for hand landmarks.

Nothing in this module knows about MediaPipe; it only operates on
(x, y) points expressed in pixel coordinates. Keeping the maths separate
makes it trivial to unit-test and reuse.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Point = Tuple[float, float]


def distance(a: Point, b: Point) -> float:
    """Euclidean distance between two points."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def midpoint(a: Point, b: Point) -> Point:
    """Midpoint of the segment a-b."""
    return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)


def centroid(points: Sequence[Point]) -> Point:
    """Arithmetic mean of a list of points."""
    n = len(points)
    if n == 0:
        return (0.0, 0.0)
    sx = sum(p[0] for p in points)
    sy = sum(p[1] for p in points)
    return (sx / n, sy / n)


def angle_at_vertex(a: Point, b: Point, c: Point) -> float:
    """Interior angle (degrees) at vertex *b* formed by a-b-c.

    Returns 0..180. Returns 0 if any two points coincide.
    """
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    dot = ba[0] * bc[0] + ba[1] * bc[1]
    mag = math.hypot(*ba) * math.hypot(*bc)
    if mag == 0.0:
        return 0.0
    cos_v = max(-1.0, min(1.0, dot / mag))
    return math.degrees(math.acos(cos_v))


def vector_angle_deg(origin: Point, target: Point) -> float:
    """Angle of the vector origin->target measured from the positive X axis.

    Returned in the range [0, 360). Because image Y grows downward the
    visual rotation is clockwise, which matches how OpenCV draws arcs.
    """
    dx = target[0] - origin[0]
    dy = target[1] - origin[1]
    return math.degrees(math.atan2(dy, dx)) % 360.0


def clamp(value: float, lo: float, hi: float) -> float:
    """Constrain *value* into [lo, hi]."""
    return max(lo, min(hi, value))


def lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation between *a* and *b*."""
    return a + (b - a) * t


def lerp_point(a: Point, b: Point, t: float) -> Point:
    """Linearly interpolate between two points."""
    return (lerp(a[0], b[0], t), lerp(a[1], b[1], t))


def bounding_box(points: Sequence[Point], pad: float = 0.0) -> Tuple[int, int, int, int]:
    """Axis-aligned bounding box of *points*.

    Returns (x, y, w, h) as ints, optionally padded outward by *pad* pixels.
    """
    if not points:
        return (0, 0, 0, 0)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    x = int(x0 - pad)
    y = int(y0 - pad)
    w = int(x1 - x0 + 2 * pad)
    h = int(y1 - y0 + 2 * pad)
    return (x, y, w, h)


def point_on_circle(center: Point, radius: float, angle_deg: float) -> Point:
    """Point on a circle at *center* with *radius* at the given angle."""
    rad = math.radians(angle_deg)
    return (center[0] + radius * math.cos(rad), center[1] + radius * math.sin(rad))


def ease_in_out(t: float) -> float:
    """Smooth easing function in [0, 1] -> [0, 1]."""
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def to_int_point(p: Point) -> Tuple[int, int]:
    """Round a float point to an int tuple suitable for OpenCV."""
    return (int(round(p[0])), int(round(p[1])))


# ---------------------------------------------------------------------------
# 3D helpers (used by the enhanced holographic effects)
# ---------------------------------------------------------------------------
Point3D = Tuple[float, float, float]


def rotate_x(p: Point3D, angle_rad: float) -> Point3D:
    """Rotate a 3D point around the X axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return (p[0], c * p[1] - s * p[2], s * p[1] + c * p[2])


def rotate_y(p: Point3D, angle_rad: float) -> Point3D:
    """Rotate a 3D point around the Y axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return (c * p[0] + s * p[2], p[1], -s * p[0] + c * p[2])


def rotate_z(p: Point3D, angle_rad: float) -> Point3D:
    """Rotate a 3D point around the Z axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return (c * p[0] - s * p[1], s * p[0] + c * p[1], p[2])


def rotate_xyz(p: Point3D, ax: float, ay: float, az: float) -> Point3D:
    """Apply X, Y then Z rotation in one call."""
    return rotate_z(rotate_y(rotate_x(p, ax), ay), az)


def project_perspective(
    p3d: Point3D,
    center: Point,
    cam_dist: float,
    focal: float,
    unit: float,
) -> Tuple[Point, float]:
    """Perspective-project a 3D point onto the 2D screen.

    *p3d* is in abstract 3D units; *unit* converts those units to pixels at
    the projection plane. Returns the (screen_x, screen_y) point and the
    projection scale (used for depth-based sizing / brightness).
    """
    x, y, z = p3d
    z_eff = cam_dist - z
    if z_eff < 0.1:
        z_eff = 0.1
    proj_scale = focal / z_eff
    sx = center[0] + x * unit * proj_scale
    sy = center[1] + y * unit * proj_scale
    return (sx, sy), proj_scale


def lerp_color(c1, c2, t: float):
    """Linearly interpolate between two BGR colour tuples."""
    t = clamp(t, 0.0, 1.0)
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def scale_color(color, factor: float):
    """Scale a BGR colour by *factor* (0..1 dims, >1 brightens, clamped)."""
    return (
        int(clamp(color[0] * factor, 0, 255)),
        int(clamp(color[1] * factor, 0, 255)),
        int(clamp(color[2] * factor, 0, 255)),
    )


def circle_points_3d(
    radius: float,
    n: int,
    axis: str = "z",
) -> list:
    """Return *n*+1 points on a circle of *radius* lying in the plane
    perpendicular to the given axis ('x', 'y' or 'z')."""
    pts = []
    for i in range(n + 1):
        ang = 2.0 * math.pi * i / n
        if axis == "x":
            pts.append((0.0, radius * math.cos(ang), radius * math.sin(ang)))
        elif axis == "y":
            pts.append((radius * math.cos(ang), 0.0, radius * math.sin(ang)))
        else:
            pts.append((radius * math.cos(ang), radius * math.sin(ang), 0.0))
    return pts
