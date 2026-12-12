"""Pure-numpy geometry helpers used by the walkway checker.

Conventions
-----------
* A polygon is a sequence of ``(x, y)`` points in pixel coordinates.
* ``signed_distance`` is positive inside the polygon, negative outside and
  zero on the boundary (same convention as ``cv2.pointPolygonTest``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Point = tuple[float, float]
Box = tuple[float, float, float, float]  # x1, y1, x2, y2


def is_normalized(polygons: Sequence[Sequence[Sequence[float]]]) -> bool:
    """Return True when every coordinate of every polygon is within [0, 1]."""
    return all(0.0 <= float(v) <= 1.0 for poly in polygons for pt in poly for v in pt)


def to_pixel_polygons(
    polygons: Sequence[Sequence[Sequence[float]]],
    frame_w: int,
    frame_h: int,
    coord_mode: str = "auto",
) -> list[np.ndarray]:
    """Convert polygons to pixel coordinates.

    ``coord_mode`` is ``normalized``, ``pixel`` or ``auto``. In ``auto`` mode the
    polygons are treated as normalized when all coordinates are <= 1.0.
    """
    if coord_mode not in {"auto", "normalized", "pixel"}:
        raise ValueError(f"unknown coord_mode: {coord_mode}")
    normalized = coord_mode == "normalized" or (coord_mode == "auto" and is_normalized(polygons))
    out: list[np.ndarray] = []
    for poly in polygons:
        arr = np.asarray(poly, dtype=float).reshape(-1, 2)
        if normalized:
            arr = arr * np.array([frame_w, frame_h], dtype=float)
        out.append(arr)
    return out


def point_in_polygon(point: Point, polygon: np.ndarray) -> bool:
    """Ray-casting point-in-polygon test (boundary handled by signed_distance)."""
    x, y = point
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def distance_to_boundary(point: Point, polygon: np.ndarray) -> float:
    """Shortest Euclidean distance from ``point`` to the polygon's edges."""
    p = np.asarray(point, dtype=float)
    a = polygon
    b = np.roll(polygon, -1, axis=0)
    ab = b - a
    ap = p - a
    denom = np.einsum("ij,ij->i", ab, ab)
    denom = np.where(denom == 0.0, 1.0, denom)
    t = np.clip(np.einsum("ij,ij->i", ap, ab) / denom, 0.0, 1.0)
    closest = a + ab * t[:, None]
    return float(np.min(np.linalg.norm(closest - p, axis=1)))


def signed_distance(point: Point, polygon: np.ndarray) -> float:
    """Signed distance in pixels: > 0 inside, < 0 outside, 0 on the boundary."""
    dist = distance_to_boundary(point, polygon)
    if dist == 0.0:
        return 0.0
    return dist if point_in_polygon(point, polygon) else -dist


def best_signed_distance(point: Point, polygons: Sequence[np.ndarray]) -> tuple[float, int]:
    """Return the largest signed distance over all polygons and its polygon index.

    Being inside *any* allowed polygon is compliant, so the most favourable
    (largest) signed distance decides.
    """
    best, best_idx = float("-inf"), -1
    for idx, poly in enumerate(polygons):
        d = signed_distance(point, poly)
        if d > best:
            best, best_idx = d, idx
    return best, best_idx


def box_area(box: Box) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def overlap_ratio(inner: Box, outer: Box) -> float:
    """Fraction of ``inner``'s area that lies inside ``outer`` (0..1)."""
    area = box_area(inner)
    if area <= 0.0:
        return 0.0
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    return box_area((ix1, iy1, ix2, iy2)) / area


def foot_point(box: Box) -> Point:
    """Bottom-centre of a person bounding box: where the person stands."""
    x1, _, x2, y2 = box
    return ((x1 + x2) / 2.0, y2)
