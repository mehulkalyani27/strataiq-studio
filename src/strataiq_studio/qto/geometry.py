import math

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polylabel

Point2 = tuple[float, float]


def polygon_of(points: list[Point2]) -> Polygon:
    return Polygon(points)


def rectangle_sides(polygon: Polygon) -> tuple[float, float]:
    """(short side, long side) of the minimum rotated rectangle: the governing spans of a slab."""
    box = polygon.minimum_rotated_rectangle
    if not isinstance(box, Polygon):
        return 0.0, 0.0
    corners = list(box.exterior.coords)[:3]
    a, b = math.dist(corners[0], corners[1]), math.dist(corners[1], corners[2])
    return min(a, b), max(a, b)


def mean_distance_to_boundary(polygon: Polygon, steps: int) -> float:
    """(1/A) * integral_0^r area(inward buffer s) ds, trapezoid rule: the mean drainage run of a flat roof."""
    if polygon.area <= 0:
        return 0.0
    centre = polylabel(polygon, tolerance=0.01)
    radius = polygon.exterior.distance(centre)
    if radius <= 0:
        return 0.0
    areas = [polygon.buffer(-radius * k / steps).area for k in range(steps + 1)]
    integral = sum((areas[k] + areas[k + 1]) / 2 for k in range(steps)) * radius / steps
    return float(integral / polygon.area)


def sides_inside(start: Point2, end: Point2, thickness: float, offset: float, rooms: list[Polygon]) -> tuple[int, int]:
    """Rooms touched on the left and right face of a wall, probed at its midpoint (0 or 1 each)."""
    line = LineString([start, end])
    length = line.length
    if length <= 0:
        return 0, 0
    nx, ny = -(end[1] - start[1]) / length, (end[0] - start[0]) / length
    mid = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
    distance = thickness / 2 + offset
    left = Point(mid[0] + nx * distance, mid[1] + ny * distance)
    right = Point(mid[0] - nx * distance, mid[1] - ny * distance)
    return int(any(r.covers(left) for r in rooms)), int(any(r.covers(right) for r in rooms))
