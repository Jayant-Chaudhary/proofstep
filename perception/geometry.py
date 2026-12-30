"""Pure-Python 2D geometry helpers (workspace mm). No numpy/OpenCV so the executor
logic can be unit-tested anywhere."""
import math


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def footprint(center, angle, length, width):
    """Rectangle corners for a box of (length x width) centred at `center`,
    long axis rotated by `angle` radians."""
    c, s = math.cos(angle), math.sin(angle)
    hl, hw = length / 2.0, width / 2.0
    pts = []
    for dx, dy in ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)):
        pts.append((center[0] + dx * c - dy * s, center[1] + dx * s + dy * c))
    return pts


def point_in_polygon(p, poly):
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xi:
                inside = not inside
    return inside


def point_segment_dist(p, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return dist(p, a)
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    return dist(p, (ax + t * dx, ay + t * dy))


def point_polygon_dist(p, poly):
    """0 if inside, else distance to nearest edge."""
    if point_in_polygon(p, poly):
        return 0.0
    n = len(poly)
    return min(point_segment_dist(p, poly[i], poly[(i + 1) % n]) for i in range(n))


def poly_in_rect(poly, rect, tol=0.0):
    xmin, ymin, xmax, ymax = rect
    return all(xmin - tol <= x <= xmax + tol and ymin - tol <= y <= ymax + tol for x, y in poly)


def poly_overlaps_rect(poly, rect):
    xmin, ymin, xmax, ymax = rect
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return not (max(xs) < xmin or min(xs) > xmax or max(ys) < ymin or min(ys) > ymax)


def cosine(v1, v2):
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
