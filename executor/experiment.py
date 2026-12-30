"""Experiment-file helpers. Each object may override the default `box` size:
{"id": "B", "marker_id": 11, "length_mm": 120, "width_mm": 80, "height_mm": 50}"""

DIM_KEYS = ("length_mm", "width_mm", "height_mm")


def object_dims(exp):
    """{object_id: (length_mm, width_mm, height_mm)} with per-object overrides."""
    default = exp.get("box", {})
    out = {}
    for o in exp["objects"]:
        out[o["id"]] = tuple(float(o.get(k, default.get(k, 0))) for k in DIM_KEYS)
    return out


def base_size(exp):
    """(width, height) in mm of the corner rectangle the zones in the file are drawn for."""
    pts = exp["workspace"]["corner_markers"].values()
    return (max(p[0] for p in pts) - min(p[0] for p in pts),
            max(p[1] for p in pts) - min(p[1] for p in pts))


def scale_zones(zones, base, size):
    """Zones stretched from the `base` rectangle to the measured `size` rectangle."""
    sx, sy = size[0] / base[0], size[1] / base[1]
    return {n: [r[0] * sx, r[1] * sy, r[2] * sx, r[3] * sy] for n, r in zones.items()}
