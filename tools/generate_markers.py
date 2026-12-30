"""Generate printable A4 sheets of DICT_4X4_50 markers:
  page 1 - corner markers 0-3 (2 copies each)
  page 2 - box markers A/B/C = 10/11/12 (4 copies each)

Sizes come from experiment.json (workspace.corner_marker_size_mm / box_marker_size_mm).
Each tile = black marker + white quiet zone (MARGIN_MM on every side) inside a thin grey cut
line; the label sits in a strip below the cut line, so cutting never trims the quiet zone.
PRINT AT "ACTUAL SIZE" / 100 % and check the 50 mm scale bar with a ruler.

Outputs markers/markers_corners_A4.{pdf,png}, markers/markers_boxes_A4.{pdf,png}
and markers/markers_A4.pdf (both pages in one file)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

DPI = 300
A4 = (210, 297)
PAGE_MARGIN_MM = 10
MARGIN_MM = 6        # white quiet zone around each marker (ArUco needs >= 1 cell ~4 mm) + cut tolerance
LABEL_MM = 5         # label strip under each tile (outside the cut line)
GUTTER_MM = 1
HEADER_MM = 14
CORNER_COPIES, BOX_COPIES = 2, 4


def mm(v):
    return int(round(v / 25.4 * DPI))


def text(img, s, x, y, scale=0.9, thick=2):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, 0, thick, cv2.LINE_AA)


def corner_items(exp):
    ws = exp["workspace"]
    return [(int(m), ws["corner_marker_size_mm"], f"CORNER {m} @({p[0]},{p[1]})")
            for m, p in ws["corner_markers"].items() for _ in range(CORNER_COPIES)]


def box_items(exp):
    size = exp["workspace"].get("box_marker_size_mm", 25)
    return [(o["marker_id"], size, f"BOX {o['id']}  id{o['marker_id']}")
            for o in exp["objects"] for _ in range(BOX_COPIES)]


def render_page(items, title, d):
    W, H = mm(A4[0]), mm(A4[1])
    page = np.full((H, W), 255, np.uint8)
    size_mm = max(s for _, s, _ in items)
    tile_w = size_mm + 2 * MARGIN_MM
    tile_h = tile_w + LABEL_MM
    cols = int((A4[0] - 2 * PAGE_MARGIN_MM + GUTTER_MM) // (tile_w + GUTTER_MM))
    rows = -(-len(items) // cols)
    if HEADER_MM + rows * (tile_h + GUTTER_MM) > A4[1] - 2 * PAGE_MARGIN_MM:
        sys.exit(f"{len(items)} tiles do not fit on one page ({cols} cols)")

    # header + 50 mm scale bar for print-scale verification
    x0, y0 = mm(PAGE_MARGIN_MM), mm(PAGE_MARGIN_MM)
    text(page, f"ProofStep {title} - {config.ARUCO_DICT} - print at ACTUAL SIZE (100%)", x0, y0 + mm(4), 1.0, 2)
    bar_y = y0 + mm(9)
    cv2.rectangle(page, (x0, bar_y), (x0 + mm(50), bar_y + mm(2)), 0, -1)
    for t in range(0, 51, 10):
        cv2.line(page, (x0 + mm(t), bar_y - mm(1.5)), (x0 + mm(t), bar_y + mm(2)), 0, 2)
    text(page, f"<- must measure 50 mm.  marker black square = {size_mm:g} mm, white margin {MARGIN_MM} mm",
         x0 + mm(53), bar_y + mm(2), 0.75, 2)

    top = y0 + mm(HEADER_MM)
    for i, (mid, s_mm, label) in enumerate(items):
        r, c = divmod(i, cols)
        tx = x0 + mm(c * (tile_w + GUTTER_MM))
        ty = top + mm(r * (tile_h + GUTTER_MM))
        m = cv2.aruco.generateImageMarker(d, mid, mm(s_mm))
        off = mm(MARGIN_MM + (size_mm - s_mm) / 2)
        page[ty + off:ty + off + m.shape[0], tx + off:tx + off + m.shape[1]] = m
        cv2.rectangle(page, (tx, ty), (tx + mm(tile_w), ty + mm(tile_w)), 170, 2)  # cut line
        text(page, label, tx + mm(1), ty + mm(tile_w) + mm(3.8), 0.62, 2)
    print(f"  {title}: {len(items)} tiles, {cols} cols x {rows} rows, tile {tile_w:g}x{tile_h:g} mm")
    return page


def main():
    exp = json.loads(config.EXPERIMENT_FILE.read_text())
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.ARUCO_DICT))
    out = ROOT / "markers"
    out.mkdir(exist_ok=True)
    for old in list(out.glob("corners_A4.*")) + list(out.glob("boxes_A4.*")) + list(out.glob("markers_A4.png")):
        old.unlink()  # avoid printing stale layouts

    pages = {"corners": render_page(corner_items(exp), "CORNER markers", d),
             "boxes": render_page(box_items(exp), "BOX markers", d)}
    for name, page in pages.items():
        cv2.imwrite(str(out / f"markers_{name}_A4.png"), page)
    try:  # PDFs with embedded 300 DPI so "actual size" printing gives exact mm
        from PIL import Image
        imgs = {n: Image.fromarray(p) for n, p in pages.items()}
        for n, im in imgs.items():
            im.save(out / f"markers_{n}_A4.pdf", "PDF", resolution=DPI)
        imgs["corners"].save(out / "markers_A4.pdf", "PDF", resolution=DPI,
                             save_all=True, append_images=[imgs["boxes"]])
        print("wrote markers_corners_A4.pdf, markers_boxes_A4.pdf, markers_A4.pdf (2 pages)")
    except ImportError:
        print("(install pillow for PDFs with exact print scale)")
    ids = sorted({mid for mid, _, _ in corner_items(exp) + box_items(exp)})
    for m in ids:
        cv2.imwrite(str(out / f"marker_{m}.png"), cv2.aruco.generateImageMarker(d, m, 400))


if __name__ == "__main__":
    main()
