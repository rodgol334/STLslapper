"""Build the Sprint 1 test parts (STEP + STL) from geometry.json.

Run from the repo root:

    pip install cadquery
    python experiments/cad/build_cad.py

Outputs go to experiments/cad/step/ and experiments/cad/stl/. Each STL is
already rotated into its print orientation, so it can be dropped straight onto
a Bambu Studio plate without rotating anything. STEP files are in the
"model frame" described in geometry.json (useful for FEA and for editing).
"""

from __future__ import annotations

import json
from pathlib import Path

import cadquery as cq

HERE = Path(__file__).resolve().parent
G = json.loads((HERE / "geometry.json").read_text())
STEP_DIR = HERE / "step"
STL_DIR = HERE / "stl"

# STL tessellation: fine enough that the 5 mm radii look round in the slicer.
STL_TOL = 0.01
STL_ANG_TOL = 0.1


# ---------------------------------------------------------------- helpers
def on_bed(shape: cq.Workplane) -> cq.Workplane:
    """Translate so the part sits on z = 0 and is centred in X and Y."""
    bb = shape.val().BoundingBox()
    return shape.translate((-(bb.xmin + bb.xmax) / 2, -(bb.ymin + bb.ymax) / 2, -bb.zmin))


def export(shape: cq.Workplane, name: str, *, step: bool = True, stl: bool = True) -> None:
    if step:
        cq.exporters.export(shape, str(STEP_DIR / f"{name}.step"))
    if stl:
        cq.exporters.export(
            on_bed(shape),
            str(STL_DIR / f"{name}.stl"),
            tolerance=STL_TOL,
            angularTolerance=STL_ANG_TOL,
        )


def export_stl_only(shape: cq.Workplane, name: str) -> None:
    export(shape, name, step=False, stl=True)


# ---------------------------------------------------------- specimen bar
def specimen_bar() -> cq.Workplane:
    """80 x 10 x 4 mm bar. Model frame: length along X, width along Y, thickness along Z."""
    b = G["specimen_bar"]
    return cq.Workplane("XY").box(b["length"], b["width_b"], b["thickness_h"])


# -------------------------------------------------------------- L-bracket
def l_bracket(fillet_r: float) -> cq.Workplane:
    """L-bracket in the model frame from geometry.json.

    Outer corner at the origin. Leg A along +X (x 0..40, z 0..t), leg B along
    +Z (x 0..t, z 0..40), width along +Y.
    """
    lb = G["l_bracket"]
    L, w, t = lb["leg_length"], lb["width"], lb["thickness"]
    d, c, yc = lb["hole_diameter"], lb["hole_center_from_outer_face"], lb["hole_center_across_width"]

    # L profile drawn in the XZ plane, extruded along +Y.
    pts = [(0, 0), (L, 0), (L, t), (t, t), (t, L), (0, L)]
    # Workplane("XZ") has its normal along -Y, so draw then mirror the extrude direction.
    prof = cq.Workplane("XZ").polyline(pts).close().extrude(-w)

    if fillet_r > 0:
        # The inside corner edge is the line x = t, z = t running along Y.
        prof = prof.edges(
            cq.selectors.BoxSelector((t - 0.01, -1, t - 0.01), (t + 0.01, w + 1, t + 0.01))
        ).fillet(fillet_r)

    hole_a = cq.Workplane("XY").cylinder(t * 4, d / 2).translate((c, yc, t / 2))
    hole_b = (
        cq.Workplane("YZ").cylinder(t * 4, d / 2).translate((t / 2, yc, c))
    )
    return prof.cut(hole_a).cut(hole_b)


# ------------------------------------------------------------ bar rig base
def bar_rig_base() -> cq.Workplane:
    """Base plate with two R5 supports 64 mm apart and a front notch for the yoke.

    Frame: X along the bar, Y from the front edge (y = 0) to the back, Z up.
    Plate top at z = 0. The back edge of the notch (y = 42) lines up with the
    table edge; clamp the back of the plate to the table.
    """
    r = G["rig"]["bar_rig_base"]
    px, py, pt = r["plate"]
    nx, ny = r["notch_open_at_front"]
    sr = r["support_radius"]
    sh = r["support_top_above_plate"]
    yc = r["bar_center_y_from_front_edge"]
    sup_len = 30.0

    plate = cq.Workplane("XY").box(px, py, pt, centered=(True, False, False)).translate((0, 0, -pt))
    plate = plate.cut(cq.Workplane("XY").box(nx, ny + 1, pt * 3, centered=(True, False, True)).translate((0, -1, 0)))
    # Round the two inner notch corners (vertical edges at y = ny) to avoid cracks.
    plate = plate.edges("|Z").edges(
        cq.selectors.BoxSelector((-nx / 2 - 0.1, ny - 0.1, -pt - 1), (nx / 2 + 0.1, ny + 0.1, 1))
    ).fillet(3.0)

    for sx in r["support_centers_x"]:
        y0 = yc - sup_len / 2
        block = (
            cq.Workplane("XY")
            .box(2 * sr, sup_len, sh - sr, centered=(True, False, False))
            .translate((sx, y0, 0))
        )
        nose = (
            cq.Workplane("XZ")
            .center(sx, sh - sr)
            .circle(sr)
            .extrude(-sup_len)
            .translate((0, y0, 0))
        )
        plate = plate.union(block).union(nose)

    # Engraved alignment marks (0.6 mm deep): bar centre line and bar end positions.
    bar_half = G["specimen_bar"]["length"] / 2
    groove = 0.8
    depth = 0.6
    for sgn in (-1, 1):
        # centre line on each arm, outside the supports
        x0 = sgn * (G["specimen_bar"]["test"]["span_L"] / 2 + sr + 2)
        x1 = sgn * (px / 2 - 2)
        line = cq.Workplane("XY").box(abs(x1 - x0), groove, depth * 2).translate(((x0 + x1) / 2, yc, 0))
        plate = plate.cut(line)
        # bar end mark
        end = cq.Workplane("XY").box(groove, 14, depth * 2).translate((sgn * bar_half, yc, 0))
        plate = plate.cut(end)
    return plate


# ------------------------------------------------------------ loading yoke
def loading_yoke() -> cq.Workplane:
    """Stirrup that wraps the bar: R5 nose on top of the bar, eye below for the S-hook.

    Frame as used in the test: X along the bar (thickness 12), Y across the bar,
    Z up, with the nose contact line (bar top surface) at z = 0.
    """
    y = G["rig"]["loading_yoke"]
    nr = y["nose_radius"]
    tx = y["thickness_along_bar"]
    iw = y["inner_width"]
    eye = y["eye_hole_diameter"]
    leg = 6.0
    ow = iw + 2 * leg
    top = 15.0
    cross_top = -48.0
    cross_bot = -56.0
    tab_bot = -70.0

    body = cq.Workplane("XY").box(tx, ow, top - cross_bot, centered=(True, True, False)).translate((0, 0, cross_bot))
    opening = cq.Workplane("XY").box(tx * 2, iw, nr - cross_top, centered=(True, True, False)).translate((0, 0, cross_top))
    body = body.cut(opening)
    nose = cq.Workplane("XZ").center(0, nr).circle(nr).extrude(iw / 2, both=True)
    body = body.union(nose)
    tab = cq.Workplane("XY").box(tx, 16.0, cross_bot - tab_bot, centered=(True, True, False)).translate((0, 0, tab_bot))
    tab = tab.edges("|X and <Z").fillet(7.0)
    body = body.union(tab)
    hole = cq.Workplane("YZ").circle(eye / 2).extrude(tx * 2, both=True).translate((0, 0, (cross_bot + tab_bot) / 2 - 1))
    return body.cut(hole)


# ---------------------------------------------------- bracket wall fixture
def bracket_wall_fixture() -> cq.Workplane:
    """Upright wall with an M5 hole; leg A of the bracket bolts to its front face.

    Frame: X across the wall, Y from the front face (y = 0, flush with the table
    edge) to the back, Z up, base plate top at z = 0.
    """
    f = G["rig"]["bracket_wall_fixture"]
    bx, by, bt = f["base_plate"]
    wx, wy, wz = f["wall"]
    hd = f["bolt_hole_diameter"]
    hz = f["bolt_hole_height_above_base_top"]
    gap = f["guide_rail_gap"]

    base = cq.Workplane("XY").box(bx, by, bt, centered=(True, False, False)).translate((0, 0, -bt))
    wall = cq.Workplane("XY").box(wx, wy, wz, centered=(True, False, False))
    part = base.union(wall)

    # Two triangular ribs behind the wall.
    rib_len, rib_h, rib_t = 40.0, 45.0, 6.0
    for sx in (-(wx / 2 - rib_t / 2), wx / 2 - rib_t / 2):
        rib = (
            cq.Workplane("YZ")
            .polyline([(wy, 0), (wy + rib_len, 0), (wy, rib_h)])
            .close()
            .extrude(rib_t / 2, both=True)
            .translate((sx, 0, 0))
        )
        part = part.union(rib)

    # Guide rails on the front face either side of the bracket's leg A.
    rail_w, rail_d, rail_h = 4.0, 3.0, 30.0
    for sgn in (-1, 1):
        cx = sgn * (gap / 2 + rail_w / 2)
        rail = cq.Workplane("XY").box(rail_w, rail_d, rail_h, centered=(True, False, False)).translate((cx, -rail_d, 0))
        part = part.union(rail)

    hole = cq.Workplane("XZ").center(0, hz).circle(hd / 2).extrude(-(wy * 3)).translate((0, -wy, 0))
    part = part.cut(hole)

    # Engraved line on the front face showing where the bracket's outer corner sits.
    bottom = f["bracket_bottom_above_base_top"]
    mark = cq.Workplane("XY").box(gap + 2 * rail_w + 10, 1.2, 0.8).translate((0, 0, bottom))
    return part.cut(mark)


# ------------------------------------------------------------------- main
def rot(shape: cq.Workplane, axis: tuple[float, float, float], deg: float) -> cq.Workplane:
    return shape.rotate((0, 0, 0), axis, deg)


def main() -> None:
    STEP_DIR.mkdir(exist_ok=True)
    STL_DIR.mkdir(exist_ok=True)

    bar = specimen_bar()
    export(bar, "specimen_bar", stl=False)
    export_stl_only(bar, "specimen_bar_flat")                     # 80 x 10 on the bed
    export_stl_only(rot(bar, (1, 0, 0), 90), "specimen_bar_edge")  # 80 x 4 on the bed
    export_stl_only(rot(bar, (0, 1, 0), 90), "specimen_bar_upright")  # 10 x 4 on the bed

    for name, v in G["l_bracket"]["variants"].items():
        br = l_bracket(v["inside_fillet_radius"])
        export(br, f"l_bracket_{name}", stl=False)
        export_stl_only(br, f"l_bracket_{name}_standing")                 # leg A on the bed
        export_stl_only(rot(br, (1, 0, 0), 90), f"l_bracket_{name}_side")  # L outline on the bed

    export(bar_rig_base(), "rig_bar_base")
    # Print the yoke lying on one leg: the nose circle and the loop are then in the layer plane.
    yoke = loading_yoke()
    export(yoke, "rig_loading_yoke", stl=False)
    export_stl_only(rot(yoke, (1, 0, 0), 90), "rig_loading_yoke")
    export(bracket_wall_fixture(), "rig_bracket_wall")

    for p in sorted(STL_DIR.glob("*.stl")) + sorted(STEP_DIR.glob("*.step")):
        print(p.relative_to(HERE))


if __name__ == "__main__":
    main()
