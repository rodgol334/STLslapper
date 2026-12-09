"""Make the Sprint 1 print plan, blank results CSVs and the printable results sheet.

Run once from the repo root (re-running with the same seed gives the same plan):

    pip install reportlab        # only needed for the PDF
    python experiments/make_sheets.py

Writes:
    data/measurements/round1.csv     36 bars, one row each, blank measurement columns
    data/measurements/brackets.csv   8 brackets, prediction columns to fill BEFORE testing
    experiments/results_sheet.pdf    the same rows as a paper sheet for the test bench

Do not re-run after you start typing results into the CSVs: it overwrites them.
Use --force if you really mean it.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEAS = ROOT / "data" / "measurements"
SEED = 2027

ORIENT = {"flat": "F", "edge": "E", "upright": "U"}
LAYERS = [0.12, 0.28]
WALLS = [2, 4]
REPS = [1, 2, 3]

BAR_COLUMNS = [
    "specimen_id", "experiment_id", "plate_no", "test_order",
    "orientation", "layer_height_mm", "walls", "infill_pct", "infill_pattern",
    "cad_file", "material_grade", "spool_lot", "printed_on",
    "measured_width_mm", "measured_thickness_mm",
    "test_method", "span_mm", "bucket_water_kg", "hardware_kg", "failure_force_n", "deflection_mm",
    "failed", "failure_location", "room_c", "humidity_pct", "equipment", "operator",
    "tested_on", "status", "reject_reason", "prediction_id", "notes",
]

BRACKET_COLUMNS = [
    "specimen_id", "experiment_id", "plate_no", "test_order",
    "variant", "inside_fillet_mm", "print_orientation", "layer_height_mm", "walls",
    "infill_pct", "infill_pattern", "cad_file", "material_grade", "spool_lot", "printed_on",
    "measured_thickness_corner_mm", "measured_width_mm",
    "prediction_id", "predicted_failure_n_datasheet", "predicted_failure_n_model1",
    "predicted_low_n", "predicted_high_n", "model_version",
    "test_method", "lever_arm_mm", "bucket_water_kg", "hardware_kg", "failure_force_n",
    "failed", "failure_location", "room_c", "humidity_pct", "equipment", "operator",
    "tested_on", "status", "reject_reason", "notes",
]


def bar_rows() -> list[dict]:
    rows = []
    for rep in REPS:
        for li, lh in enumerate(LAYERS):
            plate = (rep - 1) * len(LAYERS) + li + 1  # P1..P6, one layer height per plate
            for o, code in ORIENT.items():
                for w in WALLS:
                    rows.append({
                        "specimen_id": f"R1-{code}{int(round(lh * 100)):02d}W{w}-{rep}",
                        "experiment_id": "round1",
                        "plate_no": f"P{plate}",
                        "orientation": o,
                        "layer_height_mm": lh,
                        "walls": w,
                        "infill_pct": 20,
                        "infill_pattern": "gyroid",
                        "cad_file": f"experiments/cad/stl/specimen_bar_{o}.stl",
                        "test_method": "3pt_bend_bucket_iso178_inspired",
                        "span_mm": 64,
                        "status": "pending",
                    })
    order = list(range(1, len(rows) + 1))
    random.Random(SEED).shuffle(order)
    for r, n in zip(rows, order):
        r["test_order"] = n
    return rows


def bracket_rows() -> list[dict]:
    rows = []
    for rep in (1, 2):
        for variant, fr in (("sharp", 0), ("fillet5", 5)):
            for po in ("side", "standing"):
                rows.append({
                    "specimen_id": f"BR-{variant.upper()}-{po.upper()}-{rep}",
                    "experiment_id": "brackets1",
                    "plate_no": f"B{rep}",
                    "variant": variant,
                    "inside_fillet_mm": fr,
                    "print_orientation": po,
                    "layer_height_mm": 0.28,
                    "walls": 2,
                    "infill_pct": 20,
                    "infill_pattern": "gyroid",
                    "cad_file": f"experiments/cad/stl/l_bracket_{variant}_{po}.stl",
                    "test_method": "cantilever_end_load_bucket",
                    "lever_arm_mm": 28,
                    "status": "pending",
                })
    order = list(range(1, len(rows) + 1))
    random.Random(SEED + 1).shuffle(order)
    for r, n in zip(rows, order):
        r["test_order"] = n
    return rows


def write_csv(path: Path, columns: list[str], rows: list[dict], force: bool) -> None:
    if path.exists() and not force:
        sys.exit(f"{path} already exists. Use --force to overwrite (this erases typed results).")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: r["test_order"])
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=columns)
        wr.writeheader()
        for r in rows:
            wr.writerow({c: r.get(c, "") for c in columns})


def write_pdf(path: Path, bars: list[dict], brackets: list[dict]) -> None:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import landscape, letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError:
        print("reportlab not installed; skipped the PDF")
        return

    ss = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=landscape(letter),
                            leftMargin=12 * mm, rightMargin=12 * mm, topMargin=10 * mm, bottomMargin=10 * mm)
    header_fields = [
        ["Date", "", "Operator", "", "Second checker", ""],
        ["Filament brand / colour", "", "Spool lot", "", "Printer", "Bambu Lab P1S, 0.4 mm nozzle"],
        ["Room temp (C)", "", "Humidity (%)", "", "Scale model + resolution", ""],
        ["Scale check: 2 L bottle reads (kg)", "", "Hardware mass (kg)", "", "Empty bucket (kg, for reference)", ""],
    ]

    def header_table():
        t = Table(header_fields, colWidths=[52 * mm, 38 * mm, 52 * mm, 38 * mm, 44 * mm, 52 * mm])
        t.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
            ("BACKGROUND", (2, 0), (2, -1), colors.whitesmoke),
            ("BACKGROUND", (4, 0), (4, -1), colors.whitesmoke),
        ]))
        return t

    def grid(head, body, widths):
        t = Table([head] + body, colWidths=widths, repeatRows=1, rowHeights=[None] + [7.2 * mm] * len(body))
        t.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        return t

    story = [
        Paragraph("STL Slapper round 1: three-point bend results sheet", ss["Title"]),
        Paragraph("Test in this order. Measure width and thickness at mid-span with calipers before loading. "
                  "Weigh bucket + water on the luggage scale right after the break. Hardware = yoke + S-hook + strap, weighed once (top box). "
                  "If the bar holds 15 kg, stop and write 'no' in Broke?. Copy every row into data/measurements/round1.csv the same day.",
                  ss["Normal"]),
        Spacer(1, 3 * mm), header_table(), Spacer(1, 3 * mm),
    ]
    head = ["#", "Specimen ID", "Plate", "Orient.", "Layer", "Walls", "Width b (mm)", "Thick. h (mm)",
            "Bucket + water (kg)", "Broke? y/n", "Break location / look", "Defects / notes", "Check"]
    body = [[r["test_order"], r["specimen_id"], r["plate_no"], r["orientation"], r["layer_height_mm"],
             r["walls"], "", "", "", "", "", "", ""] for r in sorted(bars, key=lambda r: r["test_order"])]
    widths = [8, 30, 12, 16, 12, 11, 22, 22, 26, 16, 42, 42, 12]
    story.append(grid(head, body[:18], [w * mm for w in widths]))
    story += [PageBreak(), grid(head, body[18:], [w * mm for w in widths]), PageBreak()]

    story += [
        Paragraph("STL Slapper bracket results sheet", ss["Title"]),
        Paragraph("Fill both prediction columns BEFORE any bracket is tested. Hardware here = S-hook + strap only (no yoke). "
                  "Weigh bucket + water on the luggage scale right after the break.", ss["Normal"]),
        Spacer(1, 3 * mm), header_table(), Spacer(1, 3 * mm),
    ]
    bhead = ["#", "Specimen ID", "Variant", "Orient.", "Corner t (mm)", "Width (mm)",
             "Pred. N datasheet", "Pred. N Model 1", "Bucket+water kg", "Broke?",
             "Break location", "Notes"]
    bbody = [[r["test_order"], r["specimen_id"], r["variant"], r["print_orientation"], "", "", "", "", "", "", "", ""]
             for r in sorted(brackets, key=lambda r: r["test_order"])]
    bw = [8, 42, 16, 18, 20, 16, 25, 25, 20, 13, 30, 22]
    story.append(grid(bhead, bbody, [w * mm for w in bw]))
    doc.build(story)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite existing CSVs")
    args = ap.parse_args()
    bars, brackets = bar_rows(), bracket_rows()
    write_csv(MEAS / "round1.csv", BAR_COLUMNS, bars, args.force)
    write_csv(MEAS / "brackets.csv", BRACKET_COLUMNS, brackets, args.force)
    write_pdf(ROOT / "experiments" / "results_sheet.pdf", bars, brackets)

    print("Print plan (one layer height per plate):")
    for p in sorted({r["plate_no"] for r in bars}):
        ids = [r["specimen_id"] for r in bars if r["plate_no"] == p]
        print(f"  {p}: {', '.join(ids)}")
    for p in ("B1", "B2"):
        print(f"  {p}: {', '.join(r['specimen_id'] for r in brackets if r['plate_no'] == p)}")


if __name__ == "__main__":
    main()
