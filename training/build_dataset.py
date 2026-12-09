"""Turn tested bars into Model 1 training examples.

    python training/build_dataset.py                      # data/measurements/round1.csv
    python training/build_dataset.py --measurements data/synthetic/round1_synthetic.csv \
        --out data/model1/synthetic_dataset.csv

One example = one broken bar: its 18 input features (blueprint section 8) and
its label y = ln(F_measured / F_fea), where F_fea is the datasheet-FEA failure
load for that bar (data/fea/f_fea_round1.csv) scaled to the bar's measured
width and thickness (beam theory: failure load ~ b h^2).

Bars are skipped, with the reason printed, when they are rejected, not yet
tested, did not break (censored), or have no failure force. Nothing is ever
deleted from the measurement files.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from common import BAR_B, BAR_H, MEAS, ROOT, days_between, fea_table, failure_force, fnum, \
    material_family, read_csv, write_csv, yes

COLUMNS = ["specimen_id", "group", "config", "orientation", "source",
           "layer_height_mm", "walls", "infill_pct", "infill_pattern", "material_family",
           "nozzle_temp_c", "print_speed_mm_s", "dried", "days_since_print",
           "angle_to_layers_deg", "min_section_mm2", "wall_mm", "stress_concentration",
           "b_mm", "h_mm", "f_fea_nominal_n", "f_fea_n", "f_measured_n", "y"]


def build(meas_path: Path, fea_path: Path) -> tuple[list[dict], list[str]]:
    fea = fea_table(fea_path)
    _, rows = read_csv(meas_path)
    out, skipped = [], []
    for r in rows:
        sid = r.get("specimen_id", "?")
        status = (r.get("status") or "").strip().lower()
        if status == "rejected":
            skipped.append(f"{sid}: rejected ({r.get('reject_reason') or 'no reason given'})")
            continue
        F = failure_force(r)
        if F is None:
            skipped.append(f"{sid}: not tested yet")
            continue
        if not yes(r.get("failed")):
            skipped.append(f"{sid}: did not break (censored at {F:.0f} N); not used as a label")
            continue
        orient = r["orientation"]
        t = fea.get(("specimen_bar", orient))
        if t is None or not t["f_fea_n"]:
            skipped.append(f"{sid}: no F_fea for orientation '{orient}'")
            continue
        b = fnum(r.get("measured_width_mm")) or BAR_B
        h = fnum(r.get("measured_thickness_mm")) or BAR_H
        f_fea = t["f_fea_n"] * (b / BAR_B) * (h / BAR_H) ** 2
        source = "synthetic" if "SYNTHETIC" in (r.get("notes") or "") else "measured"
        out.append({
            "specimen_id": sid, "group": r.get("plate_no") or sid,
            "config": f"{orient}/{float(r['layer_height_mm']):.2f}/{int(float(r['walls']))}",
            "orientation": orient, "source": source,
            "layer_height_mm": float(r["layer_height_mm"]), "walls": float(r["walls"]),
            "infill_pct": float(r.get("infill_pct") or 20), "infill_pattern": r.get("infill_pattern") or "gyroid",
            "material_family": material_family(r),
            "nozzle_temp_c": fnum(r.get("nozzle_temp_c")), "print_speed_mm_s": fnum(r.get("print_speed_mm_s")),
            "dried": "y" if yes(r.get("filament_dried")) else "n",
            "days_since_print": days_between(r.get("printed_on"), r.get("tested_on")),
            "angle_to_layers_deg": t["angle_to_layers_deg"],
            # The bar's cross-section and thickness at mid-span, from its measured size.
            "min_section_mm2": round(b * h, 3), "wall_mm": round(h, 3),
            "stress_concentration": t["stress_concentration"],
            "b_mm": b, "h_mm": h, "f_fea_nominal_n": t["f_fea_n"], "f_fea_n": round(f_fea, 3),
            "f_measured_n": round(F, 3), "y": round(math.log(F / f_fea), 5),
        })
    return out, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--measurements", type=Path, default=MEAS / "round1.csv")
    ap.add_argument("--fea", type=Path, default=ROOT / "data" / "fea" / "f_fea_round1.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "model1" / "round1_dataset.csv")
    a = ap.parse_args(argv)
    rows, skipped = build(a.measurements, a.fea)
    for s in skipped:
        print("skipped", s)
    if not rows:
        raise SystemExit(f"No usable bars in {a.measurements} yet ({len(skipped)} skipped). "
                         "Test some bars and run experiments/analyze.py first.")
    write_csv(a.out, COLUMNS, rows)
    sources = {r["source"] for r in rows}
    print(f"{len(rows)} examples ({', '.join(sorted(sources))}) from {len(set(r['config'] for r in rows))} "
          f"configurations and {len(set(r['group'] for r in rows))} print batches -> {a.out}")


if __name__ == "__main__":
    main()
