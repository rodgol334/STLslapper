"""Make a SYNTHETIC copy of round1.csv with invented failure loads.

    python training/synthetic.py        # -> data/synthetic/round1_synthetic.csv

This exists only to test the training code before real bars are broken
(blueprint sprint plan, Dec 11 to 12: "baselines on synthetic data to test
the code path"). Every row is marked SYNTHETIC in its notes, and a model
trained on it is saved with data_kind "synthetic", which the server refuses
to show as a real prediction. Never mix these rows into real measurements.

The invented truth (log knockdown y = ln(F / F_fea)) has the direction the
blueprint hypothesises, nothing more: bars loaded across the layers
(upright) are much weaker than the datasheet says, thicker layers make
that worse, and more walls help a little. Batch (plate) effects and
replicate scatter are added so grouped cross-validation has something to do.
"""

from __future__ import annotations

import argparse
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from common import BAR_B, BAR_H, G, MEAS, ROOT, fea_table, read_csv, write_csv

TRUTH = {  # base y, layer-height slope per mm, 4-wall bonus, replicate sd
    "flat": (-0.12, -0.6, 0.06, 0.05),
    "edge": (-0.06, -0.4, 0.04, 0.05),
    "upright": (-0.70, -2.5, 0.03, 0.10),
}


def true_y(orient: str, layer_mm: float, walls: float) -> float:
    base, slope, wall_bonus, _ = TRUTH[orient]
    return base + slope * (layer_mm - 0.12) + wall_bonus * (walls >= 4)


def make(seed: int = 7) -> tuple[list[str], list[dict]]:
    rng = np.random.default_rng(seed)
    cols, rows = read_csv(MEAS / "round1.csv")
    for extra in ("nozzle_temp_c", "print_speed_mm_s", "filament_dried"):
        if extra not in cols:
            cols.append(extra)
    fea = fea_table()
    plates = sorted({r["plate_no"] for r in rows})
    plate_effect = {p: rng.normal(0, 0.03) for p in plates}
    start = date(2026, 12, 13)
    out = []
    for r in rows:
        r = dict(r)
        o, lh, w = r["orientation"], float(r["layer_height_mm"]), float(r["walls"])
        b, h = BAR_B + rng.normal(0, 0.04), BAR_H + rng.normal(0, 0.04)
        f_fea = fea[("specimen_bar", o)]["f_fea_n"] * (b / BAR_B) * (h / BAR_H) ** 2
        y = true_y(o, lh, w) + plate_effect[r["plate_no"]] + rng.normal(0, TRUTH[o][3])
        F = f_fea * math.exp(y)
        hardware = 0.35
        r.update(measured_width_mm=f"{b:.2f}", measured_thickness_mm=f"{h:.2f}",
                 bucket_water_kg=f"{F / G - hardware:.3f}", hardware_kg=f"{hardware:.2f}",
                 failure_force_n=f"{F:.1f}", failed="y", failure_location="mid-span",
                 room_c="21", humidity_pct="40", material_grade="PLA (synthetic)",
                 printed_on=(start + timedelta(days=int(r["plate_no"][1:]) // 2)).isoformat(),
                 tested_on=(start + timedelta(days=4)).isoformat(),
                 status="accepted", notes="SYNTHETIC: invented by training/synthetic.py, not a real test")
        out.append(r)
    return cols, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "synthetic" / "round1_synthetic.csv")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    cols, rows = make(a.seed)
    write_csv(a.out, cols, rows)
    print(f"wrote {len(rows)} SYNTHETIC bars -> {a.out}")


if __name__ == "__main__":
    main()
