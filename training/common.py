"""Shared helpers for the Model 1 training scripts (blueprint sections 8 and 10).

The feature code lives in server/app/engines/model1 so the server and the
training scripts compute inputs identically; this adds it to the import path.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "server" / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from engines.model1.features import RawFeatures  # noqa: E402

G = 9.81
MEAS = ROOT / "data" / "measurements"
FEA_TABLE = ROOT / "data" / "fea" / "f_fea_round1.csv"
MODELS = ROOT / "models" / "fdm_knockdown"

# Nominal geometry of the test pieces (experiments/cad/geometry.json).
BAR_B, BAR_H = 10.0, 4.0
BRACKET_W, BRACKET_T = 20.0, 4.0


def fnum(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        return list(rd.fieldnames or []), list(rd)


def write_csv(path: Path, cols: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def fea_table(path: Path = FEA_TABLE) -> dict[tuple[str, str], dict]:
    """(part, orientation) -> row of the datasheet-FEA table from engines.fea.cases."""
    if not path.exists():
        raise SystemExit(f"{path} is missing. Make it first, from server/app:\n"
                         "  python -m engines.fea.cases --material ../../data/materials/pla_bambu_basic.json "
                         "--csv ../../data/fea/f_fea_round1.csv")
    _, rows = read_csv(path)
    out = {}
    for r in rows:
        for k in ("f_fea_n", "angle_to_layers_deg", "stress_concentration", "min_section_mm2", "wall_mm"):
            r[k] = fnum(r.get(k))
        out[(r["part"], r["orientation"])] = r
    return out


def failure_force(r: dict) -> float | None:
    F = fnum(r.get("failure_force_n"))
    if F is None:
        bw, hw = fnum(r.get("bucket_water_kg")), fnum(r.get("hardware_kg"))
        if bw is not None and hw is not None:
            F = (bw + hw) * G
    return F


def days_between(a: str | None, b: str | None) -> float | None:
    try:
        return float((date.fromisoformat(b.strip()) - date.fromisoformat(a.strip())).days)
    except (AttributeError, ValueError):
        return None


def yes(v) -> bool:
    return str(v or "").strip().lower() in ("y", "yes", "true", "1")


def material_family(r: dict, default: str = "pla") -> str:
    g = (r.get("material_grade") or "").lower()
    for fam in ("petg", "pla"):
        if fam in g:
            return fam
    return default


def raw_from_row(r: dict) -> RawFeatures:
    """A dataset row (from build_dataset) back into RawFeatures."""
    return RawFeatures(
        layer_height_mm=float(r["layer_height_mm"]), walls=float(r["walls"]),
        infill_pct=float(r["infill_pct"]), infill_pattern=r["infill_pattern"],
        material_family=r["material_family"], angle_to_layers_deg=float(r["angle_to_layers_deg"]),
        min_section_mm2=float(r["min_section_mm2"]), wall_mm=float(r["wall_mm"]),
        stress_concentration=float(r["stress_concentration"]),
        nozzle_temp_c=fnum(r.get("nozzle_temp_c")), print_speed_mm_s=fnum(r.get("print_speed_mm_s")),
        dried=yes(r.get("dried")), days_since_print=fnum(r.get("days_since_print")),
    )


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def dump_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
