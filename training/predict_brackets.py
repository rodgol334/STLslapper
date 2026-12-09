"""Save Model 1's predictions for the test brackets BEFORE they are broken.

    python training/predict_brackets.py                 # fills data/measurements/brackets.csv
    python training/predict_brackets.py --dry-run       # print only

Blueprint section 10, feedback loop: "Every prediction is saved with its model
version before testing, so the error is computed against what the platform
actually said." For each bracket that has no prediction yet and has not been
tested, this writes the datasheet-only failure load (F_fea, scaled to the
measured width and corner thickness when they are filled in), Model 1's
corrected failure load and 90% interval, the model version and a prediction
id, and appends the full record to data/model1/predictions_log.jsonl.

It never overwrites a saved prediction (use --force only to fix a mistake made
before any testing, and say so in the notes), and it refuses to save
predictions from a model trained on synthetic data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone

from common import BRACKET_T, BRACKET_W, MEAS, ROOT, fea_table, fnum, read_csv, write_csv
from engines.model1 import Context, RawFeatures, load_model

LOG = ROOT / "data" / "model1" / "predictions_log.jsonl"


def predict_row(model, fea, r: dict, allow_synthetic: bool):
    t = fea[(f"l_bracket_{r['variant']}", r["print_orientation"])]
    w = fnum(r.get("measured_width_mm")) or BRACKET_W
    th = fnum(r.get("measured_thickness_corner_mm")) or BRACKET_T
    f_fea = t["f_fea_n"] * (w / BRACKET_W) * (th / BRACKET_T) ** 2
    raw = RawFeatures(
        layer_height_mm=float(r["layer_height_mm"]), walls=float(r["walls"]),
        infill_pct=float(r["infill_pct"]), infill_pattern=r["infill_pattern"],
        material_family="pla", angle_to_layers_deg=t["angle_to_layers_deg"],
        min_section_mm2=t["min_section_mm2"] * (w / BRACKET_W) * (th / BRACKET_T),
        wall_mm=t["wall_mm"] * (th / BRACKET_T), stress_concentration=t["stress_concentration"],
        nozzle_temp_c=fnum(r.get("nozzle_temp_c")), print_speed_mm_s=fnum(r.get("print_speed_mm_s")))
    return model.predict(raw, f_fea, Context(), allow_synthetic=allow_synthetic), t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", help="model folder under models/fdm_knockdown (default: newest)")
    ap.add_argument("--dry-run", action="store_true", help="print, do not save")
    ap.add_argument("--force", action="store_true", help="overwrite saved predictions of untested brackets")
    ap.add_argument("--allow-synthetic", action="store_true", help="only with --dry-run, to test the code")
    a = ap.parse_args(argv)

    model = load_model(a.version)
    if model.data_kind == "synthetic" and not a.dry_run:
        raise SystemExit(f"{model.version} was trained on synthetic data. Train on the real round-1 bars "
                         "first (build_dataset.py, train_model1.py), or use --dry-run --allow-synthetic.")
    fea = fea_table()
    path = MEAS / "brackets.csv"
    cols, rows = read_csv(path)
    for c in ("prediction_id", "predicted_failure_n_datasheet", "predicted_failure_n_model1",
              "predicted_low_n", "predicted_high_n", "model_version"):
        if c not in cols:
            cols.append(c)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    records = []
    print(f"Model {model.version} ({model.data_kind}, {model.stats.get('n_train')} training bars)")
    print(f"  {'specimen':<24}{'datasheet N':>12}{'Model 1 N':>11}{'90% interval':>18}  status")
    for r in rows:
        tested = fnum(r.get("failure_force_n")) is not None or fnum(r.get("bucket_water_kg")) is not None
        has_pred = bool((r.get("prediction_id") or "").strip())
        if tested:
            continue
        if has_pred and not a.force:
            continue
        p, t = predict_row(model, fea, r, a.allow_synthetic)
        interval = f"{p.low_n:.0f} to {p.high_n:.0f}" if p.low_n else "-"
        print(f"  {r['specimen_id']:<24}{p.f_fea_n:>12.1f}{(p.f_pred_n or float('nan')):>11.1f}{interval:>18}  "
              f"{p.status}{': ' + ' '.join(p.reasons) if p.reasons else ''}")
        for n in p.notes:
            print(f"  {'':<24}note: {n}")
        rec = {"specimen_id": r["specimen_id"], "created": now, "model_version": model.version,
               "data_kind": model.data_kind, "f_fea_n": p.f_fea_n, "prediction": p.to_json(),
               "fea_row": {k: t[k] for k in ("part", "orientation", "f_fea_n", "angle_to_layers_deg",
                                             "stress_concentration", "sharp_corner", "converged")}}
        pid = hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest()[:12]
        rec["prediction_id"] = pid
        records.append(rec)
        r.update(prediction_id=pid, predicted_failure_n_datasheet=f"{p.f_fea_n:.1f}",
                 predicted_failure_n_model1=f"{p.f_pred_n:.1f}" if p.f_pred_n else "",
                 predicted_low_n=f"{p.low_n:.1f}" if p.low_n else "",
                 predicted_high_n=f"{p.high_n:.1f}" if p.high_n else "", model_version=model.version)
    if a.dry_run:
        print("dry run: nothing saved")
        return
    if not records:
        print("nothing to predict (every untested bracket already has a saved prediction)")
        return
    write_csv(path, cols, rows)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        for rec in records:
            f.write(json.dumps(rec, default=str) + "\n")
    print(f"saved {len(records)} predictions to {path} and {LOG}. Commit both BEFORE testing.")


if __name__ == "__main__":
    main()
