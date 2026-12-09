"""Turn the typed-in test results into forces, strengths and scatter checks.

    python experiments/analyze.py

Reads data/measurements/round1.csv and data/measurements/brackets.csv, fills in
failure_force_n ((bucket_water_kg + hardware_kg) x 9.81) in both files, and prints:
  * flexural strength of every bar, sigma_f = 3 F L / (2 b h^2)
  * mean, standard deviation and coefficient of variation (CV) per configuration,
    flagging any configuration with CV over 10 percent (blueprint success criterion)
  * possible outliers: more than 3 SD from the other replicates when there are
    5 or more, otherwise more than 15 percent from the group median
  * bracket failure loads next to the saved predictions (error = measured - predicted)

Standard library only, so it runs anywhere Python 3.10+ is installed.
"""

from __future__ import annotations

import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEAS = ROOT / "data" / "measurements"
G = 9.81
CV_LIMIT = 0.10


def fnum(v: str) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="") as f:
        rd = csv.DictReader(f)
        return list(rd.fieldnames or []), list(rd)


def save(path: Path, cols: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def fill_force(rows: list[dict]) -> None:
    for r in rows:
        bw, hw = fnum(r.get("bucket_water_kg")), fnum(r.get("hardware_kg"))
        if bw is not None and hw is not None:
            r["failure_force_n"] = f"{(bw + hw) * G:.1f}"


def bars() -> None:
    path = MEAS / "round1.csv"
    cols, rows = load(path)
    fill_force(rows)
    save(path, cols, rows)

    groups: dict[tuple, list[tuple[str, float]]] = defaultdict(list)
    print("Bars (accepted, broken, with dimensions):")
    print(f"  {'specimen':<14}{'F (N)':>8}{'b':>7}{'h':>7}{'sigma_f (MPa)':>15}")
    censored = []
    for r in rows:
        F, b, h, L = (fnum(r.get(k)) for k in ("failure_force_n", "measured_width_mm", "measured_thickness_mm", "span_mm"))
        if r.get("status") == "rejected" or None in (F, b, h, L):
            continue
        if r.get("failed", "").strip().lower() in ("n", "no", "false", "0"):
            censored.append(r["specimen_id"])
            continue
        s = 3 * F * L / (2 * b * h * h)
        key = (r["orientation"], r["layer_height_mm"], r["walls"])
        groups[key].append((r["specimen_id"], s))
        print(f"  {r['specimen_id']:<14}{F:>8.1f}{b:>7.2f}{h:>7.2f}{s:>15.1f}")
    if censored:
        print(f"  Held the load cap without breaking (strength is at least the cap value): {', '.join(censored)}")

    print("\nPer configuration:")
    print(f"  {'orientation':<10}{'layer':>7}{'walls':>7}{'n':>4}{'mean MPa':>10}{'SD':>8}{'CV':>8}")
    for key in sorted(groups):
        vals = [s for _, s in groups[key]]
        mean = st.mean(vals)
        sd = st.stdev(vals) if len(vals) > 1 else float("nan")
        cv = sd / mean if mean else float("nan")
        flag = "  <-- CV over 10%: check the rig before trusting this" if cv > CV_LIMIT else ""
        print(f"  {key[0]:<10}{key[1]:>7}{key[2]:>7}{len(vals):>4}{mean:>10.1f}{sd:>8.1f}{cv:>8.1%}{flag}")
        med = st.median(vals)
        for sid, s in groups[key]:
            others = [v for i, v in groups[key] if i != sid]
            if len(vals) >= 5:
                # blueprint rule: more than 3 standard deviations from the other replicates
                o_mean, o_sd = st.mean(others), st.stdev(others)
                odd = o_sd > 0 and abs(s - o_mean) > 3 * o_sd
            else:
                # with 3 or 4 replicates an SD is too noisy to use; flag >15% from the median
                odd = med > 0 and abs(s - med) / med > 0.15
            if odd:
                print(f"      possible outlier: {sid} ({s:.1f} MPa); review it, never delete it")

def brackets() -> None:
    path = MEAS / "brackets.csv"
    if not path.exists():
        return
    cols, rows = load(path)
    fill_force(rows)
    save(path, cols, rows)
    print("\nBrackets:")
    print(f"  {'specimen':<24}{'measured N':>11}{'datasheet N':>13}{'Model 1 N':>11}{'rel err M1':>12}")
    for r in rows:
        F = fnum(r.get("failure_force_n"))
        if F is None or r.get("status") == "rejected":
            continue
        p0, p1 = fnum(r.get("predicted_failure_n_datasheet")), fnum(r.get("predicted_failure_n_model1"))
        rel = f"{(F - p1) / F:>12.0%}" if p1 is not None else f"{'-':>12}"
        if p0 is None and p1 is None:
            rel += "  <-- no saved prediction: this test cannot be used to validate the model"
        print(f"  {r['specimen_id']:<24}{F:>11.1f}{(p0 if p0 is not None else float('nan')):>13.1f}"
              f"{(p1 if p1 is not None else float('nan')):>11.1f}{rel}")


if __name__ == "__main__":
    bars()
    brackets()
