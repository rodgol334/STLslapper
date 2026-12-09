"""Saturday's middle step, in one command: bars in -> Model 1 v1 -> bracket predictions saved.

    python training/run_round1.py            # from the repo root, after every bar is typed in and reviewed

Runs, in order, stopping at the first problem:
  1. experiments/analyze.py           forces, strengths, CV per configuration, outliers
  2. checks                           every tested bar reviewed (accepted/rejected), spool named,
                                      no bracket tested yet
  3. training/build_dataset.py        -> data/model1/round1_dataset.csv
  4. training/train_model1.py         -> models/fdm_knockdown/v1/ (metrics.json, chart)
  5. training/predict_brackets.py     -> brackets.csv + data/model1/predictions_log.jsonl

Then it prints the git commands to commit the predictions. Commit and push
them BEFORE the first bracket is tested.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from common import MEAS, MODELS, failure_force, read_csv  # noqa: E402


def step(title: str, args: list[str]) -> None:
    print(f"\n=== {title} ===", flush=True)
    r = subprocess.run([sys.executable, *args], cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"Stopped: '{title}' failed (exit {r.returncode}). Fix that and run this again.")


def checks(allow_pending: bool) -> None:
    print("\n=== Checks ===")
    _, bars = read_csv(MEAS / "round1.csv")
    tested = [b for b in bars if failure_force(b) is not None]
    pending = [b["specimen_id"] for b in tested if (b.get("status") or "").strip().lower() == "pending"]
    accepted = [b for b in tested if (b.get("status") or "").strip().lower() == "accepted"]
    print(f"bars: {len(tested)} of {len(bars)} tested, {len(accepted)} accepted, {len(pending)} not reviewed yet")
    if not tested:
        raise SystemExit("Stopped: no bar has a result yet. Type the bench sheet into data/measurements/round1.csv.")
    if pending and not allow_pending:
        raise SystemExit("Stopped: these bars still say 'pending'. A teammate who did not run the test checks each "
                         "row against the paper sheet and sets status to accepted or rejected (protocol section 7):\n  "
                         + ", ".join(pending) + "\n(--allow-pending skips this check; say so in the write-up.)")
    grades = {(b.get("material_grade") or "").strip() for b in tested}
    if grades == {""}:
        raise SystemExit("Stopped: material_grade is empty. Type the spool's brand and colour, e.g. 'Bambu PLA Basic Black'.")
    if not any("bambu" in g.lower() and "basic" in g.lower() for g in grades):
        print(f"WARNING: spool is {sorted(grades)}, but F_fea uses Bambu PLA Basic datasheet values. "
              "Predictions still work (the model learns the correction), but the write-up must say which "
              "datasheet was used, or enter this spool's TDS in data/materials and regenerate data/fea.")
    _, brackets = read_csv(MEAS / "brackets.csv")
    done = [b["specimen_id"] for b in brackets if failure_force(b) is not None]
    if done:
        print("WARNING: these brackets already have results, so they cannot validate the model: " + ", ".join(done))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", default="v1")
    ap.add_argument("--allow-pending", action="store_true")
    a = ap.parse_args(argv)
    if (MODELS / a.version / "stats.json").exists():
        raise SystemExit(f"models/fdm_knockdown/{a.version} already exists. Use --version v2 (never overwrite a "
                         "model that made saved predictions).")
    step("1. Analyze measurements", ["experiments/analyze.py"])
    checks(a.allow_pending)
    step("3. Build the dataset", ["training/build_dataset.py"])
    step("4. Train Model 1 and baselines", ["training/train_model1.py", "--version", a.version])
    step("5. Save bracket predictions", ["training/predict_brackets.py", "--version", a.version])
    print(f"""
=== Done. Commit and push NOW, before breaking any bracket: ===
  git add data/measurements data/model1 models/fdm_knockdown/{a.version}
  git commit -m "Model 1 {a.version} trained on round 1; bracket predictions saved before testing"
  git push
(or in GitHub Desktop: tick those files, write that summary, Commit, then Push origin)
Then check on github.com that the commit is there, and only then test the brackets.""")


if __name__ == "__main__":
    main()
