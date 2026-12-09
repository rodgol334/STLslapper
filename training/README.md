# Model 1 training (FDM strength knockdown)

Blueprint section 8. Model 1 learns how much weaker (or stronger) a printed
part is than datasheet FEA says, from bars we broke ourselves:

```
y = ln(F_measured / F_fea)         predicted load = F_fea x exp(y), with a 90% range
```

FEA handles the geometry and load size; the network only learns what printing
does (orientation to the layers, layer height, walls, ...). Five small networks
(18 inputs, 64-64 SiLU, about 5,500 weights each) are trained with Gaussian
negative log-likelihood, so each gives a value and how noisy it is; their
disagreement is the "not enough data here" signal.

Everything runs on a laptop CPU (MacBook Air M4 included) in under a minute.
No GPU needed for Model 1.

## Setup (once)

```
pip install torch                      # or the CPU build: --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt    # adds scikit-learn and matplotlib
```

## After the round-1 bars are broken (the real run)

From the repo root, either all at once (see `experiments/SATURDAY.md` for the whole test day):

```
python training/run_round1.py
```

or step by step:

```
python experiments/analyze.py                  # fills failure_force_n, checks scatter (CV under 10%?)
python training/build_dataset.py               # -> data/model1/round1_dataset.csv
python training/train_model1.py --version v1   # -> models/fdm_knockdown/v1/
python training/predict_brackets.py            # saves bracket predictions BEFORE they are tested
```

Commit `data/measurements/brackets.csv`, `data/model1/predictions_log.jsonl`
and `models/fdm_knockdown/v1/` **before** breaking any bracket. That commit
time is the proof that the predictions came first.

`train_model1.py` prints the comparison table the write-up needs and saves:

| File | What |
|---|---|
| `model.pt` | The 5 networks' `state_dict`s only (load with `torch.load(..., weights_only=True)`) |
| `stats.json` | Normalization statistics, feature list, frozen features, calibration scale, refusal thresholds, data hash, git commit |
| `metrics.json` | Grouped cross-validation and held-out test results for Model 1 and all five baselines, calibration before/after |
| `oof_predictions.csv` | Every bar's out-of-fold prediction from every model (for charts) |
| `predicted_vs_measured.png` | The chart for the write-up and video |

The server picks the newest `models/fdm_knockdown/v*/` automatically; `v1`
beats `v0-synthetic`.

## How it is validated

* **Grouped 5-fold cross-validation** by print plate: bars printed together
  never sit on both sides of a split. Normalization is refitted inside each fold.
* **Held-out configuration** (`--holdout`, default `edge/0.12/4`, all 3
  replicates) is opened once at the end. Pick it before seeing any results
  and do not change it afterwards.
* **Baselines it must beat**, side by side: (a) datasheet FEA alone, (b) one
  constant per orientation, (c) linear regression, (d) gradient boosting,
  (e) Gaussian process. If the Gaussian process wins on 36 bars, say so and
  explain why (it is built for small data). That is a result, not a failure.
* **Calibration**: the out-of-fold 90% ranges are rescaled (conformal) so 90%
  of held-out bars fall inside. `metrics.json` shows coverage before and after.
* **Brackets** are the real test: different shape, predicted before breaking.

## Refusal rules (engines/model1/predictor.py)

No number is shown, and the reason is, when: the process is not FDM; the
material was not tested; a varied setting is more than 10% of its range outside
what we tested; a setting we never varied (infill %, pattern, material) differs;
the 5 networks disagree more than the validation threshold; the part is far
from the training data (Mahalanobis distance); loads or supports are missing;
the load is cyclic, impact or vibration; the temperature is outside 15 to 30 C;
or someone could be hurt if it breaks ("consult an engineer").

Geometry features (cross-section, wall thickness, stress concentration) were
constant in round 1 (all bars are the same size), so they are **frozen**: the
networks are fed the bar's value and the app shows a note instead of refusing.
FEA already accounts for geometry; the correction is assumed to carry over.
The brackets test exactly that assumption.

## Synthetic data (code test only)

```
python training/synthetic.py
python training/build_dataset.py --measurements data/synthetic/round1_synthetic.csv --out data/model1/synthetic_dataset.csv
python training/train_model1.py --dataset data/model1/synthetic_dataset.csv --version v0-synthetic
```

Invented failure loads, every row marked SYNTHETIC. The resulting
`v0-synthetic` model is refused by the app unless the server runs with
`MODEL1_ALLOW_SYNTHETIC=1`, and then every number says DEMO. Never mix
synthetic and measured rows (the trainer refuses to).

## Datasheet values (F_fea)

`data/materials/pla_bambu_basic.json` holds Bambu PLA Basic TDS V2.0 values
(sources in `data/materials/sources.csv`). The failure stress is the ISO 178
**bending** strength (76 MPa X-Y, 68 MPa Z), because every Sprint 1 test is a
bending test. `pla_bambu_basic_tensile.json` uses the ISO 527 tensile strength
(39 / 35 MPa) instead; `data/fea/f_fea_round1_tensile.csv` is the same table
on that basis, for the write-up's sensitivity check. If your spool is not
Bambu PLA Basic, enter its own TDS values with sources and regenerate:

```
cd server/app
python -m engines.fea.cases --material ../../data/materials/pla_bambu_basic.json --csv ../../data/fea/f_fea_round1.csv
```

## Ideas for Andrew (round 2 and after)

* Flat and edge bars both have the stress along the layers (angle 0), so the
  18 blueprint features cannot tell them apart. A 19th feature, the angle
  between the layer normal and the surface normal at the hotspot, would.
* Active learning for round 2: print next where the ensemble spread or GP
  variance is largest (`oof_predictions.csv` and the GP in `train_model1.py`).
* With more than ~5 materials, replace the material one-hot with an embedding.
