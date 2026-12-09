# Saturday Dec 12: test day checklist

One page for the whole day. The order matters: **bars, then train, then save the
bracket predictions and push them, and only then break brackets.** The commit time
is our proof that the predictions came first (blueprint section 10).

Details are in [protocol.md](protocol.md) (rig, safety, step-by-step tests) and
[training/README.md](../training/README.md) (what the model does).

## Before Saturday (by Friday night)

- [ ] Latest code pulled on the laptop you will use (includes `training/run_round1.py`).
- [ ] `pip install torch` and `pip install -r requirements-dev.txt` done; `python training/train_model1.py --help` runs.
- [ ] All 36 bars and 8 brackets printed from **one spool** ([protocol.md section 3](protocol.md)). Write its brand, colour and lot down.
- [ ] Trial bars T-1 to T-3 broken to practise and set the fast-fill level (protocol section 5).
- [ ] [results_sheet.pdf](results_sheet.pdf) printed, plus the shopping-list items (protocol section 1).

## Morning: bars (about 2 to 3 hours)

- [ ] Read the safety rules aloud ([protocol.md section 2](protocol.md)). Glasses on, landing pad, 15 kg cap, two people.
- [ ] Rig checks ([section 4](protocol.md)).
- [ ] Break the 36 bars **in the order on the results sheet** ([section 5](protocol.md)). Measure width and thickness of every bar first.
- [ ] Do **not** touch the brackets yet.

## Midday: data in, model trained, predictions saved (about 30 minutes)

- [ ] Type every bar row into `data/measurements/round1.csv` ([section 7](protocol.md)): `material_grade` (e.g. "Bambu PLA Basic Black"), `printed_on`, `tested_on`, both dimensions, `bucket_water_kg`, `hardware_kg`, `failed`, and the rest.
- [ ] A teammate who did not pour checks each row against the paper sheet and sets `status` to `accepted`, or `rejected` with a reason. Never delete a row.
- [ ] From the repo root: `python training/run_round1.py`
  It analyzes the bars, trains Model 1 v1 with all baselines, and saves the bracket predictions. It stops and says why if something is missing.
- [ ] Look at the CV per configuration it prints. Flat bars over 10% means the rig needs fixing (protocol section 8); say so in the write-up.
- [ ] **Commit and push** the files it lists (`data/measurements`, `data/model1`, `models/fdm_knockdown/v1`). Check the commit is on github.com.

## Afternoon: brackets (about 1 hour)

- [ ] Only after the push: break the 8 brackets in sheet order ([section 6](protocol.md)).
- [ ] Type them into `data/measurements/brackets.csv`, review, then `python experiments/analyze.py`. It prints measured vs datasheet vs Model 1 for each bracket.
- [ ] Commit and push: "brackets tested".

## Evening: write-up numbers

- [ ] Copy the tables from the training output (`models/fdm_knockdown/v1/metrics.json`) and `analyze.py` into the write-up's [FILL] spots.
- [ ] Add the chart `models/fdm_knockdown/v1/predicted_vs_measured.png`.
- [ ] Note one case where the model was wrong and why. Judges score that.
- [ ] Film the bracket footage for the video if not done during testing.

## If something goes wrong

| Problem | What to do |
|---|---|
| `run_round1.py` stops on "pending" | Finish the review, or run with `--allow-pending` and say so in the write-up. |
| A bar slipped or has a visible print defect | Set `status` to `rejected` with the reason; keep the row. |
| Only some bars got tested | Run it anyway. It trains on what exists and tells you how many were used. Test brackets only after predictions are pushed. |
| A bracket got tested before the push | Record it anyway, with a note. It counts as data but not as validation. |
| The Gaussian process beats Model 1 | That is a real result. Report it honestly (blueprint section 8). |
| Training crashes | Paste the error into the project chat. Do not test brackets until predictions are saved. |
