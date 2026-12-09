# Sprint 1 test protocol: bucket-of-water snap tests

This is the exact procedure for the Sprint 1 experiments in the STL Slapper Engineering Blueprint (section 10). It covers what to buy, what to print, how to set up the rig, how to break each part, and how to record the result.

The setup is ISO 178-inspired, not ISO 178 compliant. Say that in the write-up.

![Bar rig and bracket rig](cad/images/assemblies.png)

## 0. Files

| File | What it is |
|---|---|
| `cad/geometry.json` | Every dimension. The CAD script and the FEA engine both read these numbers, so the prints and the simulations match. |
| `cad/build_cad.py` | Rebuilds every STEP and STL from `geometry.json` (`pip install cadquery`, then `python experiments/cad/build_cad.py`). |
| `cad/stl/` | Print files, already rotated into their print orientation. Do not press auto-orient in Bambu Studio. |
| `cad/step/` | The same parts as STEP solids in the model frame (for FEA and editing). |
| `make_sheets.py` | Makes the randomized test order, the blank CSVs and `results_sheet.pdf`. Already run; do not re-run once you have typed results in. |
| `results_sheet.pdf` | Print this and keep it at the test bench. |
| `analyze.py` | After typing results into the CSVs, run `python experiments/analyze.py` for forces, strengths, scatter and outliers. |
| `../data/measurements/round1.csv` | One row per bar, in test order. |
| `../data/measurements/brackets.csv` | One row per bracket, with prediction columns that must be filled before testing. |

## 1. Shopping list (about $25 to $45 if you have nothing)

Prices are rough US hardware-store figures. Skip anything you can borrow from school or home.

| Item | Why | Approx. cost |
|---|---|---|
| 5-gallon (19 L) plastic bucket with a metal handle | Holds up to the 15 kg cap | $5 |
| Digital luggage scale, 50 kg x 10 g, with hold function | Weighs bucket + water after the break | $8 to $12 |
| 2 steel S-hooks, about 5 cm, wire 3 to 4 mm (must pass through a 5.5 mm hole) | Bucket to yoke, bucket to bracket | $3 |
| 1 M5 x 30 mm bolt, 1 M5 nut, 2 M5 washers (10 mm outer diameter) | Holds the bracket to the wall fixture | $1 |
| 2 C-clamps or F-clamps, at least 10 cm opening | Clamps the rigs to the table | $8 (or borrow) |
| Digital calipers, 0.01 mm | Bar width and thickness; strength depends on thickness squared | $15 (or borrow) |
| Safety glasses, one pair per person within 2 m | Snapping plastic | $3 each (or borrow) |
| Measuring jug (1 L) and a drinking cup | Pouring | at home |
| Old towel, a sturdy cardboard box or step stool | Landing pad under the bucket | at home |
| Fine permanent marker, masking tape | Labels, bucket fill marks | at home |
| About 600 g PLA (one spool you already have) | 36 bars (~150 g), 8 brackets (~60 g), rig parts (~250 g), trials and spares | already have |

Use one spool for everything in round 1 and the brackets. Write its brand, colour and lot number on the results sheet. Pigment changes strength, so a second spool is a different material.

## 2. Safety rules (read aloud before every test session)

These match blueprint section 12 and become the Safety section of the submission.

1. **Safety glasses on** for everyone within 2 m of the rig while a load is hanging. PLA snaps with sharp fragments; PETG and resin can shatter.
2. **Landing pad 5 cm or less below the bucket.** Build up a box or stool with a folded towel on top so that the bucket bottom hangs no more than 5 cm above it. When the part breaks, the bucket drops onto the pad, not onto a foot.
3. **Feet and hands out from under the bucket.** Pour from the side. Never reach under a loaded rig.
4. **Load cap 15 kg** of bucket + water. If a part has not broken at 15 kg, stop pouring, record "did not break", and lift the bucket off gently.
5. **Rig clamped** to a sturdy table with two clamps every time. Check the clamps before each test.
6. **Water away from electronics.** Fill the jug at a sink, keep the laptop, printer and power strips at least 2 m away, and keep a towel ready for spills.
7. **Fragments:** pick up broken pieces with gloves or a cloth; deburr or cut support material away from your body.
8. **Printing:** ventilated room, P1S door closed while printing PLA, let parts and the bed cool before removing them, no hands in the chamber while it moves.
9. **Two people per test:** one pours, one watches the bar and calls "stop" at the break. Have an adult know when testing is happening.

## 3. Print everything

All prints: Bambu Lab P1S, 0.4 mm nozzle, the spool's own Bambu Studio filament profile, default speeds, no ironing, no fuzzy skin. Import the STLs and leave them in the orientation they arrive in.

### 3a. Rig parts (print once)

| STL | Settings | Notes |
|---|---|---|
| `rig_bar_base.stl` | 0.20 mm, 4 walls, 40% gyroid, top/bottom 5 layers | The rounded supports print as a fine staircase; that is fine. Lightly sand the top of each support with 400 grit if it feels ridged. |
| `rig_loading_yoke.stl` | 0.20 mm, 6 walls, 60% gyroid | Lies on one leg, so the loop and the rounded nose are in the layer plane (strong and smooth). |
| `rig_bracket_wall.stl` | 0.20 mm, 4 walls, 40% gyroid | M5 hole is 5.5 mm; if the bolt is tight, drill it out with a 5.5 mm bit. |

### 3b. Trial bars (Dec 9 to 10)

Print 3 x `specimen_bar_flat.stl` on the default 0.20 mm Standard profile. Label them T-1, T-2, T-3. They are for practising the procedure and setting the fast-fill level (section 5). They do not go in `round1.csv`.

### 3c. Round 1 bars: 36 bars on 6 plates

Each plate has one layer height, because layer height is a plate setting. Wall count is a per-object setting (right-click the object in the Objects list, **Add settings > Strength > Wall loops**).

| Setting | Value |
|---|---|
| Layer height | 0.12 mm on plates P1, P3, P5; 0.28 mm on P2, P4, P6 |
| First layer height | Profile default; record it |
| Wall loops | 2 or 4 per bar, as listed below |
| Infill | 20% gyroid, every bar |
| Top / bottom shell layers | 7 / 7 at 0.12 mm, 3 / 3 at 0.28 mm (about 0.84 mm each) |
| Brim | 5 mm brim on the upright bars only (they are 80 mm tall on a 10 x 4 mm footprint) |
| Seam | Aligned, placed on a short end face if you can (keeps it out of the test span) |

What goes on each plate (from `make_sheets.py`; R1-F12W2-1 means round 1, Flat, 0.12 mm, 2 Walls, replicate 1):

| Plate | Layer | Bars |
|---|---|---|
| P1 | 0.12 | R1-F12W2-1, R1-F12W4-1, R1-E12W2-1, R1-E12W4-1, R1-U12W2-1, R1-U12W4-1 |
| P2 | 0.28 | R1-F28W2-1, R1-F28W4-1, R1-E28W2-1, R1-E28W4-1, R1-U28W2-1, R1-U28W4-1 |
| P3 | 0.12 | same six as P1, replicate 2 |
| P4 | 0.28 | same six as P2, replicate 2 |
| P5 | 0.12 | same six as P1, replicate 3 |
| P6 | 0.28 | same six as P2, replicate 3 |

STL per orientation: F = `specimen_bar_flat.stl`, E = `specimen_bar_edge.stl`, U = `specimen_bar_upright.stl`.

Space the bars at least 10 mm apart and put the upright bars in the middle of the plate. Print plates on different days or at least not back to back from a cold start, and write the plate number and date on the sheet. If a plate fails, reprint the whole plate and note it.

**Label immediately.** As each bar comes off the plate, write its ID on one end with fine marker, within 8 mm of the end (outside the test span). For flat bars also draw a small "B" on the face that touched the bed.

### 3d. Brackets: 8 brackets on 2 plates

| Setting | Value |
|---|---|
| Layer height | 0.28 mm |
| Wall loops | 2 |
| Infill | 20% gyroid |
| Top / bottom shell | 3 / 3 layers |
| Supports | None needed |

Plate B1: `l_bracket_sharp_side`, `l_bracket_sharp_standing`, `l_bracket_fillet5_side`, `l_bracket_fillet5_standing`. Plate B2: the same four again (replicate 2).

"Side" prints the L outline flat on the bed (layers parallel to the bending, strong). "Standing" prints with leg A flat on the bed and leg B pointing up, so the bending in leg B crosses the layers (weak). On every bracket write the ID on the outer face of leg A and an "A" next to its hole: leg A is the leg that bolts to the wall.

## 4. Rig setup and checks (once per session)

1. Clamp `rig_bar_base` to the table with the back edge of the front notch lined up with the table edge, so the notch and both supports overhang the floor. Two clamps on the back half of the plate.
2. Build the landing pad under the notch: box or stool plus folded towel. Hang the empty bucket from the yoke on a trial bar and adjust the pad height until the bucket bottom is 5 cm or less above it.
3. **Scale check:** a sealed 2 L bottle full of water should read about 2.05 kg on the luggage scale. Write the reading on the sheet. If it is off by more than 2 percent, use another scale.
4. **Hardware mass:** weigh the yoke + S-hook (+ any strap) together on the luggage scale or a kitchen scale. Write it on the sheet. For brackets, weigh the S-hook (+ strap) alone. These masses are part of the load.
5. Write room temperature and humidity (phone weather reading is acceptable; mark it approximate).
6. Mark the bucket: pour water in 1 L steps from the measuring jug (1 L = 1 kg) and put a strip of tape at each kilogram. This lets you fast-fill to a known level.

## 5. Bar test, step by step (three-point bending)

Do the bars in the `#` order printed on the results sheet. That order is randomized on purpose, so that a drifting scale or a tired pourer does not look like a real effect. If you have to skip one, test it at the end and write why.

For each bar:

1. **Inspect.** Look for under-extrusion, stringing in the middle, a cracked layer, or warping. Write any defect in the notes column; test it anyway.
2. **Measure.** With calipers, measure width b and thickness h at mid-span (40 mm from either end). Take each reading twice and write the average to 0.01 mm. Thickness is the dimension in the loading direction (the 4 mm one).
3. **Place.** Put the bar across the two supports with the 10 mm face up, both ends on the engraved end marks (8 mm overhang each side), and the bar on the engraved centre line. Flat bars: the "B" (bed) face down.
4. **Hang the yoke.** Slide the yoke over the bar so the rounded nose sits at mid-span between the supports, with both yoke legs hanging through the notch. Hook the S-hook into the yoke eye and the bucket handle onto the S-hook. Make sure the bucket hangs free, is not swinging, and is no more than 5 cm above the pad.
5. **Glasses on, feet clear.** Start a phone video from the front, with a ruler behind the bar if you want deflection.
6. **Fast fill.** Pour from the jug at about 1 L every 10 s up to the fast-fill level:
   * flat and edge bars: 5 kg mark
   * upright bars: 1.5 kg mark
   * after the trial bars, change these to about half of the lowest break you have seen for that orientation.
7. **Slow fill.** Pour about one cup (250 mL) every 10 s, gently and down the inside wall of the bucket, not in a jet. Keep going until the bar breaks or the bucket reaches the 15 kg mark.
8. **At the break,** stop pouring at once. Do not tip the remaining water in the cup into the bucket.
9. **Weigh.** Lift the bucket by its handle on the luggage scale and write the bucket + water reading. Do not empty it yet if you are unsure of the reading; weigh it twice.
10. **Record the break:** where it broke (at the nose, off-centre, at a visible defect) and what the fracture looks like (clean across a layer line, jagged, partly broken). Keep both halves in a labelled zip bag.
11. **Did not break at 15 kg?** Lift the bucket off gently, write "n" in Broke?, and keep the bar. Its strength is "at least" the 15 kg value, and the analysis treats it that way.
12. Empty the bucket back to the fast-fill level and go to the next bar.

**Force and strength** (`analyze.py` does this):

* F (N) = (bucket + water + hardware, in kg) x 9.81
* flexural strength sigma_f (MPa) = 3 F L / (2 b h^2), with L = 64 mm and your measured b and h in mm.

Rough expectations, so you know the bucket is big enough: a flat or edge bar at 60 to 80 MPa breaks at about 100 to 135 N (10 to 14 kg). An upright bar at 20 to 30 MPa breaks at about 35 to 50 N (3.5 to 5 kg).

### Trial run (Dec 11 to 12)

Break T-1 to T-3 with the full procedure. Then:

* Compute their CV (standard deviation / mean). Under 10 percent: the rig is good, go to round 1. Over 10 percent: look for a cause (bar sliding off-centre, bucket swinging, pouring too fast, scale reading) and fix it before round 1.
* Set the fast-fill level for flat bars to about half of the lowest trial break.
* Change anything in this protocol now, not halfway through round 1, and commit the change.

## 6. Bracket test, step by step (cantilever end load)

**Before any bracket is tested,** the platform's predictions for all 8 brackets (datasheet-only FEA and Model 1 corrected, with low and high) must be typed into `brackets.csv` and committed to git. The commit time is your proof that the predictions came first. A bracket tested without a saved prediction is still recorded but cannot be used to validate the model.

1. Clamp `rig_bracket_wall` to the table with its front face flush with the table edge, two clamps on the base plate behind the wall. Move the landing pad under the front.
2. Measure leg thickness near the corner (on leg B, about 6 mm from the inside corner) and the width, and write them.
3. Bolt the bracket on: leg A flat against the front face of the wall between the two guide rails, leg A pointing up from the corner, the outer corner on the engraved line, leg B sticking straight out from the wall. Washer under the bolt head on the bracket side, washer and nut at the back. Tighten finger-tight plus a quarter turn with a spanner, the same for every bracket.
4. Hook the S-hook down through leg B's hole and hang the bucket from it. Check that the bucket hangs free and 5 cm or less above the pad.
5. Glasses on, feet clear, video running.
6. Fast-fill to 1 kg, then slow-fill one cup per 10 s as for bars, until the bracket breaks or the bucket reaches 15 kg. Rough expectations: "side" brackets somewhere around 5 to 12 kg (sharp lower than filleted), "standing" brackets possibly as low as 2 kg, because their corner bends across the layers.
7. Weigh bucket + water, record where it broke (inside corner, at the hole, at the bolt) and what the break looks like.
8. Keep the pieces, labelled.

F (N) = (bucket + water + S-hook/strap, in kg) x 9.81. `analyze.py` prints each bracket's measured load next to both predictions and the relative error (measured - predicted) / measured.

## 7. Recording data

* Fill the paper sheet at the bench, in pen. Cross out mistakes with one line; do not erase.
* The same day, type every row into `data/measurements/round1.csv` or `brackets.csv` (same order, same IDs), then run `python experiments/analyze.py`. It fills `failure_force_n` and prints strength, CV and possible outliers.
* Columns to type for bars: `material_grade` (brand + colour, e.g. "Bambu PLA Basic Black"), `spool_lot`, `printed_on`, `measured_width_mm`, `measured_thickness_mm`, `bucket_water_kg`, `hardware_kg`, `failed` (y/n), `failure_location`, `room_c`, `humidity_pct`, `equipment` (scale model), `operator`, `tested_on`, `notes`. Leave `status` as `pending`.
* **Second-person review:** a teammate who did not run the test checks each row against the paper sheet and sets `status` to `accepted`, or `rejected` with a reason in `reject_reason` (for example "bar slipped off the support", "visible gap in the layer at the break"). Rejected rows stay in the file. Never delete a row.
* Scan or photograph the paper sheets and keep them with the repo data.
* Commit the CSVs after each session with a message like "round1: bars 1 to 12 tested".

## 8. What counts as a good round

From blueprint section 10, to be adjusted after the trial run shows the real scatter:

* Flat bars: replicate CV under 10 percent. If it is higher, fix the rig before trusting any comparison.
* Every configuration has at least 3 accepted breaks, or the missing ones are explained.
* Every bracket has a prediction committed before its test.

## 9. Limits to state openly

* Load rate is not controlled; pouring adds small dynamic effects.
* The luggage scale has 10 g resolution and its own error (checked with the 2 L bottle).
* The rig follows ISO 178 geometry (bar size, span, support and nose radii) but not its fixtures, speed or conditioning, so results are "ISO 178-inspired".
* Room temperature and humidity are phone readings.
* The bracket load point is an S-hook on the hole rim, not a precise load line; FEA assumes the load acts on the hole axis.

The repeated measurements tell you how big these errors are. Report that scatter alongside every result.
