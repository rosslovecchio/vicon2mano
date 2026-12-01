# soma_paper

- `reproduce.sh` — the paper's full workflow (static search, labelling, evaluation, gap filling, fit).
- `label_and_fill.py` — the **minimal pipeline**: one good static + raw movement trials -> labelled, gap-filled CSVs.

## Minimal pipeline: `label_and_fill.py`

Does `calibrate_static -> train -> eval_trial -> train_filler -> gap_fill` and prints acceptance checks. It calls the
scripts in `scripts/soma_all/` and has no logic of its own beyond file handling, the status codes and the checks.
No MANO movement fit, joint angles, meshes, viewers, quality flags, static search/passes/photo refinement or static review.

**Inputs**

- `--static`: the participant's static CSV, **complete and correctly labelled** (nothing checks the labels; Vicon's labels
  on statics are often wrong, so relabel it first or review it).
- `--trials`: raw movement CSVs (Vicon exports; their labels are not trusted). Any paths, no `manual_frames.csv` needed.
- The base library `results/soma/libraries/library_P10_Trial2.npz` (`--base-library`), and MANO (`core.dataset.MANO_DIR`).
  A CUDA GPU is strongly recommended.

**Command**

```bash
.viconvenv/Scripts/python.exe scripts/soma_paper/label_and_fill.py P4 \
    --static results/soma/fullset/P4/static/soma_labelled.csv \
    --trials D/P4/Trial1_Handsonly.csv D/P4/Trial1_HOI.csv D/P4/Trial2only.csv D/P4/Trial2HOI.csv
```

Options: `--steps` (labeller, default 10000), `--filler-steps` (20000), `--holdout` (trial left out of the held-out
check, default the last), `--out` (default `results/soma/minimal`), `--force`. A finished stage is skipped on a rerun;
outputs are written to `.part` names and renamed on success, so a killed run resumes.

**Outputs** (`results/soma/minimal/<P>/`; raw exports are never written to)

| file | content |
|---|---|
| `library.npz`, `labeler.pt`, `filler.pt` | participant library, labeller, own-data gap filler |
| `<trial>/soma_labelled.csv`, `labels.npz` | voted labels per raw point (gaps left) |
| `<trial>/labelled_filled.csv` | labelled and gap-filled markers (`.json` = per-marker report) |
| `<trial>/labelled_filled_status.csv` | one status code per value, same shape as the markers |
| `acceptance.txt`, `logs/` | the checks below, one log per stage |

Status codes: `0` observed, `1` spline (gaps up to 10 frames), `2` rigid (not produced here, see below), `3` dropped as a
label jump (left empty), `4` learned, `5` empty. Filled values are reconstructions, not measurements.

**Acceptance checks** (printed and saved in `acceptance.txt`)

1. Static screen: markers flagged suspect and finger/palm segments outside the base subject's range. The range test fires
   for any hand unlike P10's, so look for large deviations; there is no automatic accept/reject.
2. Labelling on the reviewed frames, Vicon vs this labeller, if the participant has reviewed frames
   (`results/shared/frame_sample`); otherwise "not measured".
3. Per trial: share of all values observed / spline / learned / empty, and the share of the missing values left empty.
4. Held-out gap-fill check (needs two or more trials): a filler trained without one trial, against the rigid-body fill, on
   artificial gaps of 1, 5, 10 and 25 s cut where the marker was observed.

## Measured: P4, four trials

One run, RTX 5090, defaults (10,000 labeller steps, 20,000 filler steps), 25 min in total including the checks.
The static was P4's SOMA-relabelled static from the full pipeline (`results/soma/fullset/P4/static`), i.e. not an
independent good static.

| stage | time |
|---|---|
| calibrate | about 70 s (earlier run of the same stage) |
| train labeller | 776 s |
| label, per trial (40-65k frames) | 20-24 s |
| train filler (all trials) | 215 s |
| fill, per trial | 21-27 s |
| checks: reviewed frames / held-out filler and rigid fill | 47 s / 196 s + 21 s |

Labelling on P4's 20 reviewed frames (395 points), minimal pipeline against the full pipeline's calibrated labeller
(`bench_calibrated`) and Vicon:

| trial | Vicon | minimal | full pipeline |
|---|---|---|---|
| Trial 1 HOI (5 frames) | 60.4% | 97.9% | 99.0% |
| Trial 1 Hands only (7) | 93.6% | 100.0% | 100.0% |
| Trial2 HOI (3) | 83.3% | 100.0% | 100.0% |
| Trial2 Hands only (5) | 76.5% | 98.0% | 98.0% |

Values left empty per trial: 0.9-3.3% of all values (5.5-14.5% of the missing ones), none observed.
Held-out check on Trial2 HOI, median / worst error in mm, rigid fill -> own-data filler: 1 s 1.9/46.9 -> 1.6/18.5,
5 s 7.5/46.7 -> 3.2/18.1, 10 s 10.6/32.1 -> 4.0/18.2, 25 s 14.9/23.4 -> 7.5/16.5. The full pipeline's numbers for the
same trial (paper, Table of held-out gap-fill error) are close but not identical: the cuts depend on which values the
labels leave observed, and the filler was trained again. This is one participant and 20 reviewed frames: it shows the
minimal pipeline is not far from the full one on P4, not how it generalises.

## What the minimal pipeline needs, and what it does not

- **The base library is required.** `calibrate_static.py` keeps its poses, motion offsets and marker attachments and replaces
  only the hand shape and per-marker offsets with the participant's. Without it there is nothing to calibrate; the driver
  stops with a message. It is built from P10's trusted labelled trial by `scripts/soma_all/build_library.py`.
- **`labeler_P10.pt` is not needed.** It only serves the cross-participant baseline and relabelling a mislabelled static,
  which `run_fullset.py`'s `static` stage does.
- **The reviewed-static pipeline (`static_final_fit` / `static_passes`) is not needed.** Calibration fits the raw static
  CSV itself; its `--final` option, which would use that pipeline's output, is not used.
- **`run_fullset.py` sub-stages.** `--stages calibrate,train,label` run without `fit` and `flags` (read from the code,
  not run). Without `static` it expects the static at `<out>/<P>/static/soma_labelled.csv`. Its `static` stage is
  separate: it relabels the static with the P10 model and runs a static-only surface fit as a quality gate, and it finds trials
  through `manual_frames.csv`, so the driver does not use it.

## Where it is weaker than the full pipeline

- **No static quality gate.** `run_fullset.py` flags a participant whose static looks bad (suspect markers, extreme shape, poor
  surface fit). Here a bad static silently gives a bad labeller; only check 1 warns.
- **No relabelling of the static** with a base model: it must already be right.
- **The filler learns from the labeller's output, so its quality is capped by label quality**: label errors are in its
  training data and are reproduced in its fills. With one trial, it trains on the trial it fills and no held-out check is
  possible; a single-trial filler was no better than the rigid fill for P17.
- **The rigid-body fill is not a fallback.** In `gap_fill.py` a filler replaces the rigid fill for gaps over 10 frames, and
  where the filler declines (fewer than 3 near-rigid markers visible) the value stays empty, status `5`. Without a filler
  the script does rigid fill, so a rigid fill needs a separate run.
- **Nothing tells you the output is physically plausible**: no flags, no model fit. Use the checks above.
