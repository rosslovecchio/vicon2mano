# SOMA pipelines: minimal vs full (2026-12-01)

Two ways to go from raw Vicon trials to labelled, gap-filled markers with the SOMA labeller. Both call the same
scripts in `scripts/soma_all/`; they differ in how much they check, relabel and fit around them.

| | Minimal | Full |
|---|---|---|
| Entry point | [`scripts/soma_paper/label_and_fill.py`](../scripts/soma_paper/label_and_fill.py) | [`run_fullset.py`](../scripts/soma_all/run_fullset.py), then [`run_realfill.sh`](../scripts/soma_all/run_realfill.sh); the paper's end-to-end script is [`reproduce.sh`](../scripts/soma_paper/reproduce.sh) |
| Goal | labelled + gap-filled marker CSVs | the same, plus MANO movement fit, joint angles, flags, viewers |
| Static | one good static CSV, **assumed complete and correctly labelled** | relabelled with the P10 model, then gated; a reviewed final static for the fit |
| Trials found by | paths on the command line | `manual_frames.csv` |
| Guide | [`scripts/soma_paper/README.md`](../scripts/soma_paper/README.md) | [strategies/soma.md](strategies/soma.md), [strategies/soma_gap_fill.md](strategies/soma_gap_fill.md), [fitting.md](fitting.md) |

Use the minimal one when you have a trusted static and only need labels and filled markers. Use the full one when you
need the fit, joint angles or the quality gates, or when the static is not yet known to be good.

## Minimal pipeline, stage by stage

```
static.csv ──► calibrate ──► library.npz ──► train ──► labeler.pt
                  ▲                                      │
        base library (P10)                               ▼
raw trial CSVs ───────────────────────────────► label (per trial) ──► soma_labelled.csv
                                                         │
                                          train filler (all labelled trials) ──► filler.pt
                                                         │
                                          fill (per trial) ──► labelled_filled.csv + status
                                                         │
                                                  acceptance checks
```

The driver has no pipeline logic of its own. Each stage runs one existing script with its log in `<out>/<P>/logs/`; a
stage whose output exists is skipped, and training and the filler write to `.part` names renamed on success, so a killed
run resumes. It checks that the base library exists, builds the status CSV and runs the acceptance checks.

| Stage | Script | What it does |
|---|---|---|
| 1 calibrate | [`calibrate_static.py`](../scripts/soma_all/calibrate_static.py) | Picks about 200 still frames of the static as one cloud and fits MANO shape and pose to it with a pull toward a flat hand (`w_pose` 20; code in `vicon2mano/strategies/soma/calibrate.py`). Suspect markers are excluded and keep the base offsets; forearm markers are not fitted and keep the base offsets. Prints a segment screen against the base subject's range, which catches a fingertip swap the fit error does not. Miss rates come from the participant's own raw trials (label-free) via `manual_frames.csv`; without an entry it proceeds without them. Writes `library.npz`: the base library's poses, motion offsets and attachments, with this participant's hand shape and per-marker mean offsets. |
| 2 train | [`train.py`](../scripts/soma_all/train.py) | Synthetic clouds from the library (real library poses, 20% of clouds mixing each finger from its own frame, pose noise, occlusions, ghosts, random rotation, shuffle); 8 transformer layers (width 128), Sinkhorn with a dustbin; negative log-likelihood of the true assignment; AdamW, batch 256, 10,000 steps. A real-frame monitor on the first trial uses Vicon's own labels as stand-in truth. It is monitoring only; the last checkpoint is saved. Writes `labeler.pt`. |
| 3 label | [`eval_trial.py`](../scripts/soma_all/eval_trial.py) | Per frame, one-to-one Hungarian assignment; a point may take its own dustbin and so be a ghost. Raw trajectory pieces are cut at gaps or jumps over 5 mm; each piece gets the label with the largest summed confidence, clashes to the larger vote share. No ground truth here. Writes `<trial>/soma_labelled.csv`, `labels.npz`. |
| 4 train filler | [`train_filler.py`](../scripts/soma_all/train_filler.py) | On the labeller's own `soma_labelled.csv` files for all trials (no synthetic clouds). Each frame is aligned to a template by a visibility-weighted Kabsch fit on the near-rigid markers; a 4-layer MLP predicts every marker from the visible ones; 0–50% of the observed markers are hidden per frame and only they enter the loss. 20,000 steps. Writes `filler.pt`. |
| 5 fill | [`gap_fill.py`](../scripts/soma_all/gap_fill.py) | Drops short label-jump fragments, splines gaps of up to 10 frames, and fills longer gaps with the filler, shifted to meet both gap edges. Where fewer than 3 near-rigid markers are visible the filler declines and the value stays empty. Writes `labelled_filled.csv`, a `.json` report, an `.npz` of status. |
| 6 checks | driver, reusing [`eval_sample.py`](../scripts/soma_all/eval_sample.py) and [`gap_fill_check.py`](../scripts/soma_all/gap_fill_check.py) | Static screen from the calibrate log; labelling on the reviewed frames (Vicon vs this labeller) if the participant has any; per-trial share of values observed / spline / learned / empty; and a held-out gap-fill check: a rigid-filled reference of the held-out trial, a filler trained without it, then artificial gaps of 1, 5, 10 and 25 s cut where observed (8 markers, up to 6 cuts each) filled by the rigid fill and by the held-out filler. |

Status codes in `labelled_filled_status.csv`: 0 observed, 1 spline, 2 rigid, 3 dropped as a label jump (left empty),
4 learned, 5 empty. `gap_fill.py` marks observed and empty both as 0; the driver adds code 5. Code 2 is not produced
with a filler (see below). Filled values are reconstructions, not measurements.

## Full pipeline, in the same terms

| Stage | Script(s) | Reference |
|---|---|---|
| Static calibration with human review | [`static_search.py`](../scripts/soma_all/static_search.py), [`static_passes.py`](../scripts/soma_all/static_passes.py) (→ `static_final_fit.py`, `static_pose_check.py`), optional [`photo_overlay.py`](../scripts/soma_all/photo_overlay.py) | [`paper/main.tex`](../paper/main.tex) Appendix B, Step 1; [fitting.md](fitting.md) |
| Static relabel + gate | `run_fullset.py` `static` stage: relabel the static with the P10 model, then fail the participant if markers are suspect, any shape coefficient (beta) is above 3 in absolute value, more than 2 hand markers are absent or a static-only surface fit is worse than 8 mm | [strategies/soma.md](strategies/soma.md), "Running the whole dataset" |
| Calibrate, train, label | `run_fullset.py` → `calibrate_static.py`, `train.py`, `eval_trial.py` (same scripts as the minimal pipeline) | [strategies/soma.md](strategies/soma.md), "Static calibration for a new participant" |
| Surface fit, flags, angles | `run_fullset.py` → `scripts/mano/fit_surface_markers.py`, `flag_frames.py`; `angles.csv` | [strategies/soma.md](strategies/soma.md), "Joint angles"; [fitting.md](fitting.md) |
| Gap filling + movement fit | `run_realfill.sh` → `train_filler.py`, `gap_fill_check.py`, `fit_trials.py` → `gap_fill.py`, `movement_fit.py`, `frame_diagnostics.py`, `live_viewer.py`; then `score_observed.py` | [strategies/soma_gap_fill.md](strategies/soma_gap_fill.md), "Recommendation" and "Reproduce" |

In the full pipeline the labeller's library comes from the same automatic calibration as in the minimal one
(`calibrate_static.py` without `--final`); the reviewed static is used by the movement fit only
([paper](../paper/main.tex), "Personalisation across steps"; whether using it for the labeller helps is inconclusive,
see [strategies/soma_gap_fill.md](strategies/soma_gap_fill.md) section 1).

## What the minimal pipeline drops, and the cost

| Dropped | Consequence |
|---|---|
| Static relabel with a base model | The static must already be correct. Vicon's labels on statics are often wrong (P12: wrong almost everywhere; P9: wrong in the palm, see [CLAUDE.md](../CLAUDE.md)). |
| Static quality gate | A bad static silently gives a bad labeller. Only the printed static screen warns, and its range test fires for any hand unlike P10's, so read it, there is no accept/reject. |
| Reviewed-static pipeline and human review | Not used by the labeller anyway; needed only for the fit. |
| MANO fit, flags, angles, viewers | Nothing tells whether the output is physically plausible. No joint angles. |
| `manual_frames.csv` for trials | Fewer assumptions, but also no check that the files are the right trials. It is still read for miss rates and the reviewed-frame check. |

Two behaviours differ from what you might assume:
- **Rigid fill is not a fallback.** In `gap_fill.py`, a filler replaces the rigid fill for gaps over 10 frames, and
  where the filler declines the value stays empty (status 5). Rigid fill runs only when no filler is given.
- **The filler learns from the labeller's output**, so its quality is capped by label quality; with a single trial it
  trains on the trial it fills and no held-out check is possible (a single-trial filler was no better than the rigid
  fill for P17, [strategies/soma_gap_fill.md](strategies/soma_gap_fill.md) section 5).

## Requirements, checked in the code

- **Base library: mandatory.** `calibrate_static.py` keeps its poses, motion offsets and attachments. It must be at
  `results/soma/libraries/library_P10_Trial2.npz` (`--base-library`); the driver stops with a message if it is
  missing. It is built from P10's trusted labelled trial by [`build_library.py`](../scripts/soma_all/build_library.py)
  ([strategies/soma.md](strategies/soma.md), "Marker library").
- **`labeler_P10.pt`: not needed.** It serves the cross-participant baseline and relabelling a mislabelled static.
- **Reviewed-static pipeline output: not needed.** Calibration fits the raw static CSV; `--final` is unused.
- **`run_fullset.py` stages:** `--stages calibrate,train,label` can run without `fit` and `flags` (read from the code,
  not run). Without `static` it expects the static at `<out>/<P>/static/soma_labelled.csv`.
- A CUDA GPU is strongly recommended; MANO via `core.dataset.MANO_DIR`.

## Measured on P4 (one run, RTX 5090)

Defaults (10,000 labeller steps, 20,000 filler steps), four trials, 25 min including the checks. The static was P4's
SOMA-relabelled static from the full pipeline, i.e. not an independent good static.

| Stage | Time |
|---|---|
| calibrate | about 70 s (an earlier run of the same stage) |
| train labeller | 776 s |
| label, per trial (40–65k frames) | 20–24 s |
| train filler (all trials) | 215 s |
| fill, per trial | 21–27 s |
| checks: reviewed frames; held-out filler and rigid fill | 47 s; 196 s + 21 s |

For scale, [strategies/soma.md](strategies/soma.md) records a 10k-step P12 model at 12.6 min and 34 s to label the
42k-frame P10 trial; the full pipeline adds the static stage (about 75 s per trial inside the fit script) and the
fit itself. No whole-pipeline total is recorded for it.

Labelling on P4's 20 reviewed frames (395 points), % of real points named correctly:

| Trial | Vicon | Minimal | Full (`bench_calibrated`) |
|---|---|---|---|
| Trial 1 HOI (5 frames) | 60.4 | 97.9 | 99.0 |
| Trial 1 Hands only (7) | 93.6 | 100.0 | 100.0 |
| Trial2 HOI (3) | 83.3 | 100.0 | 100.0 |
| Trial2 Hands only (5) | 76.5 | 98.0 | 98.0 |

Values left empty per trial: 0.9–3.3% of all values (5.5–14.5% of the missing ones). Held-out gap fill on Trial2 HOI,
median / worst error in mm, rigid → own-data filler, against the full pipeline's P4 row
([strategies/soma_gap_fill.md](strategies/soma_gap_fill.md) section 5):

| Gap | Minimal | Full |
|---|---|---|
| 1 s | 1.9/46.9 → 1.6/18.5 | 1.8/25.5 → 1.8/17.4 |
| 5 s | 7.5/46.7 → 3.2/18.1 | 7.5/32.6 → 3.4/16.5 |
| 10 s | 10.6/32.1 → 4.0/18.2 | 11.2/32.1 → 4.1/16.7 |
| 25 s | 14.9/23.4 → 7.5/16.5 | 14.7/22.9 → 5.9/14.9 |

Close but not identical: the cuts depend on which values the labels leave observed, and the filler was trained again.
This is one participant and 20 reviewed frames. It shows the minimal pipeline is not far from the full one on P4, not
how it generalises; the other eight participants with an accepted static are not run
(open item in [`paper/TBD_LOG.md`](../paper/TBD_LOG.md)).

## Sanity check that the checks work

A 300-step wiring test labelled badly (3–6% on reviewed frames) and left 95% of values empty; the acceptance output
showed it, and the held-out check came out empty. A model that is bad enough is visible in the printout.

## Where this is used

- Paper: the minimal pipeline is described in [`paper/main.tex`](../paper/main.tex), "Reproduction and the minimal
  pipeline"; its open items are tracked in [`paper/TBD_LOG.md`](../paper/TBD_LOG.md). The paper plan is
  [paper.md](paper.md).
- `reproduce.sh` is not yet self-contained: it does not build the P10 base model, run the rigid-fill `fit_trials.py`
  that `run_realfill.sh` expects, or copy the accepted static to `static_final/<P>`.
- Function index: [API_REFERENCE.md](API_REFERENCE.md).
