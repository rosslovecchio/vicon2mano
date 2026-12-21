# Next experiments for the SOMA method paper

Prioritised list of the experiments that fill the open `\tbd{}` items of `paper/main.tex` (tracked in
[paper/TBD_LOG.md](../paper/TBD_LOG.md)). Written so that an agent can pick one experiment and run it without the
conversation that produced it. Pipeline background: [soma_minimal_vs_full.md](soma_minimal_vs_full.md),
[strategies/soma.md](strategies/soma.md), [soma_gap_fill.md](soma_gap_fill.md).

## How to work on an item

- Environment, data root and conventions: [CLAUDE.md](../CLAUDE.md). Python: `.viconvenv/Scripts/python.exe`.
- Outputs go under `results/soma/experiments/<name>/` (gitignored). Never write to the raw exports.
- Every experiment below has an ID. The scripts live in `scripts/soma_paper/experiments/` and call the existing
  `scripts/soma_all/*` scripts; they do not duplicate their logic.
- When a result exists: put the number in `paper/main.tex` in place of its `\tbd{}`, rerun
  `.viconvenv/Scripts/python.exe paper/tbd_log.py`, and set the item to `done` in `paper/TBD_LOG.md`.
  Report unfavourable results too; no number is estimated.
- Do not commit or push unless asked.

**Status of the code** (each experiment says which applies):

| Code status | Meaning |
|---|---|
| coded | the script runs end to end; it was compiled and smoke-tested, but the full experiment has **not** been run |
| partly coded | the script covers part of the experiment; the missing part is listed |
| not coded | needs new code or manual work; the spec says what |

Smoke-tested means: `train.py --head softmax --mean-residual --p-mix 0` and `train_filler.py --no-align --width 64
--depth 2` ran for 20 steps and their checkpoints reload (`infer.load_model`, `fill.load`); `failure_breakdown.py` ran on
`results/soma/eval/bench_calibrated_points.csv`. The drivers `labeller_ablation.py`, `filler_ablation.py`,
`weight_sweep.py` and `minimal_all.py` were only compiled.

## Code added for these experiments

| Change | Where | Default behaviour |
|---|---|---|
| `head="softmax"` (per-point softmax over labels + dustbin, no Sinkhorn); stored in the checkpoint, read by `infer.load_model` | `vicon2mano/strategies/soma/model.py`, `infer.py` | unchanged (`sinkhorn`) |
| `train.py --head --p-mix --p-subject-shape --mean-residual` | `scripts/soma_all/train.py` | unchanged |
| `Filler(width, depth, align_rigid)`; stored in the checkpoint, read by `fill.load` | `vicon2mano/strategies/soma/fill.py` | unchanged (512, 4, aligned); old checkpoints still load |
| `train_filler.py --width --depth --no-align` | `scripts/soma_all/train_filler.py` | unchanged |

Run `.viconvenv/Scripts/python.exe -m pytest tests/soma -q` after touching these.

---

## Priority 1: decide whether this is a method paper

If these show no gain over SOMA's recipe, the contribution has to be reframed. Run them first and on a pilot subset.

### E1. SOMA-recipe baseline

- **Question:** does the participant library (real per-frame residuals, calibrated shape) beat training the way SOMA does?
- **Fills:** `tab:ablate-label`, `tab:bench-label` baseline rows, abstract claim on the labeller.
- **Status:** partly coded. Variant `soma_recipe` in `labeller_ablation.py` = marker offset fixed to its mean (no per-frame
  residual) + random shape instead of the participant's. **Not covered:** SOMA places markers at random on the
  surface; here the attachment points are still the participant's calibrated ones. Implementing random placement needs
  a `MarkerLibrary` built with random `face_idx`/`bary` (see `build_library.py`, `strategies/soma/library.py`), a
  new variant that loads it, and an evaluation under which the labels are mapped to the real marker names (SOMA
  would have to solve that with a per-subject fine-tune, which this repo does not have). State the limitation in the
  paper if only the partial baseline is run.
- **Run:** `python scripts/soma_paper/experiments/labeller_ablation.py --participants P4,P10,P16 --variants full,soma_recipe --seeds 0,1,2`
- **Inputs:** `results/soma/libraries/library_<P>.npz`, reviewed frames (`results/shared/frame_sample/manual_annotations.csv`).
- **Output:** `results/soma/experiments/labeller_ablation/results.csv`.
- **Cost:** ~13 min per model (776 s measured); 18 models for this call, about 4 h.
- **Done when:** `soma_recipe` and `full` have 3 seeds on the pilot participants and `paired_stats.py` is run (E4).

### E2. Labeller ablations

- **Question:** which design choice carries the gain?
- **Fills:** `tab:ablate-label`.
- **Status:** coded for no real residuals (`no_residual`), no finger-block mixing (`no_mix`), softmax instead of Sinkhorn
  (`softmax`), no piece vote (the `soma_frame` column of every run is the labeller without the vote). **Not coded:**
  "own labelled frames as the library" (upper bound): build the library from the participant's reviewed/labelled frames
  with `build_library.py --labelled ... --raw ... --fit ...` (arguments in `--help`) and train with `train.py --library`;
  it needs a per-participant MANO fit of those frames (`results/mano/...`).
- **Run:** `python scripts/soma_paper/experiments/labeller_ablation.py --participants P4,P10,P16 --seeds 0,1,2`
- **Output / cost:** as E1; 5 variants x 3 participants x 3 seeds = 45 models, about 10 h on this machine.
- **Done when:** the table has mean and spread over seeds for each variant on each participant.

### E3. Seed variance and the P16 personalisation retrain

- **Question:** how large is run-to-run noise, and is the "personalisation inconclusive" result inside it?
- **Fills:** error bars in every labelling table; the P16 retrain item (`p16-retrain` in `TBD_LOG.md`).
- **Status:** coded: it is the `full` variant with several seeds in `labeller_ablation.py`.
- **Run:** `python scripts/soma_paper/experiments/labeller_ablation.py --participants P16 --variants full --seeds 0,1,2,3,4`. The driver uses `library_P16.npz`; for the retrain comparison run it again after pointing `--library` at `library_P16_final.npz` (not coded: add a `--library-suffix` option to the driver).
- **Cost:** 13 min per seed.

**Pilot first:** 5 variants x 3 participants x 3 seeds is 45 models (about 10 h). The full 9 participants would be 135
models (about 29 h).

---

## Priority 2: close attacks on results you already have

### E4. Paired tests and multiple-comparison correction

- **Fills:** `tab:stats`, abstract.
- **Status:** coded: `paired_stats.py` (Wilcoxon signed-rank on per-participant seed means, Holm over variants).
  It refuses to give a p-value below 6 participants; report the paired differences instead then.
- **Run:** `python scripts/soma_paper/experiments/paired_stats.py results/soma/experiments/labeller_ablation/results.csv`
- **Cost:** seconds; needs E1/E2 outputs. For comparisons already on disk (Vicon vs SOMA), use `eval_sample.py`'s
  `_summary.csv` of the existing runs in `results/soma/eval/` with a `variant,participant,seed,soma_voted` file.

### S1. Scope of the 0.1-15% label-quality statement

- **Question:** CLAUDE.md measured 0.1-15.1% fully self-consistent frames on 16 trials of P7/P9/P10/P11; the paper
  says 17 participants.
- **Fills:** Results 5.1 and the abstract wording.
- **Status:** coded, existing: `python scripts/shared/geometric_self_consistency.py --all` (see its `--help`; reports go to
  its `--out-dir`). Run it over all participants and replace the per-trial range with the measured one; if the 17
  cannot be run (P1/P2 have no anchor triangle, see CLAUDE.md), say so.
- **Cost:** minutes.

### E5. Filler ablations

- **Fills:** `tab:fill-ablate`.
- **Status:** coded for alignment (`no_align`) and size (`small_mlp`, `big_mlp`). **Not coded:** visibility-mask
  ablation (the mask is the network's input, so removing it needs a changed `Filler.forward`), edge blending and the
  spline-then-learned hybrid (both live in `scripts/soma_all/gap_fill.py`: add flags there and a `methods` entry in
  `filler_ablation.py`).
- **Run:** `python scripts/soma_paper/experiments/filler_ablation.py P16 --holdout Trial2_HOI` (use a participant with
  at least two labelled trials in `results/soma/fullset/<P>/`; P4, P16 qualify).
- **Output:** `results/soma/experiments/filler_ablation/<P>/results.txt`.
- **Cost:** ~3.5 min per held-out filler, 4 variants.

### E6. Other fills on identical cuts (Nexus, synthetic-trained filler)

- **Fills:** `tab:bench-fill`.
- **Status:** the rigid and spline rows come out of `filler_ablation.py`. **Not coded:** (a) the synthetic-trained filler:
  `train_filler.py --library results/soma/libraries/library_<P>.npz --out ...` trains it; add it to `FILLERS` in
  `filler_ablation.py` as a method that is trained on the library only (a different command, not `--csv`).
  (b) Nexus spline/pattern/rigid fills need a manual export from Vicon Nexus of the held-out trial with the same
  gaps cut (the cut positions come from `gap_fill_check.py`: print `cuts` there); then score the Nexus CSV against the
  observed values at those cuts with the same median-distance rule.

### E7. Weight of filled markers in the fit

- **Fills:** `tab:weight-sweep`, `tab:bench-fit`.
- **Status:** coded: `weight_sweep.py` wraps `fit_trials.py --w-filled` and `score_observed.py`.
- **Run:** `python scripts/soma_paper/experiments/weight_sweep.py P16 --filler "results/soma/real_fill/filler_{p}_all.pt"`
- **Cost:** several minutes to hours per weight (full movement fits); start on one trial.

---

## Priority 3: explain the failures

All four use per-marker results of `eval_sample.py`. Script (coded): `scripts/soma_paper/experiments/failure_breakdown.py`
on `results/soma/eval/bench_calibrated_points.csv` (the calibrated run); it prints per trial and per marker accuracy
and which label each failing marker most often receives.

| ID | Failure | Analysis | Code status |
|---|---|---|---|
| F1 | P9 Trial2 Hands only (52% vs Vicon 92%) | `failure_breakdown.py ... --participants P9 --trial "Trial2 Hands only"`; then rerun P9 with a corrected static (`results/soma/static_final_fit*`) or with the static of another trial; the cause hypothesis is the mislabelled palm in the P9 static (CLAUDE.md) | analysis coded; rerun with a new static needs a good P9 static first |
| F2 | P16 whole-hand mirroring, frames 14204-20255 | `failure_breakdown.py ... --participants P16`: frames with <50% right cluster there; then compare `eval_trial.py --out labels.npz` per-frame vs voted labels in that range; test a handedness constraint in `strategies/soma/` | analysis coded; the constraint test is not coded |
| F3 | P14, P15, P16 below Vicon on HOI | `failure_breakdown.py ... --participants P14,P15,P16`; compare the worst markers with `static_pose_check.py` output for those statics | coded |
| F4 | P17 single-trial filler | train a second labelled trial for P17 with `run_fullset.py`, then `filler_ablation.py P17 --holdout ...` | not coded beyond reuse of E5 |

---

## Priority 4: generalisation and harder ground truth

### G1. Minimal pipeline on the other participants

- **Question:** does the P4 result (minimal about equal to full) hold elsewhere?
- **Fills:** the "minimal vs full" statements, `tab:min-label`.
- **Status:** coded: `minimal_all.py` (static = the SOMA-relabelled static from `results/soma/fullset`).
- **Run:** `python scripts/soma_paper/experiments/minimal_all.py P5,P6,P7,P8,P11,P13,P14,P15`
- **Cost:** about 25 min per participant. Read each `results/soma/minimal/<P>/acceptance.txt`; P9, P12 fail the static
  screen by design.

### G2. Fingertip and occlusion curves

- **Fills:** `tab:fingertip`, `tab:occlusion`.
- **Status:** not coded. Protocol to write first: remove k = 0..8 markers (fingertips first, then random) from the
  reviewed frames only, label with the participant model, score the remaining. Implement as a script that reuses
  the clouds in `eval_sample.py` (it builds clouds per reviewed frame) and masks markers before inference; report
  accuracy per k. Models: those from E1 (`results/soma/experiments/labeller_ablation/<P>/full_s0.pt`).

### G3. 19-marker labeller for P1/P2

- **Fills:** `tab:general`.
- **Status:** the flag exists (`train.py --drop-labels Forearm3,Forearm4,Palm3`); no driver. Run:
  `python scripts/soma_all/train.py --library results/soma/libraries/library_P1.npz --drop-labels Forearm3,Forearm4,Palm3 --out results/soma/experiments/p1_19/labeler.pt`
  then `eval_sample.py --model ... --participants P1 --out ...`. Same for P2. Cost: 13 min each.

### G4. Verified grasp windows

- **Fills:** `tab:grasp`.
- **Status:** not coded, manual: review 5-10 s windows (2-3 per participant, at least 5 participants) of HOI trials
  in the review tool that wrote `manual_annotations.csv` (`scripts/shared/select_frames_for_review.py`), then score with
  `eval_sample.py`. Start early; it is the slow item.

---

## Priority 5: only for angle claims, or before submission

| ID | Experiment | Status |
|---|---|---|
| H1 | Synthetic known-shape angle test and a public dense-marker hand dataset subset (`tab:angle-synth`); the paper makes no joint-angle claim until this exists | not coded: generate poses with MANO, place the 22 markers with a library, fit with `static_final_fit.py`/`movement_fit.py`, compare angles |
| H2 | Second laboratory | not coded: needs recordings |
| H3 | Make `scripts/soma_paper/reproduce.sh` self-contained and test it from a clean checkout (it still lacks the P10 base-model build, the rigid-fill run before `run_realfill.sh`, and the copy of the accepted static) | not coded |
| H4 | Runtime table (GPU memory, static-fit and movement-fit runtimes), `tab:bench-cost` | not coded: time the stages of `label_and_fill.py` (`logs/*.log`) plus `nvidia-smi` |

---

## Suggested order

1. S1, E4 and F1-F3 (days, no new training).
2. E1 + E2 + E3 pilot on P4, P10, P16.
3. If the pilot shows a difference: all participants. In parallel E5, E6, E7 and G1.
4. Start G4 early; it is manual and independent.

---

## Run log

### 2026-12-02: S1, F1-F3 done; E1-E3, G1, E5, G3 launched

All outputs under `results/soma/experiments/` (logs in `logs/`). Launch scripts: `logs/chain_e123.sh`, `logs/chain_small.sh`.

**S1 (done).** `geometric_self_consistency.py --all --no-plots --out-dir results/soma/experiments/s1`: 66 trials, 0 failures
(`s1/dataset/dataset_trial_summary.csv`, `report.md`). All 17 participants ran, including P1/P2 (their reference geometry
is weaker: 18 trials have `reference_status=insufficient_bones`, 48 valid). Fraction of frames in the consensus-inlier set
(`n_consensus_inlier_frames / n_frames`):

- all 66 trials: min 1.3%, median 23.2%, max 63.7% (mean 24.5%)
- Hands only median 25.5%, HOI median 21.3% (not the 2-10x gap CLAUDE.md reports for P7/P9/P10/P11)
- lowest: P9 (1.3-14.0%), P7 (4.4-8.5%), P16 (5.9-31.9%); highest: P2 (to 63.7%), P1 (to 58.2%), P13 (to 51.6%)

Caveat for the paper: this is the inlier-frame fraction of this script, not the "fully self-consistent frame" count behind
CLAUDE.md's 0.1-15.1%. The P7 range matches (4.4-8.5 vs 2.7-6.8), P9 and P10 are higher here (P10 20-25% vs 6.4-15.1%).
The two thresholds differ, so quote one definition only. P1/P2 are the highest values and are the least trustworthy
(no anchor triangle, weak reference). Not yet in `paper/main.tex`; the abstract wording is still to be decided.

**F1-F3 (done).** `failure_breakdown.py` on `bench_calibrated_points.csv`; text in `failures/F1.txt`, `F2.txt`, `F3.txt`.

- F1, P9 Trial2 Hands only: voted 51.6% vs Vicon 91.7% (47 reviewed frames). 20 of 47 frames have <50% of markers right.
  Worst: Pinky2 (17%, taken for Ring2), Ring3 (17.8%, unlabelled), Palm3 (21%, taken for Palm2), Index2/Index3/Middle2/Middle3 (adjacent-finger swaps), Forearm1 (taken for Forearm3).
  Consistent with the mislabelled P9 palm static; the rerun with a corrected static is still open.
- F2, P16: the failure is Trial 1 HOI, not mirroring everywhere: voted 54.5% vs Vicon 95.8% (6 of 11 sampled frames <50%).
  Forearm1<->Forearm3, Forearm2<->Forearm4 and Palm1<->Thumb1 are exchanged, which is the whole-hand mirror. Trial2 HOI
  has the same forearm exchange in a minority of frames (61.5%). Hands only trials are 100%. Frame-range check (14204-20255) and handedness constraint: not done.
- F3, P14/P15/P16 HOI: voted P14 89.9/95.9, P15 92.3/95.3, P16 54.5/91.9 (Trial 1 / Trial2 HOI). Vicon is higher on
  Trial 1 HOI for all three (98.7, 98.7, 95.8), lower than SOMA on P16 Trial2 HOI (78.8). P14/P15 failures are small-count Ring3/Middle3/Pinky3 swaps (2-4 points each).
  Per-marker n is small, so these are indicative only. The `static_pose_check.py` comparison is not done.

**Launched (running, not finished).**

| ID | Command (output) | Notes |
|---|---|---|
| E1 | `labeller_ablation.py --participants P4,P10,P16 --variants full,soma_recipe --seeds 0,1,2 --out results/soma/experiments/e1` | partial baseline only (see E1 status) |
| E2 | same driver, all 5 variants, default out `labeller_ablation/` | runs after E1 in one chain; `full` models are not retrained (the driver skips existing `.pt`, but E1 wrote to `e1/`, so they ARE retrained here: ~9 extra models) |
| E3 | `--participants P16 --variants full --seeds 0,1,2,3,4 --out results/soma/experiments/e3` | `library_P16_final.npz` comparison still not coded |
| G1 | `minimal_all.py P5,P6,P7,P8,P11,P13,P14,P15` | results in `results/soma/minimal/<P>/acceptance.txt`; log `logs/g1.log` |
| E5 | `filler_ablation.py P16 --holdout Trial2_HOI` | alignment and size variants only |
| G3 | `train.py --drop-labels Forearm3,Forearm4,Palm3` then `eval_sample.py`, P1 then P2 | `p1_19/`, `p2_19/` |

Code change: `labeller_ablation.py` falls back to `library_<P>_Trial2.npz` when `library_<P>.npz` is missing (only P10 has no plain library).

**Next:** when E1/E2 finish run E4 (`paired_stats.py` on `labeller_ablation/results.csv`), read the G1 acceptance files, then fill the `\tbd{}` items and update `paper/TBD_LOG.md`.

### 2026-12-02 (later): first results

**E1 (done, 18 models, `e1/results.csv`).** Partial baseline (`soma_recipe` = mean marker offset + random shape; attachment points still the participant's). Per-frame (`soma_frame`) / voted accuracy, mean (sd) over seeds 0-2, on the reviewed frames:

| P | frames/points | Vicon | full frame | full voted | soma_recipe frame | soma_recipe voted |
|---|---|---|---|---|---|---|
| P4 | 20 / 395 | 79.8 | 97.3 (0.1) | 98.9 (0.2) | 90.9 (3.1) | 97.4 (1.5) |
| P10 | 11 / 236 | 94.1 | 99.2 (0.0) | 99.2 (0.0) | 93.5 (1.1) | 96.9 (0.2) |
| P16 | 28 / 554 | 87.7 | 76.2 (0.9) | 78.0 (0.4) | 67.3 (2.7) | 73.8 (1.7) |
| mean | | | 90.9 | 92.0 | 83.9 | 89.3 |

The participant library beats the SOMA-style recipe on every participant: +7 points per frame on average, +2.7 voted (P16 +9.0 per frame, +4.2 voted; P10 +5.7 / +2.3; P4 +6.4 / +1.5). The voted gap is small because voting repairs per-frame errors. Three participants only, so `paired_stats.py` will not give a p-value (needs >= 6); report the paired differences. Caveats: only 11-28 reviewed frames per participant; P10's library is the Trial2-only library, and the reviewed frames come from the same trial, so P10 is likely optimistic; P16 stays below Vicon (76-78 vs 87.7).

**G3 (done).** 19-marker labeller (`--drop-labels Forearm3,Forearm4,Palm3`), `p1_19/eval_summary.csv`, `p2_19/eval_summary.csv`:
P1 voted 83.9% (5 frames, 87 points, Vicon 98.9%; Hands only 100%, HOI 54.8%, `>4 missing` 14.3%); P2 voted 99.5% (20 frames, 364 points, Vicon 97.5%). P1 has only 5 reviewed frames, so its number is anecdotal.

**E5 (first attempt failed, rerun in progress).** `filler_ablation.py` passes `--spline` to `gap_fill_check.py`, which did not accept it. Fixed by adding a `--spline` pass-through to `gap_fill_check.py`; the rigid-fill baseline and four trained fillers from the first attempt were kept. Rerun log: `logs/e5.log`; result `filler_ablation/P16/results.txt`.

**G1 (blocked for 6 of 8 participants).** Only P11 and P14 ran (their `fullset/<P>/static/soma_labelled.csv` exists); P5, P6, P7, P8, P13, P15 were skipped ("static found: False"). Their `fullset/<P>/static/` has only `pseudo_static.csv`, a stand-in made from a window of movement data, so they have no real static to relabel. The minimal pipeline cannot be shown on them as designed. Options: (a) report G1 on P4, P11, P14 only, (b) use the pseudo-static (a different, weaker claim), (c) check whether those participants have a real static recording that `run_fullset.py` did not find. Not decided. P11 and P14 outputs: `results/soma/minimal/<P>/acceptance.txt` (P11's static fails 5 bone screens, so read it before using P11; its reviewed-frame voted accuracy is 92.0 / 95.1 / 76.5 on three trials with 1-4 frames each).

**E2 / E3:** E2 is training now (`labeller_ablation/`), E3 follows. Nothing to report yet.

### 2026-12-03: E5 done; G1 option (b) launched

**E5 (done, P16, held-out Trial2_HOI).** `filler_ablation/P16/results.txt`. Median / worst error in mm (200 Hz; 5000-frame gaps had no cuts, so only 1, 5, 10 s):

| Method | 1 s | 5 s | 10 s |
|---|---|---|---|
| rigid | 3.5 / 66.1 | 3.9 / 22.8 | 2.8 / 4.1 |
| spline (any length) | 54.3 / 494.9 | 126.4 / 2330 | 242.4 / 321.4 |
| learned (512 wide, 4 deep, aligned) | 3.0 / 21.4 | 4.1 / 6.1 | 1.4 / 2.9 |
| no_align | 12.7 / 266.1 | 9.3 / 111.6 | 9.4 / 19.1 |
| small_mlp (128, 2) | 3.8 / 12.4 | 4.9 / 10.1 | 1.6 / 4.8 |
| big_mlp (1024, 6) | 2.9 / 22.8 | 4.4 / 9.2 | 1.7 / 4.4 |

Alignment matters most (removing it: 3-7x worse median). Size barely matters (small and big are within 1 mm of the default).
Learned vs rigid: better at 1 s and 10 s, slightly worse median at 5 s (4.1 vs 3.9) but a much smaller worst case (6.1 vs 22.8). Only 14-48 cuts, one participant, one held-out trial; `tab:fill-ablate` still lacks the visibility-mask, edge-blend and hybrid rows (not coded).

**G1, option (b).** P5, P6, P7, P8, P13, P15 run with their pseudo-static as the static (`results/soma/experiments/g1_pseudo/<P>/static/soma_labelled.csv`, copied from `fullset/<P>/static/pseudo_static.csv`; log `logs/g1_pseudo.log`; outputs `results/soma/minimal/<P>/`). The pseudo-static is a short window of a movement trial with **Vicon's own labels**, not a recorded static and not SOMA-relabelled. This is a different claim from the paper's: "no static needed, only a clean-labelled movement window". Report it as such; P11 and P14 (real relabelled statics) stay a separate row.

### 2026-12-17: minimal pipeline on a new participant, Px2

Static `...\data_June25\Px2\Px2_static.csv` (377 frames, 22 markers, 100% available, Vicon labels, not relabelled or reviewed). Calibration screen (`results/soma/minimal/Px2/screen/`): 17/22 markers calibrated, **Palm1 SUSPECT** (25.8 mm fit error, excluded); 11 of 13 segments outside P10's p5-p95, all proximal finger segments long (Index1-2 60, Middle1-2 68, Ring1-2 66 vs ~46-50), which looks like a bigger hand or different marker placement rather than a swap, but a swap is not excluded. Run on all six movement files (`logs/px2.log`, output `results/soma/minimal/Px2/`); no reviewed frames exist for Px2, so there is no accuracy number, only the acceptance printout.

Px2 update: the user confirmed all Px2 markers (Palm1 included) were visually checked, so the Palm1 flag is a placement difference, not a mislabel. The first run was stopped and restarted with `--offset-only Palm1` (new passthrough in `label_and_fill.py`), so Palm1's offset comes from Px2's static instead of the base subject's.

### 2026-12-18: E2 and E3 done; G1 pseudo-static died; Px2 partly run

**E2 (done, 45 models, `labeller_ablation/results.csv`).** Mean (sd over seeds 0-2); per-frame / voted, % of real points on the reviewed frames:

| Variant | P4 | P10 | P16 | mean of 3 |
|---|---|---|---|---|
| full | 97.6 / 98.6 | 99.0 / 99.2 | 76.1 / 78.2 | 90.9 / 92.0 |
| no_mix (no finger-block mixing) | 96.5 / 98.0 | 98.0 / 98.3 | 74.6 / 77.5 | 89.7 / 91.3 |
| no_residual (mean marker offset) | 89.0 / 97.6 | 92.2 / 95.3 | 65.2 / 73.6 | 82.1 / 88.8 |
| softmax (no Sinkhorn) | 97.6 / 98.7 | 99.2 / 99.2 | 77.3 / 78.5 | 91.4 / 92.1 |
| soma_recipe | 88.9 / 96.9 | 90.7 / 95.1 | 68.4 / 75.0 | 82.7 / 89.0 |

Reading: the per-frame gain comes from the real per-frame marker residuals (no_residual loses 8.8 points per frame, nearly the whole soma_recipe gap); mixing is worth about 1 point; the Sinkhorn head is worth nothing here (softmax equal or slightly better), so it cannot be claimed as a contribution. Voting shrinks every gap. Not coded: "own labelled frames as the library" upper bound. 3 participants, so no p-values (`paired_stats.py` needs >= 6). The `full` and `soma_recipe` numbers differ slightly from E1 (separately trained models, same seeds): e.g. P16 full 76.1 here vs 76.2 in E1, so run-to-run noise is not fully fixed by the seed.

**E3 (done, `e3/results.csv`, P16, 5 seeds).** Per-frame 75.9 (sd 1.0, range 74.2-76.7); voted 77.8 (sd 0.48, range 77.3-78.5). The P16 personalisation comparison (`library_P16_final.npz`) is still not run (no `--library-suffix` option).

**G1 pseudo-static: died, not finished.** The background job was killed at the end of the 2026-12-03 session after P5's calibration; only `results/soma/minimal/P5/` has a partial output (library + partial training). P6, P7, P8, P13, P15 have nothing. Not restarted: the GPU is currently busy with another job (89% load, 29 of 32 GB). Restart with `minimal_all.py P5,P6,P7,P8,P13,P15 --static-from results/soma/experiments/g1_pseudo` (about 3 h).

**Px2 (labelling done for 2 of 6 files).** The four `Px2_apraxia_*` files contain no marker data (every Px2 marker is NaN for every frame; they also carry a second subject, `Subjectx2`, with different marker names), so labelling crashed on them (`IndexError` in `vote_pieces` on an empty cloud). Dropped from the run. `trial1_handsonly` and `trial1_hoi` are labelled; the filler and gap fill are running (`logs/px2b.log`).

### 2026-12-20: full pipeline on Px2

`run_fullset.py --sessions-from-files --participants Px2 --trials Px2_trial1_handsonly,Px2_trial1_hoi --static-map Px2=<raw static> --offset-only Px2=Palm1 --out-root results/soma/fullset_px2` (log `logs/px2_full.log`, 3.5 h on a shared GPU). The `static` stage was **not** used: relabelling Px2's static with the P10 model dropped Palm1 entirely and Ring2 in 19% of frames (kept in `fullset_px2/Px2/static_relabelled_bad/`), while the Vicon labels on that static were checked by eye. The raw static was written to `static/soma_labelled.csv` and the run restarted at `calibrate`; the static surface-fit gate was run by hand on it: 6.0 mm (gate 8 mm; Palm1 19 mm, Pinky1/2 11 mm).

| Trial | Frames | Fit, all / fingers (mm) | ok / review / unreliable | Flag cause: label / fit |
|---|---|---|---|---|
| trial1_handsonly | 62,537 | 9.0 / 9.9 | 56.0 / 19.9 / 24.1 % | 26.1 / 3.5 % |
| trial1_hoi | 47,832 | 9.8 / 10.3 | 42.3 / 25.5 / 32.3 % | 46.1 / 19.5 % |

The labeller agrees with Vicon's labels on 32% of hands-only points (same as the minimal run's labeller); no reviewed Px2 frames exist, so neither is scored. Views: `results/soma/mesh/Px2/`, copied with angles/flags/labels to `soma_transfer/results/soma/Px2/`.
