# Kinematic synergies: pantomime vs object use (feasibility)

Question (E. Rounis, Dec 2026): does apraxia change the *repertoire* of movement components, or how
they are *combined* according to action context? Plan: PCA synergies from controls over matched
pantomime (`Apraxia_transitive`) and object-use (`Apraxia_objects` / `SingleObject`) actions, left
hand; project patients; compare reconstruction, weighting and temporal recruitment by group x
context; later relate to EMG.

Script: `scripts/synergy/synergy_feasibility.py` -> `results/synergy/` (CSVs + 4 figures).
`--all-actions` compares conditions over every action, not just the matched ones; its output
goes to `results/synergy/all_actions/`. The write-up for E. Rounis is
`results/synergy/report/index.html`, built from `template.html`.

## Data used

- **Kinematics:** SOMA-labelled, gap-filled hands in `results/soma/pxset/out/<P>_L/` (left hands
  are mirrored into right-hand coordinates).
- **Action segmentation:** the EMG study's gesture labels,
  `ASKILLS/Research stay ICL/data_apraxia/data_submission/<P>/<Session>/synced_vicon/gesture_labels/gesture_labels.csv`.
  Each row gives gesture, hand ("(Left)"/"(Right)"), repetition, Start and End.
  - Their frame numbers are **raw Vicon frames**: `trajectories_synced.csv` equals the raw export
    at offset 0 (checked on Pxh1, Pxh6, Pxh9, Px12 and Px7). It is only truncated to the EMG overlap.
- **Groups:** `data_submission/groups.csv`, "Included" rows only.
  - Control: Pxh*, excluding Pxh4 (age 82), Pxh5 and Pxh8 (left-handed), Pxh13 (EMG artefacts).
  - Apraxic: "Stroke".
  - Paretic: "Stroke_paretic", i.e. complete right hemiparesis: Px4, 5, 7, 8, 13, 14, 20.
- **Every patient has apraxia.** `demographics_deidentified.csv` lists IM, or IM+IA, for all of them,
  so "apraxic" here means apraxic without complete paresis. Px7 (IM+IA, one of the most apraxic) is
  paretic, which was confirmed on 2026-12-22.

### Matched actions

Number of participants with left-hand labels:

| Action | Pantomime | Object |
|---|---|---|
| Sprinkling Salt | 30 | 30 |
| Cutting with a Knife | 31 | 12 |
| Cutting with Scissors | 13 | 11 |
| Combing Hair | 31 | 7 |

No other action is in both sets. "Drinking from a Glass" (pantomime) does not match "Grasping
Cup" or "Drinking with a Straw" (object).

## Method

1. **12 marker-based angles.**
   - The angles:
     - MCP flexion of the four fingers, from the Finger1->Finger2 segment in a palm frame built from
       Palm1-3 and the MCP markers.
     - Spread between adjacent fingers.
     - Thumb abduction and opposition.
     - Wrist flexion and deviation, against the forearm-marker axis.
     - Hand roll relative to lab vertical. This is an orientation, not a joint angle; it stands in
       for pronation/supination.
   - **Distal flexion is left out.** Marker 3 (the fingertip) has the right value in only 30-55% of
     labelled repetitions.
2. **Rules on filled frames.** An angle is invalid in a frame where one of its articulating markers
   (Finger2, Thumb2) is learned-filled or a dropped jump.
   - A learned fill is drawn from a hand prior, so it would put synergy structure into the data.
   - Fills of the near-rigid frame markers are accepted.
   - A repetition is kept if every angle is valid in at least 60% of its frames. Gaps are then
     linearly interpolated and the repetition is resampled to 100 points.
3. **Centring.** Each participant is centred on their own mean posture, because marker placement
   shifts every marker-based angle.
4. **Control PCA.**
   - Data: all left-hand pantomime and object actions, z-scored with control SDs.
   - Weighting: each participant counts equally, and so does each (condition, action) cell within a
     participant.
   - k is chosen by leave-one-control-out held-out VAF.
5. **Outcomes, per repetition.**
   - VAF, using a leave-one-out basis for controls.
   - Weighting: the share of the squared score per PC.
   - Temporal similarity: Pearson r between a PC score time course and the control template for the
     same action and condition, leaving the participant out.

## Results (2026-12-22)

### Data that survives

- Repetitions kept: 293 from 10 controls, about 400 from 16 patients.
- At least one angle is unmeasurable in 20-40% of labelled repetitions, because finger markers are
  occluded during actions. This hits the old controls and the paretic group hardest.
- Some participants contribute nothing:
  - Px3, Px6, Px8, Px10, Px17 and Px21: almost nothing.
  - Pxh3, Pxh10 and Pxh17: nothing. Their left hand is missing from the split, or not labelled.
- Matched actions with both conditions (participants per group, Control / Apraxic / Paretic):
  - Salt: 6 / 7 / 3.
  - Knife: 3 / 1 / 3.
  - Scissors and Comb: 0-2 each.
- **In practice the matched comparison is Sprinkling Salt, plus a little Knife.**

### Synergies

- The structure is not strongly low-dimensional. Held-out control VAF by k:

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| VAF | 0.28 | 0.43 | 0.58 | 0.65 | 0.74 | 0.80 | 0.85 | 0.91 |

  - So 90% VAF needs 8 of the 12 angles.
  - The spread across controls is wide (shaded band in fig1).
- The leading components are interpretable:
  - PC1 (33%): coupled MCP flexion of all four fingers, i.e. whole-hand closing.
  - PC2: thumb opposition with wrist flexion.
  - PC3: wrist deviation and hand roll, with ring-pinky spread.

### Group x context

Participant means over matched actions. These are exploratory and the groups are tiny.

- **Reconstruction at k=8** is high everywhere (0.85-0.94), so it cannot separate the groups.
  - At k=3 controls show a large context effect: pantomime is reconstructed better than object use,
    +0.21 (bootstrap 95% CI 0.07 to 0.37, n=6).
  - Apraxic patients: +0.07 (-0.01 to 0.15, n=6).
  - Paretic patients: -0.02 (n=2).
- **Weighting.** PC1 (hand closing) takes a larger share in pantomime than in object use:
  - Controls: +0.17 (0.00 to 0.31).
  - Apraxic: +0.08 (0.02 to 0.15).
- **Both results point the same way.** Apraxic patients modulate synergy use *less* with object
  context than controls, while their synergies themselves are reconstructed about as well.
  - That fits "combination, not repertoire", but with n=6 vs 6 on about two actions it is a
    hypothesis, not a finding.
- **Temporal similarity** to control templates is low even among controls (r of about 0.1-0.3). The
  time courses are not stereotyped enough, under linear time normalisation of the labelled
  repetitions, for this to be a sensitive outcome yet.

### All actions (`--all-actions`): the matched-action difference does not hold

Condition comparison over every left-hand action.
- Participants with both conditions: 7 controls, 8 apraxic, 4 paretic.
- Repetitions: 293 / 283 / 116.

Context effect, pantomime minus object:

| Group | Reconstruction at k=3 | PC1 share |
|---|---|---|
| Controls | +0.09 (0.06 to 0.13) | +0.13 (0.06 to 0.20) |
| Apraxic | +0.07 (0.00 to 0.12) | +0.14 (0.08 to 0.21) |
| Paretic | +0.17 (0.07 to 0.32) | +0.13 (0.01 to 0.28) |

- Every group shifts towards hand closing in pantomime. The apraxic effect lies within the control
  range.
- The paretic group's larger reconstruction effect is driven by Px13 (+0.39).
- Patients' k=3 reconstruction is about 0.05-0.07 lower in both conditions.
- **Caveat:** this contrast mixes context with action content. The sets share only 4 of 14/13
  actions, so it needs a (1|action) random effect.

### Mixed model (2026-12-22)

`y ~ group * context + (1 | participant) + (context | participant) + (1 | action)` is fitted on
repetition-level outcomes, by REML in statsmodels `MixedLM`.
- The random effects are crossed variance components. The participant intercept and slope are
  uncorrelated.
- Reference levels: Control, object use.
- Written to `mixed_model.csv` in each output folder.

| Term | Matched actions (199 reps): VAF k=3 | Matched: PC1 share | All actions (692 reps): VAF k=3 | All: PC1 share |
|---|---|---|---|---|
| Pantomime (controls) | +0.19 [0.09, 0.30] p<.001 | +0.15 [0.04, 0.25] p=.006 | +0.11 [0.06, 0.16] p<.001 | +0.13 [0.06, 0.20] p=.001 |
| Apraxic x pantomime | -0.09 [-0.23, 0.06] p=.25 | -0.07 [-0.22, 0.08] p=.34 | -0.00 [-0.06, 0.05] p=.92 | -0.00 [-0.10, 0.10] p=.99 |
| Paretic x pantomime | -0.15 [-0.35, 0.04] p=.13 | -0.08 [-0.28, 0.11] p=.41 | +0.03 [-0.06, 0.11] p=.51 | -0.02 [-0.15, 0.10] p=.71 |
| Apraxic (object) | +0.04 p=.56 | +0.05 p=.42 | -0.05 p=.27 | -0.04 p=.34 |

- **Context is a robust main effect.** Pantomime is more compressible and leans more on hand
  closing, in every model.
- **No group x context interaction anywhere.**
- **The random context slope matters.** With random intercepts only, the matched-action apraxic
  interaction came out at -0.11, p=.03. With the slope it is p=.25. Participants differ in their
  own context effect, so repetitions are not independent evidence of it.
- **No group main effects either.** Patients' synergies reconstruct as well as controls'.

### Landmark-aligned timing (`--align`, default `peak`)

Each repetition is resampled piecewise, with a landmark at sample 50 of 100.
- `peak`: the label's `Peak_Frame`.
- `speed`: peak smoothed palm speed.
- `linear`: the old plain stretch.

**`Peak_Frame` is mostly not a movement landmark.**
- In 42% of the 1,626 left-hand repetitions it is the exact centre of Start..End.
- For 15 participants it is the centre every time: Px3-Px8, Px10, Px11, Pxh7, Pxh11, Pxh12, Pxh14,
  Pxh15. For them `peak` equals `linear`.
- Elsewhere it often sits a round 150-300 frames after Start, with a median of 0.50 of the window.
- It is a median 17% of the window away from peak palm speed (r=0.36).
- It looks like the anchor the windows were cut around, perhaps an EMG peak.

Control self-similarity to the leave-out template, pantomime, all actions:

| Alignment | PC1 | PC2 | PC3 |
|---|---|---|---|
| linear | 0.28 | 0.16 | 0.21 |
| peak | 0.29 | 0.21 | 0.26 |
| speed | 0.18 | 0.17 | 0.30 |

- `peak` is slightly better, so it is the default. It changes no other outcome by more than 0.01.
- Timing stays weak as an outcome (r of about 0.1-0.4, lower for object use). It is not yet usable
  for group comparisons.

### DTW to the control template

PC1-3 scores of each repetition, already peak-aligned, are warped jointly onto the leave-one-out
control template for the same action and condition (`dtw_warp`, Sakoe-Chiba band +-10% of the
repetition).
- Outcomes: `tsim_dtw_PC*` is the similarity after warping. `warp` is the mean |path - diagonal|
  as a fraction of the repetition.
- **Warping helps a little.** Control self-similarity, pantomime, all actions:

| | PC1 | PC2 | PC3 |
|---|---|---|---|
| Before DTW | 0.29 | 0.21 | 0.26 |
| After DTW | 0.37 | 0.32 | 0.37 |

  - Object use stays lower: 0.21 / 0.06 / 0.14.
  - Patients gain about as much as controls.
- **Warp size shows no effect.** It is about 4-5% of the repetition in every group and condition.
  The mixed model finds no group, context or interaction effect:
  - All actions: apraxic x pantomime +0.000, p=.97.
  - Matched actions: +0.009, p=.42.
- **The warp depends on the band.** With +-20% it rises to about 8%, and 44% of repetitions
  exceed 8%. Similarity improves by only +0.03 to +0.05, and the group results are unchanged. So
  read warp size relative to controls, never as an absolute timing measure.
- **Shape, not timing.** Even with timing removed, controls match the group template at only
  r of about 0.2-0.4. Participants differ mainly in the *shape* of their synergy time courses,
  that is, how they perform an action. A group template is therefore a weak reference. The next
  step for temporal recruitment is a within-participant comparison: the same participant's
  pantomime against their own object use of the same action.

### Within-participant timing: pantomime vs own object use

`context_timing` -> `within_participant_timing.csv`.
- Per participant x matched action, all repetition pairs are compared. Each pair gets a DTW warp
  and the shape similarity after warping (mean r over PC1-3).
- *Within* pairs are from one condition: the repetition-to-repetition baseline.
- *Across* pairs are pantomime vs object.
- Outcomes: `d_warp` = across - within warp. `d_shape` = within - across similarity.

**Coverage is thin.** 17 participant x action units, mostly sprinkling salt. Controls 5, apraxic 6,
paretic 1 (Px7).

Participant means with bootstrap 95% CIs:

| | d_shape | d_warp |
|---|---|---|
| Controls | +0.41 [0.06, 0.76] | -0.016 [-0.030, -0.003] |
| Apraxic | +0.25 [0.06, 0.44] | -0.009 [-0.023, 0.005] |
| Paretic (Px7) | +0.01 | +0.002 |

- Controls' shape similarity: within about 0.55, across about 0.15.
- Mixed model (group + participant and action intercepts), apraxic vs control: d_shape -0.16,
  p=.44; d_warp +0.008, p=.42.
- **Context changes the shape of synergy use, not its timing.** A participant's pantomime and
  object repetitions differ much more in shape than two repetitions of one condition.
- **Apraxic patients show a smaller shape change.** The direction is the same as the matched-action
  VAF effect, but it is not significant at this n.
- **Warp size is confounded with shape** (r=-0.39). When two time courses differ in shape, DTW
  finds less consistent shift, so across pairs warp *less*. Read `d_warp` only together with
  `d_shape`.

### Synergy recruitment vs HD-EMG (`emg_coupling`)

**EMG used:** the EMG study's `synced_emg/track*_rms_synced.npy`.
- Each is the grid-mean RMS envelope at 2 kHz, aligned to synced Vicon frame 1. Each Vicon frame
  is averaged over its 10 samples, and the log is taken.
- Left forearm only, as extensor and flexor grids. The 96-channel data is not in the package.
- **Tracks differ by participant.** The default is extensor = track 1 and flexor = track 5. Px6,
  Px7, Px8 and Px10 have `emg_track_map` (left = 9/13), but it is stored in only some of their
  sessions. Activity during left-hand gestures confirms 9/13 in all their sessions, e.g. Px7's
  object session: 1.23× the session median on 9/13 vs 1.0 on 1/5. `load_emg` therefore takes the
  map from any of the participant's sessions. (Before this fix, those four participants' EMG was
  read from the right arm.)
- **Sync quality varies a lot.** `sync_meta.json` mean error ranges from 0 to 910 ms. EMG from
  sessions above 50 ms is dropped (`EMG_SYNC_MAX_MS`). That removes 15 sessions, including both
  of Pxh15's and Pxh6's.
  - Many fits have only 2 anchor pairs, which gives zero error by construction.
  - Clock slopes reach ±4–11% (Px4, Px5, Px7, Pxh15). That is implausible for real clock drift,
    so the EMG study's sync deserves its own check.
- Envelopes are z-scored per participant and taken 100 ms before the kinematics
  (`--emg-lag-ms`). Results barely change between 0 and 200 ms.

**Model.**
- Features: PC1-3 scores, their absolute rates of change, and an intercept.
- A ridge map predicts the two envelopes over the repetition.
- Outcome: correlation between predicted and observed envelope, averaged over both grids, per
  held-out repetition.
  - `emg_r_self`: map fitted on the participant's other repetitions (needs at least 5).
  - `emg_r_ctrl`: map fitted on the other controls.
- Per-rep R² was tried first. It has a heavy left tail (median 0.3, min -5), and the mixed model
  then failed to converge.

**Coupling is real and repetition-specific.**
- Participant-level r is about 0.25 in every group.
- In a leave-one-repetition-out check on 7 participants, the true kinematics give r = 0.25-0.51.
  Another repetition's kinematics give about 0 (-0.06 to +0.09). The coupling therefore is not
  just the generic bell shape of a movement.
- 8 synergies, or the 12 raw angles, predict better than 3 (Pxh1 0.07 -> 0.14 -> 0.18 pooled R²).
  Much of the EMG-related variance is outside PC1-3.

All actions, participant means with bootstrap 95% CIs (524 repetitions with EMG):

| | object `r_ctrl` | pantomime `r_ctrl` | object `r_self` | pantomime `r_self` |
|---|---|---|---|---|
| Controls | 0.21 [0.09, 0.33] n=6 | 0.12 [-0.03, 0.25] n=5 | 0.26 [0.16, 0.37] | 0.24 [0.14, 0.33] |
| Apraxic | 0.04 [-0.09, 0.15] n=9 | 0.29 [0.11, 0.46] n=5 | 0.21 [0.10, 0.31] | 0.35 [0.21, 0.49] |
| Paretic | 0.27 [0.19, 0.35] n=6 | 0.18 [-0.13, 0.35] n=3 | 0.26 [0.17, 0.35] | 0.26 [0.07, 0.38] |

Px7: `r_self` 0.29 for object use and 0.38 for pantomime.

**Mixed model** (all actions), apraxic x pantomime:
- `emg_r_ctrl` +0.27 [-0.02, 0.55], p=.06.
- `emg_r_self` +0.16, p=.17.
- Apraxic main effect on `emg_r_ctrl`: -0.13, p=.08.

The control-derived synergy-to-muscle map works worst for apraxic patients' object use. Possible
readings:
- In apraxia, object use recruits the forearm muscles differently for the same kinematics.
- Their object trials differ in grip or load.

This is a hypothesis to test, not a finding. Only 3 controls and 4-5 apraxic patients have EMG
in both conditions, and on matched actions every interval spans 0.

## What to fix before the real analysis

1. **Severity.** Every patient is apraxic, so apraxia test scores as a continuous predictor would
   be more sensitive than group membership. They are not in the de-identified demographics.
2. **Joint angles.**
   - Measured distal flexion needs the fingertip markers. Those are occluded during object use, and
     model-based fills (SOMA learned filler, MANO fit) give the hand prior back in exactly those
     frames.
   - A MANO surface fit (`run_fullset.py` fit stage) would give anatomical angles and pronation, but
     not more measured information.
3. **Matched actions.** Salt alone carries the matched design. The alternative is to compare
   conditions over all actions (the PCA already pools them), giving up exact action matching.
4. **Temporal analysis.** The within-participant comparison (below) works, but it rests on
   sprinkling salt. More matched object trials are what it needs.
5. **Mixed model.** Done; see below. Next: use apraxia severity as a continuous predictor.
6. **EMG.**
   - The EMG study's Vicon sync needs checking (2-anchor fits, slopes of several percent).
     Recovering the sessions above 50 ms error would add EMG for Pxh15, Pxh6, Pxh2 and Pxh9.
   - Per-channel 96-ch envelopes would allow muscle-specific maps instead of grid means.
