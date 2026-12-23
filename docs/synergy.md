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

## Results (2026-12-22, final pxset run)

Rerun after the pxset rebuild of 2026-12-22, which added Px17, Pxh3 and Pxh17 and redid Px13 and
Px21. The numbers below are from that run, except the next subsection.

### Rerun 2026-12-23 (pxset rebuilt again overnight)

The rebuild added Px8 and added repetitions for Px3, Px5 and Px7: now 342 / 346 / 133 repetitions
from 12 controls, 11 apraxic and 7 paretic patients. The conclusions below hold. Changes:
- Matched actions, mixed model: apraxic x pantomime on `vaf_k3` -0.11 [-0.26, 0.04], p=.15
  (unchanged); paretic x pantomime -0.18, p=.11.
- All actions: interactions still about 0. `emg_r_ctrl` apraxic main effect -0.16 [-0.27, -0.04],
  p=.008.
- Within-participant `d_shape`: paretic -0.66, p=.04, from 2 paretic participants; not a finding.

### Data that survives

- Repetitions kept: 342 from 12 controls, 337 from 11 apraxic and 116 from 6 paretic patients.
- At least one angle is unmeasurable in 20-40% of labelled repetitions, because finger markers are
  occluded during actions. This hits the old controls and the paretic group hardest.
- Some participants contribute almost nothing: Px3, Px6 and Px10 (1-2 repetitions). Pxh10 and Px8
  contribute nothing.
- Matched actions with both conditions (participants per group, Control / Apraxic / Paretic):
  - Salt: 6 / 7 / 1.
  - Knife: 1 / 1 / 2.
  - Scissors and Comb: 0-1 each.
- **In practice the matched comparison is Sprinkling Salt.**

### Synergies

- The structure is not strongly low-dimensional. Held-out control VAF by k:

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| VAF | 0.29 | 0.45 | 0.59 | 0.66 | 0.74 | 0.80 | 0.86 | 0.91 |

  - So 90% VAF needs 8 of the 12 angles.
  - The spread across controls is wide (shaded band in fig1).
- The leading components are interpretable:
  - PC1 (29%): coupled MCP flexion of all four fingers, i.e. whole-hand closing.
  - PC2: thumb abduction against opposition, with wrist flexion.
  - PC3: wrist deviation and hand roll, with ring-pinky spread.

### Group x context

Participant means over matched actions. These are exploratory and the groups are tiny.

- **Reconstruction at k=8** is high everywhere (0.85-0.94), so it cannot separate the groups.
  - At k=3 controls show a large context effect: pantomime is reconstructed better than object use,
    +0.19 (bootstrap 95% CI 0.07 to 0.34, n=7).
  - Apraxic patients: +0.04 (-0.08 to 0.15, n=8).
  - Paretic patients: -0.06 (n=2).
- **Weighting.** PC1 (hand closing) takes a larger share in pantomime than in object use:
  - Controls: +0.15 (0.01 to 0.28).
  - Apraxic: +0.05 (-0.02 to 0.12).
- **Both results point the same way.** Apraxic patients modulate synergy use *less* with object
  context than controls, while their synergies themselves are reconstructed about as well.
  - That fits "combination, not repertoire", but with n=7 vs 8, almost all sprinkling salt, it is a
    hypothesis, not a finding.

### All actions (`--all-actions`): the matched-action difference does not hold

Condition comparison over every left-hand action.
- Participants with both conditions: 8 controls, 9 apraxic, 4 paretic.
- Repetitions: 342 / 337 / 116.

Context effect, pantomime minus object:

| Group | Reconstruction at k=3 | PC1 share |
|---|---|---|
| Controls | +0.08 (0.05 to 0.11) | +0.12 (0.05 to 0.18) |
| Apraxic | +0.06 (-0.01 to 0.10) | +0.09 (0.04 to 0.14) |
| Paretic | +0.15 (0.05 to 0.30) | +0.13 (0.00 to 0.28) |

- Every group shifts towards hand closing in pantomime. The apraxic effect lies within the control
  range.
- The paretic group's larger reconstruction effect is driven by Px13 (+0.38).
- Patients' k=3 reconstruction is about 0.03-0.07 lower in both conditions.
- **Caveat:** this contrast mixes context with action content. The sets share only 4 of 14/13
  actions, so it needs a (1|action) random effect.

### Mixed model

`y ~ group * context + (1 | participant) + (context | participant) + (1 | action)` is fitted on
repetition-level outcomes, by REML in statsmodels `MixedLM`.
- The random effects are crossed variance components. The participant intercept and slope are
  uncorrelated.
- Reference levels: Control, object use.
- Written to `mixed_model.csv` in each output folder.

| Term | Matched actions (222 reps): VAF k=3 | Matched: PC1 share | All actions (795 reps): VAF k=3 | All: PC1 share |
|---|---|---|---|---|
| Pantomime (controls) | +0.18 [0.08, 0.28] p<.001 | +0.13 [0.04, 0.22] p=.006 | +0.10 [0.05, 0.14] p<.001 | +0.12 [0.06, 0.18] p<.001 |
| Apraxic x pantomime | -0.11 [-0.25, 0.04] p=.14 | -0.07 [-0.20, 0.06] p=.29 | -0.00 [-0.05, 0.04] p=.88 | -0.03 [-0.11, 0.05] p=.46 |
| Paretic x pantomime | -0.17 [-0.38, 0.03] p=.10 | -0.08 [-0.26, 0.11] p=.41 | +0.01 [-0.06, 0.09] p=.74 | -0.03 [-0.14, 0.08] p=.59 |
| Apraxic (object) | +0.07 p=.32 | +0.05 p=.41 | -0.05 p=.20 | -0.05 p=.17 |

- **Context is a robust main effect.** Pantomime is more compressible and leans more on hand
  closing, in every model.
- **No group x context interaction anywhere.**
- **The random context slope matters.** With random intercepts only, the matched-action apraxic
  interaction came out at p=.03 on the earlier cohort. With the slope it is p=.14. Participants
  differ in their own context effect, so repetitions are not independent evidence of it.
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
| linear | 0.33 | 0.27 | 0.21 |
| peak | 0.34 | 0.33 | 0.26 |
| speed | 0.26 | 0.21 | 0.29 |

- `peak` is slightly better, so it is the default.
- Timing stays weak as an outcome (r of about 0.2-0.35, lower for object use). It is not yet usable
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
| Before DTW | 0.34 | 0.33 | 0.26 |
| After DTW | 0.43 | 0.42 | 0.36 |

  - Object use stays lower: 0.30 / 0.06 / 0.11.
  - Patients gain about as much as controls.
- **Warp size shows no effect with all actions.** It is about 5% of the repetition in every group
  and condition (0.047-0.054). Apraxic x pantomime: +0.001, p=.86.
  - On matched actions the paretic x pantomime term is +0.025 (p=.01), but that model did not
    converge, and it rests on 2 paretic participants. Ignore it.
- **The warp depends on the band.** With +-20% it rises to about 8%, and similarity improves by
  only +0.03 to +0.05 (earlier cohort). So read warp size relative to controls, never as an absolute
  timing measure.
- **Shape, not timing.** Even with timing removed, controls match the group template at only
  r of about 0.35-0.45. Participants differ mainly in the *shape* of their synergy time courses,
  that is, how they perform an action. A group template is therefore a weak reference, which is
  why the within-participant comparison below was added.

### Within-participant timing: pantomime vs own object use

`context_timing` -> `within_participant_timing.csv`.
- Per participant x matched action, all repetition pairs are compared. Each pair gets a DTW warp
  and the shape similarity after warping (mean r over PC1-3).
- *Within* pairs are from one condition: the repetition-to-repetition baseline.
- *Across* pairs are pantomime vs object.
- Outcomes: `d_warp` = across - within warp. `d_shape` = within - across similarity.

**Coverage is thin.** 19 participant x action units, 14 of them sprinkling salt. Controls 6
participants, apraxic 7, paretic 1 (Px7).

Participant means with bootstrap 95% CIs:

| | d_shape | d_warp |
|---|---|---|
| Controls | +0.42 [0.13, 0.69] | -0.016 [-0.029, -0.003] |
| Apraxic | +0.21 [0.03, 0.40] | -0.009 [-0.022, 0.003] |
| Paretic (Px7) | +0.01 | -0.004 |

- Controls' shape similarity: within about 0.55, across about 0.13.
- Mixed model (group + participant and action intercepts), apraxic vs control: d_shape -0.21,
  p=.22. The d_warp model did not converge.
- **Context changes the shape of synergy use, not its timing.** A participant's pantomime and
  object repetitions differ much more in shape than two repetitions of one condition.
- **Apraxic patients show about half the shape change.** The direction is the same as the
  matched-action VAF effect, but it is not significant at this n.
- **Warp size is confounded with shape** (r=-0.36). When two time courses differ in shape, DTW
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
- Features: the k=8 synergy scores, their absolute rates of change, and an intercept.
- A ridge map predicts the two envelopes over the repetition.
- Outcome: correlation between predicted and observed envelope, averaged over both grids, per
  held-out repetition.
  - `emg_r_self`: map fitted on the participant's other repetitions (needs at least 5).
  - `emg_r_ctrl`: map fitted on the other controls.
- Per-rep R² was tried first. It has a heavy left tail (median 0.3, min -5), and the mixed model
  then failed to converge.
- **Why 8 synergies, not 3.** Much of the EMG-related variance is outside PC1-3. For Pxh1, pooled
  R² is 0.07 with 3 synergies, 0.14 with 8 and 0.18 with the 12 raw angles. On the same data, going
  from 3 to 8 raised the controls' `emg_r_ctrl` by about 0.05 and the apraxic patients' by less.

**Coupling is real and repetition-specific.**
- Participant-level r is about 0.15-0.4.
- In a leave-one-repetition-out check on 7 participants (3 synergies), the true kinematics give
  r = 0.25-0.51. Another repetition's kinematics give about 0 (-0.06 to +0.09). The coupling
  therefore is not just the generic bell shape of a movement.

All actions, participant means with bootstrap 95% CIs (602 repetitions with EMG):

| | object `r_ctrl` | pantomime `r_ctrl` | object `r_self` | pantomime `r_self` |
|---|---|---|---|---|
| Controls | 0.32 [0.23, 0.41] n=7 | 0.28 [0.13, 0.43] n=7 | 0.31 [0.16, 0.44] | 0.39 [0.32, 0.46] |
| Apraxic | 0.14 [0.06, 0.21] n=9 | 0.20 [-0.01, 0.43] n=6 | 0.24 [0.13, 0.33] | 0.33 [0.21, 0.50] |
| Paretic | 0.26 [0.19, 0.32] n=6 | 0.13 [-0.39, 0.44] n=3 | 0.18 [0.07, 0.29] | 0.28 [-0.03, 0.49] |

Px7: `r_ctrl` 0.34 for object use and 0.35 for pantomime.

**Mixed model** (all actions):
- Apraxic main effect on `emg_r_ctrl`: -0.15 [-0.27, -0.04], p=.01.
- Apraxic x pantomime: `emg_r_ctrl` +0.09, p=.58; `emg_r_self` +0.10, p=.37.
- On matched actions, controls' own map fits pantomime better than object use (`emg_r_self`
  +0.30, p=.03), and the apraxic x pantomime term is -0.32 (p=.10). This rests on 4 controls and 4
  apraxic patients with EMG in both conditions.

**The control-derived synergy-to-muscle map fits apraxic patients less well, in both conditions.**
Their own map fits them nearly as well as controls' own map fits controls (0.24-0.33 vs
0.31-0.39), so the coupling exists but is organised differently. Possible readings:
- Apraxic patients recruit the forearm muscles differently for the same kinematics.
- Electrode placement or muscle bulk differs, which a per-participant z-score does not fully
  remove.

An earlier version of this section reported a lead on apraxic object use specifically (p=.06).
That did not survive the corrected EMG tracks and the added participants. On this data there is
no context-specific EMG effect.

## Figure 2D for the Crick proposal (`figure2d.py`)

`scripts/synergy/figure2d.py` -> `results/synergy/figure2d/` (2026-12-23 data). Four panels for
the proposal, plus a supplementary per-participant link figure.

**A. Synergy use by condition (all actions).** PC1 (hand closing) share, pantomime - object, per
participant with both conditions:
- Controls +0.12 [0.06, 0.18], n=8; apraxic +0.07 [0.01, 0.13], n=9; paretic +0.11 [-0.04, 0.27], n=4.

**B. Preserved components.**
- Held-out VAF with 3 synergies, all fitted in the control z-space.
  - "Control-derived": controls without the participant.
  - "Own-group": the participant's own group without them.
- Baselines:
  - Random 3-D subspaces.
  - "Shuffled": PCA on controls with each angle's trajectory drawn from an independent
    repetition, which keeps the angles' own time courses but removes their coordination.
- **Sensitivity check:** synthetic controls with synergy j's contribution moved onto a direction
  outside the first 3 synergies. This is what a genuinely lost (replaced) component looks like.

| k=3 | control-derived | own-group | own - control [95% CI] | shuffled | random |
|---|---|---|---|---|---|
| Controls (LOO) | 0.58 | = | 0 | 0.42 | 0.24 |
| Apraxic | 0.51 | 0.46 | -0.05 [-0.10, 0.00] | 0.36 | 0.25 |
| Paretic | 0.53 | 0.55 | +0.02 [-0.02, 0.05] | 0.37 | 0.24 |
| synthetic, lost syn. 1 | 0.29 | 0.61 | +0.32 [0.28, 0.37] | | |
| synthetic, lost syn. 2 | 0.42 | 0.63 | +0.21 [0.19, 0.22] | | |
| synthetic, lost syn. 3 | 0.46 | 0.63 | +0.17 [0.14, 0.20] | | |

- At k=8 the pattern is the same: apraxic -0.06, paretic +0.02, synthetic +0.14 to +0.32.
- **Patients' own synergies reconstruct them no better than the control synergies do.** Losing
  even the weakest of the three synergies would open a gap of about 0.17, against an observed upper
  CI bound of 0.05.
- For apraxic patients, own-group synergies are slightly *worse*. Their group is heterogeneous,
  so a basis pooled from other patients generalises less well than the control one.

**C. Synergy-to-EMG mapping, adjusted for grip strength.**
- Covariates come from the EMG study's per-repetition table
  (`08_active_hand_cci_analysis/cci_all_reps.csv`):
  - `MVC Left 1/2`: dynamometer grip, kg. Completely paretic right hands read 1-3 kg. Left grip is
    known for 12 patients and 13 controls; it is missing for Px3-Px8 and Px10.
  - `Apraxia`: ideomotor (IM) vs IM + ideational (IA), known for all patients.
- **No non-apraxic stroke group exists.** Px9 (no apraxia) is excluded and has no gesture labels
  or synced EMG.
- Mixed models of `emg_r_ctrl` (random participant and action intercepts, no context term):

| model | apraxic | paretic | other terms | n participants |
|---|---|---|---|---|
| group | -0.14 [-0.28, 0.00] | -0.09 [-0.24, 0.07] | | 27 |
| group, grip known | -0.13 [-0.27, 0.02] | +0.01 | | 20 |
| group + grip | -0.11 [-0.25, 0.03] | +0.04 | grip -0.005/kg [-0.013, 0.002] | 20 |
| patients: IA + paretic + grip | | +0.14 [-0.08, 0.37] | IA -0.07 [-0.26, 0.12]; grip -0.007/kg | 11 |

- Grip explains little (the apraxic estimate goes from -0.13 to -0.11 on the same 20 participants).
- Within patients, neither ideational apraxia nor paresis predicts the fit.
- The group effect is borderline (p=.05 without the context term, p=.008 with it): direction
  consistent, but not robust.

**D. Sprinkling Salt (matched action).** PC1 share, pantomime - object:
- Controls +0.14 [-0.05, 0.32], n=6; apraxic +0.03 [-0.03, 0.10], n=7; paretic +0.09, n=1.

**Per-participant link (supplementary).**
- EMG context modulation from the EMG study: left-active repetitions, Transitive - Objects, for
  active-hand co-contraction (`cci_active`) and extensor mirror frequency (`mirror_ext`).
- Spearman correlations with the kinematic shift (PC1 share, VAF k=3), pantomime - object:
  - Co-contraction: rho +0.10 and +0.26, n=21.
  - Mirror frequency: rho -0.21 and -0.42 (p=.10), n=17.
- No reliable link.

## What to fix before the real analysis

1. **Severity.** Every patient is apraxic. The EMG study's tables have apraxia type (IM vs IM+IA,
   all patients), gesture accuracy (`04_clinical_correlates`, 11 patients) and grip strength; see
   Figure 2D, panel C.
2. **Joint angles.**
   - Measured distal flexion needs the fingertip markers. Those are occluded during object use, and
     model-based fills (SOMA learned filler, MANO fit) give the hand prior back in exactly those
     frames.
   - A MANO surface fit (`run_fullset.py` fit stage) would give anatomical angles and pronation, but
     not more measured information.
3. **Matched actions.** Salt alone carries the matched design. The alternative is to compare
   conditions over all actions (the PCA already pools them), giving up exact action matching.
4. **Temporal analysis.** The within-participant comparison (above) works, but it rests on
   sprinkling salt. More matched object trials are what it needs.
5. **Mixed model.** Done; see above. Next: use apraxia severity as a continuous predictor.
6. **EMG.**
   - The EMG study's Vicon sync needs checking (2-anchor fits, slopes of several percent).
     Recovering the sessions above 50 ms error would add EMG for Pxh15, Pxh6, Pxh2 and Pxh9.
   - Per-channel 96-ch envelopes would allow muscle-specific maps instead of grid means.
