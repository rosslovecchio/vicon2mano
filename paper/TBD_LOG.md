# TBD log for `paper/main.tex`

Generated 2026-12-01 by `paper/tbd_log.py`: 254 TBD macros = 77 named + 177 empty table cells. Edit **Status** (open / in progress / done / dropped) and **Notes** here; rerun the script after editing `main.tex` and both are kept (matched by ID). Line numbers are of `main.tex` at generation time.

**Status:** open 90 (empty-cell groups count once)

| Category | Items |
|---|---|
| experiments | 40 |
| statistics | 2 |
| figures | 8 |
| front matter | 18 |
| literature | 3 |
| data release | 6 |

## Experiments

| ID | Status | Where | What is missing | Fills | Line | Notes |
|---|---|---|---|---|---|---|
| T-f8d010 | open | front matter | abstract sentence: result of the SOMA-recipe baseline and ablations (Table [tab:ablate-label]); until it is filled the labeller is claimed only as adapted to sparse hand markers | tab:ablate-label | 48 |  |
| T-157359 | open | Introduction | fill Table [tab:ablate-label] (SOMA-recipe baseline and ablations, at least 3 seeded trainings per row) | tab:ablate-label | 100 |  |
| T-87c066 | open | Reproduction and the minimal pipeline | make reproduce.sh self-contained and test it from a clean checkout: it does not yet build the P10 base model (build_library.py, then train.py), run the rigid-fill fit_trials.py that run_realfill.sh expects, or copy the accepted static to static_final/<P> |  | 226 |  |
| T-396d44 | open | Reproduction and the minimal pipeline | run the minimal pipeline on the other eight participants with an accepted static and compare with Table [tab:bench-label] | tab:bench-label | 271 |  |
| T-ab5e2f | open | Data and evaluation protocol | continuous hand-verified HOI grasp windows of 5--10 s, 2--3 per participant, at least 5 participants |  | 311 |  |
| T-428247 | open | Labelling: participant-calibrated vs cross-participant | per-marker breakdown |  | 358 |  |
| T-24d698 | open | Labelling: participant-calibrated vs cross-participant | repeat seeded trainings |  | 385 |  |
| T-971c14 | open | Baselines and ablations for the method claims | at least 3 seeded trainings per trained row, reported as mean $\pm$ sd |  | 395 |  |
| T-ade0be | open | Baselines and ablations for the method claims | fill all empty cells | tab:ablate-label | 398 |  |
| T-3a5d1f | open | Confusable fingertips and occlusion robustness | define the occlusion and ghost injection protocol (on the reviewed frames or on real frames with a given number of absent markers) and the fingertip-distance threshold |  | 420 |  |
| T-cc0b7c | open | Confusable fingertips and occlusion robustness | fill; threshold for ``close'' fingertips | tab:fingertip | 423 |  |
| T-c3816d | open | Confusable fingertips and occlusion robustness | fill; protocol above | tab:occlusion | 435 |  |
| T-56991b | open | Failure analysis | per-marker and per-frame error breakdown on these participants' reviewed HOI frames, and a comparison with the static fit quality of Table [tab:static-accept], to say whether calibration quality, the library poses or the trial explains it | tab:static-accept | 451 |  |
| T-c5d24f | open | Failure analysis | rerun with a corrected P9 static or a static from another trial; inspect the 63 frames |  | 456 |  |
| T-fe0f6c | open | Failure analysis | per-frame versus voted labels on frames 14204--20255, and whether a symmetry-breaking constraint (for example on the forearm) removes it |  | 458 |  |
| T-38576b | open | Failure analysis | effect of a second labelled trial for P17, or of training the filler with synthetic clouds added |  | 460 |  |
| T-d3a808 | open | Gap filling: rigid vs learned | run Vicon Nexus fills on the same cuts and add the synthetic-trained filler for all nine participants |  | 522 |  |
| T-732278 | open | Gap filling: rigid vs learned | fill all empty cells | tab:fill-ablate | 526 |  |
| T-074b61 | open | Gap filling: rigid vs learned | values to test | tab:fill-ablate | 533 |  |
| T-f24639 | open | Movement fit: observed-only vs down-weighted reconstructions | weight sweep $w_\text{filled} \in \{0.03, 0.1, 0.3\}$ |  | 567 |  |
| T-c2d9c9 | open | Movement fit: observed-only vs down-weighted reconstructions | reference configuration | tab:bench-fit | 572 |  |
| T-8bd2c2 | open | Movement fit: observed-only vs down-weighted reconstructions | fill the 0.03, 0.3 and unweighted rows | tab:weight-sweep | 589 |  |
| T-fee361 | open | Occluded markers: verified grasp windows | select, verify and annotate the grasp windows; fill Table [tab:grasp] | tab:grasp | 603 |  |
| T-5e73f9 | open | Occluded markers: verified grasp windows | fill | tab:grasp | 606 |  |
| T-3da493 | open | Occluded markers: verified grasp windows | participant | tab:grasp | 609 |  |
| T-3da493-2 | open | Occluded markers: verified grasp windows | participant | tab:grasp | 610 |  |
| T-3da493-3 | open | Occluded markers: verified grasp windows | participant | tab:grasp | 611 |  |
| T-2ade86 | open | Calibration alternatives | all three tests |  | 616 |  |
| T-6aba0b | open | Calibration alternatives | fill; no joint-angle claim is made in this paper until it is | tab:angle-synth | 632 |  |
| T-c0bf9f | open | Reduced marker layout and external data | evaluate the 19-marker labeller on the reviewed frames of P1 and P2 and fill Table [tab:general] | tab:general | 647 |  |
| T-588c75 | open | Reduced marker layout and external data | fill | tab:general | 652 |  |
| T-0c427c | open | Statistical comparisons | choose and apply the test, the correction and the effect size; fill all empty cells | tab:stats | 663 |  |
| T-b27379 | open | Runtime and manual effort | measure the empty cells: GPU memory, static-fit and movement-fit runtimes, diagnostics, and manual review time per participant | tab:bench-cost | 695 |  |
| T-566e77 | open | Discussion and limitations | discussion of what the ablations show; if there is no difference, reposition as a resource paper |  | 713 |  |
| T-34e3dd | open | Discussion and limitations | minimum quality thresholds |  | 732 |  |
| T-ae8133 | open | Conclusion | two to three sentences once results are final |  | 760 |  |
| T-81904a | open | Step 1: personalised static MANO fit | review criteria and how many fits needed refits |  | 898 |  |
| T-2ac7c6 | open | Step 1: personalised static MANO fit | override reason as recorded by the reviewer |  | 917 |  |
| T-8539f9 | open | Step 1: personalised static MANO fit | photo-to-mesh agreement of the accepted statics: marker positions, palm widths, web positions and finger lengths, in mm |  | 956 |  |
| T-2418a9 | open | Expected reviewer objections | Results; if no difference, retreat to a resource paper. |  | 1124 |  |

## Statistics

| ID | Status | Where | What is missing | Fills | Line | Notes |
|---|---|---|---|---|---|---|
| T-d08a90 | open | front matter | abstract sentence: paired per-participant tests and multiple-comparison correction for these comparisons (Table [tab:stats]) | tab:stats | 54 |  |
| T-3cd81c | open | Data and evaluation protocol | statistical analysis plan: paired per-participant tests for every comparison made in the abstract and Section [sec:validation] (Table [tab:stats]), the test used, the multiple-comparison correction and the effect-size summary | sec:validation, tab:stats | 323 |  |

## Figures

| ID | Status | Where | What is missing | Fills | Line | Notes |
|---|---|---|---|---|---|---|
| T-225622 | open | Method | Fig. 1: workflow overview with inputs, calibration, labelling, gap filling, fit, diagnostics, outputs and provenance |  | 167 |  |
| T-3cbaeb | open | Raw label quality | confirm the scope of the 0.1--15% range and of the 2--10$\times$ HOI/hands-only ratio (which participants and trials), add the per-trial figure (Fig. 9) and, if it was measured on fewer than 17 participants, restate it here and in the abstract |  | 339 |  |
| T-7b10bd | open | Worked example: one participant | figure |  | 679 |  |
| T-fc63b5 | open | Worked example: one participant | figure; final per-marker distances |  | 682 |  |
| T-29b00f | open | Worked example: one participant | figure: Vicon mislabel and SOMA relabel, crossed vs straight finger chains |  | 683 |  |
| T-7e9e7f | open | Worked example: one participant | figure: true, rigid-filled and learned-filled trajectory of one fingertip |  | 685 |  |
| T-2b47b2 | open | Worked example: one participant | figure: viewer |  | 687 |  |
| T-7b10bd-2 | open | Worked example: one participant | figure |  | 689 |  |

## Front matter

| ID | Status | Where | What is missing | Fills | Line | Notes |
|---|---|---|---|---|---|---|
| T-80b80d | open | front matter | First author |  | 31 |  |
| T-9bab08 | open | front matter | Co-authors |  | 32 |  |
| T-de7f29 | open | front matter | Affiliation |  | 33 |  |
| T-54de9e | open | Data and evaluation protocol | system and camera count |  | 290 |  |
| T-5a192d | open | Data and evaluation protocol | task description and objects |  | 292 |  |
| T-e84feb | open | Data and evaluation protocol | ethics approval number; consent |  | 294 |  |
| T-520d36 | open | Data and evaluation protocol | recruitment, inclusion criteria and participant characteristics (age, sex, handedness) |  | 295 |  |
| T-bb0c78 | open | Ethics approval and consent | ethics approval number and consent statement |  | 768 |  |
| T-653330 | open | Funding | funding sources |  | 771 |  |
| T-04599f | open | Declaration of competing interest | conflict-of-interest statement |  | 774 |  |
| T-a3d967 | open | CRediT authorship contribution statement | CRediT roles per author |  | 777 |  |
| T-0693d3 | open | Acknowledgements | acknowledgements |  | 780 |  |
| T-37f4dc | open | Front matter and journal requirements | authors, affiliations and corresponding author |  | 1101 |  |
| T-a796eb | open | Front matter and journal requirements | highlights (separate file for Journal of Biomechanics) |  | 1102 |  |
| T-ec2ec7 | open | Front matter and journal requirements | graphical abstract, if required |  | 1103 |  |
| T-922533 | open | Front matter and journal requirements | ethics approval number, consent, funding, conflict of interest, CRediT statement, acknowledgements (back matter above) |  | 1104 |  |
| T-213d7e | open | Front matter and journal requirements | Vicon system and camera count; task description and objects (Section [sec:data]) | sec:data | 1105 |  |
| T-ee9322 | open | Front matter and journal requirements | conclusion (two to three sentences once results are final) |  | 1106 |  |

## Literature

| ID | Status | Where | What is missing | Fills | Line | Notes |
|---|---|---|---|---|---|---|
| T-b38e3c | open | Introduction | cite sources for the clinical and ergonomic importance of finger kinematics and for sparse-marker optical capture as the laboratory standard |  | 84 |  |
| T-b83261 | open | Introduction | literature search confirming that no published learned labeller exists for sparse hand-only passive markers with participant calibration; add any found (e.g.\ [han2018online] for hand markers on a fixed-shape hand) to Section [sec:soma-diff] and to the baselines of Table [tab:ablate-label] | sec:soma-diff, tab:ablate-label | 112 |  |
| T-84d672 | open | Related work | complete the Vicon Nexus bibliography entry (year, version, URL): it prints as a bare key |  | 140 |  |

## Data release

| ID | Status | Where | What is missing | Fills | Line | Notes |
|---|---|---|---|---|---|---|
| T-d9d609 | open | front matter | repository URL, licence, DOI (Section [sec:avail]) | sec:avail | 58 |  |
| T-be7463 | open | Calibration alternatives | licence; marker-layout mapping; task similarity |  | 643 |  |
| T-37341d | open | Reduced marker layout and external data | labelling accuracy on a public dense-marker hand dataset subsampled to 22 markers (dataset, licence, marker mapping), and a second-laboratory recording if available |  | 649 |  |
| T-64f28c | open | Discussion and limitations | repository URL, licence, DOI |  | 738 |  |
| T-adb5ea | open | Data and code availability | repository URL, licence and DOI; release decision for P3's excerpt (public, controlled access or none); which labelled, filled, status-code, MANO-parameter, flag and provenance files are released; hand photographs only if consent allows |  | 764 |  |
| T-4ce058 | open | Prerequisites, software and smoke test | release decision for P3's data: public, controlled access or none |  | 839 |  |

## Empty table cells

Each cell is a value still to be measured; the table's caption carries the named item that says how.

| ID | Status | Table | Empty cells | Notes |
|---|---|---|---|---|
| C-tab:occlusion | open | tab:occlusion | 28 |  |
| C-tab:fingertip | open | tab:fingertip | 24 |  |
| C-tab:ablate-label | open | tab:ablate-label | 18 |  |
| C-tab:bench-fit | open | tab:bench-fit | 17 |  |
| C-tab:stats | open | tab:stats | 15 |  |
| C-tab:bench-fill | open | tab:bench-fill | 14 |  |
| C-tab:fill-ablate | open | tab:fill-ablate | 12 |  |
| C-tab:grasp | open | tab:grasp | 12 |  |
| C-tab:bench-cost | open | tab:bench-cost | 12 |  |
| C-(checklist) | open | (checklist) | 7 |  |
| C-tab:weight-sweep | open | tab:weight-sweep | 6 |  |
| C-tab:angle-synth | open | tab:angle-synth | 6 |  |
| C-tab:general | open | tab:general | 6 |  |
