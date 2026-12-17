# Dataset paper (Scientific Data, Data Descriptor)

Draft of the Data Descriptor for the hand motion capture, forearm electromyography and RealSense video
dataset. It is not the method paper in `../paper/` (which is not touched). Written 2026-12-01.

## Build

```bash
cd dataset_paper
latexmk -pdf main.tex
```

Result of the last build: exit 0, 19 pages. Warnings: no undefined references or citations, no BibTeX
errors or warnings, no LaTeX or package warnings. Box warnings only: 1 overfull `\hbox` (0.7 pt, in
Table 1), 15 underfull `\hbox` and 19 underfull `\vbox` (justified text and float placement).

MiKTeX needs the `cuted` package, which `sn-jnl.cls` loads. It ships inside the `sttools` bundle:
`miktex packages install sttools`.

## Template

`sn-jnl.cls` and `sn-nature.bst` are copied **unmodified** from the official Springer Nature LaTeX template,
version 3.1 (December 2024), downloaded on 2026-12-01 from the template link of
<https://www.springernature.com/gp/authors/campaigns/latex-author-support>
(`.../springer-cms/rest/v1/content/18782940/data/v12`). SHA-256 of the downloaded zip and of the two copied files:

```
812e76dcaa9c28dc1bff1fb6065d51729b67d4ea140552a05088317414a3ecae  sn-template zip (v12)
36d0c3273a59d48dc6a9c7b080dfa1ec50dc10229d8751568d1f2e490ffa5ecc  sn-jnl.cls
638d68f5b0e92ffb25d64d29c7334e1bac6bbf54574b602bc633af8d96e1fd9b  sn-nature.bst
```

The document class option is `sn-nature` ("style for submissions to Nature Portfolio journals").

## Where this draft differs from your instructions or from the journal (read before submitting)

I read the journal's current pages on 2026-12-01 (see the next section). These points need a decision:

1. **The journal does not point authors to a LaTeX template.** The guidelines say: "We do not provide, suggest or
   recommend the use of a LaTeX template ... Please do not use the LaTeX template of any other journal. The only
   formatting requirement are the headings". The paper uses the Springer Nature template as instructed, and it
   follows the required headings, so it can be switched to a plain `article` class by copying the sections.
2. **References must be embedded in the `.tex` for submission** ("Please do not use separate .bib or .bbl files").
   This draft keeps `references.bib`, as requested. Before submission, copy the `\begin{thebibliography}` block
   from `main.bbl` into `main.tex` in place of `\bibliography{references}`, and check that the `.tex` compiles alone.
3. **Two required statements were not in your list and were added:** *Data Availability* and *Funding*. The journal
   also lists an *Ethics statement* (recommended as a sub-heading of Methods: it is, as a `\todo`).
4. **Author contributions, Competing interests and Acknowledgements** are in the file as you asked. If you submit
   through the journal's SNAPP system, it captures them in the system and asks that they are *not* in the file;
   delete those sections then.
5. **`@inproceedings` cannot be used with the official `sn-nature.bst`.** BibTeX stops with "You can't pop an empty
   literal stack" when there is no `editor` field, and with an editor it prints "(ed.)" twice. The SOMA entry is
   therefore typed `@article` with the same key and fields (`booktitle` becomes `journal`); your original text is
   kept as a comment in `references.bib`. The GRAB entry is typed the same way. The `.bst` was not edited.
6. **Human data.** Every human-derived dataset needs the journal's *Human Data Checklist* as a related file, and
   open sharing is only supported for fully anonymised data. Video of participants can be identifying (the
   guidelines name faces). Whether the video is open or controlled access is open: see the `\todo` list.
7. **Hyperlinks.** `sn-jnl.cls` always loads `hyperref`, so citations print as links. The guidelines ask not to link
   to sections, figures or tables, so those are written as plain text ("Fig. 2", "Table 4"), not `\ref`. Check the
   numbers if floats are added or reordered.

## Journal rules: checked, and not checked

Read (plain HTTP, 2026-12-01): `nature.com/sdata/submission-guidelines`, `nature.com/sdata/policies/data-policies`
and `nature.com/sdata/policies/repositories`. (A web-fetch agent got only a login redirect from the same URLs; a
direct `curl` with a cookie jar returned the pages.)

| Rule (from those pages) | This draft |
|---|---|
| Title at most 110 characters including spaces; no colons or parentheses; no acronyms or brand names; sentence case | 108 characters |
| Abstract: recommended at most 170 words; no sub-headings; no URLs; no claims of new findings | 159 words; no citations |
| Headings: Abstract, Background & Summary, Methods, Data Records, (Data Overview), Technical Validation, Usage Notes, Data Availability, Code Availability, References, Author Contributions, Competing Interests, Acknowledgements, Funding, Ethics statement | all present, in that order (Data Overview omitted: optional) |
| No results, discussion or analysis; descriptive statistics not recommended; Methods and Data Records without summary statistics | numbers are in Technical Validation, apart from the counts that define the dataset (Table 3, durations) |
| Figures: at most 8 recommended, legend at most 350 words, one file per figure | 4 placeholders, legends well under 350 words |
| Tables: at most 10 recommended | 8 |
| Numbered references; no footnotes; datasets cited like papers (repository, URL, year) | numbered; no footnotes; dataset and code entries are placeholders |
| Data deposited in a repository with a persistent identifier; open licence (CC0 or CC-BY) unless controlled access | `\todo` |
| Code Availability statement | present |

**Not verified:** the text of the *Human Data Checklist*; Nature Portfolio's authorship and competing-interests
policies; the AI policy; any wording the journal requires for the ethics statement beyond "recommend this is
included as a sub-heading within the Methods" (`nature.com/sdata/policies/editorial-policies` returned 404);
the journal's current article processing charge. The rules above are the ones on the three pages.

## Where the numbers come from

All counts and values were recomputed from files on 2026-12-01, not copied from memory.

| Numbers | Source |
|---|---|
| Sync accuracy (36 lags, median -16 ms, 89 % and 94 % within 30 ms) | `results/video/sync_summary.csv`, `xcorr_err_ms` of the 18 pulse trials; the 16 ms correction is `XCORR_BIAS_S` in `vicon2mano/core/video_sync.py` |
| Durations (160-329 s, 4.3 h), frame rates kept (12.6 and 8.3 fps) | last Vicon frame of each `sync.json` CSV; `results/video/*/*/cam*_frames.csv` |
| EMG sync (56 pattern, 2 trigger log, 9 none; overlap, ambiguity) | `results/video/sync_summary.csv`, `emg_*` columns |
| EMG quality (268 grids, 25,728 channels, 7.5 uV, 22.1 dB, flags) | `results/emg/quality/summary.csv` |
| Trial statuses (Table 3) | `results/dataset/manifest.csv`, regenerated with `scripts/shared/dataset_manifest.py`; identical to the 2026-11-03 version |
| Labelling accuracy (Table 6) | `results/soma/eval/bench_calibrated_points.csv`, restricted to the 14 participants with SOMA-labelled recordings. The restricted totals were computed here; the all-17 totals reproduce `bench_calibrated_summary.csv` exactly (8,031 points, 80.69 % and 89.30 %) |
| P10 Trial 2 whole-trial labelling and joint-angle check | `docs/strategies/soma.md` |
| Gap-fill errors (Table 7), completeness (median 47.6 % and 10.2 %) | `docs/strategies/soma_gap_fill.md`, section 5 |
| Fit distances (Table 8) | `results/soma/real_fill/*_score.log` (34 trials) |
| Flag rates | `results/soma/real_fill_w01/movement/*/*/*_every10/flags.json` (160,522 frames) and `results/soma/fullset/*/*/flags.csv` (2,250,078 frames) |
| Raw volume (0.64 TB) | file sizes under `D:\june25_data` (all `.bag`, `.otb4`, `.c3d`, including statics) |
| Camera calibration (1.7 px, 3.3 px) | `docs/camera_calibration.md` (one trial) |
| Vicon cameras (30, P16 session) | `D:\june25_data\P16\P16\trial2_hoi.xcp` |
| "State of the data" figures (0.1-15.1 %, 22 of 22) | `CLAUDE.md` |

Found while writing, to fix in the repository: the manifest's `markers` row says "SOMA relabel + gap fill" for
52 trials, but gap-filled trajectories exist for 34 (see `\todo` 23).

The task list in Methods comes from `D:\june25_data\experiments_notes_MVCs.txt` (laboratory notes, P3 to P17 only).
That file also holds names and health details of other people; none of it is used.

## References

`ghorbani2021soma` is as supplied, and its pages are verified against the PDF in the repository root (first page
numbered 11117, last page of the paper 11126). `taheri2020grab` and `han2018hand` were verified against the reference
list of that PDF. **Not verified, marked in `references.bib`:** `romero2017mano`, `atzori2014ninapro`,
`jiang2021hyser` (also check what it contains), `zhang2020mediapipe`, `otbpython` (title and year). `vicon2mano_data`
and `vicon2mano_code` are placeholders.

## Figures

The four figures are placeholders: `\figfile{name}{...}` draws `figures/<name>.pdf` (or `.png`) when it exists and
a labelled box otherwise. Put the files in `figures/` and the boxes disappear:
`fig1_setup`, `fig2_sync`, `fig3_labelling`, `fig4_player`. Their legends say what each should show.

## Every `\todo` (38)

Generated from `main.tex` (line numbers refer to the current file). To regenerate, list the `\todo{...}` macros of
`main.tex`; each is shown in red in the PDF.

1. `main.tex:29` (title page): authors
2. `main.tex:29` (title page): corresponding email
3. `main.tex:30` (title page): affiliations
4. `main.tex:54` (Background & Summary): prior publications that used these data, in whole or in part, to be cited and summarised here
5. `main.tex:75` (Methods / Participants and ethics statement): participant characteristics: age, sex, handedness, health status, inclusion and exclusion criteria, recruitment
6. `main.tex:77` (Methods / Participants and ethics statement): ethics approval number, committee, consent statement, including consent to share the data
7. `main.tex:79` (Methods / Participants and ethics statement): Human Data Checklist of the journal and the sharing model (open or controlled access); whether faces or other identifying features are visible in the video
8. `main.tex:85` (Methods / Tasks): confirm the task list against the protocol document: it is taken from the laboratory notes, which list it for P3 to P17 only
9. `main.tex:89` (Methods / Acquisition): confirm the instrumented hand of every participant
10. `main.tex:89` (Methods / Acquisition): camera configuration in every session, system software and version, calibration, capture volume
11. `main.tex:91` (Methods / Acquisition): camera mounting in every session
12. `main.tex:93` (Methods / Acquisition): placement of the four grids on the forearm and the muscles they cover
13. `main.tex:95` (Methods / Acquisition): the source of the trigger pulse, and how the Vicon analogue input, the electromyography auxiliary input and the RealSense recorder were connected
14. `main.tex:100` (Methods / Acquisition, Fig. 1 legend): figure to be made
15. `main.tex:115` (Methods / Synchronisation of the video): no manual check has been recorded yet: the file is empty; state here the checks made before submission
16. `main.tex:125` (Methods / Marker labelling): the labelling and processing pipeline applied in the Vicon software before export, and who did it
17. `main.tex:139` (Methods / Quality of the electromyography): electromyography cleaning (comb filter at 50 Hz, channel masks, exclusion of faulty grids) is planned and not done; describe it here when it is
18. `main.tex:143` (Methods / Camera calibration and depth): the calibration and the depth export have been run on one trial only (P16 Trial 2 HOI); run on every trial with a hand-model fit, and state which trials have them
19. `main.tex:147` (Data Records): repository and DOI
20. `main.tex:149` (Data Records): licence; open or controlled access
21. `main.tex:151` (Data Records): the layout below is the draft design: no exporter exists yet, so confirm all names and structure once the files are built
22. `main.tex:153` (Data Records): size of the released package
23. `main.tex:179` (Data Records): the manifest describes its marker row as "SOMA relabel + gap fill" for 52 recordings, but gap filling exists for 34; make the manifest separate the two and update Table 3
24. `main.tex:198` (Data Records): final file names in the repository
25. `main.tex:222` (Technical Validation / Synchronisation of the video): validation by eye at sharp events (the end of a reach, contact with an object), on the trials flagged and on a sample of the others; report the result here
26. `main.tex:229` (Technical Validation / Synchronisation of the video, Fig. 2 legend): figure to be made
27. `main.tex:264` (Technical Validation / Marker labelling): re-run the scoring on the exported labels once the labelled set is frozen
28. `main.tex:290` (Technical Validation / Marker labelling, Fig. 3 legend): figure to be made
29. `main.tex:338` (Technical Validation / Camera calibration): results of the calibration for every trial that has one, and a check of the pose of the fixed camera across the trials of a session
30. `main.tex:365` (Usage Notes): state where the players are shared, if they are part of the release
31. `main.tex:370` (Usage Notes, Fig. 4 legend): screenshot to be made
32. `main.tex:375` (Data Availability): repository and DOI
33. `main.tex:379` (Code Availability): release or tag and archive DOI, and licence
34. `main.tex:390` (Code Availability): versions of the main software packages
35. `main.tex:396` (Author contributions): author contributions
36. `main.tex:400` (Competing interests): competing interests statement
37. `main.tex:404` (Acknowledgements): acknowledgements of non-author contributors, including the participants if appropriate
38. `main.tex:408` (Funding): funding sources and grant numbers, or a statement that there is no external funding

Not a `\todo` but still open: the instrumented hand, the Vicon camera set-up and the camera mounting are stated in
the text from the files of one session (P16) or from the analysis code, and are marked for confirmation above.
