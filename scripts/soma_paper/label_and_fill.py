#!/usr/bin/env python3
"""Minimal pipeline: one good static + raw movement trials -> labelled, gap-filled marker CSVs.

calibrate_static -> train -> eval_trial (every trial) -> train_filler -> gap_fill, then the acceptance checks.
No MANO movement fit, flags or viewers; every stage is an existing script. Writes only under --out
(<out>/<P>/); a finished stage is skipped on a rerun unless --force. See scripts/soma_paper/README.md.

    python scripts/soma_paper/label_and_fill.py P4 --static results/soma/fullset/P4/static/soma_labelled.csv \
        --trials D/P4/Trial1_HOI.csv D/P4/Trial2HOI.csv
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from vicon2mano.core.loader import load_csv  # noqa: E402

S = "scripts/soma_all/"
CODES = "0 observed, 1 spline, 2 rigid, 3 dropped as a label jump (empty), 4 learned, 5 empty"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("participant")
    ap.add_argument("--static", required=True, help="the participant's good static CSV (complete, correctly labelled)")
    ap.add_argument("--trials", nargs="+", required=True, help="raw movement CSVs (Vicon export, labels not trusted)")
    ap.add_argument("--out", default="results/soma/minimal")
    ap.add_argument("--base-library", default="results/soma/libraries/library_P10_Trial2.npz")
    ap.add_argument("--steps", type=int, default=10000, help="labeller training steps")
    ap.add_argument("--filler-steps", type=int, default=20000)
    ap.add_argument("--holdout", default=None, help="trial (file stem) left out of the held-out filler check; default last")
    ap.add_argument("--offset-only", default=None, help="markers placed differently from the base subject: not fitted, "
                    "their offset is recorded from the static (calibrate_static.py --offset-only)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    p, out = a.participant, REPO / a.out / a.participant
    if not (REPO / a.base_library).exists():
        sys.exit(f"base library {a.base_library} missing: calibration reuses its poses and motion offsets "
                 f"(build it with {S}build_library.py)")
    trials = {Path(t).stem: Path(t) for t in a.trials}
    lib, model, filler = out / "library.npz", out / "labeler.pt", out / "filler.pt"
    report = out / "acceptance.txt"
    out.mkdir(parents=True, exist_ok=True)
    report.write_text("")

    def say(s=""):
        print(s, flush=True)
        with open(report, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    def run(name, outputs, cmd):
        """Run one existing script into <out>/logs unless its outputs exist; the log text, or '' if skipped."""
        log = out / "logs" / f"{name}.log"
        if outputs and not a.force and all(o.exists() for o in outputs):
            print(f"{name:22s} done before", flush=True)
            return log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        log.parent.mkdir(exist_ok=True)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            rc = subprocess.run([sys.executable, "-W", "ignore"] + [str(c) for c in cmd], cwd=REPO, stdout=f,
                                stderr=subprocess.STDOUT).returncode
        if rc:
            sys.exit(f"{name} failed ({rc}), see {log}")
        print(f"{name:22s} ok ({time.time() - t0:.0f}s)", flush=True)
        return log.read_text(encoding="utf-8", errors="replace")

    def atomic(name, final, cmd):
        """run() writing to <final>.part<ext>, renamed on success (train.py checkpoints as it goes)."""
        tmp = final.with_name(final.stem + ".part" + final.suffix)
        text = run(name, [final], [c if c != "OUT" else tmp for c in cmd])
        if tmp.exists():
            os.replace(tmp, final)
            if tmp.with_suffix(".log.json").exists():
                os.replace(tmp.with_suffix(".log.json"), final.with_suffix(".log.json"))
        return text

    cal = atomic("calibrate", lib, [S + "calibrate_static.py", "--participant", p, "--static", a.static,
                                    "--base-library", a.base_library, "--out", "OUT"]
                 + (["--offset-only", a.offset_only] if a.offset_only else []))
    first = next(iter(trials.values()))
    atomic("train", model, [S + "train.py", "--library", lib, "--steps", a.steps, "--out", "OUT",
                            "--monitor-raw", first, "--monitor-truth", first, "--monitor-name", "VICON"])
    labelled = {}
    for t, raw in trials.items():
        labelled[t] = out / t / "soma_labelled.csv"
        run(f"label {t}", [labelled[t]], [S + "eval_trial.py", "--model", model, "--raw", raw, "--truth", "",
                                          "--csv-out", labelled[t], "--out", out / t / "labels.npz"])
    atomic("train filler", filler, [S + "train_filler.py", "--csv", *labelled.values(), "--steps", a.filler_steps,
                                    "--out", "OUT"])
    for t in trials:
        filled = out / t / "labelled_filled.csv"
        run(f"fill {t}", [filled.with_suffix(".json")], [S + "gap_fill.py", "--csv", labelled[t], "--out", filled,
                                                         "--filler", filler, "--max-gap", 100000])

    say(f"== acceptance checks: {p} ==")
    say("static (no human review in this pipeline; check these yourself):")
    bad = [l for l in cal.splitlines() if "SUSPECT" in l or "outside base" in l]
    say("\n".join("  " + l for l in bad) if bad else "  no suspect markers, no segment outside the base range")
    ann = REPO / "results/shared/frame_sample/manual_annotations.csv"
    if ann.exists() and (pd.read_csv(ann, usecols=["participant"]).participant == p).any():
        run("reviewed frames", [], [S + "eval_sample.py", "--model", model, "--model-for", f"{p}={model}",
                                    "--participants", p, "--out", out / "eval" / "reviewed"])
        say("labelling on the reviewed frames (the manual_frames.csv trials of this participant):")
        say("\n".join("  " + l for l in (out / "logs/reviewed frames.log").read_text(encoding="utf-8").splitlines()
                      if "| Vicon" in l))
    else:
        say("labelling: no reviewed frames for this participant, accuracy not measured")
    say(f"gap filling, share of all values (codes: {CODES}):")
    for t in trials:
        filled = out / t / "labelled_filled.csv"
        how = np.load(filled.with_suffix(".npz"))["how"].astype(np.int8)
        names = [str(n) for n in np.load(filled.with_suffix(".npz"))["names"]]
        how[(how == 0) & ~np.isfinite(load_csv(str(filled))[0]).all(-1)] = 5
        pd.DataFrame(how, columns=names).rename_axis("frame").to_csv(out / t / "labelled_filled_status.csv")
        n, c = how.size, np.bincount(how.ravel(), minlength=6)
        miss = c[1] + c[2] + c[4] + c[5]
        say(f"  {t:24s} observed {100 * c[0] / n:5.1f}%  spline {100 * c[1] / n:4.1f}%  learned {100 * c[4] / n:4.1f}%  "
            f"empty {100 * (c[3] + c[5]) / n:4.1f}%  ({100 * c[5] / max(miss, 1):.1f}% of the missing values left empty)")
    if len(trials) < 2:
        say("held-out gap-fill check: skipped, needs at least two trials (the filler above saw the only trial)")
        return
    hold = a.holdout or list(trials)[-1]
    rest = [str(v) for t, v in labelled.items() if t != hold]
    rigid = out / hold / "rigid_filled.csv"
    run("holdout rigid fill", [rigid.with_suffix(".json")], [S + "gap_fill.py", "--csv", labelled[hold], "--out", rigid])
    run("holdout filler", [out / "filler_heldout.pt"], [S + "train_filler.py", "--csv", *rest, "--steps",
                                                        a.filler_steps, "--out", out / "filler_heldout.pt"])
    say(f"held-out gap-fill check on {hold}: artificial gaps cut where observed, filler trained without it:")
    for name, extra in (("rigid-body fill", []), ("own-data filler", ["--filler", out / "filler_heldout.pt"])):
        r = subprocess.run([sys.executable, "-W", "ignore", S + "gap_fill_check.py", "--filled", rigid, "--lengths",
                            "200,1000,2000,5000", "--max-gap", "100000"] + [str(x) for x in extra], cwd=REPO,
                           capture_output=True, text=True)
        say(f"  {name}:\n" + "\n".join("    " + l for l in r.stdout.splitlines() if l.startswith("gap")))
    say(f"saved {report}")


if __name__ == "__main__":
    main()
