#!/usr/bin/env python3
"""Fit weight of gap-filled markers: fit_trials.py at several --w-filled, scored on observed markers only
(docs/next_experiments.md, E7).

    python scripts/soma_paper/experiments/weight_sweep.py P16 --filler "results/soma/real_fill/filler_{p}_all.pt"

Needs the labelled trials (results/soma/fullset) and the participant's filler. Each weight is a full movement fit
(slow). Ends with score_observed.py: per trial and run, median max / median / all-marker distance (mm). Weight 1.0 is
the no-down-weighting reference.
"""
import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
S = REPO / "scripts/soma_all"

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("participant")
ap.add_argument("--weights", default="0.03,0.1,0.3,1.0")
ap.add_argument("--filler", required=True, help="gap_fill.py --filler; {p} = participant")
ap.add_argument("--out", default="results/soma/experiments/weight_sweep")
a = ap.parse_args()
runs = []
for w in a.weights.split(","):
    work = f"{a.out}/w{w}"
    subprocess.run([sys.executable, "-W", "ignore", str(S / "fit_trials.py"), a.participant, "--filler", a.filler,
                    "--max-gap", "100000", "--w-filled", w, "--work", work, "--name", f"{a.participant}_wsweep_{w}"],
                   cwd=REPO, check=True)
    runs.append(f"w{w}={work}")
subprocess.run([sys.executable, str(S / "score_observed.py"), a.participant, *runs], cwd=REPO, check=True)
