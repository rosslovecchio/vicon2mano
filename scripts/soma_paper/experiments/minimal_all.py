#!/usr/bin/env python3
"""Run the minimal pipeline (label_and_fill.py) on more participants (docs/next_experiments.md, G1).

    python scripts/soma_paper/experiments/minimal_all.py P5,P6,P7 [--static-from results/soma/fullset]

Static = the participant's SOMA-relabelled static <static-from>/<P>/static/soma_labelled.csv; trials = every session
manual_frames.csv maps for the participant except the static. There is no human review of the static here, so read each
acceptance.txt: P9 and P12 are expected to fail the static screen.
"""
import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from vicon2mano.core.dataset import DATA_ROOT, REF_CSV, find_session_file, load_trial_sessions  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("participants")
ap.add_argument("--static-from", default="results/soma/fullset")
ap.add_argument("--steps", type=int, default=10000)
a = ap.parse_args()
for p in a.participants.split(","):
    static = REPO / a.static_from / p / "static" / "soma_labelled.csv"
    sess = load_trial_sessions(REF_CSV).get(p, {})
    trials = [f for k, v in sess.items() if k.lower() != "static" and (f := find_session_file(DATA_ROOT / p, v))]
    if not static.exists() or not trials:
        print(f"{p}: skipped (static found: {static.exists()}, trials found: {len(trials)})")
        continue
    subprocess.run([sys.executable, str(REPO / "scripts/soma_paper/label_and_fill.py"), p, "--static", str(static),
                    "--steps", str(a.steps), "--trials", *map(str, trials)], cwd=REPO, check=True)
