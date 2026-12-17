#!/usr/bin/env python3
"""Labeller ablations and seed variance (docs/next_experiments.md, E1-E3): train each variant per participant and seed
on the participant's calibrated library, score it on the reviewed frames with eval_sample.py.

    python scripts/soma_paper/experiments/labeller_ablation.py --participants P4,P10,P16 --seeds 0,1,2

Writes <out>/results.csv (participant, variant, seed, frames, points, vicon, soma_frame, soma_voted, in %).
soma_frame is the labeller without the piece vote. A finished model/score is skipped on a rerun.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
S = REPO / "scripts/soma_all"
VARIANTS = {                      # train.py flags
    "full": [],
    "no_residual": ["--mean-residual"],
    "no_mix": ["--p-mix", "0"],
    "softmax": ["--head", "softmax"],
    "soma_recipe": ["--mean-residual", "--p-subject-shape", "0"],   # marker offsets and shape not the participant's
}


def run(cmd):
    """Run one script from the repo root, stop on failure."""
    subprocess.run([sys.executable, "-W", "ignore"] + [str(c) for c in cmd], cwd=REPO, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--participants", default="P4,P10,P16")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--out", default="results/soma/experiments/labeller_ablation")
    a = ap.parse_args()
    out = REPO / a.out
    rows = []
    for p in a.participants.split(","):
        lib = REPO / f"results/soma/libraries/library_{p}.npz"
        if not lib.exists():  # P10's library is built from Trial2 only
            lib = lib.with_name(f"library_{p}_Trial2.npz")
        for v in a.variants.split(","):
            for seed in map(int, a.seeds.split(",")):
                stem = out / p / f"{v}_s{seed}"
                if not stem.with_suffix(".pt").exists():
                    run([S / "train.py", "--library", lib, "--steps", a.steps, "--seed", seed, "--eval-every", 5000,
                         "--out", stem.with_suffix(".pt"), *VARIANTS[v]])
                if not Path(f"{stem}_summary.csv").exists():
                    run([S / "eval_sample.py", "--model", stem.with_suffix(".pt"), "--participants", p, "--out", stem])
                s = pd.read_csv(f"{stem}_summary.csv", index_col=0).loc[p]
                rows.append(dict(participant=p, variant=v, seed=seed, **s[["frames", "points", "vicon", "soma_frame", "soma_voted"]]))
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "results.csv", index=False)
    print(df.groupby("variant")[["vicon", "soma_frame", "soma_voted"]].agg(["mean", "std"]).round(2))


if __name__ == "__main__":
    main()
