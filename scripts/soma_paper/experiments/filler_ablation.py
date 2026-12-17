#!/usr/bin/env python3
"""Gap-fill comparison on identical artificial gaps (docs/next_experiments.md, E5-E6).

For a participant with >= 2 labelled trials (<labelled>/<P>/<trial>/soma_labelled.csv): hold one trial out, train each
filler variant on the others, and score every method with gap_fill_check.py on the same cuts (its rng is fixed, so the
cuts are identical). Methods: rigid, spline (any length), and each learned variant.

    python scripts/soma_paper/experiments/filler_ablation.py P16 --holdout Trial2_HOI

Writes <out>/<P>/results.txt (gap_fill_check lines per method). Each held-out filler takes ~3.5 min to train.
"""
import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
S = REPO / "scripts/soma_all"
FILLERS = {"learned": [], "no_align": ["--no-align"], "small_mlp": ["--width", "128", "--depth", "2"],
           "big_mlp": ["--width", "1024", "--depth", "6"]}


def run(cmd, **kw):
    """Run one script from the repo root."""
    return subprocess.run([sys.executable, "-W", "ignore"] + [str(c) for c in cmd], cwd=REPO, check=True, **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("participant")
    ap.add_argument("--holdout", required=True, help="trial folder name left out of filler training")
    ap.add_argument("--labelled", default="results/soma/fullset")
    ap.add_argument("--lengths", default="200,1000,2000,5000")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--out", default="results/soma/experiments/filler_ablation")
    a = ap.parse_args()
    p, out = a.participant, REPO / a.out / a.participant
    out.mkdir(parents=True, exist_ok=True)
    trials = {d.name: d / "soma_labelled.csv" for d in sorted((REPO / a.labelled / p).iterdir()) if (d / "soma_labelled.csv").exists()}
    rest = [str(v) for k, v in trials.items() if k != a.holdout]
    assert a.holdout in trials and rest, f"need the held-out trial and at least one other in {list(trials)}"
    base = out / "holdout_rigid.csv"                       # gap_fill output whose .npz marks the observed values
    run([S / "gap_fill.py", "--csv", trials[a.holdout], "--out", base, "--max-gap", 100000], capture_output=True)
    methods = {"rigid": [], "spline": ["--spline", "100000"]}
    for k, flags in FILLERS.items():
        f = out / f"filler_{k}.pt"
        if not f.exists():
            run([S / "train_filler.py", "--csv", *rest, "--steps", a.steps, "--out", f, *flags], capture_output=True)
        methods[k] = ["--filler", f]
    lines = []
    for k, extra in methods.items():
        r = run([S / "gap_fill_check.py", "--filled", base, "--lengths", a.lengths, "--max-gap", 100000, *extra],
                capture_output=True, text=True)
        lines += [f"{k:10s} {l}" for l in r.stdout.splitlines() if l.startswith("gap")]
    (out / "results.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
