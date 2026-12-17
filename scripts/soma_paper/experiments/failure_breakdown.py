#!/usr/bin/env python3
"""Where does the labeller fail? Per trial and marker accuracy from eval_sample.py's points CSV
(docs/next_experiments.md, F1-F4: P9 Trial2, P16 mirroring, P14-P16 against Vicon, P17).

    python scripts/soma_paper/experiments/failure_breakdown.py results/soma/eval/bench_calibrated_points.csv --participants P9,P16 [--trial "Trial 2 Hands only"] [--worst 8]

Per participant and trial: Vicon, per-frame and voted accuracy; then the worst markers with the label each is most often
given instead. Whole-hand mirroring shows as many markers failing together in few frames.
"""
import argparse

import pandas as pd

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("points")
ap.add_argument("--participants", default="")
ap.add_argument("--trial", default=None)
ap.add_argument("--worst", type=int, default=8)
a = ap.parse_args()
d = pd.read_csv(a.points, keep_default_na=False)
d = d[d.true_label != "GHOST"]
if a.participants:
    d = d[d.participant.isin(a.participants.split(","))]
if a.trial:
    d = d[d.trial_id == a.trial]
d = d.assign(vicon=d.vicon_label == d.true_label, per_frame=d.soma_frame == d.true_label, voted=d.soma_voted == d.true_label)
by = d.groupby(["participant", "trial_id"])
print((100 * by[["vicon", "per_frame", "voted"]].mean()).round(1).join(by.size().rename("points")).to_string())
for (p, t), g in by:
    m = g.groupby("true_label")[["vicon", "voted"]].mean() * 100
    m["points"] = g.groupby("true_label").size()
    wrong = g[~g.voted].groupby("true_label").soma_voted.agg(lambda s: s.value_counts().index[0] or "(unlabelled)")
    print(f"\n{p} / {t}: worst markers by voted accuracy (%)")
    print(m.sort_values("voted").head(a.worst).round(1).join(wrong.rename("usually_labelled_as")).to_string())
    fr = g.groupby("frame").voted.mean()
    print(f"  frames with < 50% of markers right: {(fr < .5).sum()} of {len(fr)} (mirroring and block swaps cluster here)")
