#!/usr/bin/env python3
"""Paired comparison of each variant against `full` over participants (docs/next_experiments.md, E4).

Per participant the seed-mean accuracy; Wilcoxon signed-rank on those pairs, Holm-corrected over variants. Reads the
results.csv of labeller_ablation.py (any file with participant, variant, seed and the metric column).

    python scripts/soma_paper/experiments/paired_stats.py results/soma/experiments/labeller_ablation/results.csv [--metric soma_frame]
"""
import argparse

import pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("results")
ap.add_argument("--metric", default="soma_voted")
ap.add_argument("--baseline", default="full")
a = ap.parse_args()
m = pd.read_csv(a.results).groupby(["variant", "participant"])[a.metric].mean().unstack(0)
rows = []
for v in m.columns.drop(a.baseline):
    d = (m[v] - m[a.baseline]).dropna()
    p = wilcoxon(d).pvalue if len(d) >= 6 and d.any() else float("nan")     # fewer than 6 pairs cannot reach p < .05
    rows.append(dict(variant=v, n=len(d), mean_diff=d.mean(), median_diff=d.median(), min=d.min(), max=d.max(), p=p))
t = pd.DataFrame(rows).sort_values("p")
k = t.p.notna().sum()
t["p_holm"] = pd.Series([min(1.0, p * (k - i)) for i, p in enumerate(t.p.dropna())], index=t.p.dropna().index).cummax()
print(f"{a.metric}: variant minus {a.baseline}, paired over participants (percentage points)\n", t.round(3).to_string(index=False))
