#!/usr/bin/env python3
"""Split the Px/Pxh exports into one 22-marker CSV per physical hand, for SOMA.

The Px/Pxh exports carry one or two hands per file, in any mix of subject
templates (``Px9_both:Index_Left1``, ``Px9:Index1``, ...), and the names are
not a reliable guide to which hand a set is on: one unsided set can follow the
left hand for part of a trial and the right for the rest, and a hand can carry
a set fitted with the wrong template, so its *labels* are mirrored (Px13's
"Right" set on the left hand). So every complete 22-marker set is routed
**frame by frame**, label-free, by the right-hand SOMA model itself: its mean
confidence on the set's cloud as is vs mirrored (x -> -x). The higher one is the
hand (Px12 statics 0.84 vs 0.64 and 0.64 vs 0.83; P10 0.97 vs 0.85). Single
frames can be close (a flat hand is nearly mirror-symmetric: Px12's left hand
reads right in 27% of frames, by 0.83 vs 0.79), so the decision is made per
**track segment**: a set can only change hands where it jumps (a gap, or most
of its markers moving > --jump-mm in one frame), and each segment takes the
sign of its summed confidence difference over frames with >= --min-points
markers (fewer carry no handedness). A segment with no such frame falls back to
the set's name (``_Left``/``_Right``), or is dropped if unsided. If two sets land on the same hand in
a frame, the one with more markers wins (counted in the report). --one-hand sends every unsided set of a
participant recorded with one hand only (Px3/4/5/7/8, left) to that hand. Statics are routed by the set's name when it has
one: a still, flat hand is too mirror-symmetric to tell, and both sets of a two-hand static landed on one hand
(Px16/17/19, Pxh1/5/7/8/9/10/12/14 each lost a hand that way).

Left hands are mirrored (x -> -x) into right hands, so the right-hand SOMA
model labels them; mirror the output back to recover lab coordinates. Every
output keeps the source's frame numbering (all frames, blank where the hand is
not seen), so the L and R files of one trial line up.

    python scripts/soma_all/split_hands.py                 # every Px*/Pxh*
    python scripts/soma_all/split_hands.py --participants Px12,Pxh1
    python scripts/soma_all/split_hands.py --participants Px16 --files static --force   # redo the static only
    python scripts/soma_all/split_hands.py --participants Px3,Px4,Px5,Px7,Px8 --one-hand Px3=L,Px4=L,Px5=L,Px7=L,Px8=L --force

Out: <out>/<P>_L/<stem>.csv, <out>/<P>_R/<stem>.csv, <out>/split_report.csv.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from vicon2mano.core.dataset import DATA_ROOT, participant_sort_key  # noqa: E402
from vicon2mano.core.loader import load_csv  # noqa: E402
from vicon2mano.strategies.soma.realdata import write_wide_csv  # noqa: E402

MARKERS = ([f"Forearm{i}" for i in range(1, 5)] + [f"Palm{i}" for i in range(1, 4)]
           + [f"{f}{i}" for f in ("Thumb", "Index", "Middle", "Ring", "Pinky") for i in (1, 2, 3)])


def marker_sets(names: list[str]) -> dict[str, list[int]]:
    """{'<subject>:<Left|Right|->': column index per MARKERS name} for every complete set."""
    sets: dict[str, dict[str, int]] = {}
    for i, n in enumerate(names):
        subj, _, m = n.rpartition(":")
        side = "Left" if "_Left" in m else "Right" if "_Right" in m else "-"
        sets.setdefault(f"{subj}:{side}", {})[m.replace("_Left", "").replace("_Right", "")] = i
    return {k: [v[m] for m in MARKERS] for k, v in sets.items() if all(m in v for m in MARKERS)}


def segments(h: np.ndarray, jump_mm: float) -> np.ndarray:
    """(T,) segment id per frame of one marker set (-1 not seen); a new segment
    starts after a gap or where most markers seen in both frames jump > jump_mm."""
    pres = np.isfinite(h).all(-1)
    step = np.linalg.norm(np.diff(h, axis=0), axis=-1)                     # NaN where either frame lacks it
    both = pres[1:] & pres[:-1]
    jumped = (np.where(both, step > jump_mm, False).sum(1) * 2 > both.sum(1)) | ~both.any(1)
    seg = np.r_[0, np.cumsum(jumped)]
    return np.where(pres.any(1), seg, -1)


def side_score(net, n_points: int, h: np.ndarray, jump_mm: float, min_points: int,
               name_side: int, dev: str) -> np.ndarray:
    """(T,) +1 right hand, -1 left, 0 not seen/undecided: per track segment, SOMA
    confidence on the cloud as is vs mirrored; ``name_side`` where it cannot tell."""
    from vicon2mano.strategies.soma.infer import label_trial
    pres = np.isfinite(h).all(-1)

    def conf(x):
        c = label_trial(net, x.astype(np.float32), n_points, dev)[1]
        return np.where(pres, c, 0).sum(1)

    m = h.copy()
    m[..., 0] *= -1
    d, seg = conf(h) - conf(m), segments(h, jump_mm)
    out = np.zeros(len(h), int)
    seen = seg >= 0
    rich = seen & (pres.sum(1) >= min_points)
    tot = np.bincount(seg[rich], weights=d[rich], minlength=seg.max() + 1)
    n_rich = np.bincount(seg[rich], minlength=seg.max() + 1)
    out[seen] = np.where(n_rich[seg[seen]] > 0, np.sign(tot[seg[seen]]), name_side).astype(int)
    return out


def split_file(path: Path, jump_mm: float, min_points: int, net, n_points: int, dev: str, by_name: bool = False,
               one_hand: int = 0):
    """{'L'|'R': (T, 22, 3)} for one export, plus one report row per marker set; by_name: sided sets go by name;
    one_hand (+1 R, -1 L): the participant has only that hand, so unsided sets go to it."""
    X, names = load_csv(str(path))[:2]
    T = len(X)
    out = {s: np.full((T, 22, 3), np.nan) for s in "LR"}
    count = {s: np.full(T, -1) for s in "LR"}                 # markers of the set currently holding the slot
    rows = []
    for key, cols in marker_sets(names).items():
        h = X[:, cols].astype(np.float64)
        n_seen = np.isfinite(h).all(-1).sum(-1)
        side = {"Left": -1, "Right": 1}.get(key.rsplit(":", 1)[1], 0)
        if not side and one_hand:
            side = one_hand
        c = (np.where(n_seen > 0, side, 0) if side and (by_name or side == one_hand)
             else side_score(net, n_points, h, jump_mm, min_points, side, dev))
        row = dict(set=key, frames_R=int((c > 0).sum()), frames_L=int((c < 0).sum()), conflicts=0)
        for side, sign in (("R", 1), ("L", -1)):
            on = (c == sign) & (n_seen > 0)
            row["conflicts"] += int((on & (count[side] >= 0)).sum())
            take = on & (n_seen > count[side])
            out[side][take] = h[take]
            count[side][take] = n_seen[take]
        rows.append(row)
    out["L"][..., 0] *= -1                                    # mirror: a left hand becomes a right one
    return out, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--participants", default="all", help="comma list, or all Px*/Pxh* folders")
    ap.add_argument("--out", default=str(REPO / "results/soma/pxset/data"))
    ap.add_argument("--model", default=str(REPO / "results/soma/models/labeler_P10.pt"),
                    help="right-hand SOMA labeller that decides each frame's hand")
    ap.add_argument("--jump-mm", type=float, default=40.0,
                    help="a set starts a new track segment where most markers jump more than this in a frame")
    ap.add_argument("--min-points", type=int, default=10,
                    help="frames with fewer markers neither decide a side nor count towards --min-frames")
    ap.add_argument("--min-frames", type=int, default=200,
                    help="skip a hand with fewer frames of >= --min-points markers (Nexus exports only "
                         "labelled points, so a mostly unlabelled trial has no cloud to label)")
    ap.add_argument("--one-hand", default="", help="P=L|R,... participants recorded with one hand only: "
                    "their unsided marker sets all go to that hand")
    ap.add_argument("--files", default="", help="only exports whose name contains this (case-insensitive)")
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs (the report is appended to)")
    a = ap.parse_args()
    one = dict(kv.split("=") for kv in a.one_hand.split(",") if kv)
    out = Path(a.out)
    import torch
    from vicon2mano.strategies.soma.infer import load_model
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, _, n_points = load_model(a.model, dev)
    ps = sorted((d.name for d in DATA_ROOT.iterdir() if d.is_dir() and re.fullmatch(r"Pxh?\d+", d.name)),
                key=lambda p: (p.startswith("Pxh"), participant_sort_key(p)))
    if a.participants != "all":
        ps = [p for p in ps if p in a.participants.split(",")]
    report = out / "split_report.csv"
    report.parent.mkdir(parents=True, exist_ok=True)
    with open(report, "a", newline="", encoding="utf-8") as fr:
        w = csv.DictWriter(fr, ["participant", "file", "set", "frames_R", "frames_L", "conflicts",
                                "written_R", "written_L", "note"])
        if fr.tell() == 0:
            w.writeheader()
        for p in ps:
            for f in sorted(f for f in (DATA_ROOT / p).glob("*.csv") if a.files.lower() in f.name.lower()):
                dst = {s: out / f"{p}_{s}" / f.name for s in "LR"}
                if not a.force and any(d.exists() for d in dst.values()):
                    continue
                base = dict(participant=p, file=f.name)
                try:
                    hands, rows = split_file(f, a.jump_mm, a.min_points, net, n_points, dev,
                                             by_name="static" in f.stem.lower(),
                                             one_hand={"L": -1, "R": 1}.get(one.get(p), 0))
                except Exception as e:                       # empty / truncated export
                    w.writerow(dict(base, note=f"unreadable: {type(e).__name__} {e}"[:200]))
                    continue
                if not rows:
                    w.writerow(dict(base, note="no complete 22-marker set"))
                written = {}
                for s, m in hands.items():
                    n = int((np.isfinite(m).all(-1).sum(-1) >= a.min_points).sum())
                    written[s] = n if n >= a.min_frames else 0
                    if written[s]:
                        write_wide_csv(dst[s], m, MARKERS, frames=np.arange(1, len(m) + 1))
                for r in rows:
                    w.writerow(dict(base, **r, written_R=written.get("R", 0), written_L=written.get("L", 0)))
                fr.flush()
                print(f"{p:6s} {f.name:45s} R {written.get('R', 0):7d}  L {written.get('L', 0):7d}  "
                      + "  ".join(f"{r['set']}[R{r['frames_R']}/L{r['frames_L']}]" for r in rows), flush=True)


if __name__ == "__main__":
    main()
