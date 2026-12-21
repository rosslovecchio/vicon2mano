#!/usr/bin/env python3
"""Skeleton player for the Px exports (no video, no EMG): Vicon raw | SOMA labels | SOMA labels + gap fill.

Each panel holds both hands. Reads the raw export (<DATA_ROOT>/<P>/<trial>.csv) and run_fullset.py's per-hand
output (<out>/<P>_<L|R>/<trial>/soma_labelled.csv and labelled_filled.csv); left hands are mirrored back to
lab coordinates.

    python scripts/soma_all/px_player.py Px12 Px13        # every trial of these participants
    -> results/soma/pxset/players/<P>/<trial>.html
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "shared")]

from realsense_player import markers_pane, to_50hz  # noqa: E402
from vicon2mano.core.dataset import DATA_ROOT  # noqa: E402
from vicon2mano.core.loader import load_csv  # noqa: E402
from vicon2mano.core.video_sync import hand_speed, trajectories_rate  # noqa: E402
from vicon2mano.core.viz import marker_bone_pairs  # noqa: E402

PX = REPO / "results" / "soma" / "pxset"


def hands_pane(hands: list[tuple], rate: float, title: str) -> dict:
    """One marker pane holding several hands, given as (side, X, labels, status or None); bones stay within a hand."""
    X = np.concatenate([h[1] for h in hands], 1)
    status = None
    if any(h[3] is not None for h in hands):
        status = np.concatenate([h[3] if h[3] is not None else np.where(np.isfinite(h[1]).all(-1), 0, 2)
                                 for h in hands], 1).astype(np.uint8)
    pane = markers_pane(X, [f"{s}:{l}" for s, _, ls, _ in hands for l in ls], rate, 50, title=title, status=status)
    off, pane["bones"] = 0, []
    for _, _, ls, _ in hands:
        pane["bones"] += [(i + off, j + off) for i, j in marker_bone_pairs(ls)]
        off += len(ls)
    return pane


def raw_hands(raw: Path) -> list[tuple]:
    """The raw export as Vicon labelled it, one hand per marker set (subject prefix + Left/Right in the name),
    names normalised (Px10:Index_Left1 -> Index1)."""
    X, labels = load_csv(str(raw))
    sets: dict[str, list[int]] = {}
    for i, l in enumerate(labels):
        side = re.search(r"left|right", l.split(":")[-1], re.I)
        sets.setdefault(f"{l.split(':')[0]}:{side.group().lower() if side else ''}", []).append(i)
    return [(k, X[:, idx], [re.sub(r"[_ ]?(left|right)", "", labels[i].split(":")[-1], flags=re.I) for i in idx], None)
            for k, idx in sets.items()]


def soma_hand(ho: Path, side: str, filled: bool, T: int) -> tuple | None:
    """(side, X, labels, status) of one hand's SOMA labels or gap-filled labels; left hands mirrored back."""
    f = ho / ("labelled_filled.csv" if filled else "soma_labelled.csv")
    if not f.exists():
        return None
    X, labels = load_csv(str(f))
    labels = [x.split(":")[-1] for x in labels]
    X = X[:T]
    if side == "L":
        X[..., 0] *= -1
    status = np.where(np.isfinite(X).all(-1), 0, 2).astype(np.uint8)
    if filled:                                            # gap_fill.py codes: 0 observed, anything else filled
        how = np.load(f.with_suffix(".npz"))
        how = how["how"][:T, [list(how["names"]).index(x) for x in labels]]
        status[(status == 0) & (how != 0)] = 1
    return side, X, labels, status


def build(p: str, stem: str, raw: Path, out: Path) -> Path | None:
    """Write one trial's three-panel player (stem: run_fullset's trial folder, raw: the export it came from)."""
    rate, before = trajectories_rate(raw), raw_hands(raw)
    T = len(before[0][1])
    hos = [(s, PX / "out" / f"{p}_{s}" / stem) for s in "RL"]
    soma = [h for s, ho in hos if (h := soma_hand(ho, s, False, T))]
    fill = [h for s, ho in hos if (h := soma_hand(ho, s, True, T))]
    if not soma:
        return None
    sides = "+".join({"R": "right", "L": "left"}[h[0]] for h in soma)
    panes = [hands_pane(before, rate, "Vicon raw labels"), hands_pane(soma, rate, f"SOMA labels ({sides})")]
    if fill:
        panes.append(hands_pane(fill, rate, "SOMA labels + gap fill (hollow = filled)"))
    for p_ in panes:                                      # all follow the most complete set: raw may hold forearms only
        p_["centre"] = len(panes) - 1
    _, X, labels, _ = soma[0]
    meta = {"title": f"{p} {stem} - Vicon raw vs SOMA labels vs gap fill", "trigger_ms": None, "cams": [],
            "duration_ms": T / rate * 1000, "hide_sync": True, "cols": len(panes), "span_mm": 400, "emg": None, "markers": panes,
            "sync": {"vicon_start_ms": 0, "offset_s": 0, "vicon_rate": rate, "method": "no video", "xcorr": {}},
            "speed50": to_50hz(hand_speed(X, labels, rate)[1], rate).tolist()}
    html = (REPO / "scripts/shared/realsense_player.html.in").read_text(encoding="utf-8").replace("/*META*/null", json.dumps(meta))
    f = out / p / f"{stem}.html"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(html, encoding="utf-8")
    print(f"-> {f}  ({len(panes)} panels, {sides})", flush=True)
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("participants", nargs="+", help="Px2 Px12 ...")
    ap.add_argument("--out", type=Path, default=PX / "players")
    a = ap.parse_args()
    for p in a.participants:
        stems = sorted({d.name for s in "RL" for d in (PX / "out" / f"{p}_{s}").glob("*") if d.is_dir() and d.name != "static"})
        raws = {re.sub(r"\W", "_", f.stem): f for f in (DATA_ROOT / p).glob("*.csv")}   # HOI_left&right -> HOI_left_right
        print(f"{p}: {len(stems)} trials", flush=True)
        for stem in stems:
            build(p, stem, raws[stem], a.out)


if __name__ == "__main__":
    main()
