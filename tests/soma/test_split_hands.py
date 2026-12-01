"""scripts/soma_all/split_hands.py: where a marker set may change hands."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "soma_all"))

import split_hands as sh  # noqa: E402


def test_segments_break_at_gap_and_jump_only():
    h = np.zeros((8, 22, 3))
    h[:, :, 0] = np.arange(8)[:, None]                      # 1 mm/frame: smooth motion
    h[3] = np.nan                                            # gap
    h[6:, :, 0] += 300                                       # whole set jumps (other hand)
    h[1, :5] = np.nan                                        # partial visibility: no break
    seg = sh.segments(h, jump_mm=40)
    assert seg[3] == -1
    assert seg[0] == seg[1] == seg[2] != seg[4] == seg[5] != seg[6] == seg[7]


def test_marker_sets_keep_complete_sets_by_subject_and_side():
    left = [f"S:{m[:-1]}_Left{m[-1]}" for m in sh.MARKERS]
    plain = [f"T:{m}" for m in sh.MARKERS[:-1]]             # incomplete: dropped
    sets = sh.marker_sets(left + plain)
    assert list(sets) == ["S:Left"] and sets["S:Left"] == list(range(22))
