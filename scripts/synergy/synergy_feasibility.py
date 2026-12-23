#!/usr/bin/env python3
"""Kinematic synergies, pantomime vs object use: feasibility pass (left hand).

Inputs
  * SOMA-labelled, gap-filled hands: results/soma/pxset/out/<P>_L/<trial>/labelled_filled.{csv,npz}
    (left hands are mirrored into right-hand coordinates; angles are unaffected).
  * Gesture labels from the EMG study: <labels>/<P>/<Session>/synced_vicon/gesture_labels/gesture_labels.csv.
    Their frame numbers are the raw Vicon frame numbers (checked: synced == raw at offset 0).
  * Groups: <labels>/../groups.csv (Control_*, Stroke, Stroke_paretic; only "Included" rows).

Steps
  1. 12 marker-based angles per frame: finger MCP flexion, finger spread, thumb abduction and
     opposition, wrist flexion/deviation, hand roll in the lab. Distal flexion is left out: the
     fingertip markers are missing in most action frames. An angle is invalid in a frame where
     one of its articulating markers (Finger2, Thumb2) has a learned fill or a dropped jump: a
     learned fill is drawn from a hand prior and would leak synergy structure into the data.
     Fills of the near-rigid frame markers (palm, MCP, Thumb1, forearm) are accepted.
  2. Every left-hand repetition (label Start..End) where each angle is valid in >= --min-valid
     of the frames; invalid frames interpolated, resampled to 100 points (--align: linearly, or
     piecewise with a landmark at sample 50). Each participant is
     centred on their own mean posture (marker placement shifts every marker-based angle).
  3. PCA on controls, both conditions, all actions, z-scored with control SDs, weighted so each
     participant and each (condition, action) cell within a participant counts equally.
     Leave-one-control-out held-out VAF chooses k.
  4. Patients projected on the control synergies. Per repetition: reconstruction VAF, synergy
     weighting (share of squared score per PC), temporal similarity of PC score time courses to
     the control template of the same action and condition (controls: leave-self-out), before
     and after DTW of PC1-3 onto it, and the DTW warp size (timing departure from controls).
     Within participants, on matched actions: DTW warp and shape similarity between repetition
     pairs across pantomime/object minus those within one condition (context effect on timing
     and shape beyond repetition-to-repetition variability).
     Group x condition summaries use the actions done in both conditions, or every action
     with --all-actions.
  5. Mixed model per outcome (VAF at k=3, PC1 share, DTW warp): group x context, random participant
     intercept and context slope, random action intercept; within-participant outcomes: group,
     random participant and action intercepts.
  6. HD-EMG link: left forearm extensor/flexor grid envelopes (EMG study's synced_emg; sessions
     with mean sync error > 50 ms dropped) predicted from the k synergy scores and their rates of change
     by a ridge map fitted on the participant's other repetitions or on other controls; per
     repetition, the prediction-observation correlation enters the mixed model.

    python scripts/synergy/synergy_feasibility.py            # -> results/synergy/
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from vicon2mano.core.loader import load_csv  # noqa: E402

LABELS = Path(r"C:\Users\RL000009\OneDrive - Vrije Universiteit Brussel\A-Skills\ASKILLS"
              r"\Research stay ICL\data_apraxia\data_submission")
MATCHED = ["Sprinkling Salt", "Cutting with a Knife", "Cutting with Scissors", "Combing Hair"]
NT = 100
FING = ["Index", "Middle", "Ring", "Pinky"]
# marker order in labelled_filled.csv
IDX = {n: i for i, n in enumerate(
    ["Forearm1", "Forearm2", "Forearm3", "Forearm4", "Palm1", "Palm2", "Palm3", "Thumb1", "Thumb2", "Thumb3"]
    + [f"{f}{k}" for f in FING for k in (1, 2, 3)])}


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _ang(a, b):
    return np.degrees(np.arccos(np.clip((_unit(a) * _unit(b)).sum(-1), -1, 1)))


ARTIC = [IDX["Thumb2"]] + [IDX[f"{f}2"] for f in FING]               # must be truly observed


def hand_angles(X: np.ndarray, forearm: list[int] = (0, 1, 2, 3)) -> tuple[np.ndarray, list[str], list[list[int]]]:
    """(T, 22, 3) right-hand markers -> (T, 12) marker-based angles (deg), names, markers each depends on."""
    m = lambda n: X[:, IDX[n]]
    forearm = list(forearm)
    base = [4, 5, 6] + [IDX[f"{f}1"] for f in FING]                  # hand frame: palm + MCP markers
    C = X[:, 4:7].mean(1)                                           # palm centroid
    mcp = np.stack([m(f"{f}1") for f in FING], 1).mean(1)
    h = _unit(mcp - C)                                              # hand long axis
    l = m("Index1") - m("Pinky1"); l = _unit(l - (l * h).sum(-1, keepdims=True) * h)
    n = np.cross(h, l)                                              # palm normal
    comp = lambda v: ((v * h).sum(-1), (v * l).sum(-1), (v * n).sum(-1))
    cols, names, deps = [], [], []
    prox = {}
    for f in FING:
        prox[f] = p = m(f"{f}2") - m(f"{f}1")
        a, _, c = comp(p)
        cols.append(np.degrees(np.arctan2(-c, a))); names.append(f"{f}_MCP_flex")
        deps.append(base + [IDX[f"{f}2"]])
    for f, g in zip(FING[:-1], FING[1:]):                           # spread in the palm plane
        pa = prox[f] - (prox[f] * n).sum(-1, keepdims=True) * n
        pb = prox[g] - (prox[g] * n).sum(-1, keepdims=True) * n
        cols.append(_ang(pa, pb)); names.append(f"{f}-{g}_spread")
        deps.append(base + [IDX[f"{f}2"], IDX[f"{g}2"]])
    a, b, c = comp(m("Thumb2") - m("Thumb1"))
    cols += [np.degrees(np.arctan2(b, a)), np.degrees(np.arctan2(-c, np.hypot(a, b)))]
    names += ["Thumb_abd", "Thumb_opp"]
    deps += [base + [7, 8]] * 2
    fa = C - X[:, forearm].mean(1)                                      # forearm axis, toward the hand
    a, b, c = comp(fa)
    cols += [np.degrees(np.arctan2(c, a)), np.degrees(np.arctan2(b, a))]
    names += ["Wrist_flex", "Wrist_dev"]
    deps += [base + forearm] * 2
    # hand roll about the hand axis, relative to lab vertical (orientation, not a joint angle)
    z = np.array([0, 0, 1.0])
    cols.append(np.degrees(np.arctan2((np.cross(n, z) * h).sum(-1), (n * z).sum(-1))))
    names.append("Hand_roll_lab")
    deps.append(base)
    return np.stack(cols, 1), names, deps


def find_trials(P: str) -> dict[str, list[tuple[Path, Path]]]:
    """(pxset trial dir, label csv) pairs per condition for participant P's left hand."""
    hd = REPO / "results/soma/pxset/out" / f"{P}_L"
    out = {"pantomime": [], "object": []}
    if not hd.is_dir() or not (LABELS / P).is_dir():
        return out
    sess = {s.name.lower(): s for s in (LABELS / P).iterdir() if s.is_dir()}
    for td in hd.iterdir():
        t = td.name.lower()
        if not (td / "labelled_filled.csv").exists() or "intrans" in t:
            continue
        if re.search(r"trans|transitve", t):
            c, key = "pantomime", "apraxia_transitive" + ("_left" if "_left" in t else "_right" if "_right" in t else "")
        elif re.search(r"obj", t):
            c, key = "object", "apraxia_objects"
        else:
            continue
        if key in sess:
            lab = sess[key] / "synced_vicon/gesture_labels/gesture_labels.csv"
            if lab.exists():
                out[c].append((td, lab))
    return out


def time_base(n: int, landmark: int | None) -> np.ndarray:
    """NT sample times over n frames: linear, or piecewise linear with the landmark at NT // 2."""
    if landmark is None or not 0 < landmark < n - 1:
        return np.linspace(0, n - 1, NT)
    return np.r_[np.linspace(0, landmark, NT // 2, endpoint=False), np.linspace(landmark, n - 1, NT - NT // 2)]


EMG_SYNC_MAX_MS = 50          # drop EMG from sessions whose mean sync error exceeds this


def load_emg(session: Path) -> np.ndarray | None:
    """(T, 2) left extensor/flexor RMS envelopes per Vicon frame (2 kHz averaged over each 10-sample
    frame), from the EMG study's synced_emg; None if missing or the sync is poor. Tracks follow
    the participant's emg_track_map (it is stored in only some of their sessions), else 1/5."""
    meta = session / "sync_meta.json"
    if not meta.exists() or json.loads(meta.read_text()).get("mean_error_ms", 0) > EMG_SYNC_MAX_MS:
        return None
    maps = [json.loads(m.read_text()).get("emg_track_map") for m in session.parent.glob("*/sync_meta.json")]
    tm = next((m for m in maps if m), {"ext_left": 1, "flex_left": 5})
    f = [session / "synced_emg" / f"track{tm[k]}_rms_synced.npy" for k in ("ext_left", "flex_left")]
    if not all(x.exists() for x in f):
        return None
    E = [np.load(x) for x in f]
    n = min(len(e) for e in E) // 10
    return np.stack([e[:n * 10].reshape(n, 10).mean(1) for e in E], 1)


def load_reps(P: str, min_valid: float, align: str = "linear", emg_lag: int = 0) -> tuple[list[dict], np.ndarray]:
    """Left-hand repetitions of P as time-normalised (NT, 12) angle arrays, and per-angle valid
    fractions of every labelled repetition (kept or not), for the availability report.
    align: linear, peak (the label's Peak_Frame) or speed (peak palm speed) at mid-repetition.
    Each repetition also carries "E": log left-forearm EMG envelopes (NT, 2) taken emg_lag frames
    earlier than the movement (electromechanical delay), or None where no EMG covers it."""
    reps, avail = [], []
    for cond, pairs in find_trials(P).items():
        for td, lab in pairs:
            X, _ = load_csv(str(td / "labelled_filled.csv"))
            X = X.reshape(len(X), -1, 3)
            how = np.load(td / "labelled_filled.npz")["how"]
            good = np.isfinite(X[..., 0])
            good[:, ARTIC] &= ~np.isin(how[:, ARTIC], (3, 4))      # observed, spline or rigid fill
            forearm = [i for i in range(4) if (how[:, i] == 0).mean() > 0.5] or [0, 1, 2, 3]
            A, names, deps = hand_angles(X, forearm)
            ok = np.stack([good[:, d].all(1) for d in deps], 1) & np.isfinite(A)   # (T, 12)
            sp = np.linalg.norm(np.gradient(np.nanmean(X[:, 4:7], 1), axis=0), axis=1)
            sp = np.convolve(np.nan_to_num(sp), np.ones(20) / 20, "same")         # 0.1 s smoothing
            emg = load_emg(lab.parents[2])
            L = pd.read_csv(lab)
            for _, r in L.iterrows():
                mt = re.match(r"(.*) \(Left\)$", str(r.Gesture))
                if not mt or pd.isna(r.Start):
                    continue
                s, e = int(r.Start) - 1, int(r.End)                  # 1-based frames -> slice
                if e > len(A) or e - s < 40:
                    continue
                seg, v = A[s:e], ok[s:e]
                avail.append((cond, mt.group(1), *v.mean(0)))
                if v.mean(0).min() < min_valid:                     # every angle must be mostly measured
                    continue
                t = np.arange(e - s)
                seg = np.stack([np.interp(t, t[v[:, j]], seg[v[:, j], j]) for j in range(seg.shape[1])], 1)
                lm = {"linear": None, "speed": int(np.argmax(sp[s:e])),
                      "peak": None if pd.isna(r.Peak_Frame) else int(r.Peak_Frame) - 1 - s}[align]
                tn = time_base(e - s, lm)
                seg = np.stack([np.interp(tn, t, seg[:, j]) for j in range(seg.shape[1])], 1)
                Ee = None
                if emg is not None and s - emg_lag >= 0 and e - emg_lag <= len(emg):
                    w = np.log(emg[s - emg_lag:e - emg_lag])
                    Ee = np.stack([np.interp(tn, t, w[:, j]) for j in range(2)], 1)
                    Ee = Ee if np.isfinite(Ee).all() else None             # log(0) where a track drops out
                reps.append(dict(P=P, cond=cond, action=mt.group(1), rep=int(r.Repetition),
                                 valid=v.mean(), A=seg, E=Ee))
    return reps, avail


def dtw_warp(x: np.ndarray, ref: np.ndarray, band: int = NT // 10) -> tuple[np.ndarray, float]:
    """Warp x (n, d) onto ref (n, d) by DTW within a Sakoe-Chiba band: the warped x and the mean
    |path - diagonal| as a fraction of n (0 = same timing as ref)."""
    n = len(ref)
    c = ((x[:, None] - ref[None]) ** 2).sum(-1)
    D = np.full((n + 1, n + 1), np.inf); D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(n, i + band) + 1):
            D[i, j] = c[i - 1, j - 1] + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    i, j, path = n, n, []
    while i and j:
        path.append((i - 1, j - 1))
        i, j = min(((i - 1, j - 1), (i - 1, j), (i, j - 1)), key=lambda q: D[q])
    path = np.array(path)
    w = np.stack([x[path[path[:, 1] == t, 0]].mean(0) for t in range(n)])
    return w, np.abs(path[:, 0] - path[:, 1]).mean() / n


def weighted_pca(reps, norm: tuple | None = None):
    """Balanced weighted PCA: mean, sd, components (rows), eigenvalues. norm=(mu, sd) fixes the
    standardisation (to compare bases fitted on different groups in one space)."""
    df = pd.DataFrame([(r["P"], r["cond"], r["action"]) for r in reps], columns=["P", "c", "a"])
    ncell = df.groupby(["P", "c", "a"]).size()
    nc_p = df.groupby("P")[["c", "a"]].apply(lambda d: len(d.drop_duplicates()))
    w = np.array([1.0 / (ncell[(p, c, a)] * nc_p[p]) for p, c, a in df.itertuples(index=False)])
    Y = np.concatenate([r["A"] for r in reps]); W = np.repeat(w, NT) / NT
    mu = (W[:, None] * Y).sum(0) / W.sum()
    sd = np.sqrt((W[:, None] * (Y - mu) ** 2).sum(0) / W.sum())
    if norm is not None:
        mu, sd = norm
    Z = (Y - mu) / sd
    Cv = (W[:, None] * Z).T @ Z / W.sum()
    ev, V = np.linalg.eigh(Cv)
    o = np.argsort(ev)[::-1]
    return mu, sd, V[:, o].T, ev[o]


def project(A, mu, sd, V, k):
    """Scores (NT, k) and VAF of one repetition on the first k synergies."""
    Z = (A - mu) / sd
    S = Z @ V[:k].T
    R = S @ V[:k]
    return S, 1 - ((Z - R) ** 2).sum() / (Z ** 2).sum()


def boot_ci(x, n=2000, seed=0):
    """Bootstrap 95% CI of the mean of x (NaNs dropped)."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def mixed_model(df: pd.DataFrame, y: str, context: bool = True) -> pd.DataFrame:
    """Fixed effects of y ~ group (x context) with crossed random effects: participant intercept
    (and context slope), action intercept. Control and object are the reference levels."""
    import statsmodels.formula.api as smf
    d = df.dropna(subset=[y]).assign(one=1)
    vc = {"P": "0+C(P)", "action": "0+C(action)"}
    rhs = "C(group, Treatment('Control'))"
    if context:
        d["pantomime"] = (d.cond == "pantomime").astype(float)
        vc["P_context"] = "0+C(P):pantomime"
        rhs += " * pantomime"
    m = smf.mixedlm(f"{y} ~ {rhs}", d, groups="one", re_formula="0", vc_formula=vc).fit(reml=True)
    ci = m.conf_int()
    return pd.DataFrame({"outcome": y, "term": [t.replace("C(group, Treatment('Control'))", "group")
                                                for t in m.fe_params.index],
                         "coef": m.fe_params.values, "ci_lo": ci.loc[m.fe_params.index, 0].values,
                         "ci_hi": ci.loc[m.fe_params.index, 1].values,
                         "p": m.pvalues[m.fe_params.index].values, "n_reps": len(d),
                         "converged": m.converged})


def _emg_features(S: np.ndarray) -> np.ndarray:
    """Synergy scores and their absolute rates of change, plus an intercept column."""
    return np.c_[S, np.abs(np.gradient(S, axis=0)) * NT, np.ones(len(S))]


def _ridge(X: list, Y: list, alpha: float = 1.0) -> np.ndarray:
    X, Y = np.concatenate(X), np.concatenate(Y)
    return np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ Y)


def emg_coupling(reps: list[dict], q: int = 8) -> None:
    """Per repetition with EMG, correlation between its extensor/flexor envelopes and their
    prediction from synergy scores (PC1-q and |d/dt|) by a ridge map fitted on (a) the
    participant's other repetitions (emg_r_self) and (b) other controls' (emg_r_ctrl).
    Writes into the dicts. (Per-rep R^2 has a heavy left tail, which breaks the mixed model.)"""
    have = [r for r in reps if r.get("E") is not None]
    ctrl = [r for r in have if r["group"] == "Control"]
    feats = {id(r): _emg_features(r["S"][:, :q]) for r in have}
    fit = lambda B, r: np.mean([np.corrcoef(r["E"][:, c], (feats[id(r)] @ B)[:, c])[0, 1] for c in range(2)])
    for r in have:
        own = [x for x in have if x["P"] == r["P"] and x is not r]
        if len(own) >= 5:
            r["emg_r_self"] = fit(_ridge([feats[id(x)] for x in own], [x["E"] for x in own]), r)
        pool = [x for x in ctrl if x["P"] != r["P"]]
        r["emg_r_ctrl"] = fit(_ridge([feats[id(x)] for x in pool], [x["E"] for x in pool]), r)


def context_timing(reps: list[dict], q: int = 3) -> pd.DataFrame:
    """Per participant x matched action: DTW warp and shape similarity (mean r over PC1-q, before and
    after DTW) between repetition pairs within one condition vs across pantomime/object."""
    by = {}
    for r in reps:
        if r["action"] in MATCHED:
            by.setdefault((r["group"], r["P"], r["action"]), []).append(r)
    rows = []
    for (g, P, act), rs in by.items():
        acc = {"within": [], "across": []}
        for i, x in enumerate(rs):
            for y in rs[i + 1:]:
                a, b = x["S"][:, :q], y["S"][:, :q]
                w, warp = dtw_warp(a, b)
                acc["within" if x["cond"] == y["cond"] else "across"].append(
                    (warp, np.mean([np.corrcoef(a[:, c], b[:, c])[0, 1] for c in range(q)]),
                     np.mean([np.corrcoef(w[:, c], b[:, c])[0, 1] for c in range(q)])))
        if acc["within"] and acc["across"]:
            wi, ac = np.mean(acc["within"], 0), np.mean(acc["across"], 0)
            rows.append(dict(group=g, P=P, action=act, n_reps=len(rs), warp_within=wi[0], warp_across=ac[0],
                             r_within=wi[1], r_across=ac[1], rdtw_within=wi[2], rdtw_across=ac[2]))
    d = pd.DataFrame(rows)
    return d.assign(d_warp=d.warp_across - d.warp_within, d_shape=d.rdtw_within - d.rdtw_across)


def read_groups() -> dict[str, str]:
    """Included participants -> Control / Apraxic (stroke) / Paretic (stroke, paretic right hand)."""
    g = pd.read_csv(LABELS / "groups.csv", encoding="utf-8-sig")
    g = g[g.iloc[:, -1].astype(str).str.startswith("Included")]
    return {p: ("Control" if str(x).startswith("Control") else "Apraxic" if x == "Stroke" else "Paretic")
            for p, x in zip(g["Participant ID"], g["Group"])}


def load_all(min_valid: float = 0.6, align: str = "peak", emg_lag_ms: float = 100) -> tuple[list[dict], list[str], list]:
    """Every included participant's left-hand repetitions (load_reps), each centred on the
    participant's mean posture and its EMG z-scored per participant; angle names; availability rows."""
    group = read_groups()
    names = hand_angles(np.zeros((1, 22, 3)))[1]
    reps, avail = [], []
    for P in sorted(group, key=lambda p: (p[:3], int(re.sub(r"\D", "", p)))):
        r, av = load_reps(P, min_valid, align, round(emg_lag_ms / 5))
        avail += [(P, group[P], *x) for x in av]
        if r:
            mP = np.mean([x["A"].mean(0) for x in r], 0)
        withE = [x["E"] for x in r if x["E"] is not None]
        mE, sE = (np.mean(withE, (0, 1)), np.std(withE, (0, 1))) if withE else (0, 1)
        for x in r:
            x["group"], x["A"] = group[P], x["A"] - mP
            if x["E"] is not None:
                x["E"] = (x["E"] - mE) / sE                         # per-participant z (units cancel)
        reps += r
        print(f"{P:6s} {group[P]:8s} reps: pant {sum(x['cond']=='pantomime' for x in r):3d}  "
              f"obj {sum(x['cond']=='object' for x in r):3d}", flush=True)
    return reps, names, avail


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(REPO / "results/synergy"))
    ap.add_argument("--min-valid", type=float, default=0.6)
    ap.add_argument("--align", choices=["linear", "peak", "speed"], default="peak",
                    help="time normalisation: linear, or a landmark at mid-repetition (label "
                         "Peak_Frame, or peak palm speed)")
    ap.add_argument("--emg-lag-ms", type=float, default=100,
                    help="EMG is taken this much earlier than the movement")
    ap.add_argument("--all-actions", action="store_true",
                    help="compare conditions over every action, not only those done in both")
    ap.add_argument("--vaf", type=float, default=0.90, help="held-out VAF target for k")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    reps, names, avail = load_all(a.min_valid, a.align, a.emg_lag_ms)
    av = pd.DataFrame(avail, columns=["P", "group", "cond", "action"] + names)
    av.to_csv(out / "angle_availability.csv", index=False)
    print("\nshare of labelled left reps where each angle is >= min-valid measured:")
    print((av.groupby("group")[names].apply(lambda d: (d >= a.min_valid).mean())).T.round(2).to_string())
    meta = pd.DataFrame([{k: v for k, v in r.items() if k != "A"} for r in reps])
    meta.to_csv(out / "repetitions.csv", index=False)
    ctrl = [r for r in reps if r["group"] == "Control"]
    cps = sorted({r["P"] for r in ctrl})

    # ---- held-out VAF vs k (leave one control out)
    K = len(names)
    lo = np.zeros((len(cps), K))
    for i, p in enumerate(cps):
        mu, sd, V, _ = weighted_pca([r for r in ctrl if r["P"] != p])
        test = [r for r in ctrl if r["P"] == p]
        for k in range(1, K + 1):
            lo[i, k - 1] = np.mean([project(r["A"], mu, sd, V, k)[1] for r in test])
    heldout = pd.DataFrame(lo, index=cps, columns=range(1, K + 1))
    heldout.to_csv(out / "heldout_vaf.csv")
    k = int(np.argmax(heldout.mean().values >= a.vaf) + 1)
    mu, sd, V, ev = weighted_pca(ctrl)
    print(f"\ncontrol PCA on {len(cps)} controls, {len(ctrl)} reps; variance explained "
          f"{np.round(np.cumsum(ev)[:8] / ev.sum(), 3)}")
    print(f"held-out VAF (mean over controls) {np.round(heldout.mean().values[:8], 3)} -> k = {k}")
    pd.DataFrame(V[:k].T, index=names, columns=[f"PC{j+1}" for j in range(k)]).to_csv(out / "loadings.csv")

    # ---- per-repetition outcomes. Controls: their own data was in the PCA, so use their
    # leave-one-out PCA for VAF (otherwise controls are flattered).
    loo = {p: weighted_pca([r for r in ctrl if r["P"] != p]) for p in cps}
    for r in reps:
        basis = loo[r["P"]][:3] if r["P"] in loo else (mu, sd, V)
        r["vaf"] = project(r["A"], *basis, k)[1]
        r["vaf_k3"] = project(r["A"], *basis, 3)[1]
        S, _ = project(r["A"], mu, sd, V, k)            # common basis for weights and timing
        r["S"] = S
        sq = (S ** 2).sum(0)
        for j in range(k):
            r[f"w_PC{j+1}"] = sq[j] / sq.sum()
    # temporal templates: per (cond, action), mean over control participants of per-P mean
    for r in reps:
        if not a.all_actions and r["action"] not in MATCHED:
            continue
        pool = [x for x in ctrl if x["cond"] == r["cond"] and x["action"] == r["action"] and x["P"] != r["P"]]
        if len({x["P"] for x in pool}) < 3:
            continue
        tpl = np.mean([np.mean([x["S"] for x in pool if x["P"] == p], 0) for p in {x["P"] for x in pool}], 0)
        q = min(k, 3)
        w, r["warp"] = dtw_warp(r["S"][:, :q], tpl[:, :q])
        for j in range(q):
            r[f"tsim_PC{j+1}"] = np.corrcoef(r["S"][:, j], tpl[:, j])[0, 1]
            r[f"tsim_dtw_PC{j+1}"] = np.corrcoef(w[:, j], tpl[:, j])[0, 1]
    emg_coupling(reps, k)
    res = pd.DataFrame([{kk: v for kk, v in r.items() if kk not in ("A", "S", "E")} for r in reps])
    res.to_csv(out / "rep_outcomes.csv", index=False)

    # ---- participant-level summaries (matched actions only), group x condition
    m = res if a.all_actions else res[res.action.isin(MATCHED)]
    aset = "all actions" if a.all_actions else "matched actions"
    cols = (["vaf", "vaf_k3"] + [f"w_PC{j+1}" for j in range(k)]
            + [c for c in res if c.startswith(("tsim", "emg_")) or c == "warp"])
    part = m.groupby(["group", "P", "cond"])[cols].mean().reset_index()
    part.to_csv(out / "participant_summary.csv", index=False)
    rows = []
    for (gr, c), d in part.groupby(["group", "cond"]):
        for col in cols:
            lo_, hi_ = boot_ci(d[col])
            rows.append(dict(group=gr, cond=c, outcome=col, n=d[col].notna().sum(),
                             mean=d[col].mean(), ci_lo=lo_, ci_hi=hi_))
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "group_condition_summary.csv", index=False)
    # context modulation: pantomime - object difference within participant
    piv = part.pivot_table(index=["group", "P"], columns="cond", values=cols)
    diff = pd.DataFrame({col: piv[col].get("pantomime", np.nan) - piv[col].get("object", np.nan) for col in cols}).dropna(how="all")
    diff.reset_index().to_csv(out / "context_effect.csv", index=False)
    print("\ncoverage of compared actions (participants with >=1 valid rep):")
    print(m.groupby(["group", "action", "cond"]).P.nunique().unstack().fillna(0).astype(int).to_string())
    print(f"\ngroup x condition (participant means, {aset}):")
    print(summ.pivot_table(index=["outcome", "cond"], columns="group", values="mean").round(3).to_string())
    print("\npantomime - object, mean over participants (n):")
    print(diff.groupby("group").agg(["mean", "count"]).round(3).T.to_string())
    # within-participant: how much more pantomime and object differ than two repetitions of one condition
    ct = context_timing(reps, min(k, 3))
    ct.to_csv(out / "within_participant_timing.csv", index=False)
    pt = ct.groupby(["group", "P"])[["d_warp", "d_shape"]].mean().reset_index()
    print("\nwithin-participant pantomime vs object (across - within pairs; matched actions):")
    for (gr, col), x in pt.melt(["group", "P"]).groupby(["group", "variable"]).value:
        print(f"  {gr:8s} {col:8s} {x.mean():+.3f}  95% CI {np.round(boot_ci(x), 3)}  n={len(x)}")
    mm = pd.concat([mixed_model(m, y) for y in ["vaf_k3", "w_PC1", "warp", "emg_r_self", "emg_r_ctrl"]]
                   + [mixed_model(ct, y, context=False) for y in ["d_warp", "d_shape"]])
    mm.to_csv(out / "mixed_model.csv", index=False)
    print("\nmixed models, y ~ group [x context] + (1 [+ context] | participant) + (1 | action):")
    print(mm.drop(columns=["n_reps", "converged"]).round(3).to_string(index=False))
    make_figures(out, heldout, ev, V, k, names, res, part, reps, aset, a.vaf)


def make_figures(out, heldout, ev, V, k, names, res, part, reps, aset, vaf_target):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    GC = {"Control": "#4C72B0", "Apraxic": "#DD8452", "Paretic": "#55A868"}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    kk = np.arange(1, len(ev) + 1)
    ax[0].plot(kk, np.cumsum(ev) / ev.sum(), "o-", c="grey", label="controls, in-sample")
    ax[0].plot(kk, heldout.mean().values, "o-", c=GC["Control"], label="held-out control (LOSO)")
    ax[0].fill_between(kk, heldout.min().values, heldout.max().values, color=GC["Control"], alpha=0.15)
    ax[0].axhline(vaf_target, ls=":", c="k"); ax[0].axvline(k, ls=":", c="k")
    ax[0].set(xlabel="synergies k", ylabel="VAF", title="How many synergies", ylim=(0, 1.01)); ax[0].legend()
    im = ax[1].imshow(V[:k].T, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    ax[1].set(yticks=range(len(names)), xticks=range(k), xticklabels=[f"PC{j+1}" for j in range(k)],
              title="Control synergy loadings"); ax[1].set_yticklabels(names, fontsize=7)
    plt.colorbar(im, ax=ax[1], fraction=0.04)
    pm = part.copy()
    for i, gr in enumerate(["Control", "Apraxic", "Paretic"]):
        for j, c in enumerate(["pantomime", "object"]):
            d = pm[(pm.group == gr) & (pm.cond == c)]["vaf"]
            x = i * 3 + j
            ax[2].scatter(np.full(len(d), x) + np.random.default_rng(0).uniform(-.15, .15, len(d)), d,
                          c=GC[gr], alpha=0.7 if c == "pantomime" else 0.35, edgecolor="k", lw=0.3)
            ax[2].plot([x - .3, x + .3], [d.mean()] * 2, c="k")
    ax[2].set(xticks=[0, 1, 3, 4, 6, 7], ylabel=f"VAF with k={k}", title=f"Reconstruction ({aset})")
    ax[2].set_xticklabels(["C pant", "C obj", "A pant", "A obj", "P pant", "P obj"])
    fig.tight_layout(); fig.savefig(out / "fig1_synergies_vaf.png", dpi=110); plt.close(fig)

    # weighting
    fig, ax = plt.subplots(1, 1, figsize=(8, 4.5))
    wc = [f"w_PC{j+1}" for j in range(k)]
    bars = part.groupby(["group", "cond"])[wc].mean().reindex(
        [(g, c) for g in ["Control", "Apraxic", "Paretic"] for c in ["pantomime", "object"]])
    bottom = np.zeros(len(bars))
    cmap = plt.get_cmap("tab10")
    for j, col in enumerate(wc):
        ax.bar(range(len(bars)), bars[col].values, bottom=bottom, color=cmap(j), label=f"PC{j+1}")
        bottom += bars[col].values
    ax.set_xticks(range(len(bars))); ax.set_xticklabels([f"{g[:4]}\n{c[:4]}" for g, c in bars.index])
    ax.set(ylabel="share of squared synergy score", title=f"Synergy weighting ({aset})")
    ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(out / "fig2_weighting.png", dpi=110); plt.close(fig)

    # temporal: Sprinkling Salt PC1-3 time courses, group mean per condition
    act = MATCHED[0]
    fig, ax = plt.subplots(2, 3, figsize=(15, 6.5), sharex=True)
    for i, c in enumerate(["pantomime", "object"]):
        for j in range(min(3, k)):
            for gr in ["Control", "Apraxic", "Paretic"]:
                sel = [r for r in reps if r["group"] == gr and r["cond"] == c and r["action"] == act]
                ps = sorted({r["P"] for r in sel})
                if not ps:
                    continue
                curves = np.array([np.mean([r["S"][:, j] for r in sel if r["P"] == p], 0) for p in ps])
                ax[i, j].plot(curves.T, c=GC[gr], alpha=0.15, lw=0.7)
                ax[i, j].plot(curves.mean(0), c=GC[gr], lw=2.2, label=f"{gr} (n={len(ps)})")
            ax[i, j].set_title(f"{act}, {c}: PC{j+1} score", fontsize=9)
    ax[0, 0].legend(fontsize=7); [a_.set_xlabel("% of repetition") for a_ in ax[1]]
    fig.tight_layout(); fig.savefig(out / "fig3_temporal_salt.png", dpi=110); plt.close(fig)

    # temporal similarity by group x condition
    ts = [c for c in part if c.startswith("tsim")]
    if ts:
        fig, ax = plt.subplots(1, len(ts), figsize=(5 * len(ts), 4), squeeze=False)
        for t_, col in enumerate(ts):
            for i, gr in enumerate(["Control", "Apraxic", "Paretic"]):
                for j, c in enumerate(["pantomime", "object"]):
                    d = part[(part.group == gr) & (part.cond == c)][col].dropna()
                    x = i * 3 + j
                    ax[0, t_].scatter(np.full(len(d), x), d, c=GC[gr], alpha=0.7 if j == 0 else 0.35, edgecolor="k", lw=0.3)
                    ax[0, t_].plot([x - .3, x + .3], [d.mean()] * 2, c="k")
            ax[0, t_].set(xticks=[0, 1, 3, 4, 6, 7], title=f"temporal similarity to control template, {col[5:]}",
                          ylabel="r", ylim=(-1, 1))
            ax[0, t_].set_xticklabels(["C pant", "C obj", "A pant", "A obj", "P pant", "P obj"], fontsize=8)
        fig.tight_layout(); fig.savefig(out / "fig4_temporal_similarity.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
