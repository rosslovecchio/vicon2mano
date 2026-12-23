#!/usr/bin/env python3
"""Preliminary Figure 2D (synergies, pantomime vs object use; left hand): four panels and the
per-participant link between kinematic and EMG context effects.

  A  Synergy use by condition and group: share of PC1 (hand closing), all actions, per participant.
  B  Preserved components: held-out reconstruction (VAF, k synergies) of each group by
     control-derived vs own-group synergies (leave one participant out), against random-subspace
     and shuffled-coordination baselines, and against synthetic controls with one synergy replaced
     by a new direction (what a genuine loss of a component would look like).
  C  Synergy-to-EMG mapping (control-fitted map, prediction r): by group, and in a mixed model
     with left grip strength (dynamometer, kg) and apraxia type (ideomotor vs + ideational).
  D  Context modulation on Sprinkling Salt (matched action): pantomime - object per participant.
  E  Kinematic context shift vs the EMG study's context modulation (left-active repetitions,
     Transitive - Objects: active-hand co-contraction, mirror-movement frequency), per participant.

    python scripts/synergy/figure2d.py           # -> results/synergy/figure2d/
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from synergy_feasibility import LABELS, REPO, boot_ci, emg_coupling, load_all, project, weighted_pca  # noqa: E402

CLIN = LABELS.parent / "08_active_hand_cci_analysis/cci_all_reps.csv"
GROUPS = ["Control", "Apraxic", "Paretic"]
GC = {"Control": "#4C72B0", "Apraxic": "#DD8452", "Paretic": "#55A868"}


def random_vaf(Z: np.ndarray, k: int, n: int = 100, seed: int = 0) -> float:
    """Mean VAF of z-scored data Z on n random orthonormal k-dimensional subspaces."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        Q = np.linalg.qr(rng.standard_normal((Z.shape[1], k)))[0]
        out.append(1 - ((Z - Z @ Q @ Q.T) ** 2).sum() / (Z ** 2).sum())
    return float(np.mean(out))


def reconstruction(reps: list[dict], k: int, seed: int = 0) -> pd.DataFrame:
    """Per participant: held-out VAF on control-derived, own-group, random and shuffled bases (all
    in the control z-space); plus synthetic controls with synergy j replaced by a new direction."""
    ctrl = [r for r in reps if r["group"] == "Control"]
    mu, sd, V, _ = weighted_pca(ctrl)
    norm = (mu, sd)
    rng = np.random.default_rng(seed)
    # shuffled coordination: each angle's trajectory taken from an independently drawn control rep
    shuf = [dict(r, A=np.stack([ctrl[i]["A"][:, j] for j, i in enumerate(rng.integers(len(ctrl), size=V.shape[1]))], 1))
            for r in ctrl]
    Vs = weighted_pca(shuf, norm)[2]
    # synthetic loss: synergy j's contribution moved onto a direction outside the first k synergies
    u = rng.standard_normal(V.shape[1]); u -= V[:k].T @ (V[:k] @ u); u /= np.linalg.norm(u)
    synth = {j: [dict(r, group=f"Lost PC{j + 1}", A=r["A"] + (((r["A"] - mu) / sd) @ V[j])[:, None] * (u - V[j]) * sd)
                 for r in ctrl] for j in range(3)}
    rows = []
    for gname, rs in [(g, [r for r in reps if r["group"] == g]) for g in GROUPS] + [(f"Lost PC{j + 1}", s) for j, s in synth.items()]:
        for P in sorted({r["P"] for r in rs}):
            test = [r for r in rs if r["P"] == P]
            Vc = weighted_pca([r for r in ctrl if r["P"] != P], norm)[2]
            Vo = weighted_pca([r for r in rs if r["P"] != P], norm)[2]
            Z = np.concatenate([(r["A"] - mu) / sd for r in test])
            vaf = lambda B: np.mean([project(r["A"], mu, sd, B, k)[1] for r in test])
            rows.append(dict(group=gname, P=P, n_reps=len(test), control=vaf(Vc), own=vaf(Vo),
                             shuffled=vaf(Vs), random=random_vaf(Z, k)))
    d = pd.DataFrame(rows)
    return d.assign(own_minus_control=d.own - d.control)


def clinical() -> pd.DataFrame:
    """Per participant: left grip strength (mean of two trials, kg) and apraxia type."""
    c = pd.read_csv(CLIN, low_memory=False).groupby("participant").first()
    return pd.DataFrame({"grip_left": c[["MVC Left 1", "MVC Left 2"]].mean(1),
                         "ideational": c.Apraxia.astype(str).str.contains("IA").astype(float).where(c.Apraxia.notna(), 0.0)})


def emg_context() -> pd.DataFrame:
    """EMG study, left-active repetitions: per participant Transitive - Objects active-hand CCI and
    extensor mirror-movement frequency."""
    c = pd.read_csv(CLIN, low_memory=False)
    c = c[(c.active_hand == "Left") & c.session.str.match(r"Apraxia_(transitive|objects)")]
    c = c.assign(cond=np.where(c.session.str.contains("objects"), "object", "pantomime"),
                 mirror=c.mirror_ext.astype(float))
    m = c.groupby(["participant", "cond"])[["cci_active", "mirror"]].mean().unstack()
    return pd.DataFrame({f"emg_d_{v}": m[v]["pantomime"] - m[v]["object"] for v in ["cci_active", "mirror"]}).rename_axis("P")


def emg_models(res: pd.DataFrame, clin: pd.DataFrame) -> pd.DataFrame:
    """Mixed models of emg_r_ctrl: group alone, + grip, and in patients apraxia type + paresis + grip."""
    import statsmodels.formula.api as smf
    d = res.dropna(subset=["emg_r_ctrl"]).join(clin, on="P").assign(one=1)
    d["paretic"] = (d.group == "Paretic").astype(float)
    specs = [("all", "C(group, Treatment('Control'))", d),
             ("all, grip known", "C(group, Treatment('Control'))", d.dropna(subset=["grip_left"])),
             ("all, + grip", "C(group, Treatment('Control')) + grip_left", d.dropna(subset=["grip_left"])),
             ("patients", "ideational + paretic", d[d.group != "Control"]),
             ("patients, + grip", "ideational + paretic + grip_left", d[d.group != "Control"].dropna(subset=["grip_left"]))]
    rows = []
    for name, rhs, x in specs:
        m = smf.mixedlm(f"emg_r_ctrl ~ {rhs}", x, groups="one", re_formula="0",
                        vc_formula={"P": "0+C(P)", "action": "0+C(action)"}).fit(reml=True)
        ci = m.conf_int()
        for t in m.fe_params.index:
            rows.append(dict(model=name, term=t.replace("C(group, Treatment('Control'))", "group"),
                             coef=m.fe_params[t], ci_lo=ci.loc[t, 0], ci_hi=ci.loc[t, 1], p=m.pvalues[t],
                             n_P=x.P.nunique(), n_reps=len(x)))
    return pd.DataFrame(rows)


def main():
    out = REPO / "results/synergy/figure2d"; out.mkdir(parents=True, exist_ok=True)
    reps, names, _ = load_all()
    ctrl = [r for r in reps if r["group"] == "Control"]
    mu, sd, V, _ = weighted_pca(ctrl)
    for r in reps:
        r["S"] = project(r["A"], mu, sd, V, 8)[0]
        sq = (r["S"] ** 2).sum(0); r["w_PC1"] = sq[0] / sq.sum()
        r["vaf_k3"] = project(r["A"], mu, sd, V, 3)[1]
    emg_coupling(reps, 8)
    res = pd.DataFrame([{k: v for k, v in r.items() if k not in ("A", "S", "E")} for r in reps])
    res.to_csv(out / "rep_outcomes.csv", index=False)

    # A, D: participant means per condition (all actions; salt)
    part = res.groupby(["group", "P", "cond"])[["w_PC1", "vaf_k3"]].mean().unstack()
    salt = res[res.action == "Sprinkling Salt"].groupby(["group", "P", "cond"])[["w_PC1", "vaf_k3"]].mean().unstack()
    shift = pd.DataFrame({v: part[v]["pantomime"] - part[v]["object"] for v in ["w_PC1", "vaf_k3"]})
    salt_d = pd.DataFrame({v: salt[v]["pantomime"] - salt[v]["object"] for v in ["w_PC1", "vaf_k3"]}).dropna()
    part.to_csv(out / "A_synergy_use.csv"); salt_d.to_csv(out / "D_salt_context.csv")
    # B
    rec = {k: reconstruction(reps, k) for k in (3, 8)}
    for k, d in rec.items():
        d.to_csv(out / f"B_reconstruction_k{k}.csv", index=False)
        print(f"\nB  held-out VAF, k={k} (participant means):")
        print(d.groupby("group", sort=False)[["control", "own", "own_minus_control", "shuffled", "random"]].mean().round(3).to_string())
    # C
    clin = clinical()
    pe = res.dropna(subset=["emg_r_ctrl"]).groupby(["group", "P"]).emg_r_ctrl.mean()
    mods = emg_models(res, clin)
    mods.to_csv(out / "C_emg_models.csv", index=False)
    print("\nC  control-fitted EMG map, prediction r:")
    print(mods.round(3).to_string(index=False))
    # E
    link = shift.dropna().join(emg_context(), how="inner").reset_index()
    link.to_csv(out / "E_kinematic_vs_emg_context.csv", index=False)
    from scipy.stats import spearmanr
    print("\nE  Spearman, kinematic shift vs EMG context modulation (pantomime - object):")
    for kv in ["w_PC1", "vaf_k3"]:
        for ev in ["emg_d_cci_active", "emg_d_mirror"]:
            x = link.dropna(subset=[kv, ev])
            rho, p = spearmanr(x[kv], x[ev])
            print(f"  {kv:7s} vs {ev:17s} rho={rho:+.2f} p={p:.2f} n={len(x)}")
    print("\nparticipants per analysis:")
    print(pd.DataFrame({"reps": res.groupby("group").P.nunique(),
                        "A both conditions": shift.dropna().groupby("group").size(),
                        "C EMG": pe.groupby("group").size(),
                        "C EMG + grip": pe.reset_index().join(clin, on="P").dropna(subset=["grip_left"]).groupby("group").size(),
                        "D salt both": salt_d.groupby("group").size(),
                        "E link": link.groupby("group").size()}).fillna(0).astype(int).to_string())
    figure(out, part, rec[3], pe, salt_d, link)


def _strip(ax, groups, vals, xs, **kw):
    for g, v, x in zip(groups, vals, xs):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        ax.scatter(x + np.random.default_rng(0).uniform(-.12, .12, len(v)), v, s=22, c=GC.get(g, "grey"),
                   edgecolor="k", lw=0.3, alpha=0.8, zorder=3, **kw)
        lo, hi = boot_ci(v)
        ax.errorbar(x + 0.25, v.mean(), yerr=[[v.mean() - lo], [hi - v.mean()]], fmt="o", c="k", ms=4, capsize=3, zorder=4)


def figure(out, part, rec, pe, salt_d, link):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    ax = ax.ravel()
    # A: synergy use by condition, paired per participant
    a = ax[0]
    for i, g in enumerate(GROUPS):
        d = part.loc[g]["w_PC1"]
        for _, r in d.dropna().iterrows():
            a.plot([i * 3, i * 3 + 1], [r.object, r.pantomime], c=GC[g], alpha=0.4, lw=0.8)
        _strip(a, [g, g], [d.object, d.pantomime], [i * 3, i * 3 + 1])
        a.text(i * 3 + .5, 0.62, f"{g}\n{d.dropna().shape[0]} paired / {len(d)}", ha="center", color=GC[g])
    a.set(xticks=[0, 1, 3, 4, 6, 7], ylabel="share of synergy 1 (hand closing)", ylim=(0, 0.7),
          title="A  Synergy use, object vs pantomime (all actions)")
    a.set_xticklabels(["object", "pant."] * 3)
    # B: held-out VAF, control-derived vs own-group synergies; synthetic loss of one synergy
    a = ax[1]
    order = [("Control", "Control"), ("Apraxic", "Apraxic"), ("Paretic", "Paretic"),
             ("Lost PC1", "lost syn. 1"), ("Lost PC2", "lost syn. 2"), ("Lost PC3", "lost syn. 3")]
    for i, (g, _) in enumerate(order):
        d = rec[rec.group == g]
        c = GC.get(g, "0.45")
        xs = [i * 2.5] if g == "Control" else [i * 2.5, i * 2.5 + 1]
        cols = ["control"] if g == "Control" else ["control", "own"]
        if len(cols) == 2:
            for _, r in d.iterrows():
                a.plot(xs, [r.control, r.own], c=c, alpha=0.4, lw=0.8)
        _strip(a, [g] * len(cols), [d[k] for k in cols], xs)
    for k, ls in [("shuffled", "--"), ("random", ":")]:
        a.axhline(rec[rec.group.isin(GROUPS)][k].mean(), c="k", ls=ls, lw=0.8)
        a.text(-0.7, rec[rec.group.isin(GROUPS)][k].mean() + 0.01, f"{k} baseline", fontsize=8)
    a.axvline(6.5, c="0.6", lw=0.6)
    a.text(10.5, 0.97, "synthetic controls with one synergy\nreplaced by a new direction", ha="center", va="top", fontsize=8)
    a.set(xticks=[0] + [x for i in range(1, 6) for x in (i * 2.5, i * 2.5 + 1)], ylim=(0, 1),
          ylabel="held-out VAF, 3 synergies", title="B  Preserved components: control vs own-group synergies")
    a.set_xticklabels(["ctrl"] + ["ctrl", "own"] * 5, fontsize=8)
    for i, (_, lab) in enumerate(order):
        a.text(i * 2.5 + (0 if i == 0 else 0.5), -0.12, lab, ha="center", transform=a.get_xaxis_transform(),
               color=GC.get(order[i][0], "0.3"), fontsize=8)
    # C: synergy-to-EMG mapping
    a = ax[2]
    _strip(a, GROUPS, [pe.loc[g] for g in GROUPS], range(3))
    a.axhline(0, c="k", lw=0.6)
    a.set(xticks=range(3), ylabel="EMG prediction r (control-fitted map)",
          title="C  Synergy-to-EMG mapping (extensor + flexor grids)")
    a.set_xticklabels([f"{g}\nn={len(pe.loc[g])}" for g in GROUPS])
    # D: Sprinkling Salt context modulation
    a = ax[3]
    gs = [g for g in GROUPS if g in salt_d.index.get_level_values(0)]
    _strip(a, gs, [salt_d.loc[g].w_PC1 for g in gs], range(len(gs)))
    a.axhline(0, c="k", lw=0.6)
    a.set(xticks=range(len(gs)), ylabel="synergy 1 share, pantomime - object",
          title="D  Context modulation, Sprinkling Salt (exploratory)")
    a.set_xticklabels([f"{g}\nn={len(salt_d.loc[g])}" for g in gs])
    fig.tight_layout(h_pad=3)
    for ext in ("png", "svg"):
        fig.savefig(out / f"figure2d.{ext}", dpi=200)
    plt.close(fig)
    # supplementary: kinematic context shift vs the EMG study's context modulation
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for a, (ev, lab) in zip(ax, [("emg_d_cci_active", "active-hand co-contraction"),
                                  ("emg_d_mirror", "extensor mirror frequency")]):
        for g in GROUPS:
            x = link[link.group == g]
            a.scatter(x.w_PC1, x[ev], c=GC[g], edgecolor="k", lw=0.3, label=f"{g} (n={x[ev].notna().sum()})")
        a.axhline(0, c="k", lw=0.6); a.axvline(0, c="k", lw=0.6)
        a.set(xlabel="kinematic: synergy 1 share, pantomime - object", ylabel=f"EMG: {lab}, pantomime - object")
    ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "figure2d_supp_link.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
