#!/usr/bin/env python3
"""Compute the Figure 4 mouse statistics from the frozen tables in frozen/stats/.

Run: python figures/fig4_projections/code/manuscript_stats.py
"""
from __future__ import annotations
import itertools
from pathlib import Path
import numpy as np, pandas as pd

import significance as SIG

STATS = Path(__file__).resolve().parent.parent / "frozen" / "stats"
REGIONS = ["CP", "ACB", "OT"]
PAIR = ["Sox6 family", "Calb1 family"]
ORDER = ["Calb1+", "Sox6+ core", "Anxa1+"]
LABEL = {"Anxa1+": "Anxa1+", "Sox6+ core": "Sox6+", "Calb1+": "Calb1+"}


def gradient(tag):
    com = pd.read_csv(STATS / f"{tag}_dlvm_com.csv")
    v = com.dlvm_com.to_numpy()
    idx = {g: np.where(com.group.to_numpy() == g)[0] for g in ORDER}
    sizes = [len(idx[g]) for g in ORDER]

    M = (v[None, :] > v[:, None]).astype(float) + 0.5 * (v[None, :] == v[:, None])
    np.fill_diagonal(M, 0.0)

    def jt(g0, g1, g2):
        return (M[np.ix_(g0, g1)].sum() + M[np.ix_(g0, g2)].sum() + M[np.ix_(g1, g2)].sum())

    obs = jt(idx[ORDER[0]], idx[ORDER[1]], idx[ORDER[2]])
    all_i = np.arange(len(v))
    n_ge = n_tot = 0
    for c0 in itertools.combinations(all_i, sizes[0]):
        rest = np.setdiff1d(all_i, c0, assume_unique=True)
        for c1 in itertools.combinations(rest, sizes[1]):
            c2 = np.setdiff1d(rest, c1, assume_unique=True)
            n_tot += 1
            if jt(np.array(c0), np.array(c1), c2) >= obs - 1e-12:
                n_ge += 1
    means = {g: float(v[idx[g]].mean()) for g in ORDER}
    return means, n_ge / n_tot


def _fracs(mass, codes, nt):
    M = np.vstack([np.bincount(codes, weights=mass[f], minlength=nt) for f in range(mass.shape[0])])
    tot = M.sum(1, keepdims=True)
    fr = np.zeros_like(M, float)
    np.divide(M, tot, out=fr, where=tot > 0)
    return fr


def targets(tag):
    agg = pd.read_csv(STATS / f"{tag}_superbins.csv")
    b = agg[agg.region.isin(REGIONS)].reset_index(drop=True)
    codes = pd.Categorical(b.region, categories=REGIONS).codes.astype(int)
    nt, nb = len(REGIONS), len(b)

    mass = b[PAIR].to_numpy(float).T
    obs = _fracs(mass, codes, nt)
    d_obs = obs[0] - obs[1]

    rng = np.random.default_rng(SIG.SEED)
    more = np.zeros(nt, int)
    for _ in range(SIG.N_PERM):
        swap = rng.random(nb) < 0.5
        mp = mass.copy()
        mp[0, swap], mp[1, swap] = mass[1, swap], mass[0, swap]
        f = _fracs(mp, codes, nt)
        d = f[0] - f[1]
        more += np.where(d_obs >= 0, d >= d_obs - 1e-12, d <= d_obs + 1e-12)
    return (more + 1) / (SIG.N_PERM + 1)


def main():
    means, p = gradient("LRRK2")
    print("Figure 4a,b")
    print("  centre of mass  " + "  ".join(f"{LABEL[g]} {means[g]:.2f}" for g in ORDER[::-1]))
    print(f"  Jonckheere-Terpstra exact p = {p:.3f}")
    for tag, role in (("LRRK2", "Figure 4a"), ("Salmani", "Supplementary Figure 4a")):
        p = targets(tag)
        print(role)
        print("  Sox6 family vs Calb1 family  "
              + "  ".join(f"{r} p < 0.001" if v < 0.001 else f"{r} p = {v:.3f}"
                          for r, v in zip(REGIONS, p)))


if __name__ == "__main__":
    main()
