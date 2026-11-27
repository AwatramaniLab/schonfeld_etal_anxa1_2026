"""Over-cluster the scCRAFT embedding and merge nearest clusters lacking differential-expression support.

Run: python human_integration/scripts/02_cluster_qc.py
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp

SEED, NN, OVER_RES = 42, 15, 1.2
DE_LFC, DE_FDR = 1.0, 0.05
MIN_DE = 10
HERE = Path(__file__).resolve().parent.parent
DATA, RESULTS = HERE/"data", HERE/"results"


def main():
    emb = sc.read_h5ad(DATA/"sccraft_s42.h5ad")
    X = np.asarray(emb.obsm["X_scCRAFT"], np.float32)[:, :50]
    ad = sc.AnnData(np.zeros((X.shape[0], 1), np.float32)); ad.obsm["E"] = X
    sc.pp.neighbors(ad, use_rep="E", n_neighbors=NN, random_state=SEED)
    sc.tl.leiden(ad, resolution=OVER_RES, random_state=SEED, key_added="leiden",
                 flavor="igraph", n_iterations=2, directed=False)
    lab = ad.obs["leiden"].astype(int).values

    raw = sc.read_h5ad(DATA/"combined_raw.h5ad"); raw = raw[emb.obs_names].copy()
    raw.X = raw.layers["counts"].copy(); sc.pp.normalize_total(raw, target_sum=1e4); sc.pp.log1p(raw)
    sc.pp.highly_variable_genes(raw, n_top_genes=2000); H = raw[:, raw.var.highly_variable].copy()
    E = H.X.tocsr() if sp.issparse(H.X) else sp.csr_matrix(H.X)
    Efull = sc.AnnData(E, var=pd.DataFrame(index=H.var_names))

    def distinct(a, b):
        m = np.isin(lab, [a, b]); sub = Efull[m].copy()
        sub.obs["g"] = np.where(lab[m] == a, "a", "b")
        sc.tl.rank_genes_groups(sub, "g", groups=["a"], reference="b", method="wilcoxon")
        r = sub.uns["rank_genes_groups"]; lfc = r["logfoldchanges"]["a"]; fdr = r["pvals_adj"]["a"]
        up = int(((lfc > DE_LFC) & (fdr < DE_FDR)).sum()); dn = int(((lfc < -DE_LFC) & (fdr < DE_FDR)).sum())
        return min(up, dn)

    def centroids(): return {c: X[lab == c].mean(0) for c in set(lab)}
    def nearest_pairs():
        cen = centroids(); cs = list(cen); pairs = set()
        for c in cs:
            o = min([x for x in cs if x != c], key=lambda x: np.linalg.norm(cen[c]-cen[x]))
            pairs.add(frozenset((c, o)))
        return [tuple(p) for p in pairs]

    cache = {}
    while len(set(lab)) > 2:
        pairs = nearest_pairs()
        for p in pairs:
            key = frozenset(p)
            if key not in cache: cache[key] = distinct(*p)
        p_min = min(pairs, key=lambda p: cache[frozenset(p)])
        if cache[frozenset(p_min)] >= MIN_DE: break
        a, b = p_min; lab[lab == b] = a
        cache = {k: v for k, v in cache.items() if a not in k and b not in k}
    remap = {c: i for i, c in enumerate(sorted(set(lab), key=lambda c: -(lab == c).sum()))}
    lab = np.array([remap[x] for x in lab])

    pd.DataFrame({"barcode": emb.obs_names, "leiden": lab}).to_csv(RESULTS/"clusters.csv", index=False)


if __name__ == "__main__":
    main()
