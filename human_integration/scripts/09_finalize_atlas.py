"""Assign atlas families, name clusters from count-split markers, and compute the PAGA-initialized UMAP.

Run: python human_integration/scripts/09_finalize_atlas.py
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
from sklearn.mixture import GaussianMixture

SEED, NN = 42, 15
HERE = Path(__file__).resolve().parent.parent
DATA, RESULTS = HERE/"data", HERE/"results"
SKIP = {"GAPDH","TUBB2A","TUBA1A","TUBB","HSP90AB1","HSP90AA1","STMN2","UCHL1","SELENOW","SRP14",
        "UBB","UBC","ATP1B1","DDX24","PEBP1","ALDOA","CALM1","CALM2","MALAT1","NEAT1","ACTB",
        "ACTG1","FTH1","FTL","CLU","GNAS","SNCG","MEG3","CALY","FBXO2","TUBA1B","TUBB4B","MT3"}
def is_skip(g):
    g = g.upper(); return g in SKIP or g.startswith(("MT-","MT.","RPS","RPL","RNU","MIR","LINC","SNORD","RNR"))
np.random.seed(SEED)


def gmm_hi(x, n=3, seed=SEED):
    g = GaussianMixture(n, random_state=seed, n_init=5).fit(x.reshape(-1, 1))
    hi = int(np.argmax(g.means_.ravel())); m = g.predict(x.reshape(-1, 1)) == hi
    return m, (x[m].min() if m.any() else np.nan)


def main():
    emb = sc.read_h5ad(DATA/"sccraft_s42.h5ad")
    X = np.ascontiguousarray(np.asarray(emb.obsm["X_scCRAFT"], np.float32)[:, :50])
    cl = pd.read_csv(RESULTS/"clusters.csv").set_index("barcode").reindex(emb.obs_names)
    lab = cl["leiden"].astype(int).values; clusters = sorted(set(lab))
    raw = sc.read_h5ad(DATA/"combined_raw.h5ad"); raw = raw[emb.obs_names].copy()
    study = raw.obs["study"].astype(str).values
    C = (raw.layers["counts"].tocsr() if sp.issparse(raw.layers["counts"]) else sp.csr_matrix(raw.layers["counts"]))
    ln = raw.copy(); ln.X = C.copy(); sc.pp.normalize_total(ln, target_sum=1e4); sc.pp.log1p(ln)
    def g(sym): x = ln[:, sym].X; return (x.toarray() if sp.issparse(x) else np.asarray(x)).ravel()

    S, Ca, G = g("SOX6"), g("CALB1"), g("GAD2")
    is_gad, thr_gad = gmm_hi(G, 3)
    zS = (S - S.mean())/S.std(); zC = (Ca - Ca.mean())/Ca.std()
    cellfam = np.where(is_gad, "Gad2", np.where(zS >= zC, "Sox6", "Calb1"))
    famof = {}
    for c in clusters:
        m = lab == c
        famof[c] = "Gad2" if pd.Series(cellfam[m]).value_counts().index[0] == "Gad2" \
            else ("Sox6" if S[m].mean() >= Ca[m].mean() else "Calb1")

    rng = np.random.RandomState(SEED)
    d = C.data.astype(np.int64); tr = rng.binomial(d, 0.5)
    Xte = sp.csr_matrix((d - tr, C.indices, C.indptr), shape=C.shape)
    te = sc.AnnData(Xte, var=pd.DataFrame(index=raw.var_names)); sc.pp.normalize_total(te, target_sum=1e4); sc.pp.log1p(te)
    te.obs["leiden"] = pd.Categorical(lab.astype(str))
    name = {}
    for fam in ["Sox6", "Calb1", "Gad2"]:
        cls = [c for c in clusters if famof[c] == fam]
        if not cls: continue
        used = set()
        def pick(top_list):
            for gn in top_list:
                if not is_skip(gn) and gn not in used: used.add(gn); return gn
            return "NA"
        if len(cls) == 1:
            sub = te.copy(); sub.obs["grp"] = np.where(lab == cls[0], str(cls[0]), "rest")
            sc.tl.rank_genes_groups(sub, "grp", groups=[str(cls[0])], method="wilcoxon")
            name[cls[0]] = f"{fam}_{pick(list(sub.uns['rank_genes_groups']['names'][str(cls[0])]))}"; continue
        sub = te[np.isin(lab, cls)].copy()
        sc.tl.rank_genes_groups(sub, "leiden", groups=[str(c) for c in cls], method="wilcoxon")
        nm = sub.uns["rank_genes_groups"]["names"]
        for c in sorted(cls, key=lambda c: -(lab == c).sum()):
            name[c] = f"{fam}_{pick(list(nm[str(c)]))}"

    rows = []
    for c in clusters:
        m = lab == c
        rows.append({"leiden": c, "name": name[c], "n": int(m.sum()), "family": famof[c],
                     "pct_kamath": round(100*(study[m] == "Kamath").mean(), 1),
                     "pct_siletti": round(100*(study[m] == "Siletti").mean(), 1)})
    out = pd.DataFrame(rows).sort_values(["family", "leiden"])
    out.to_csv(RESULTS/"atlas_final.csv", index=False)
    pd.DataFrame([{"leiden": c, "family": famof[c], "name": name[c]} for c in clusters]).to_csv(
        RESULTS/"cluster_names.csv", index=False)

    emb.obs["leiden"] = pd.Categorical(lab.astype(str))
    emb.obs["family"] = [famof[c] for c in lab]
    emb.obs["name"] = [name[c] for c in lab]
    emb.obs["cellfamily"] = cellfam
    emb.obsm["X_emb50"] = X
    sc.pp.neighbors(emb, use_rep="X_emb50", n_neighbors=NN, random_state=SEED)
    sc.tl.paga(emb, groups="leiden"); sc.pl.paga(emb, plot=False)
    sc.tl.umap(emb, init_pos="paga", random_state=SEED, min_dist=0.5)
    emb.write_h5ad(DATA/"human_da_atlas_annot.h5ad")


if __name__ == "__main__":
    main()
