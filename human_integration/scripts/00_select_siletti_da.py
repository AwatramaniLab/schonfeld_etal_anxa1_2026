"""Select dopaminergic neurons from the Siletti et al. 2023 human brain atlas for the Kamath + Siletti human DA atlas.

Run: python human_integration/scripts/00_select_siletti_da.py
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, scanpy as sc
import cellxgene_census
from sklearn.mixture import GaussianMixture

SEED = 42
CENSUS_VERSION = "2023-12-15"
HERE = Path(__file__).resolve().parent.parent
DATA = HERE/"data"
DA_PROGRAM = ["TH", "DDC", "SLC6A3", "SLC18A2"]
np.random.seed(SEED)


def gmm_threshold(x):
    """2-component GMM on 1-D x -> crossover into the higher-mean component."""
    g = GaussianMixture(2, random_state=SEED, n_init=10).fit(x.reshape(-1, 1))
    hi = int(np.argmax(g.means_.ravel()))
    grid = np.linspace(x.min(), x.max(), 4000)
    pr = g.predict(grid.reshape(-1, 1))
    thr = grid[np.where(pr == hi)[0][0]]
    return thr, g


def main():
    census = cellxgene_census.open_soma(census_version=CENSUS_VERSION)
    ds = census["census_info"]["datasets"].read().concat().to_pandas()
    mb = ds[ds.dataset_title.str.contains("Midbrain", na=False, regex=False)
            & ds.dataset_title.str.contains("Dissection", na=False, regex=False)
            & ds.dataset_title.str.contains("Substantia Nigra|Periaqueductal|Red Nucleus",
                                            na=False, regex=True)]
    ids = mb.dataset_id.tolist()
    id2t = {r.dataset_id: r.dataset_title.split(" - ")[-1] for _, r in mb.iterrows()}
    ad = cellxgene_census.get_anndata(
        census, "Homo sapiens",
        obs_value_filter="dataset_id in " + str(ids) + " and cell_type == 'neuron'",
        column_names={"obs": ["dataset_id", "cell_type", "raw_sum", "donor_id"]})
    census.close()
    ad.var_names = ad.var["feature_name"].astype(str).values; ad.var_names_make_unique()
    ad.obs["dissection"] = ad.obs["dataset_id"].map(id2t).astype(str)

    ad.layers["counts"] = ad.X.copy()
    sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)

    def gene(g): return ad[:, g].X.toarray().ravel() if g in ad.var_names else np.zeros(ad.n_obs)
    dbh, tph2 = gene("DBH"), gene("TPH2")

    prog = [g for g in DA_PROGRAM if g in ad.var_names]
    M = np.column_stack([gene(g) for g in prog])
    s = M.mean(1)
    nmach = (M > 0).sum(1)
    ad.obs["DA_score"] = s

    thr, _ = gmm_threshold(s[s > 0])
    da_scored = (s > thr) & (nmach >= 2)

    tp = tph2[da_scored & (tph2 > 0)]
    tph2_thr = gmm_threshold(tp)[0] if len(tp) > 20 else 1.0
    dbh_thr = 1.0
    is_5ht = tph2 > tph2_thr; is_na = dbh > dbh_thr
    DA = da_scored & ~is_5ht & ~is_na
    ad.obs["DA_score_pass"] = da_scored; ad.obs["is_DA"] = DA

    out = ad[DA].copy(); out.X = out.layers["counts"].copy()
    for k in ["DA_score", "dissection", "donor_id"]: out.obs[k] = ad.obs[k].values[DA]
    del out.layers["counts"]
    out.write_h5ad(DATA/"siletti_da_neurons.h5ad")
    print(f"wrote {DATA/'siletti_da_neurons.h5ad'}")


if __name__ == "__main__":
    main()
