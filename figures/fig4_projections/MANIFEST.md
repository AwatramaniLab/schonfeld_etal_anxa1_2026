# Figure 4: cross-species dopamine projection maps

This directory contains the Figure 4 and Supplementary Figure 4 display code, the
manuscript-statistics script, and the compute scripts that build their frozen inputs.

Most inputs under `frozen/` are written by the compute scripts in this directory from source
data located by `M2H_SOURCE_ROOT` and `M2H_DATA_ROOT`. The inputs listed under External inputs
below have no producer here and are available from the authors on request.

## Display code

| Panel | Script | Input under `frozen/` |
|---|---|---|
| Figure 4a | `code/panel_B_mouse.py` | `panelB_mouse_{matrix,sig}.csv` |
| Figure 4b | `code/panel_mouse_enrichment_series.py` | `mouse_enrichment_fields.npz`, `mouse_enrichment_{meta,structures,scales}.csv` |
| Figure 4c | `code/panel_mouse_tracing_validation.py` | `mouse_tracing_panelC.pdf`, `mouse_tracing_panelD.pdf` |
| Figure 4d | `code/panel_A_human.py` | `panelA_human_{matrix,sig}.csv` |
| Figure 4e | `compute/render_spatial_fields.py fig4e` | `extended_arm/arm2_matched_panelA_locked_bins.parquet` |
| Supplementary Figure 4a | `code/panel_D_salmani.py` | `panelD_salmani_{matrix,sig}.csv` |
| Supplementary Figure 4b | `code/panel_G_macaque.py` | `panelG_macaque_{matrix,sig}.csv` |
| Supplementary Figure 4c | `code/panel_F_kraft.py` | `panelF_kraft_{matrix,sig}.csv` |
| Supplementary Figure 4d | `compute/render_spatial_fields.py supp4d` | `extended_arm/arm1_matched_panelA_locked_bins.parquet` |
| Manuscript statistics | `code/manuscript_stats.py` | `stats/LRRK2_dlvm_com.csv`, `stats/{LRRK2,Salmani}_superbins.csv` |
| Preview montages `output/fig4_main`, `output/fig4_supp` | `code/assemble_fig4.py` | `output/panels/*.png` |

`code/fig4_common.py`, `code/heatmap.py`, and `code/significance.py` are shared modules.
`code/manuscript_stats.py` prints the Gaertner-Oram centre-of-mass means with the exact
three-group Jonckheere-Terpstra p value, and the Sox6-family versus Calb1-family permutation p value
per receiver region for both mouse datasets.

The heatmaps use three driver groups: Anxa1-associated (`Sox6:Tafa1` and `Sox6:Vcan`), all six
Sox6 subtypes, and all ten Calb1 subtypes. Significance uses 5,000 label permutations with
Benjamini-Hochberg correction across receiver regions within each sender family; a cell is marked
when its per-family q value is below 0.05.

After installing the repository environment and building the `frozen/` inputs with the compute
scripts, run from the repository root:

```bash
make fig4
```

or run the scripts individually:

```bash
python figures/fig4_projections/code/panel_B_mouse.py
python figures/fig4_projections/code/panel_mouse_enrichment_series.py
python figures/fig4_projections/code/panel_mouse_tracing_validation.py
python figures/fig4_projections/code/panel_A_human.py
python figures/fig4_projections/code/panel_D_salmani.py
python figures/fig4_projections/code/panel_F_kraft.py
python figures/fig4_projections/code/panel_G_macaque.py
python figures/fig4_projections/code/manuscript_stats.py
```

Outputs are written under `output/`. `make fig4-stats` runs `manuscript_stats.py` alone.
`make fig4-preview` runs `make fig4` and then `assemble_fig4.py`; run it after the spatial
renders below.

## Human spatial fields

`compute/render_spatial_fields.py` renders Figure 4e and Supplementary Figure 4d from the per-bin
spatial placements of the human receiver nuclei on the HMBA-BG MERSCOPE CCF coordinates. Figure 4e
uses the placements from the REMAP model trained on MERSCOPE and Kraft Slide-tags; Supplementary
Figure 4d uses the placements from the model trained on MERSCOPE alone. Both display Caudate,
Putamen, and NAc and mirror the left-hemisphere field to the right hemisphere. Color encodes the
centered within-structure enrichment of each group relative to the mean of the three groups;
saturation encodes a shared cross-column magnitude.

The renders require a locally installed BrainGlobe `allen_human_500um` atlas:

```bash
python figures/fig4_projections/compute/render_spatial_fields.py fig4e
python figures/fig4_projections/compute/render_spatial_fields.py supp4d
```

The commands write `output/panels/{fig4e,supp4d}_spatial_fields.{png,pdf}`.

## Compute code

The compute scripts read source data located by two environment variables and write staged
tables under `work/` and frozen tables under `frozen/`:

- `M2H_SOURCE_ROOT`: workspace holding `Data/Human/Kamath/Kamath_DA_predicted.h5ad`,
  `Data/Mouse/Mouse_LRRK2_Dopamine_RAW.h5ad`,
  `Data/Mouse/YaghmaeianSalmani/YaghmaeianSalmani_authorDA_predicted.h5ad`,
  `cell2cell_final_v2/results/stage1/cache/wholebrain_target_structures.h5ad`,
  `cell2cell_final_v2/data/senders/lrrk2_da_senders_spatial_fixed.h5ad`,
  `cell2cell_final_v2/results/stage2_finalized_nonspatial/parafac_projection_matrix_full18.tsv`, and
  `fMRI/projection_atlas/canonical/h4_bin_435_metadata.csv`.
- `M2H_DATA_ROOT`: directory holding `human/atlas/allen/basal_ganglia/multiome/`,
  `macaque/allen/`, and `human/spatial/kraft_macosko/`.

| Script | Writes | Inputs |
|---|---|---|
| `compute/mouse/build_receiver_bins.py` | `work/mouse/receiver_bins_ccf.csv`, `work/mouse/recv_bin_expr.npz`, `work/mouse/recv_bin_genes.json` | `M2H_SOURCE_ROOT` whole-brain MERFISH cache |
| `compute/mouse/build_mouse_projection.py` | `work/mouse/allenFinal_bin_level_{LRRK2,Salmani}.tsv`, `work/mouse/allenFinal_receiver_bins.csv` | `work/mouse/` receiver bins, the two mouse sender h5ads, the sender gene list, LIANA `mouseconsensus` |
| `compute/freeze_mouse_panels.py` | `panelB_mouse_{matrix,sig}.csv`, `panelD_salmani_{matrix,sig}.csv` | `work/mouse/` projections, sender h5ads (cell counts) |
| `compute/mouse/build_enrichment_fields.py` | `mouse_enrichment_fields.npz`, `mouse_enrichment_{meta,structures,scales}.csv` | `work/mouse/` projection and receiver bins, `M2H_SOURCE_ROOT` broad-target matrix, BrainGlobe `allen_mouse_25um` |
| `compute/freeze_manuscript_stats.py` | `stats/LRRK2_dlvm_com.csv`, `stats/{LRRK2,Salmani}_superbins.csv` | `work/mouse/` projections, sender h5ads (cell counts) |
| `compute/human/prepare_human_inputs.py` | `work/human/{senders,receivers}_pseudobulk.csv`, `work/human/bin_metadata.csv`, `work/human/receiver_genes.json`, `work/human/sender_subtype_counts.json` | Kamath h5ad, HMBA-BG human 10x multiome h5ad and its sidecar tables |
| `compute/human/select_lr_pairs.py` | `work/<name>/lr_pairs_filtered.csv` | `work/<name>/` pseudobulks, LIANA `consensus` |
| `compute/human/build_human_projection.py` | `work/human/constrained_targets.tsv`, `work/human/constrained_spatial_bins.csv` | `work/human/` inputs, `h4_bin_435_metadata.csv` |
| `compute/kraft/prepare_kraft_inputs.py` | `work/kraft/{senders,receivers}_pseudobulk.csv`, `work/kraft/{bin_metadata.csv,receiver_genes.json,lr_pairs_filtered.csv,sender_subtype_counts.json}` | Kamath h5ad, 19 Kraft Slide-tags h5ads, `work/human/lr_pairs_filtered.csv` |
| `compute/kraft/kraft_spatialbins.py` | `work/kraft/projection_matrix_zones.tsv`, `work/kraft/anchored_mass.tsv`, `work/kraft/anchored_bins.csv` | `work/kraft/` inputs, 19 Kraft Slide-tags h5ads |
| `compute/macaque/build_macaque_senders.py` | `work/macaque/senders_pseudobulk.csv`, `work/macaque/sender_subtype_counts.json` | HMBA-BG macaque h5ad, joint-taxonomy sidecars, `hmoe_annotate/model` |
| `compute/macaque/build_macaque_receivers.py` | `work/macaque/{receivers_pseudobulk.csv,bin_metadata.csv,receiver_genes.json}` and the same three files under `work/macaque/donor/` | HMBA-BG macaque h5ad, joint-taxonomy sidecars, `donor_metadata.csv` |
| `compute/macaque/build_macaque_projection.py` | `work/macaque/projection/{projection_bin_level.tsv,projection_matrix_macaque.tsv}` | `work/macaque/` senders, `work/macaque/donor/` receivers, `work/macaque/lr_pairs_filtered.csv` |
| `compute/freeze_display_panels.py` | `panelA_human_{matrix,sig}.csv`, `panelF_kraft_{matrix,sig}.csv`, `panelG_macaque_{matrix,sig}.csv` | `work/human/`, `work/kraft/`, `work/macaque/` |
| `compute/render_spatial_fields.py` | `output/panels/{fig4e,supp4d}_spatial_fields.{png,pdf}` | `frozen/extended_arm/` |

`compute/lib/` holds the tensor construction, PARAFAC projection, and display-matrix modules the
dataset scripts share. All PARAFAC fits use rank 20, `l1_receiver` 0.05, `n_iter_max` 300, seed 42,
and the top-3 plus within-family hierarchical reconstruction. The mouse receiver drops the
amygdala and septal slabs before the tensor is built. Ligand-receptor tables keep the row order of
the LIANA resource.

Sender pseudobulks: both mouse datasets pool all cells of each subtype; the Figure 4d senders pool
all Kamath cells per predicted subtype; the Supplementary Figure 4c senders pool Kamath cells from
control donors (`Status == Ctrl`) with a confident subtype prediction (`pred_confident`) and not
flagged `gad2_excluded`, per predicted subtype with at least 30 cells. The Supplementary Figure 4c
group means are weighted by the Figure 4d subtype cell counts.

Run order:

```bash
export M2H_SOURCE_ROOT=/path/to/source-workspace
export M2H_DATA_ROOT=/path/to/atlas-data
cd figures/fig4_projections/compute
python mouse/build_receiver_bins.py
python mouse/build_mouse_projection.py
python freeze_mouse_panels.py
python freeze_manuscript_stats.py
python mouse/build_enrichment_fields.py
python human/prepare_human_inputs.py
python human/select_lr_pairs.py human
python human/build_human_projection.py
python kraft/prepare_kraft_inputs.py
python kraft/kraft_spatialbins.py
python macaque/build_macaque_senders.py
python macaque/build_macaque_receivers.py
python human/select_lr_pairs.py macaque
python macaque/build_macaque_projection.py
python freeze_display_panels.py
```

## External inputs

These inputs have no producer in this repository and are external inputs to Figure 4:

| Input | Description |
|---|---|
| `frozen/mouse_tracing_panelC.pdf`, `frozen/mouse_tracing_panelD.pdf` | Built from the anterograde SNc eYFP/mCherry tracing data listed in the Key Resource Table as available from the Awatramani Lab |
| `frozen/extended_arm/arm2_matched_panelA_locked_bins.parquet`, `frozen/extended_arm/arm1_matched_panelA_locked_bins.parquet` | Per-bin REMAP placements on the HMBA-BG MERSCOPE reference with the eight-region scores of each subtype, from the model trained on MERSCOPE and Kraft Slide-tags and on MERSCOPE alone |
| `fMRI/projection_atlas/canonical/h4_bin_435_metadata.csv` under `M2H_SOURCE_ROOT` | 435 HMBA spatial bins with region, cell type, cell count, and CCF centroid per bin |
| `cell2cell_final_v2/results/stage2_finalized_nonspatial/parafac_projection_matrix_full18.tsv` under `M2H_SOURCE_ROOT` | Mouse broad-target projection matrix over 18 receiver zones, used for the ventral target signs of the Figure 4b fields |
