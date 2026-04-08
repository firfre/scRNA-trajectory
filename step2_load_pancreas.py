"""
Step 2: Load Pancreas Dataset & Basic Exploration
==================================================
Biology context
---------------
The pancreas dataset (Bastidas-Ponce et al., 2019) captures mouse embryonic
pancreas development across four timepoints (E14.5 – E17.5).  Progenitor cells
(Ductal, Ngn3 low/high EP) commit to four endocrine fates: Alpha (glucagon),
Beta (insulin), Delta (somatostatin), and Epsilon (ghrelin).

This is the canonical benchmark dataset for RNA velocity / trajectory tools
because the differentiation hierarchy is well-known, making it easy to judge
whether a method recovers the correct fate decisions.

scVelo stores:
  adata.X              – normalised/log-transformed spliced counts (used for
                         PCA / UMAP)
  adata.layers['spliced']   – raw spliced UMI counts
  adata.layers['unspliced'] – raw unspliced (nascent) UMI counts
  adata.obs['clusters']     – manually annotated cell types
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless rendering for scripts
import matplotlib.pyplot as plt
import scanpy as sc
import scvelo as scv

# ── Reproducibility ──────────────────────────────────────────────────────────
sc.settings.seed = 42
np.random.seed(42)

# ── Output directories ────────────────────────────────────────────────────────
os.makedirs("results/step2", exist_ok=True)
os.makedirs("data",          exist_ok=True)

# ── Verbosity ─────────────────────────────────────────────────────────────────
scv.settings.verbosity = 3          # print progress messages
sc.settings.verbosity  = 2

# =============================================================================
# 2.1  Load dataset
# =============================================================================
print("Loading pancreas dataset via scVelo …")

# scvelo.datasets.pancreas() downloads ~17 MB h5ad cached in ~/.cache/scvelo
adata = scv.datasets.pancreas()

# Persist a local copy so later steps don't need internet access
adata.write("data/pancreas_raw.h5ad")
print(f"Saved raw data → data/pancreas_raw.h5ad")

# =============================================================================
# 2.2  Basic statistics
# =============================================================================
print("\n" + "="*60)
print("DATASET SUMMARY")
print("="*60)
print(f"  Cells (observations) : {adata.n_obs:,}")
print(f"  Genes (variables)    : {adata.n_vars:,}")
print(f"  Available layers     : {list(adata.layers.keys())}")
print(f"  Observation keys     : {list(adata.obs.columns)}")
print(f"  Embedding keys       : {list(adata.obsm.keys())}")

# Cell-type distribution – the 'clusters' column holds the annotation
if "clusters" in adata.obs.columns:
    ct_counts = adata.obs["clusters"].value_counts()
    print("\nCell-type composition:")
    for ct, n in ct_counts.items():
        pct = 100 * n / adata.n_obs
        bar = "█" * int(pct / 2)
        print(f"  {ct:25s}  {n:4d}  ({pct:5.1f}%)  {bar}")
else:
    print("No 'clusters' column found; listing obs columns:", adata.obs.columns.tolist())

# =============================================================================
# 2.3  Quality-control visualisation
# =============================================================================
print("\nComputing QC metrics …")
sc.pp.calculate_qc_metrics(adata, inplace=True)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
sc.pl.violin(adata, ["n_genes_by_counts", "total_counts"],
             ax=axes[0], show=False)
axes[0].set_title("Counts / genes per cell")

# Spliced vs unspliced balance – healthy cells typically have ~10-20 % unspliced
s_total = adata.layers["spliced"].sum(axis=1)
u_total = adata.layers["unspliced"].sum(axis=1)
ratio   = np.asarray(u_total / (s_total + 1e-6)).flatten()
axes[1].hist(ratio, bins=50, color="steelblue", edgecolor="white")
axes[1].set_xlabel("Unspliced / Spliced ratio")
axes[1].set_ylabel("Cells")
axes[1].set_title("Splicing ratio (target: 0.05–0.25)")

# Top-5 expressed genes
gene_means = np.asarray(adata.X.mean(axis=0)).flatten()
top_idx    = gene_means.argsort()[-10:][::-1]
top_genes  = adata.var_names[top_idx]
axes[2].barh(top_genes[::-1], gene_means[top_idx[::-1]], color="coral")
axes[2].set_xlabel("Mean expression (normalised)")
axes[2].set_title("Top 10 expressed genes")

plt.tight_layout()
plt.savefig("results/step2/qc_overview.png", dpi=150, bbox_inches="tight")
print("Saved → results/step2/qc_overview.png")

# =============================================================================
# 2.4  UMAP coloured by cell type
# =============================================================================
print("\nPlotting UMAP …")

# The built-in dataset already contains a pre-computed UMAP embedding
# (adata.obsm['X_umap']).  We use that directly for reproducibility.
if "X_umap" not in adata.obsm:
    # Recompute if absent
    sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat_v3")
    sc.pp.pca(adata, n_comps=50)
    sc.pp.neighbors(adata, n_neighbors=30)
    sc.tl.umap(adata)

fig, ax = plt.subplots(figsize=(7, 6))
sc.pl.umap(
    adata,
    color="clusters",
    legend_loc="on data",
    legend_fontsize=9,
    title="Pancreas development – cell types",
    ax=ax,
    show=False,
)
plt.savefig("results/step2/umap_celltypes.png", dpi=150, bbox_inches="tight")
print("Saved → results/step2/umap_celltypes.png")

# =============================================================================
# 2.5  Spliced / unspliced UMAP (sanity check for velocity)
# =============================================================================
print("Plotting spliced/unspliced counts on UMAP …")
scv.pl.proportions(adata, groupby="clusters", show=False)
plt.savefig("results/step2/splicing_proportions.png", dpi=150, bbox_inches="tight")
print("Saved → results/step2/splicing_proportions.png")

print("\nStep 2 complete. Outputs in results/step2/")
