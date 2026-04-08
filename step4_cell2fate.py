"""
Step 4: CellRank Deep-Dive – Driver Genes & Lineage Analysis
=============================================================
(cell2fate skipped – CellRank-only workflow)

Biology context
---------------
CellRank's fate probability scores act as a continuous lineage axis.
We use them to:

  1. Driver gene heatmaps: top correlated genes per terminal fate
  2. Known marker validation via dotplot
  3. Fate probability distributions by cell type

Expected findings in pancreas:
  • Beta fate: Ins1/Ins2 peak late; Neurog3 peaks early
  • Alpha fate: Gcg as specific marker
  • Epsilon fate (rare): Ghrl as specific marker
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scanpy as sc
import scvelo as scv
import cellrank as cr
from cellrank.kernels import VelocityKernel, ConnectivityKernel
from cellrank.estimators import GPCCA

sc.settings.seed = 42
np.random.seed(42)
os.makedirs("results/step4", exist_ok=True)

# =============================================================================
# 4.1  Load CellRank-annotated object from Step 3
# =============================================================================
print("Loading CellRank object ...")
if os.path.exists("data/pancreas_cellrank.h5ad"):
    adata = sc.read_h5ad("data/pancreas_cellrank.h5ad")
else:
    print("Step 3 output not found – rerunning preprocessing ...")
    adata = scv.datasets.pancreas()
    scv.pp.filter_and_normalize(adata, min_shared_counts=20, n_top_genes=2000)
    scv.pp.moments(adata, n_pcs=30, n_neighbors=30)
    scv.tl.recover_dynamics(adata, n_jobs=4)
    scv.tl.velocity(adata, mode="dynamical")
    scv.tl.velocity_graph(adata, n_jobs=4)

# =============================================================================
# 4.2  Rebuild GPCCA estimator
# =============================================================================
print("Rebuilding CellRank kernels ...")
vk = VelocityKernel(adata).compute_transition_matrix()
ck = ConnectivityKernel(adata).compute_transition_matrix()
combined = 0.8 * vk + 0.2 * ck

g = GPCCA(combined)
g.fit(n_states=6, cluster_key="clusters")
g.predict_initial_states(allow_overlap=True)
g.predict_terminal_states(allow_overlap=True)
g.compute_fate_probabilities()

terminal_fates = g.terminal_states.cat.categories.tolist()
print(f"Terminal fates: {terminal_fates}")

# =============================================================================
# 4.3  Driver genes per lineage
# =============================================================================
print("\nComputing lineage driver genes ...")
all_drivers = {}
for fate in terminal_fates:
    try:
        drivers = g.compute_lineage_drivers(lineages=fate, cluster_key="clusters")
        all_drivers[fate] = drivers
        top = drivers.head(20)
        out_path = f"results/step4/drivers_{fate.replace(' ', '_')}.csv"
        top.to_csv(out_path)
        print(f"  {fate}: top gene = {top.index[0]}  (corr={top['corr'].iloc[0]:.3f})")
    except Exception as e:
        print(f"  {fate}: skipped ({e})")

# =============================================================================
# 4.4  Combined driver heatmap: top 5 per fate x all cell types
# =============================================================================
print("\nPlotting combined driver heatmap ...")
top5_per_fate = []
for fate, drivers in all_drivers.items():
    top5_per_fate.extend(drivers.head(5).index.tolist())
top5_per_fate = list(dict.fromkeys(top5_per_fate))
top5_per_fate = [gene for gene in top5_per_fate if gene in adata.var_names]

if top5_per_fate:
    fig = sc.pl.heatmap(
        adata,
        var_names=top5_per_fate,
        groupby="clusters",
        standard_scale="var",
        cmap="RdBu_r",
        show=False,
        return_fig=True,
    )
    fig.savefig("results/step4/driver_heatmap_all_fates.png", dpi=150, bbox_inches="tight")
    print("Saved -> results/step4/driver_heatmap_all_fates.png")

# =============================================================================
# 4.5  Known biology validation
# =============================================================================
print("\nValidating with known pancreas markers ...")
markers = {
    "Ductal":  ["Hnf1b", "Sox9", "Krt19"],
    "Ngn3 EP": ["Neurog3", "Hes6", "Dll1"],
    "Beta":    ["Ins1", "Ins2", "Pdx1", "Nkx6-1"],
    "Alpha":   ["Gcg", "Irx1", "Irx2"],
    "Delta":   ["Sst", "Hhex"],
    "Epsilon": ["Ghrl", "Arx"],
}
flat = list(dict.fromkeys(g for genes in markers.values() for g in genes if g in adata.var_names))
if flat:
    fig = sc.pl.dotplot(adata, var_names=flat, groupby="clusters",
                        standard_scale="var", show=False, return_fig=True)
    fig.savefig("results/step4/known_marker_dotplot.png", dpi=150, bbox_inches="tight")
    print("Saved -> results/step4/known_marker_dotplot.png")

# =============================================================================
# 4.6  Fate probability distributions
# =============================================================================
print("\nPlotting fate probability distributions ...")
fate_prob_key = "lineages_fwd"
if fate_prob_key in adata.obsm:
    lins = np.array(adata.obsm[fate_prob_key])
    fate_names = adata.uns.get("lineage_names", [f"Fate_{i}" for i in range(lins.shape[1])])
    fig, axes = plt.subplots(1, len(fate_names), figsize=(4 * len(fate_names), 4))
    if len(fate_names) == 1:
        axes = [axes]
    for i, (name, ax) in enumerate(zip(fate_names, axes)):
        probs = lins[:, i]
        for ct in adata.obs["clusters"].cat.categories:
            mask = adata.obs["clusters"] == ct
            ax.hist(probs[mask], bins=20, alpha=0.5, label=ct, density=True)
        ax.set_title(name)
        ax.set_xlabel("Fate probability")
    axes[-1].legend(fontsize=7, bbox_to_anchor=(1.05, 1))
    plt.tight_layout()
    plt.savefig("results/step4/fate_prob_distributions.png", dpi=150, bbox_inches="tight")
    print("Saved -> results/step4/fate_prob_distributions.png")

print("\nStep 4 complete. Outputs in results/step4/")
