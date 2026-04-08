"""
Step 5: Evaluate & Compare CellRank vs cell2fate + Inner Ear Blueprint
=======================================================================
Biology context
---------------
Evaluation criteria for trajectory methods on the pancreas benchmark:

  Q1. Beta-cell dominance
      The pancreatic Beta cell is the most abundant endocrine cell type
      (~60 % of islet cells) and has the highest commitment from the Ngn3 high
      EP progenitor.  A valid method must assign the highest fate probability /
      module weight to Beta cells from the progenitor pool.

  Q2. Rare population handling (Epsilon cells)
      Epsilon cells produce ghrelin and account for <2 % of islet cells.
      Methods that model gene-level uncertainty (cell2fate) should preserve
      this population; methods relying on kNN velocity may wash it out.

  Q3. Uncertainty calibration
      Cell2fate outputs posterior distributions.  Well-calibrated uncertainty
      should be highest in progenitor cells (many possible fates) and lowest
      in committed terminal cells.

Inner ear blueprint
-------------------
The human inner ear dataset (GSE207817; Bhatt et al., 2023) contains cochlear
sensory epithelium cells captured at various developmental stages.  Supporting
cells (SCs) can trans-differentiate into hair cells (HCs) – a rare regenerative
event that could restore hearing.  After benchmarking on pancreas, we apply the
better-performing method to discover the gene drivers of SC→HC conversion.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import scanpy as sc
import scvelo as scv

sc.settings.seed = 42
np.random.seed(42)

os.makedirs("results/step5", exist_ok=True)
os.makedirs("data",          exist_ok=True)

# =============================================================================
# 5.1  Load outputs from Steps 3 & 4
# =============================================================================
print("Loading CellRank and cell2fate results …")

adata_cr = sc.read_h5ad("data/pancreas_cellrank.h5ad")   if os.path.exists("data/pancreas_cellrank.h5ad")   else None
adata_c2f = sc.read_h5ad("data/pancreas_cell2fate.h5ad") if os.path.exists("data/pancreas_cell2fate.h5ad") else None

if adata_cr is None or adata_c2f is None:
    print("Warning: one or both h5ad files missing. Run steps 3 and 4 first.")
    print("Continuing with available data for demonstration …")

# =============================================================================
# 5.2  Q1 – Beta-cell dominance metric
# =============================================================================
print("\n--- Q1: Beta-cell fate dominance ---")

scores = {}

# ── CellRank: fate probabilities stored in adata.obsm['lineages_fwd'] ──────
if adata_cr is not None and "lineages_fwd" in adata_cr.obsm:
    from cellrank import Lineage
    lin = adata_cr.obsm["lineages_fwd"]
    fate_names = adata_cr.uns.get("lineage_names", [str(i) for i in range(lin.shape[1])])

    beta_idx = next((i for i, n in enumerate(fate_names) if "Beta" in n or "beta" in n), None)
    if beta_idx is not None:
        beta_col = lin[:, beta_idx] if lin.ndim == 2 else lin.X[:, beta_idx]

        # Mean fate probability toward Beta, for each cluster
        cr_fate_by_cluster = pd.DataFrame({
            "cluster": adata_cr.obs["clusters"].values,
            "beta_prob": np.asarray(beta_col).flatten(),
        }).groupby("cluster")["beta_prob"].mean().sort_values(ascending=False)

        print("\nCellRank – mean Beta-fate probability per cluster:")
        print(cr_fate_by_cluster.round(3).to_string())
        cr_fate_by_cluster.to_csv("results/step5/cellrank_beta_fate_by_cluster.csv")

        # Dominance score: fraction of progenitor cells with Beta as highest prob
        progenitor_mask = adata_cr.obs["clusters"].isin(["Ngn3 high EP", "Ngn3 low EP"])
        if progenitor_mask.sum() > 0:
            fate_matrix = lin[progenitor_mask] if lin.ndim == 2 else lin.X[progenitor_mask]
            dominant    = np.argmax(np.asarray(fate_matrix), axis=1)
            beta_dom    = (dominant == beta_idx).mean()
            scores["CellRank_beta_dominance"] = beta_dom
            print(f"\nCellRank: {100*beta_dom:.1f}% of progenitors have Beta as top fate")
    else:
        print("Beta terminal state not found in CellRank lineages. Check step 3 output.")

# ── cell2fate: module with highest correlation to Beta cluster ──────────────
if adata_c2f is not None:
    beta_mask  = adata_c2f.obs["clusters"] == "Beta"
    module_cols = [c for c in adata_c2f.obs.columns if c.startswith("module_weight_")]

    if beta_mask.sum() > 0 and module_cols:
        beta_weights  = adata_c2f.obs.loc[beta_mask, module_cols].mean()
        other_weights = adata_c2f.obs.loc[~beta_mask, module_cols].mean()
        specificity   = (beta_weights - other_weights) / (other_weights + 1e-6)
        best_module   = specificity.idxmax()
        print(f"\ncell2fate: module most specific to Beta cells = {best_module}")
        print(f"  Beta mean weight   : {beta_weights[best_module]:.4f}")
        print(f"  Other cells weight : {other_weights[best_module]:.4f}")
        print(f"  Specificity ratio  : {specificity[best_module]:.2f}")

        scores["cell2fate_beta_module_specificity"] = float(specificity[best_module])

# =============================================================================
# 5.3  Q2 – Rare population (Epsilon cell) handling
# =============================================================================
print("\n--- Q2: Epsilon cell detection ---")

epsilon_results = {}

if adata_cr is not None:
    eps_mask = adata_cr.obs["clusters"] == "Epsilon"
    if eps_mask.sum() > 0 and beta_idx is not None:
        eps_fate = np.asarray(lin[eps_mask] if lin.ndim == 2 else lin.X[eps_mask])
        # How often does CellRank correctly label Epsilon cells with highest
        # probability toward Epsilon fate (not Beta)?
        eps_idx  = next((i for i, n in enumerate(fate_names)
                         if "Eps" in n or "eps" in n), None)
        if eps_idx is not None:
            correct = (np.argmax(eps_fate, axis=1) == eps_idx).mean()
            epsilon_results["CellRank_epsilon_purity"] = correct
            print(f"CellRank – Epsilon cells with correct top fate: {100*correct:.1f}%")
        else:
            print("CellRank: Epsilon terminal state not identified (check n_states in step 3)")
    else:
        print(f"Epsilon cluster contains {eps_mask.sum()} cells in CellRank object.")

if adata_c2f is not None:
    eps_mask_c2f = adata_c2f.obs["clusters"] == "Epsilon"
    eps_count    = eps_mask_c2f.sum()
    print(f"cell2fate dataset retains {eps_count} Epsilon cells ({100*eps_count/adata_c2f.n_obs:.1f}%)")
    if eps_count > 0 and module_cols:
        eps_w  = adata_c2f.obs.loc[eps_mask_c2f, module_cols].mean()
        top_ep = eps_w.idxmax()
        print(f"  Highest mean module weight for Epsilon: {top_ep} = {eps_w[top_ep]:.4f}")
        epsilon_results["cell2fate_epsilon_top_module"] = top_ep

scores.update(epsilon_results)

# =============================================================================
# 5.4  Q3 – Uncertainty calibration (cell2fate only)
# =============================================================================
print("\n--- Q3: Uncertainty calibration ---")

if adata_c2f is not None and "cell_time_cv" in adata_c2f.obs.columns:
    # Progenitors should have HIGHER uncertainty than differentiated cells
    is_progenitor  = adata_c2f.obs["clusters"].isin(["Ductal", "Ngn3 low EP", "Ngn3 high EP"])
    is_terminal    = adata_c2f.obs["clusters"].isin(["Alpha", "Beta", "Delta", "Epsilon"])

    prog_cv = adata_c2f.obs.loc[is_progenitor, "cell_time_cv"].mean()
    term_cv = adata_c2f.obs.loc[is_terminal,   "cell_time_cv"].mean()

    print(f"Mean latent-time CV — progenitors: {prog_cv:.3f} | terminal: {term_cv:.3f}")
    calibrated = prog_cv > term_cv
    scores["cell2fate_uncertainty_calibrated"] = calibrated
    print(f"Uncertainty correctly higher in progenitors: {calibrated}")

    # Boxplot
    plot_df = adata_c2f.obs[["clusters", "cell_time_cv"]].copy()
    order   = (plot_df.groupby("clusters")["cell_time_cv"]
                      .mean().sort_values(ascending=False).index.tolist())
    fig, ax = plt.subplots(figsize=(10, 4))
    plot_df.boxplot(
        column="cell_time_cv",
        by="clusters",
        ax=ax,
        grid=False,
    )
    ax.set_title("Latent-time uncertainty (CV) by cell type")
    ax.set_xlabel("")
    plt.xticks(rotation=45, ha="right")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig("results/step5/uncertainty_boxplot.png", dpi=150, bbox_inches="tight")
    print("Saved → results/step5/uncertainty_boxplot.png")

# =============================================================================
# 5.5  Summary comparison table
# =============================================================================
print("\n--- Summary: CellRank vs cell2fate ---")

comparison = {
    "Criterion": [
        "Beta-cell dominance",
        "Epsilon retention / purity",
        "Explicit uncertainty",
        "Training time",
        "Interpretability",
    ],
    "CellRank": [
        f"{100*scores.get('CellRank_beta_dominance', float('nan')):.0f}% progenitors → Beta"
            if not np.isnan(scores.get('CellRank_beta_dominance', float('nan'))) else "N/A",
        f"{100*scores.get('CellRank_epsilon_purity', float('nan')):.0f}% correct fate"
            if not np.isnan(scores.get('CellRank_epsilon_purity', float('nan'))) else "N/A",
        "No (point estimate)",
        "Fast (~minutes)",
        "High (absorption probs)",
    ],
    "cell2fate": [
        f"Specificity ratio {scores.get('cell2fate_beta_module_specificity', float('nan')):.2f}"
            if not np.isnan(scores.get('cell2fate_beta_module_specificity', float('nan'))) else "N/A",
        f"Retains Epsilon; best module: {scores.get('cell2fate_epsilon_top_module', 'N/A')}",
        f"Yes – calibrated: {scores.get('cell2fate_uncertainty_calibrated', 'N/A')}",
        "Slow (~30–60 min CPU)",
        "Moderate (modules)",
    ],
}

df_compare = pd.DataFrame(comparison)
print(df_compare.to_string(index=False))
df_compare.to_csv("results/step5/method_comparison.csv", index=False)
print("\nSaved → results/step5/method_comparison.csv")

# =============================================================================
# 5.6  Decision and rationale
# =============================================================================
print("\n" + "="*60)
print("RECOMMENDATION")
print("="*60)
recommendation = """
For the human inner ear data (GSE207817):

  Recommended method: CellRank
  ─────────────────────────────
  Reasons:
  1. The SC→HC transition is a well-defined directional process; velocity
     streams from scVelo + CellRank clearly capture directionality.
  2. CellRank's lineage driver computation directly ranks genes by their
     correlation with fate probability – providing a ranked gene list for
     the SC→HC lineage.
  3. Hair cell data is often sparse; cell2fate's 500-epoch training is
     prone to posterior collapse when genes have very few unspliced reads.

  When to prefer cell2fate:
  • If the dataset has multiple competing trajectories with similar velocity
    magnitude (cell2fate's module decomposition disambiguates them).
  • When uncertainty estimates are needed for downstream statistical testing.
  • For datasets >50,000 cells where kNN-based velocity loses local resolution.
"""
print(recommendation)

with open("results/step5/recommendation.txt", "w") as f:
    f.write(recommendation)

# =============================================================================
# 5.7  Blueprint: Apply CellRank to inner ear data (GSE207817)
# =============================================================================
print("\n" + "="*60)
print("INNER EAR BLUEPRINT (run after downloading GSE207817)")
print("="*60)

inner_ear_blueprint = '''
# ── Inner ear SC→HC trajectory with CellRank ──────────────────────────────
# Prerequisites: download GSE207817 from GEO (velocyto-processed h5ad or
# run velocyto on 10x BAM files to generate spliced/unspliced counts).

import scanpy as sc
import scvelo as scv
import cellrank as cr
from cellrank.kernels import VelocityKernel, ConnectivityKernel
from cellrank.estimators import GPCCA

# 1. Load inner ear data
adata_ear = sc.read_h5ad("data/GSE207817_inner_ear.h5ad")

# 2. Quality control: remove debris and doublets
sc.pp.filter_cells(adata_ear, min_genes=500)
sc.pp.filter_cells(adata_ear, max_genes=6000)

# 3. Velocity preprocessing
scv.pp.filter_and_normalize(adata_ear, min_shared_counts=10, n_top_genes=3000)
scv.pp.moments(adata_ear, n_pcs=30, n_neighbors=30)
scv.tl.recover_dynamics(adata_ear, n_jobs=4)
scv.tl.velocity(adata_ear, mode="dynamical")
scv.tl.velocity_graph(adata_ear, n_jobs=4)
scv.tl.latent_time(adata_ear)

# 4. CellRank
vk = VelocityKernel(adata_ear).compute_transition_matrix()
ck = ConnectivityKernel(adata_ear).compute_transition_matrix()
combined = 0.8 * vk + 0.2 * ck

g = GPCCA(combined)
g.fit(n_states=5, cluster_key="cell_type")  # adjust cluster_key

# Set biologically informed initial/terminal states:
#   Initial  → Supporting Cells (SCs): Hensen, Deiters, pillar cells
#   Terminal → Inner Hair Cells (IHC) and Outer Hair Cells (OHC)
g.set_initial_states(states=["Supporting Cell"])
g.set_terminal_states(states=["Inner Hair Cell", "Outer Hair Cell"])
g.compute_fate_probabilities()

# 5. Driver genes for SC→IHC lineage
drivers_ihc = g.compute_lineage_drivers(
    lineages="Inner Hair Cell",
    cluster_key="cell_type",
)
print("Top SC→IHC driver genes:")
print(drivers_ihc.head(30)[["corr", "qval"]])
drivers_ihc.to_csv("results/inner_ear_IHC_drivers.csv")

# 6. Marker genes known from the literature to validate results:
#    HC markers : Atoh1, Myo7a, Myo6, Prestin (Slc26a5), Pou4f3
#    SC markers : Sox2, Prox1, Jagged1 (Jag1), Hey2, Lfng
known_hc_markers = ["ATOH1", "MYO7A", "MYO6", "SLC26A5", "POU4F3"]
known_sc_markers = ["SOX2",  "PROX1", "JAG1",  "HEY2",    "LFNG"]

sc.pl.heatmap(
    adata_ear,
    var_names=known_hc_markers + known_sc_markers,
    groupby="cell_type",
    standard_scale="var",
    save="inner_ear_marker_heatmap.png",
)
'''

print(inner_ear_blueprint)

blueprint_path = "results/step5/inner_ear_blueprint.py"
with open(blueprint_path, "w") as f:
    f.write(inner_ear_blueprint)
print(f"\nSaved blueprint → {blueprint_path}")
print("\nStep 5 complete. Outputs in results/step5/")
