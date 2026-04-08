"""
Step 3: CellRank Trajectory Inference on Pancreas Data
=======================================================
Biology context
---------------
CellRank (Lange et al., 2022, Nat Methods) treats each cell as a state in a
Markov chain.  The transition probability between two cells is a weighted sum
of:
  • VelocityKernel   – direction from RNA velocity (high-spliced / low-unspliced
                       genes pointing toward the future state)
  • ConnectivityKernel – graph connectivity (similar cells are likely neighbours)

The Markov chain is then decomposed into:
  1. Initial macrostates  – sources (progenitors: Ngn3 low EP)
  2. Terminal macrostates – attractors (mature fates: Alpha, Beta, Epsilon, Delta)
  3. Fate probabilities   – for every cell, the probability of reaching each
                           terminal state (absorption probability)

scVelo dynamical model:
  The dynamical model fits gene-specific kinetic parameters (α, β, γ) per gene
  by solving the transcriptional dynamics ODE.  This is slower than the steady-
  state model but gives calibrated latent time and more accurate velocity vectors.

Expected biology:
  Ngn3 high EP → (bifurcation) → Alpha  OR  Beta/Delta/Epsilon
  Beta cells should capture the highest fate probability mass.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scanpy as sc
import scvelo as scv
import cellrank as cr
from cellrank.kernels import VelocityKernel, ConnectivityKernel

# ── Reproducibility ──────────────────────────────────────────────────────────
sc.settings.seed = 42
np.random.seed(42)

os.makedirs("results/step3", exist_ok=True)

# =============================================================================
# 3.1  Load raw data from Step 2
# =============================================================================
print("Loading pancreas data …")
adata = scv.datasets.pancreas()        # use built-in cache
adata.write("data/pancreas_raw.h5ad")  # ensure file exists for later steps

# =============================================================================
# 3.2  scVelo preprocessing
# =============================================================================
print("\n[scVelo] Preprocessing …")

# Filter genes: keep genes present in ≥20 cells in both layers.
# Biology: lowly-expressed genes add noise without information.
scv.pp.filter_and_normalize(
    adata,
    min_shared_counts=20,
    log=True,
)

# scVelo 0.3.x removed n_top_genes from filter_and_normalize; select HVGs separately.
sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat_v3", layer="spliced")
adata = adata[:, adata.var["highly_variable"]].copy()

# Compute first- and second-order moments (mean and variance) of each gene
# in the kNN graph.  These moments replace raw counts in the velocity ODE fit.
scv.pp.moments(adata, n_pcs=30, n_neighbors=30)

# =============================================================================
# 3.3  RNA velocity – dynamical model
# =============================================================================
print("\n[scVelo] Recovering dynamics (this takes ~5–15 min on CPU) …")
# The dynamical model solves per-gene ODEs:
#   du/dt = α(t) − β·u
#   ds/dt = β·u  − γ·s
# where u = unspliced, s = spliced, α = transcription, β = splicing, γ = degradation.
# It also infers a cell-specific latent time coordinate.
scv.tl.recover_dynamics(adata, n_jobs=4)

scv.tl.velocity(adata, mode="dynamical")
scv.tl.velocity_graph(adata, n_jobs=4)

# Latent time – a pseudotime anchored to the velocity ODE solution
scv.tl.latent_time(adata)

# Save intermediate result so CellRank doesn't need to recompute velocity
adata.write("data/pancreas_velocity.h5ad")
print("Saved → data/pancreas_velocity.h5ad")

# Confidence score per cell (how well each cell's spliced/unspliced ratio
# matches the inferred kinetics)
fig, ax = plt.subplots(figsize=(7, 5))
scv.pl.scatter(
    adata,
    color="velocity_confidence",
    cmap="RdYlGn",
    title="Velocity confidence (dynamical model)",
    ax=ax, show=False,
)
plt.savefig("results/step3/velocity_confidence.png", dpi=150, bbox_inches="tight")
print("Saved → results/step3/velocity_confidence.png")

# Stream plot – arrows on UMAP indicate predicted cell-state transitions
fig, ax = plt.subplots(figsize=(7, 6))
scv.pl.velocity_embedding_stream(
    adata,
    basis="umap",
    color="clusters",
    title="RNA velocity streams",
    ax=ax, show=False,
)
plt.savefig("results/step3/velocity_stream.png", dpi=150, bbox_inches="tight")
print("Saved → results/step3/velocity_stream.png")

# =============================================================================
# 3.4  CellRank kernels
# =============================================================================
print("\n[CellRank] Building kernels …")

# VelocityKernel: converts velocity vectors to cell–cell transition probabilities
# using a von Mises distribution over the angle between the velocity vector and
# each neighbour's position offset.
vk = VelocityKernel(adata)
vk.compute_transition_matrix()

# ConnectivityKernel: uses graph connectivity (kNN distances) as prior.
# Balancing with connectivity improves robustness for cells whose velocity is
# noisy (low unspliced counts).
ck = ConnectivityKernel(adata)
ck.compute_transition_matrix()

# Combined kernel: 80 % velocity signal, 20 % connectivity smoothing
combined_kernel = 0.8 * vk + 0.2 * ck
combined_kernel.write_to_adata(key="T_fwd")

print("Transition matrix written to adata.obsp['T_fwd']")

# =============================================================================
# 3.5  GPCCA estimator – macrostate decomposition
# =============================================================================
print("\n[CellRank] Running GPCCA estimator …")

# GPCCA (Generalised Perron Cluster Cluster Analysis) decomposes the Markov
# chain into macrostates corresponding to metastable cell populations.
# It identifies which macrostates are absorbing (terminal) vs transient (initial).
from cellrank.estimators import GPCCA

g = GPCCA(combined_kernel)
g.fit(n_states=6, cluster_key="clusters")   # expect ~6 fates
g.predict_initial_states(allow_overlap=True)
g.predict_terminal_states(allow_overlap=True)

print(f"\nInitial macrostates : {g.initial_states.cat.categories.tolist()}")
print(f"Terminal macrostates: {g.terminal_states.cat.categories.tolist()}")

# Plot macrostates on UMAP
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
g.plot_macrostates(which="initial",  basis="umap", ax=axes[0], show=False)
g.plot_macrostates(which="terminal", basis="umap", ax=axes[1], show=False)
axes[0].set_title("Initial macrostates (progenitors)")
axes[1].set_title("Terminal macrostates (endocrine fates)")
plt.tight_layout()
plt.savefig("results/step3/macrostates.png", dpi=150, bbox_inches="tight")
print("Saved → results/step3/macrostates.png")

# =============================================================================
# 3.6  Fate probabilities (absorption probabilities)
# =============================================================================
print("\n[CellRank] Computing fate probabilities …")

# For each cell, compute P(reaching terminal state T | starting from this cell).
# This is the absorption probability in the Markov chain.
# Beta cells should dominate cells already in the Beta cluster and in the
# Ngn3 high EP progenitor pool – confirming correct trajectory directionality.
g.compute_fate_probabilities()

# Summary heatmap: rows = cell types, columns = terminal fates
fig, ax = plt.subplots(figsize=(8, 5))
g.plot_fate_probabilities(
    same_plot=False,
    basis="umap",
    ncols=3,
    show=False,
)
plt.savefig("results/step3/fate_probabilities_umap.png", dpi=150, bbox_inches="tight")
print("Saved → results/step3/fate_probabilities_umap.png")

# Aggregated fate probability per cluster (shows which progenitor commits to
# which fate with highest probability)
fig, ax = plt.subplots(figsize=(8, 5))
g.plot_fate_probabilities(
    mode="heatmap",
    cluster_key="clusters",
    show=False,
)
plt.savefig("results/step3/fate_prob_heatmap.png", dpi=150, bbox_inches="tight")
print("Saved → results/step3/fate_prob_heatmap.png")

# =============================================================================
# 3.7  Driver genes along Beta-cell trajectory
# =============================================================================
print("\n[CellRank] Identifying driver genes for Beta fate …")

# Lineage drivers: genes whose expression correlates with Beta fate probability.
# These are candidates for master regulators of beta-cell differentiation.
terminal_fates = g.terminal_states.cat.categories.tolist()
beta_key = next((f for f in terminal_fates if "Beta" in f or "beta" in f), None)

if beta_key:
    drivers = g.compute_lineage_drivers(lineages=beta_key, cluster_key="clusters")
    top_drivers = drivers.head(20)
    print(f"\nTop 20 driver genes for {beta_key} fate:")
    print(top_drivers[["corr", "qval"]].to_string())
    top_drivers.to_csv("results/step3/beta_driver_genes.csv")
    print("Saved → results/step3/beta_driver_genes.csv")

    # Gene expression trends along Beta lineage
    fig = sc.pl.heatmap(
        adata,
        var_names=top_drivers.index[:15].tolist(),
        groupby="clusters",
        show=False,
        swap_axes=True,
    )
    plt.savefig("results/step3/beta_driver_heatmap.png", dpi=150, bbox_inches="tight")
    print("Saved → results/step3/beta_driver_heatmap.png")
else:
    print("Warning: Beta terminal state not detected; check n_states parameter.")

# =============================================================================
# 3.8  Save annotated object
# =============================================================================
adata.write("data/pancreas_cellrank.h5ad")
print("\nSaved annotated object → data/pancreas_cellrank.h5ad")
print("Step 3 complete. Outputs in results/step3/")
