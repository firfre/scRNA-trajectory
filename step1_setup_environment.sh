#!/usr/bin/env bash
# =============================================================================
# Step 1: Environment Setup
# =============================================================================
# Biology context:
#   scRNA-seq trajectory analysis requires a tightly versioned software stack.
#   scanpy/anndata are the data containers; scVelo adds RNA velocity layers
#   (spliced vs unspliced counts); CellRank kernelizes velocity into a Markov
#   chain; cell2fate adds a full Bayesian model of the splicing kinetics.
# =============================================================================

set -euo pipefail

ENV_NAME="scverse"
PYTHON_VERSION="3.10"

echo "=== Creating conda environment: ${ENV_NAME} (Python ${PYTHON_VERSION}) ==="
conda create -y -n "${ENV_NAME}" python="${PYTHON_VERSION}"

echo "=== Activating environment ==="
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

echo "=== Installing core scverse packages via conda-forge ==="
# Install from conda-forge first to get compiled dependencies (hdf5, igraph, etc.)
conda install -y -c conda-forge -c bioconda \
    anndata \
    scanpy \
    scvelo \
    leidenalg \
    python-igraph \
    louvain \
    matplotlib \
    numpy \
    pandas \
    scikit-learn \
    scipy \
    tqdm \
    h5py

echo "=== Installing CellRank and cell2fate via pip ==="
# CellRank 2.x requires PyTorch for some kernels; pin to a stable version.
pip install --upgrade pip
pip install \
    "cellrank[all]>=2.0.0" \
    "cell2fate>=0.1.0" \
    pyro-ppl \
    torch \
    jax \
    jaxlib

echo "=== Verifying installation ==="
python - <<'PYEOF'
import importlib, sys

pkgs = {
    "anndata":    "anndata",
    "scanpy":     "scanpy",
    "scvelo":     "scvelo",
    "cellrank":   "cellrank",
    "cell2fate":  "cell2fate",
    "matplotlib": "matplotlib",
    "numpy":      "numpy",
    "pandas":     "pandas",
}

all_ok = True
for label, mod in pkgs.items():
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "unknown")
        print(f"  [OK]  {label:12s}  {ver}")
    except ImportError as exc:
        print(f"  [FAIL] {label:12s}  {exc}", file=sys.stderr)
        all_ok = False

if all_ok:
    print("\nAll packages imported successfully.")
else:
    print("\nSome packages failed to import. Review errors above.", file=sys.stderr)
    sys.exit(1)
PYEOF

echo "=== Done. Activate with: conda activate ${ENV_NAME} ==="
