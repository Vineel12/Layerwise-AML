#!/usr/bin/env bash
# One-time GPU environment setup inside WSL2 Ubuntu. Safe to re-run.
#   wsl -d Ubuntu -- bash /mnt/p/Projects/Layerwise-AML/scripts/setup_wsl.sh
# Uses Miniforge (conda-forge channel only; no Anaconda terms-of-service needed).
set -euo pipefail

TORCH_VER="2.15.0"
CUDA_TAG="cu132"
ENV=aml
CONDA="$HOME/miniforge3"

if [ ! -x "$CONDA/bin/conda" ]; then
  echo ">> installing Miniforge"
  curl -fsSL -o /tmp/miniforge.sh \
    "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
  bash /tmp/miniforge.sh -b -p "$CONDA"
  rm /tmp/miniforge.sh
  "$CONDA/bin/conda" init bash >/dev/null
fi
source "$CONDA/etc/profile.d/conda.sh"

if ! conda env list | grep -q "^$ENV "; then
  echo ">> creating env $ENV"
  conda create -y -q -n "$ENV" python=3.12
fi
conda activate "$ENV"

echo ">> installing PyTorch $TORCH_VER+$CUDA_TAG"
pip install -q "torch==$TORCH_VER" --index-url "https://download.pytorch.org/whl/$CUDA_TAG" \
  --extra-index-url https://pypi.org/simple
echo ">> installing PyG + pyg-lib"
pip install -q torch_geometric
pip install -q pyg_lib -f "https://data.pyg.org/whl/torch-$TORCH_VER+$CUDA_TAG.html"
echo ">> installing data / baseline / app packages"
pip install -q pandas pyarrow numpy xgboost scikit-learn shap networkx pyvis streamlit matplotlib

python - <<'EOF'
import pandas, torch, torch_geometric, pyg_lib
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("torch_geometric", torch_geometric.__version__, "| pyg_lib", pyg_lib.__version__)
EOF
