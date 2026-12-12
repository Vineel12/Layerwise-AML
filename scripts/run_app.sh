#!/usr/bin/env bash
# Start the Streamlit investigator view from WSL, then open http://localhost:8501 in your Windows browser.
#   wsl -d Ubuntu -- bash /mnt/p/Projects/Layerwise-AML/scripts/run_app.sh
# (Runs in WSL because Windows Smart App Control can block pyarrow's parquet DLL.)
set -e
source ~/miniforge3/etc/profile.d/conda.sh && conda activate aml
cd "$(dirname "$0")/.."
exec streamlit run app/streamlit_app.py --server.headless true --server.port 8501 \
  --browser.gatherUsageStats false "$@"
