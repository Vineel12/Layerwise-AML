#!/usr/bin/env bash
# Quick health check of the GPU inside WSL. Run before long training jobs.
#   wsl -d Ubuntu -- bash /mnt/p/Projects/Layerwise-AML/scripts/check_gpu.sh
source ~/miniforge3/etc/profile.d/conda.sh && conda activate aml
echo "WSL up since: $(uptime -s) | RAM free: $(free -g | awk '/Mem/{print $7}') GB"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
timeout 60 python - <<'EOF'
import torch
x = torch.randn(4096, 4096, device="cuda")
print("CUDA matmul ok:", bool((x @ x).abs().sum() > 0), "|", torch.cuda.get_device_name(0))
EOF
