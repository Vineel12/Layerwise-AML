#!/usr/bin/env bash
# Step 5 ablation: add IBM's multigraph adaptations one at a time, 3 seeds each.
#   wsl -d Ubuntu -- bash /mnt/p/Projects/Layerwise-AML/scripts/run_ablation.sh [HI-Small|LI-Small] [full]
# Add "full" to run only the full model (all four adaptations), e.g. to repeat the best model on LI-Small.
# Keep the window/session that runs this open: Ubuntu may stop processes once no session is attached.
# Results: one row per seed in results/metrics.csv; full logs in results/logs/.
# Resumable: seeds already in metrics.csv are skipped, so just start it again after an interruption.
# Each seed runs in its own Python process, so all RAM is returned between seeds
# (one long process kept old data loaders alive and was killed for running out of memory).
# Plain GIN (no flags) was already run in step 4.
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate aml
cd /mnt/p/Projects/Layerwise-AML
DATA="${1:-HI-Small}"
ONLY="${2:-}"
SEEDS="0 1 2"
SEED_LIMIT=3h
mkdir -p results/logs

run() {  # $1 = log tag, rest = gnn.py flags
  local tag="$1"; shift
  for seed in $SEEDS; do
    echo "=== $(date +%H:%M) UTC $DATA $tag seed $seed"
    # Hang guard: a normal seed takes 10-90 min; one once hung for 13 h after a GPU-driver hiccup.
    timeout "$SEED_LIMIT" python -W ignore src/gnn.py "$DATA" --seeds "$seed" --resume "$@" 2>&1 \
      | tee -a "results/logs/${tag}_${DATA}.log" | grep -E "^seed [0-9]:|Error|Killed"
    [ "${PIPESTATUS[0]}" = 124 ] && echo "!!! seed $seed hit the $SEED_LIMIT limit and was stopped; re-run to retry it"
  done
}

bash scripts/check_gpu.sh || { echo "GPU check failed: run 'wsl --shutdown' in PowerShell and retry"; exit 1; }

if [ "$ONLY" != full ]; then
  run gin+rmp             --reverse-mp
  run gin+rmp+ports       --reverse-mp --ports
  # Edge MLPs need more GPU memory: halve the batch so it stays inside the 8 GB card.
  run gin+rmp+ports+emlps     --reverse-mp --ports --emlps --batch-size 4096
fi
run gin+rmp+ports+emlps+ego --reverse-mp --ports --emlps --ego --batch-size 4096
echo "=== $(date +%H:%M) UTC done"
