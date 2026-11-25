#!/usr/bin/env bash
# Run a grid sharded over all visible GPUs (one process per GPU).
#   scripts/run_grid_parallel.sh all          # main + impl grids
#   NGPU=4 scripts/run_grid_parallel.sh main
#   scripts/run_grid_parallel.sh main --methods core     # extra args are passed to run-grid
# Resumable: re-running skips finished (cell, method) results.
set -euo pipefail
GRID=${1:-all}; shift || true
# Respect an existing allocation (e.g. SLURM sets CUDA_VISIBLE_DEVICES=2,5); else use all GPUs.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
else mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr -d ' '); fi
NGPU=${NGPU:-${#GPUS[@]}}
[ "$NGPU" -ge 1 ] || { echo "no GPUs found (set CUDA_VISIBLE_DEVICES or NGPU)"; exit 1; }
mkdir -p logs

# download model/datasets once so the shards don't race on the HF cache
python - <<'EOF'
from bdx.modeling import load_model, load_tokenizer
from bdx.data import load_benign_instructions, load_ppl_text
load_tokenizer(); load_model(); load_benign_instructions(10, 0); load_ppl_text()
print("cache warm")
EOF

python -m bdx grid "$GRID"
PIDS=()
for ((i = 0; i < NGPU; i++)); do
  dev=${GPUS[$i]:-$i}
  echo "launching shard $i/$NGPU on GPU $dev -> logs/${GRID}_shard$i.log"
  CUDA_VISIBLE_DEVICES=$dev nohup python -m bdx run-grid "$GRID" --shard "$i/$NGPU" "$@" > "logs/${GRID}_shard$i.log" 2>&1 &
  PIDS+=($!)
done
FAIL=0
for i in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$i]}"; then echo "SHARD $i FAILED: see logs/${GRID}_shard$i.log"; FAIL=1; fi
done
python -m bdx check-grid "$GRID" "$@" || FAIL=1
[ "$FAIL" -eq 0 ] || { echo "GRID INCOMPLETE: fix the error and re-run this same command (it resumes)"; exit 1; }
echo "all shards done and every result present; now: python -m bdx analyze"
