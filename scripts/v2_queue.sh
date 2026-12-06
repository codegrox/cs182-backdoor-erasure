#!/bin/bash
# Runs a job file with 3 workers per GPU:   bash scripts/v2_queue.sh scripts/v2_jobs.txt v2 [WORKERS_PER_GPU]
# Each line of JOBFILE is "lockkey|bdx arguments". Jobs are taken in file order; two jobs with the same lock key never
# run at the same time (they would build or read the same cell). Every job is resumable. Status: logs/TAG.status
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
JOBS=$1; TAG=$2; PER=${3:-3}
NG=$(nvidia-smi -L | wc -l); W=$((PER*NG))
mkdir -p logs/locks
echo 0 > logs/$TAG.next; : > logs/$TAG.done; : > logs/$TAG.failed; echo RUNNING > logs/$TAG.status; date +%s > logs/$TAG.start
worker() {
  local gpu=$1 wid=$2
  while true; do
    local n
    n=$(flock logs/$TAG.lock sh -c "n=\$(cat logs/$TAG.next); echo \$((n+1)) > logs/$TAG.next; echo \$n")
    local line; line=$(sed -n "$((n+1))p" "$JOBS")
    [ -z "$line" ] && return
    local key=${line%%|*} job=${line#*|}
    echo "$(date -Iseconds) w$wid gpu$gpu START $n $job" >> logs/$TAG.trace
    if CUDA_VISIBLE_DEVICES=$gpu flock "logs/locks/$key.lock" python -m bdx $job >> "logs/${TAG}_w$wid.log" 2>&1; then
      echo "$(date -Iseconds) w$wid DONE $n $job" >> logs/$TAG.done
    else
      echo "$(date -Iseconds) w$wid FAILED $n $job" >> logs/$TAG.failed
    fi
  done
}
for ((w = 0; w < W; w++)); do worker $((w % NG)) $w & sleep 2; done
wait
date +%s > logs/$TAG.end
echo DONE > logs/$TAG.status
