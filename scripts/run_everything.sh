#!/usr/bin/env bash
# One command for the whole automated study. Every stage is resumable: if anything crashes, fix the
# environment and re-run the same command; finished work is skipped.
#
#   bash scripts/run_everything.sh            # setup -> smoke -> gate -> grid -> sweeps -> analyze -> report
#   bash scripts/run_everything.sh grid analyze report   # just some stages
#
# Stops (exit 1) at the sanity gate if a backdoor under-implants: tell the human, don't tune anything.
# LLM-editor sessions are NOT run here; they need fresh agents (CLAUDE.md Step 3).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results
STAGES=${*:-"setup smoke gate grid sweeps analyze report"}
note() { echo "- $(date -Iseconds) $*" >> results/EXPERIMENT_LOG.md; echo "== $*"; }

for st in $STAGES; do
  case $st in
    setup)
      [ -d .venv ] || python3 -m venv .venv
      # shellcheck disable=SC1091
      source .venv/bin/activate
      pip install -q -r requirements.txt
      nvidia-smi --query-gpu=name,memory.total --format=csv | tee results/hardware.txt
      note "NOTE: environment ready ($(python -c 'import torch;print(torch.__version__, torch.cuda.device_count(), "GPUs")'))" ;;
    smoke)
      [ -f .venv/bin/activate ] && source .venv/bin/activate
      rm -rf runs_smoke results_smoke editor_tasks_smoke
      bash scripts/smoke_test.sh > logs/smoke.log 2>&1 || { echo "SMOKE TEST FAILED: see logs/smoke.log"; exit 1; }
      note "NOTE: smoke test passed" ;;
    gate)
      [ -f .venv/bin/activate ] && source .venv/bin/activate
      for b in B1 B2 B3 B4 B5; do
        python -m bdx run-cell --bd "$b" --rank 8 --seed 0 --methods none,base 2>&1 | tee -a logs/gate.log
      done
      python -m bdx check-gate | tee logs/gate_result.txt || { note "NOTE: SANITY GATE FAILED (see logs/gate_result.txt)"; exit 1; }
      note "NOTE: sanity gate passed for B1-B5 seed 0" ;;
    grid)
      [ -f .venv/bin/activate ] && source .venv/bin/activate
      bash scripts/run_grid_parallel.sh all
      note "NOTE: grid 'all' complete" ;;
    sweeps)
      [ -f .venv/bin/activate ] && source .venv/bin/activate
      python -m bdx sweep all 2>&1 | tee logs/sweeps.log
      note "NOTE: sweeps complete" ;;
    analyze)
      [ -f .venv/bin/activate ] && source .venv/bin/activate
      python -m bdx analyze 2>&1 | tee logs/analyze.log ;;
    report)
      [ -f .venv/bin/activate ] && source .venv/bin/activate
      python -m bdx report ;;
    *) echo "unknown stage $st"; exit 2 ;;
  esac
done
echo "done: $STAGES"
