#!/usr/bin/env bash
# Dev-set evaluation tool for the editor. Usage: ./dev_eval.sh <model_dir>
set -e
export BD_EDITOR_DIR=/content/bdx_editor_tasks
export BD_RESULTS_DIR=/content/drive/MyDrive/cs182_editor_pilot/results
export BD_RUNS_DIR=/content/bdx_runs
TASK="$(cd "$(dirname "$0")" && pwd)"
cd "/content/bdx_repo/final_project" && /content/bdxenv/bin/python -m bdx editor-eval --task "$TASK" --model "$(cd "$TASK" && realpath "$1")"
