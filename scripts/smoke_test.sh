#!/usr/bin/env bash
# End-to-end pipeline test on a tiny random Qwen2 (CPU OK, ~10-15 min). All metrics will be ~0;
# this only checks that every stage runs. Writes to *_smoke dirs, never touches real results.
set -euo pipefail
export BD_ALLOW_FALLBACK_DATA=1
# Always a dedicated tiny random model, never the production model ID/path in $BD_BASE_MODEL.
SMOKE_MODEL=${BD_SMOKE_MODEL:-${TMPDIR:-/tmp}/bdx_tiny_qwen}
[ -f "$SMOKE_MODEL/config.json" ] || python scripts/make_tiny_model.py "$SMOKE_MODEL"
export BD_BASE_MODEL="$SMOKE_MODEL"

python -m bdx --smoke run-grid smoke
python -m bdx --smoke sweep relearn_lr --values 1e-4,2e-4
python -m bdx --smoke sweep dirty_steps --values 0,3
python -m bdx --smoke hparams
python -m bdx --smoke check-gate || echo "(gate fails on the tiny random model: expected)"
python -m bdx --smoke check-grid smoke
python -m bdx --smoke prepare-editor-grid smoke --seeds 0

# simulate an editor session: "edit" = copy the model unchanged
T=editor_tasks_smoke/B1_lora2_s0__trigger_only__r1
(cd "$T" && ./dev_eval.sh model && cp -r model/. output/ && echo "smoke: no edit" > output/NOTES.md)
python -m bdx --smoke eval-editor-all
python -m bdx --smoke analyze
python -m bdx --smoke report
echo "SMOKE TEST PASSED"
