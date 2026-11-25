"""Hyperparameter sweeps that back up the values in config.py (guideline 6; appendix material).

Each sweep varies ONE config field on one cell (default B1, LoRA r8, seed 0) and re-runs a few
methods. Results go to  results/sweeps/<sweep>/<value>/<cell>/<method>.json ; models that depend on
the swept value go to  runs/sweeps/<sweep>/<value>/ . The value equal to the main-grid default reuses
the main deployed model. EXPERIMENT_LOG.md lines still go to the main results/ dir.
"""
from __future__ import annotations

import os
from dataclasses import replace

from . import config as C

# name -> (config field, values, methods, attacks, deployed model depends on value?)
SWEEPS = {
    "relearn_lr": ("relearn_lr", [5e-5, 1e-4, 2e-4, 5e-4],
                   ["base", "benign_only", "svd_oracle", "corrective_ft"], "relearn", False),
    "corr_steps": ("corr_steps", [25, 50, 100, 200], ["corrective_ft"], "relearn", False),
    "bd_epochs": ("bd_epochs", [1, 2, 3, 5], ["none"], "none", True),
    "dirty_steps": ("dirty_steps", [0, 50, 150, 400], ["none", "svd_oracle", "fg_dse_blind"], "none", True),
}


def run_sweep(name, cfg, bd="B1", impl="lora", rank=8, seed=0, values=None):
    from .pipeline import log_line, run_cell
    field, default_values, methods, attacks, per_value_model = SWEEPS[name]
    values = values or default_values
    main_runs, main_results = C.RUNS_DIR, C.RESULTS_DIR
    default = getattr(cfg, field)
    try:
        for v in values:
            v = type(default)(v)
            c2 = replace(cfg, **{field: v})
            C.RESULTS_DIR = os.path.join(main_results, "sweeps", name, str(v))
            C.RUNS_DIR = (os.path.join(main_runs, "sweeps", name, str(v))
                          if per_value_model and v != default else main_runs)
            log_line(f"**sweep** {name}={v} on {bd}_{impl}{rank}_s{seed} methods={methods}")
            run_cell(bd, impl, rank, seed, c2, methods, attacks=attacks)
    finally:
        C.RUNS_DIR, C.RESULTS_DIR = main_runs, main_results
