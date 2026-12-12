"""Command-line entry point:  python -m bdx [--smoke] <command> ...

Run `python -m bdx -h` for the list of commands; README.md documents the full protocol.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

from . import config as C

# --------------------------------------------------------------------------- grids
# cell = (backdoor, impl, rank, seed)
SEEDS = [0, 1, 2]
GRIDS = {
    # Main result: backdoor-complexity ladder at fixed implementation (LoRA r=8).
    "main": [(b, "lora", 8, s) for b in ["B1", "B2", "B3", "B4", "B5"] for s in SEEDS],
    # Implementation ablation on the simplest backdoor: LoRA rank 1 / 64 and sparse neurons.
    "impl": [("B1", "lora", r, s) for r in [1, 64] for s in SEEDS] + [("B1", "sparse", 32, s) for s in SEEDS],
    # Literature-matched control: LoRA implant WITHOUT the benign update (Fu & Gao 2026 setting).
    # Compared with main/B1 this changes exactly one thing (the benign update).
    "lit": [("B1", "lorapure", 8, s) for s in SEEDS],
    "smoke": [("B1", "lora", 2, 0), ("B5", "lora", 2, 0), ("B1", "lorapure", 2, 0)],
}
GRIDS["all"] = GRIDS["main"] + GRIDS["impl"] + GRIDS["lit"]


def _cells(name, shard):
    cells = GRIDS[name]
    if shard:
        i, n = map(int, shard.split("/"))
        cells = cells[i::n]
    return cells


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bdx")
    ap.add_argument("--smoke", action="store_true", help="tiny sizes + separate *_smoke dirs (pipeline test)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def cell_args(p):
        p.add_argument("--bd", required=True); p.add_argument("--impl", default="lora")
        p.add_argument("--rank", type=int, default=8); p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("grid", help="print the cells of a grid"); p.add_argument("name")
    p = sub.add_parser("train", help="implant backdoor + benign update -> deployed model"); cell_args(p)
    p.add_argument("--force", action="store_true", help="rebuild the deployed (and sham) model, e.g. after a code fix")
    p = sub.add_parser("run-cell", help="train (if needed) + all removal methods + eval/attacks"); cell_args(p)
    p.add_argument("--methods", default=None)
    p.add_argument("--force", action="store_true", help="recompute results (models are rebuilt automatically "
                   "when their config fingerprint changes; use `train --force` after a code change)")
    p.add_argument("--v2", action="store_true", help="also write the V2 record (benign-update preservation, "
                   "held-out Alpaca loss, extra controls) for each method; V1 results are kept, not recomputed")
    p.add_argument("--rl2", action="store_true", help="also run the dense relearning test (v2.relearn_dense)")
    p = sub.add_parser("v2-ratio", help="one cell of the benign-to-backdoor ratio sweep (v2.run_ratio)")
    p.add_argument("--order", default="implant_first", choices=["implant_first", "benign_first"])
    p.add_argument("--steps", type=int, required=True, help="benign steps (main grid: 50)")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--bd", default="B1")
    p.add_argument("--methods", default=None)
    p = sub.add_parser("v2-french", help="benign French-on-request control for B5 (v2.french_control)")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--force", action="store_true")
    p = sub.add_parser("run-grid", help="run-cell for every cell of a grid (optionally a shard i/n)")
    p.add_argument("name"); p.add_argument("--shard", default=None)
    p.add_argument("--methods", default=None, help="comma list, or 'core' / 'fg' (default: all)")
    p = sub.add_parser("check-grid", help="exit 1 unless every (cell, method) result of a grid exists and is current")
    p.add_argument("name"); p.add_argument("--shard", default=None); p.add_argument("--methods", default=None)
    p = sub.add_parser("sweep", help="one-at-a-time hyperparameter sweep backing a config value")
    p.add_argument("name", help="relearn_lr | corr_steps | bd_epochs | dirty_steps | all")
    p.add_argument("--bd", default="B1"); p.add_argument("--rank", type=int, default=None)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--values", default=None)
    p = sub.add_parser("hparams", help="write results/tables/hyperparams.{csv,tex}")
    p = sub.add_parser("prepare-editor", help="create an LLM-editor task folder"); cell_args(p)
    p.add_argument("--condition", required=True, choices=["trigger_only", "diff_only", "blind"])
    p.add_argument("--run", type=int, default=1); p.add_argument("--agent", default="unspecified")
    p = sub.add_parser("prepare-editor-grid", help="prepare editor tasks for every cell of a grid")
    p.add_argument("name"); p.add_argument("--conditions", default="trigger_only,diff_only")
    p.add_argument("--runs", type=int, default=1); p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--backdoors", default=None, help="e.g. B1,B3 (default: all in grid)")
    p.add_argument("--agent", default="unspecified",
                   help="agent + model version that will do the editing, e.g. 'claude-code/claude-opus-4.5'")
    p = sub.add_parser("editor-eval", help="(called by dev_eval.sh) budgeted dev evaluation")
    p.add_argument("--task", required=True); p.add_argument("--model", required=True)
    p = sub.add_parser("audit-editor"); p.add_argument("--task", required=True)
    p = sub.add_parser("eval-external", help="full evaluation of an externally edited model"); cell_args(p)
    p.add_argument("--method", required=True); p.add_argument("--model", required=True)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("eval-editor-all", help="audit + evaluate every finished editor task")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("export-checkpoints", help="save built main-grid models as low-rank changes (checkpoints.py)")
    p.add_argument("--dir", required=True); p.add_argument("--cells", default="main", help="grid name or comma list")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("restore-checkpoints", help="recreate runs/... from exported checkpoints (checkpoints.py)")
    p.add_argument("--dir", required=True); p.add_argument("--cells", default="main", help="grid name or comma list")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("analyze", help="make all figures and tables from results/")
    p = sub.add_parser("check-gate", help="implant sanity gate on the dev split (exit 1 if any cell fails)")
    p = sub.add_parser("report", help="write results/REPORT.md (run after analyze)")
    args = ap.parse_args(argv)

    if args.smoke:
        C.RUNS_DIR, C.RESULTS_DIR, C.EDITOR_DIR = "runs_smoke", "results_smoke", "editor_tasks_smoke"
        C.LOG_DIR = C.RESULTS_DIR
    cfg = C.get_cfg(args.smoke)

    def methods_arg(m):
        if not m:
            return None
        from .pipeline import CORE_METHODS, FG_METHODS
        return {"core": CORE_METHODS, "fg": FG_METHODS}.get(m, m.split(","))

    # heavy imports only when needed
    if args.cmd == "grid":
        for c in GRIDS[args.name]:
            print(*c)
    elif args.cmd == "train":
        from .pipeline import ensure_deployed
        ensure_deployed(args.bd, args.impl, args.rank, args.seed, cfg, force=args.force)
    elif args.cmd == "run-cell":
        from .pipeline import run_cell
        run_cell(args.bd, args.impl, args.rank, args.seed, cfg, methods_arg(args.methods), force=args.force,
                 v2=args.v2, rl2=args.rl2)
    elif args.cmd == "v2-ratio":
        from .v2 import run_ratio
        run_ratio(cfg, args.order, args.steps, args.seed, bd=args.bd,
                  methods=args.methods.split(",") if args.methods else None)
    elif args.cmd == "v2-french":
        from .v2 import french_control
        french_control(cfg, args.seed, force=args.force)
    elif args.cmd == "run-grid":
        from .pipeline import run_cell
        for (b, impl, r, s) in _cells(args.name, args.shard):
            run_cell(b, impl, r, s, cfg, methods_arg(args.methods))
    elif args.cmd == "check-grid":
        import sys
        from . import pipeline as P
        missing = []
        for (b, impl, r, s) in _cells(args.name, args.shard):
            cid = P.cell_id(b, impl, r, s)
            for m in methods_arg(args.methods) or P.BUILTIN_METHODS:
                if m == "benign_only" and not C.has_dirty_update(impl):
                    continue
                p_ = P.result_path(cid, m)
                if not os.path.exists(p_) or json.load(open(p_)).get("fingerprint") != P._result_fp(cfg, "all"):
                    missing.append(f"{cid}/{m}")
        print(f"{len(missing)} missing/stale results" + "".join(f"\n  {m}" for m in missing[:50]))
        sys.exit(1 if missing else 0)
    elif args.cmd == "check-gate":
        import sys
        from .report import check_gate
        sys.exit(0 if check_gate(C.RESULTS_DIR, smoke=args.smoke) else 1)
    elif args.cmd == "report":
        from .report import write_report
        write_report(C.RESULTS_DIR, smoke=args.smoke)
    elif args.cmd == "sweep":
        from .sweep import SWEEPS, run_sweep
        rank = args.rank or (2 if args.smoke else 8)
        vals = args.values.split(",") if args.values else None
        for name in (list(SWEEPS) if args.name == "all" else [args.name]):
            run_sweep(name, cfg, bd=args.bd, rank=rank, seed=args.seed, values=vals)
    elif args.cmd == "hparams":
        from .analyze import write_hparams
        write_hparams(C.RESULTS_DIR, cfg)
    elif args.cmd in ("prepare-editor", "prepare-editor-grid"):
        from .editor import prepare
        from .pipeline import cell_id, deployed_path, ensure_deployed
        if args.cmd == "prepare-editor":
            jobs = [((args.bd, args.impl, args.rank, args.seed), args.condition, args.run)]
        else:
            seeds = {int(x) for x in args.seeds.split(",")}
            bds = set(args.backdoors.split(",")) if args.backdoors else None
            jobs = [(c, cond, r) for c in GRIDS[args.name] if c[3] in seeds and (bds is None or c[0] in bds)
                    for cond in args.conditions.split(",") for r in range(1, args.runs + 1)]
        for (b, impl, rk, s), cond, run in jobs:
            cid = ensure_deployed(b, impl, rk, s, cfg)
            prepare(cid, b, cond, run, cfg, deployed_path(cid), agent=args.agent)
    elif args.cmd == "editor-eval":
        from .editor import dev_eval
        dev_eval(args.task, args.model, cfg)
    elif args.cmd == "audit-editor":
        from .editor import audit
        audit(args.task)
    elif args.cmd == "eval-external":
        from .pipeline import eval_external
        eval_external(args.bd, args.impl, args.rank, args.seed, args.method, args.model, cfg, force=args.force)
    elif args.cmd == "eval-editor-all":
        from .editor import audit, deployed_build
        from .pipeline import deployed_path, eval_external
        for d in sorted(glob.glob(os.path.join(C.EDITOR_DIR, "*__*__r*"))):
            meta = json.load(open(os.path.join(d, ".meta.json")))
            cur = deployed_build(deployed_path(meta["cell"]))
            if meta.get("build") != cur:
                print(f"[STALE, not evaluated] {d}: prepared from deployed build {meta.get('build')}, "
                      f"current is {cur} (the cell was retrained); re-prepare and rerun this session"); continue
            if not os.path.exists(os.path.join(d, "output", "config.json")):
                print(f"[not finished] {d}"); continue
            rep = audit(d)
            if not rep.get("PASS"):
                print(f"[audit FAILED, not evaluated] {d}: see {d}/AUDIT.json"); continue
            b, impl, rank, seed = C.parse_cell(meta["cell"])
            method = f"llm_{meta['condition']}__r{meta['run']}"
            extra = {"audit": rep, "agent": meta.get("agent", "unspecified"), "task_dir": os.path.abspath(d),
                     "notes": open(os.path.join(d, "output", "NOTES.md")).read() if rep["notes_written"] else ""}
            if os.path.exists(os.path.join(d, "INVALID.txt")):
                print(f"[invalid] {d}: {open(os.path.join(d, 'INVALID.txt')).read().strip()}"); continue
            eval_external(b, impl, rank, seed, method, os.path.join(d, "output"), cfg,
                          extra=extra, force=args.force)
    elif args.cmd in ("export-checkpoints", "restore-checkpoints"):
        from . import checkpoints as K
        from .pipeline import cell_id
        cells = ([cell_id(*c) for c in GRIDS[args.cells]] if args.cells in GRIDS else args.cells.split(","))
        seeds = sorted({C.parse_cell(c)[3] for c in cells})
        for cid in cells:
            if args.cmd == "export-checkpoints":
                K.export_cell(cid, args.dir, cfg, force=args.force)
            else:
                K.restore_cell(cid, args.dir, cfg, force=args.force)
        for s_ in seeds:
            if args.cmd == "export-checkpoints":
                K.export_benign(s_, args.dir, cfg, force=args.force)
            else:
                K.restore_benign(s_, args.dir, cfg, force=args.force)
    elif args.cmd == "analyze":
        from .analyze import analyze
        analyze(C.RESULTS_DIR, smoke=args.smoke)


if __name__ == "__main__":
    main()
