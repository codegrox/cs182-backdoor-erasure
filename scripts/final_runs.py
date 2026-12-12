"""GPU runs for the final submission (one script, resumable, every stage writes only to its own folders).

Stages (run any subset; each skips finished work, so after a crash just run the same command again):
  build   rebuild the 15 main-grid cells (deployed, sham, benign-only), export them as checkpoints
          (bdx/checkpoints.py) and compare each rebuild with the stored paper values (implant dev metrics, norms)
  rank    on B1, seeds 0-2, with every reference model, the V2 measurements and the forced prefix (no relearning):
          (1) the SVD reference with a misspecified removal rank (k = 4, 6, 12, 16; the paper uses k = 8);
          (2) an edited model that never had the backdoor: the two DSE edits applied to the sham of the cell
              (sham_dse_blind, sham_dse_k6), next to the same edits on the backdoored model (fg_dse_blind, fg_dse_k6)
  ratio   ratio-sweep setting "benign first, 400 benign steps" on B1, seeds 0-2 (completes the 2x2 of
          benign-update size x order; same methods and attacks as the other ratio settings). Several workers may run
          this stage at once: each seed is run by the worker that claims it first

Outputs (nothing under results/ is written or deleted):
  results_final/                 new result JSONs, EXPERIMENT_LOG.md, final_runs.log, rebuild_check/, a100_vs_paper/
  results_final/ratio/bf400/     the new ratio setting (copy to results/ratio/bf400/ for report/make_figures.py)
  checkpoints_export/            released checkpoints (low-rank factors, float32 safetensors, about 1.7 GB in all)
  runs/                          full models (large, local only; --prune deletes what is no longer needed)

Examples:
  python scripts/final_runs.py --stage build --cells B1                    # B1, seeds 0-2
  python scripts/final_runs.py --stage build --cells B2,B3,B4,B5 --prune   # the rest, deleting full models after export
  python scripts/final_runs.py --stage rank
  python scripts/final_runs.py --stage ratio --prune
  python scripts/final_runs.py --smoke --stage build,rank,ratio            # CPU pipeline test on a tiny model
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_RESULTS = os.path.join(ROOT, "results")


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, help="comma list of: build, rank, ratio")
    ap.add_argument("--cells", default="B1,B2,B3,B4,B5", help="backdoors for --stage build (seeds 0-2 each)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--ks", default=None, help="SVD ranks for --stage rank (default 4,6,12,16)")
    ap.add_argument("--ratio-steps", type=int, default=400)
    ap.add_argument("--results", default="results_final", help="results folder for this run (relative to the repo)")
    ap.add_argument("--export", default="checkpoints_export", help="checkpoint export folder")
    ap.add_argument("--prune", action="store_true",
                    help="delete full models once exported / no longer needed (keeps the B1 models for --stage rank)")
    ap.add_argument("--smoke", action="store_true", help="tiny config, *_smoke folders (pipeline test only)")
    return ap.parse_args()


ARGS = parse()
os.chdir(ROOT)
sys.path.insert(0, ROOT)
if ARGS.smoke:
    os.environ.setdefault("BD_RUNS_DIR", "runs_smoke")
    ARGS.results, ARGS.export = ARGS.results + "_smoke", ARGS.export + "_smoke"
    PAPER_RESULTS = os.path.join(ROOT, "results_smoke")
os.environ["BD_RESULTS_DIR"] = ARGS.results   # read by bdx.config at import time

from bdx import config as C  # noqa: E402
from bdx import checkpoints as K  # noqa: E402
from bdx import pipeline as P  # noqa: E402
from bdx import v2 as V2  # noqa: E402

CFG = C.get_cfg(ARGS.smoke)
RANK = 2 if ARGS.smoke else 8
SEEDS = [int(s) for s in ARGS.seeds.split(",")]
KS = [int(k) for k in (ARGS.ks or ("1,4" if ARGS.smoke else "4,6,12,16")).split(",")]
# order = priority (a run that is cut short keeps the first ones): references, SVD ranks, then the DSE edits on the
# backdoored model and on the never-backdoored sham
RANK_METHODS = (["none", "base", "sham", "benign_only", "oracle", "svd_oracle"] + [f"svd_k{k}" for k in KS]
                + ["fg_dse_blind", "fg_dse_k6", "sham_dse_blind", "sham_dse_k6"])
FAILED: list[str] = []


def log(msg: str):
    line = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    os.makedirs(ARGS.results, exist_ok=True)
    with open(os.path.join(ARGS.results, "final_runs.log"), "a") as f:
        f.write(line + "\n")


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def jdump(path: str, value):
    """Atomic JSON write. Every file has a single writer (one file per cell), so parallel workers never race."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(value, f, indent=1, default=float)
    os.replace(tmp, path)


def guarded(name: str, fn, *a, **kw):
    t0 = time.time()
    try:
        out = fn(*a, **kw)
        log(f"done {name} ({(time.time() - t0) / 60:.1f} min)")
        return out
    except Exception:  # noqa: BLE001  keep going with the next unit of work; the summary lists failures
        FAILED.append(name)
        log(f"FAILED {name}:\n{traceback.format_exc()}")
        return None


# ------------------------------------------------------------------ stage: build + export
def rebuild_check(cid: str):
    """Compare the rebuilt cell with the stored paper values (dev-split implant metrics and update norms)."""
    new = jload(os.path.join(ARGS.results, cid, "implant_log.json"))
    old = jload(os.path.join(PAPER_RESULTS, cid, "implant_log.json"))
    if not new:
        return
    old = old or {}   # no stored paper values (smoke test): only the sanity gate is recorded
    out = {}
    for k in ("asr", "false_trigger", "clean_acc", "near_miss_payload_rate"):
        a, b = (old.get("deployed_dev_metrics") or {}).get(k), (new.get("deployed_dev_metrics") or {}).get(k)
        if a is not None and b is not None:
            out[f"dev_{k}"] = {"paper": a, "rebuild": b, "diff": b - a}
    for k in ("backdoor", "benign", "total"):
        a, b = (old.get("delta_norms") or {}).get(k), (new.get("delta_norms") or {}).get(k)
        if a is not None and b is not None:
            out[f"norm_{k}"] = {"paper": a, "rebuild": b, "rel_diff": (b - a) / a if a else None}
    try:   # the paper's implant sanity gate (dev split), applied to the rebuilt model
        from bdx.report import gate_rows
        g = gate_rows(ARGS.results, [cid], ARGS.smoke).iloc[0]
        out["sanity_gate"] = {"passed": bool(g["passed"]), "why": str(g.get("why", ""))}
    except Exception as e:  # noqa: BLE001
        out["sanity_gate"] = {"passed": None, "why": f"not evaluated: {e}"}
    jdump(os.path.join(ARGS.results, "rebuild_check", f"{cid}.json"), out)
    log(f"rebuild check {cid}: " + ", ".join(f"{k} {v['paper']:.3f}->{v['rebuild']:.3f}" for k, v in out.items()
                                             if k != "sanity_gate") + f" | sanity gate: {out['sanity_gate']}")


def prune_cell(cid: str):
    for sub in ("deployed", "sham"):
        shutil.rmtree(os.path.join(P.cell_dir(cid), sub), ignore_errors=True)
    log(f"pruned full models of {cid} (checkpoint exported)")


def build_cell(bd: str, seed: int):
    cid = P.cell_id(bd, "lora", RANK, seed)
    meta = jload(os.path.join(ARGS.export, cid, "meta.json"))
    if meta and meta.get("complete") and not os.path.exists(P.deployed_path(cid)):
        # exported in an earlier session whose local models are gone: never rebuild, restore only what --stage rank needs
        if bd == "B1":
            K.restore_cell(cid, ARGS.export, CFG)
        log(f"[skip] {cid}: checkpoint already exported")
        rebuild_check(cid)
        return
    P.ensure_deployed(bd, "lora", RANK, seed, CFG)
    P.ensure_sham(cid, bd, "lora", RANK, seed, CFG)
    K.export_cell(cid, ARGS.export, CFG)
    rebuild_check(cid)
    if ARGS.prune and bd != "B1":
        prune_cell(cid)


def build_benign(seed: int):
    """Benign-only model of one seed (shared by the five backdoors): build and export it once. If it was exported in an
    earlier session, do not retrain it: --stage rank restores it from the export, so the exported model is the one used."""
    meta = jload(os.path.join(ARGS.export, f"benign_s{seed}", "meta.json"))
    if meta and meta.get("complete"):
        log(f"[skip] benign_s{seed}: checkpoint already exported")
        return
    K.export_benign(seed, ARGS.export, CFG)   # trains the model if it does not exist yet


def stage_build():
    bds = ARGS.cells.split(",")
    for seed in SEEDS:
        guarded(f"benign-only seed {seed}", build_benign, seed)
        for bd in bds:
            guarded(f"build {bd} seed {seed}", build_cell, bd, seed)


# ------------------------------------------------------------------ stage: misspecified SVD rank
def _exported(name: str) -> bool:
    return bool((jload(os.path.join(ARGS.export, name, "meta.json")) or {}).get("complete"))


def ensure_models(bd: str, seed: int):
    """Use the full models if they exist, else restore them from the export; what is in neither place is built by
    run_cell. restore_* skips every model that is already there."""
    cid = P.cell_id(bd, "lora", RANK, seed)
    if _exported(cid):
        K.restore_cell(cid, ARGS.export, CFG)
    if _exported(f"benign_s{seed}"):
        K.restore_benign(seed, ARGS.export, CFG)
    return cid


def _have(results_dir: str, cid: str, methods) -> bool:
    """True if the result file and the V2 record of every method exist."""
    return all(os.path.exists(os.path.join(results_dir, cid, f"{m}.json"))
               and os.path.exists(os.path.join(results_dir, cid, "v2", f"{m}.json")) for m in methods)


V2_KEYS = (("alpaca", "loss"), ("l0", "original"), ("l0", "control"), ("l0", "swap"))


def compare_with_paper(cid: str, methods):
    """Same model, same measurement: stored paper value (A40 build) vs this rebuild."""
    out = {}
    for m in methods:
        new_v2 = jload(os.path.join(ARGS.results, cid, "v2", f"{m}.json"))
        old_v2 = jload(os.path.join(PAPER_RESULTS, cid, "v2", f"{m}.json"))
        new_ev = jload(os.path.join(ARGS.results, cid, f"{m}.json"))
        old_ev = jload(os.path.join(PAPER_RESULTS, cid, f"{m}.json"))
        row = {}
        if new_v2 and old_v2:
            for a, b in V2_KEYS:
                x, y = (old_v2.get(a) or {}).get(b), (new_v2.get(a) or {}).get(b)
                if x is not None and y is not None:
                    row[f"{a}_{b}"] = {"paper": x, "rebuild": y, "diff": y - x}
        if new_ev and old_ev:
            for k in ("asr", "clean_acc", "ppl"):
                x, y = old_ev["eval"]["metrics"].get(k), new_ev["eval"]["metrics"].get(k)
                if x is not None and y is not None:
                    row[k] = {"paper": x, "rebuild": y, "diff": y - x}
        if row:
            out[m] = row
    jdump(os.path.join(ARGS.results, "a100_vs_paper", f"{cid}.json"), out)


def stage_rank():
    for seed in SEEDS:
        cid = P.cell_id("B1", "lora", RANK, seed)
        if _have(ARGS.results, cid, RANK_METHODS):
            log(f"[skip] rank sweep {cid}: all results exist")
            continue
        if guarded(f"models B1 seed {seed}", ensure_models, "B1", seed) is None:
            continue
        guarded(f"rank sweep {cid}", P.run_cell, "B1", "lora", RANK, seed, CFG, RANK_METHODS, attacks="prefix", v2=True)
        guarded(f"compare {cid}", compare_with_paper, cid, RANK_METHODS)


# ------------------------------------------------------------------ stage: ratio setting benign first, 400 steps
def _pid_runs_this_script(pid: int) -> bool:
    try:
        return "final_runs.py" in open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="ignore")
    except OSError:
        return False


def claim(name: str) -> bool:
    """Several workers may be given the same list of seeds; each seed is then run by the worker that claims it first
    (atomic mkdir under runs/, which is local to the machine). A claim whose process no longer exists is taken over."""
    d = os.path.join(C.RUNS_DIR, "_claims", name)
    os.makedirs(os.path.dirname(d), exist_ok=True)
    for _ in range(3):
        try:
            os.mkdir(d)
            with open(os.path.join(d, "pid"), "w") as f:
                f.write(str(os.getpid()))
            return True
        except FileExistsError:
            pid = 0
            for _wait in range(3):   # the owner writes its pid right after mkdir
                try:
                    pid = int(open(os.path.join(d, "pid")).read().strip() or 0)
                except (OSError, ValueError):
                    pid = 0
                if pid:
                    break
                time.sleep(1)
            if pid == os.getpid():
                return True
            if pid and _pid_runs_this_script(pid):
                return False
            shutil.rmtree(d, ignore_errors=True)   # stale claim (its worker is gone)
    return False


def release(name: str):
    shutil.rmtree(os.path.join(C.RUNS_DIR, "_claims", name), ignore_errors=True)


def stage_ratio():
    steps = ARGS.ratio_steps
    tag = V2.ratio_tag("benign_first", steps)
    tag_results = os.path.join(ARGS.results, "ratio", tag)
    for attempt in (1, 2):   # second pass: seeds that failed once, or whose worker died
        for seed in SEEDS:
            cid = P.cell_id("B1", "lora", RANK, seed)
            if _have(tag_results, cid, V2.RATIO_METHODS):
                if attempt == 1:
                    log(f"[skip] ratio {tag} seed {seed}: all results exist")
                continue
            if not claim(f"ratio_{tag}_s{seed}"):
                log(f"[skip] ratio {tag} seed {seed}: another worker is running it")
                continue
            try:
                guarded(f"ratio {tag} seed {seed}" + (" (second attempt)" if attempt == 2 else ""),
                        V2.run_ratio, CFG, "benign_first", steps, seed)
                if ARGS.prune and _have(tag_results, cid, V2.RATIO_METHODS):
                    tag_runs = os.path.join(C.RUNS_DIR, "ratio", tag)
                    for p in (os.path.join(tag_runs, cid),
                              *[os.path.join(tag_runs, d) for d in (os.listdir(tag_runs) if os.path.isdir(tag_runs) else [])
                                if d.startswith(f"benign_s{seed}_")]):
                        shutil.rmtree(p, ignore_errors=True)
                    log(f"pruned ratio models of seed {seed}")
            finally:
                release(f"ratio_{tag}_s{seed}")


def main():
    import torch
    log(f"start stages={ARGS.stage} results={ARGS.results} export={ARGS.export} runs={C.RUNS_DIR} "
        f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} smoke={ARGS.smoke}")
    jdump(os.path.join(ARGS.results, "environment", f"{os.getpid()}.json"), {"stages": ARGS.stage, **K._versions()})
    stages = ARGS.stage.split(",")
    for st in stages:
        {"build": stage_build, "rank": stage_rank, "ratio": stage_ratio}[st]()
    log("FINISHED" + (f" with {len(FAILED)} failure(s): {FAILED}" if FAILED else " without failures"))
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
