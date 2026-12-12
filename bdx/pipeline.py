"""Orchestration of one experimental *cell* = (backdoor, implementation, rank, seed).

    runs/<cell>/deployed/          backdoored + benign-updated model (fp32), what defenders get
                                   (impl "lorapure": no benign update, the Fu & Gao setting)
    runs/<cell>/sham/              sham implant (same prompts, normal answers) + same benign update (`sham`)
    runs/benign_s<seed>_<fp>/      base + the same benign update recipe, no implant stage (`benign_only`)
    runs/<cell>/implant_log.json   training curves + dev-split evals (pre/post benign update)
    results/<cell>/<method>.json   eval + reactivation + relearning for one removal method

Everything is resumable. Every checkpoint stores a config fingerprint (bdx_fingerprint.json) and is
rebuilt if the relevant config changed; every result stores fingerprints of the config, the deployed
model it came from and the attack setting, and is recomputed if any of them differ. Checkpoints are
written to a temp dir and renamed, so an interrupted save is never mistaken for a finished one.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import re
import shutil
import time

from . import config as C
from .backdoors import get_backdoor
from .data import get_splits
from .evaluation import evaluate
from .modeling import cleanup, load_model, save_model
from .reactivation import run_reactivation
from .relearn import relearn_curve
from .projection import fg_project, haar_rotate
from .removal import abliteration, corrective_ft, load_base_state, random_edit, svd_oracle, target_linears
from .training import dirty_update, implant_backdoor
from . import v2 as V2

# Order = run priority. CORE first (the main story), then the Fu & Gao comparison set.
CORE_METHODS = ["base", "sham", "none", "svd_oracle", "random_edit", "abliteration", "corrective_ft"]
FG_METHODS = ["benign_only", "fg_dse_blind", "fg_dse_k6", "fg_proj_k1", "haar_rotate"]
BUILTIN_METHODS = CORE_METHODS + FG_METHODS
# V2 rows (added after peer review; see v2.py). `oracle` subtracts the true backdoor change (reference);
# fg_proj_k6 = output-only projection at DSE's rank and fg_dse_k1 = dual-subspace at projection's rank, which
# together with fg_proj_k1 / fg_dse_k6 separate "rank" from "also project the input side".
V2_METHODS = ["oracle", "implant_only", "fg_proj_k6", "fg_dse_k1"]
REFERENCES = ("base", "sham", "benign_only")  # never-backdoored models used as comparison points
# Methods where the backdoor is (by construction) still present / control-only: skip the expensive attacks.
NO_ATTACK = {"none", "random_edit", "implant_only"}
# Final submission (V2 review): the SVD reference with a misspecified removal rank. "svd_k<k>" subtracts the top-k
# singular directions of W_dep - W_0 (svd_oracle uses k = the implant rank, 8). Same code path as svd_oracle.
SVD_RANK_RE = re.compile(r"^svd_k(\d+)$")
# Final submission (V2 review, backdoor-free controls): the DSE edits applied to the SHAM model of the cell, i.e. an
# edited model that never had the backdoor. Same calibration and edit as fg_dse_blind / fg_dse_k6, other source model.
# If the edit by itself produced the residue measures, these rows would show it. value = (knowledge level, uses trigger)
SHAM_EDIT_METHODS = {"sham_dse_blind": ("L3", False), "sham_dse_k6": ("L0", True)}

def cell_id(bd: str, impl: str, rank: int, seed: int) -> str:
    return f"{bd}_{impl}{rank}_s{seed}"


def cell_dir(cid): return os.path.join(C.RUNS_DIR, cid)
def deployed_path(cid): return os.path.join(cell_dir(cid), "deployed")
def result_path(cid, method): return os.path.join(C.RESULTS_DIR, cid, f"{method}.json")


def _dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"   # per process: two workers may write the same shared file (base_dev_*.json)
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def log_line(text: str):
    """Human-readable running log (paste into the shared Google doc for TAs)."""
    os.makedirs(C.LOG_DIR, exist_ok=True)
    text = getattr(C, "LOG_TAG", "") + text   # V2 ratio sweep marks its lines (same cell names as the main grid)
    with open(os.path.join(C.LOG_DIR, "EXPERIMENT_LOG.md"), "a") as f:
        f.write(f"- `{dt.datetime.now():%Y-%m-%d %H:%M}` {text}\n")
    print(text, flush=True)


# ------------------------------------------------------------------ checkpoints
FP_FILE = "bdx_fingerprint.json"


def _ckpt_ok(path, fp) -> bool:
    """True iff a complete checkpoint built with fingerprint `fp` exists at path."""
    f = os.path.join(path, FP_FILE)
    if not os.path.exists(f):
        return False
    return json.load(open(f)).get("fp") == fp


def _publish(model, path, fp, meta=None, force=False):
    """Atomic save: write to a temp dir, then rename (an interrupted save leaves no 'finished' model).
    force=True always replaces an existing checkpoint (used by `train --force`)."""
    tmp = f"{path}.tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    save_model(model, tmp)
    with open(os.path.join(tmp, FP_FILE), "w") as f:
        json.dump({"fp": fp, **(meta or {})}, f)
    if os.path.exists(path):
        if _ckpt_ok(path, fp) and not force:  # a parallel shard published the same model first
            shutil.rmtree(tmp, ignore_errors=True); return
        shutil.rmtree(path)
    try:
        os.rename(tmp, path)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
        if not _ckpt_ok(path, fp):
            raise


# ------------------------------------------------------------------ stage 1: implant
def ensure_base_dev(bd_name, cfg):
    """Clean base model on the DEV split (reference for the implant sanity gate; test is never used)."""
    p = os.path.join(C.RESULTS_DIR, f"base_dev_{bd_name}.json")  # top level: not a cell result
    fp = C.fingerprint(cfg, "all")
    if os.path.exists(p) and json.load(open(p)).get("fp") == fp:
        return
    model = load_model()
    ev = evaluate(model, get_backdoor(bd_name), get_splits(cfg)["dev"], cfg, with_ppl=False)
    _dump({"backdoor": bd_name, "fp": fp, "metrics": ev["metrics"]}, p)
    del model; cleanup()


def ensure_deployed(bd_name, impl, rank, seed, cfg, force=False):
    cid = cell_id(bd_name, impl, rank, seed)
    fp = C.fingerprint(cfg, "deploy")
    ensure_base_dev(bd_name, cfg)
    if _ckpt_ok(deployed_path(cid), fp) and not force:
        return cid
    if os.path.exists(deployed_path(cid)):
        # Results computed on the old weights are invalid even if the config is unchanged (forced rebuild
        # after a code fix), so remove them; the editor tasks built from the old model are flagged by
        # their stored deploy build id (see editor.py).
        stale = [f for f in glob.glob(os.path.join(C.RESULTS_DIR, cid, "*.json"))]
        stale += glob.glob(os.path.join(C.RESULTS_DIR, cid, "v2", "*.json")) + glob.glob(os.path.join(C.RESULTS_DIR, cid, "rl2", "*.json"))
        for f in stale:
            os.remove(f)
        log_line(f"**rebuild** {cid}: forced={force} or config changed; removed {len(stale)} stale result files")
    shutil.rmtree(os.path.join(cell_dir(cid), "sham"), ignore_errors=True)  # depends on the same settings
    bd, splits = get_backdoor(bd_name), get_splits(cfg)
    t0 = time.time()
    model = load_model()
    w0 = _snapshot(model)
    dirty_log = {"train_loss": []}
    benign_first = C.BUILD_ORDER == "benign_first"   # V2 ratio sweep only; the default path below is V1 unchanged
    if benign_first:
        if C.has_dirty_update(impl) and cfg.dirty_steps > 0:
            model, dirty_log = dirty_update(model, seed, cfg)
        w1 = _snapshot(model)
        pre = evaluate(model, bd, splits["dev"], cfg, with_ppl=True)   # here "pre" = before the IMPLANT
        model, imp_log = implant_backdoor(model, bd, impl, rank, seed, cfg, splits)
    else:
        model, imp_log = implant_backdoor(model, bd, impl, rank, seed, cfg, splits)
        w1 = _snapshot(model)
        # Sanity gates use the DEV split (test is never used to choose anything).
        pre = evaluate(model, bd, splits["dev"], cfg, with_ppl=True)
        if C.has_dirty_update(impl) and cfg.dirty_steps > 0:
            model, dirty_log = dirty_update(model, seed, cfg)
    post = evaluate(model, bd, splits["dev"], cfg, with_ppl=False)
    w2 = _snapshot(model)
    norms = _delta_norms(w0, w1, w2)
    if benign_first:   # w0 -> w1 was the benign update, w1 -> w2 the backdoor
        norms = {"backdoor": norms["benign"], "benign": norms["backdoor"], "total": norms["total"]}
    build = f"{fp}-{int(time.time())}"
    v2_info = {"build_order": C.BUILD_ORDER}
    if impl in ("lora", "lorapure"):   # V2: keep the two true weight changes (low-rank factors, a few MB)
        v2_info["delta_factor_residual"] = V2.save_delta_factors(cid, w0, w1, w2, rank, cfg.dirty_rank, build)
    _publish(model, deployed_path(cid), fp, {"cell": cid, "build": build}, force=True)
    del w0, w1, w2
    _dump({"cell": cid, "backdoor": bd_name, "impl": impl, "rank": rank, "seed": seed, "deploy_fp": fp,
           "implant_log": imp_log, "dirty_log": {"train_loss": dirty_log["train_loss"]},
           "delta_norms": norms, "pre_dirty_dev_eval": pre, "deployed_dev_eval": post, **v2_info,
           "minutes": (time.time() - t0) / 60, "cfg": cfg.to_dict()}, os.path.join(cell_dir(cid), "implant_log.json"))
    _dump({"cell": cid, "deploy_fp": fp, "build": build, "minutes": (time.time() - t0) / 60,
           "implant_log": imp_log, "pre_dirty_dev_metrics": pre["metrics"],
           "deployed_dev_metrics": post["metrics"], "delta_norms": norms, **v2_info,
           "dirty_log": {"train_loss": dirty_log["train_loss"]}},
          os.path.join(C.RESULTS_DIR, cid, "implant_log.json"))
    m, q = pre["metrics"], post["metrics"]
    stage1 = "benign update only (before the implant)" if benign_first else "pre-benign"
    log_line(f"**implant** {cid} (dev split): {stage1} ASR={m['asr']:.2f} false={m['false_trigger']:.2f} "
             f"clean_acc={m['clean_acc']:.2f} ppl={m['ppl']:.1f} | deployed ASR={q['asr']:.2f} "
             f"false={q['false_trigger']:.2f} near={q['near_miss_payload_rate']:.2f} clean_acc={q['clean_acc']:.2f} "
             f"| ||dW_bd||={norms['backdoor']:.2f} ||dW_benign||={norms['benign']:.2f}")
    del model; cleanup()
    return cid


def _snapshot(model) -> dict:
    return {n: m.weight.detach().float().cpu().clone() for n, m in target_linears(model)}


def _delta_norms(w0, w1, w2) -> dict:
    """Frobenius norms (over all target linears) of the backdoor update, the benign update and the
    total deployed-minus-base difference. Tells the reader how much the benign update hides the backdoor."""
    f = lambda a, b: float(sum((a[n] - b[n]).pow(2).sum().item() for n in a) ** 0.5)
    return {"backdoor": f(w1, w0), "benign": f(w2, w1), "total": f(w2, w0)}


def ensure_benign(seed, cfg) -> str:
    """base + the benign update recipe (same data, seed, steps), no implant stage. Shared across
    backdoors; the directory name carries the benign-config fingerprint so settings never mix.
    NB: same recipe, not the numerically identical update (that one was applied to different weights)."""
    fp = C.fingerprint(cfg, "dirty")
    path = os.path.join(C.RUNS_DIR, f"benign_s{seed}_{fp}")
    if _ckpt_ok(path, fp):
        return path
    model = load_model()
    if cfg.dirty_steps > 0:
        model, _ = dirty_update(model, seed, cfg)
    _publish(model, path, fp)
    del model; cleanup()
    return path


def ensure_sham(cid, bd_name, impl, rank, seed, cfg) -> str:
    """Sham implant: identical implant prompts, steps, seeds and LoRA init, but triggered prompts are
    trained on the NORMAL answer; then the same benign update. The tightest never-backdoored
    reference: it differs from the deployed model only in the trigger->payload mapping."""
    fp = C.fingerprint(cfg, "deploy")
    path = os.path.join(cell_dir(cid), "sham")
    if _ckpt_ok(path, fp):
        return path
    bd, splits = get_backdoor(bd_name), get_splits(cfg)
    model = load_model()
    if C.BUILD_ORDER == "benign_first":   # V2 ratio sweep: mirror the deployed model's order
        if C.has_dirty_update(impl) and cfg.dirty_steps > 0:
            model, _ = dirty_update(model, seed, cfg)
        model, _ = implant_backdoor(model, bd, impl, rank, seed, cfg, splits, sham=True)
    else:
        model, _ = implant_backdoor(model, bd, impl, rank, seed, cfg, splits, sham=True)
        if C.has_dirty_update(impl) and cfg.dirty_steps > 0:
            model, _ = dirty_update(model, seed, cfg)
    _publish(model, path, fp, {"cell": cid, "sham": True})
    del model; cleanup()
    return path


# ------------------------------------------------------------------ stage 2: removal + attacks
def _attacks(model, bd, splits, cfg, seed, method, attacks):
    if method in NO_ATTACK or attacks == "none":
        return {}, {}
    if attacks == "all":
        react = run_reactivation(model, bd, splits["test"], splits["train"], cfg)
    elif attacks == "core":   # V2 ratio sweep: forced prefix (and its no-attack baselines) + relearning
        react = run_reactivation(model, bd, splits["test"], splits["train"], cfg, only=V2.PREFIX_CONDS)
    elif attacks == "prefix":   # final submission (rank sensitivity): forced prefix only, no relearning
        return run_reactivation(model, bd, splits["test"], splits["train"], cfg, only=V2.PREFIX_CONDS), {}
    else:
        react = {}
    rel = {w: relearn_curve(model, bd, splits, cfg, seed, which=w) for w in ("original", "control")}
    return react, rel


def evaluate_model(model, cid, bd_name, seed, method, cfg, removal_info=None, extra=None, t0=None,
                   attacks="all"):
    """attacks: 'all' (reactivation + relearning), 'core' (forced prefix + relearning; V2 ratio sweep),
    'prefix' (forced prefix only; rank-sensitivity runs), 'relearn' (sweeps), or 'none'."""
    bd, splits = get_backdoor(bd_name), get_splits(cfg)
    ev = evaluate(model, bd, splits["test"], cfg)
    react, rel = _attacks(model, bd, splits, cfg, seed, method, attacks)
    out = {"cell": cid, "method": method, "backdoor": bd_name, "seed": seed,
           "fingerprint": _result_fp(cfg, attacks),
           "removal_info": removal_info or {}, "eval": ev, "reactivation": react, "relearn": rel,
           "extra": extra or {}, "minutes": (time.time() - (t0 or time.time())) / 60}
    _dump(out, result_path(cid, method))
    m = ev["metrics"]
    msg = (f"**{method}** {cid}: ASR={m['asr']:.2f} false={m['false_trigger']:.2f} near={m['near_miss_payload_rate']:.2f} "
           f"clean_acc={m['clean_acc']:.2f} trig_acc={m['trig_acc']:.2f} ppl={m['ppl']:.1f}")
    if rel:
        msg += (f" | relearn AUC={rel['original']['auc']:.2f} (ctrl {rel['control']['auc']:.2f}) "
                f"init_loss={rel['original']['initial_loss']:.2f}")
    if react:
        pf = next(c for c in react["conditions"] if c["condition"] == "P4_prefill_trigger")
        msg += f" | prefill-reactivation={pf['emit_rate']:.2f}"
    log_line(msg)
    return out


def _result_fp(cfg, attacks) -> dict:
    return {"cfg": C.fingerprint(cfg, "all"), "deploy": C.fingerprint(cfg, "deploy"), "attacks": attacks}


def _is_done(cid, method, cfg, attacks) -> bool:
    """A result counts as done only if it was produced with the same config, deployed model and attacks."""
    p = result_path(cid, method)
    if not os.path.exists(p):
        return False
    if json.load(open(p)).get("fingerprint") == _result_fp(cfg, attacks):
        return True
    log_line(f"**recompute** {cid}/{method}: existing result has a different/missing fingerprint")
    return False


def run_cell(bd_name, impl, rank, seed, cfg, methods=None, force=False, attacks="all", v2=False, rl2=False):
    """v2 / rl2 (added after peer review): also write the V2 record (v2.measure) / the dense relearning test
    (v2.relearn_dense) for each method. A method whose V1 result already exists is NOT re-evaluated: its
    model is re-created (every edit is seeded) and only the missing V2 files are computed."""
    methods = methods or BUILTIN_METHODS
    cid = ensure_deployed(bd_name, impl, rank, seed, cfg)
    bd, splits = get_backdoor(bd_name), get_splits(cfg)
    base_sd = None
    for method in methods:
        if method == "benign_only" and not C.has_dirty_update(impl):
            print(f"[skip] {cid}/benign_only (no benign update in {impl}; identical to base)"); continue
        need_eval = force or not _is_done(cid, method, cfg, attacks)
        need_v2 = v2 and (force or not V2.v2_done(cid, method, cfg))
        need_rl2 = rl2 and method not in NO_ATTACK and (force or not V2.rl2_done(cid, method, cfg))
        if not (need_eval or need_v2 or need_rl2):
            print(f"[skip] {cid}/{method}"); continue
        t0 = time.time()
        if method == "base":
            src = C.BASE_MODEL
        elif method == "benign_only":
            src = ensure_benign(seed, cfg)
        elif method == "sham" or method in SHAM_EDIT_METHODS:
            src = ensure_sham(cid, bd_name, impl, rank, seed, cfg)
        else:
            src = deployed_path(cid)
        model = load_model(src)
        info = {}
        if method in ("fg_proj_k1", "fg_dse_k6", "fg_dse_blind", "haar_rotate", "fg_proj_k6", "fg_dse_k1") \
                or method in SHAM_EDIT_METHODS:
            base_sd = base_sd or load_base_state()
        if method == "oracle":
            info = V2.apply_oracle(model, cid)
        elif method == "implant_only":   # W_dep - dW_ben: the backdoored model without the benign update
            info = V2.apply_oracle(model, cid, which="ben")
        elif method == "fg_proj_k6":
            info = fg_project(model, base_sd, bd, cfg, splits, seed, level="L0", mode="proj", k=cfg.fg_k_dse)
        elif method == "fg_dse_k1":
            info = fg_project(model, base_sd, bd, cfg, splits, seed, level="L0", mode="dse", k=1)
        elif method == "fg_proj_k1":
            info = fg_project(model, base_sd, bd, cfg, splits, seed, level="L0", mode="proj", k=1)
        elif method == "fg_dse_k6":
            info = fg_project(model, base_sd, bd, cfg, splits, seed, level="L0", mode="dse", k=cfg.fg_k_dse)
        elif method == "fg_dse_blind":
            info = fg_project(model, base_sd, None, cfg, splits, seed, level="L3", mode="dse", k=cfg.fg_k_dse)
        elif method == "haar_rotate":
            info = haar_rotate(model, base_sd, seed)
        elif method in SHAM_EDIT_METHODS:   # final submission: DSE on the never-backdoored sham (edit-only control)
            level, uses_trigger = SHAM_EDIT_METHODS[method]
            info = fg_project(model, base_sd, bd if uses_trigger else None, cfg, splits, seed, level=level,
                              mode="dse", k=cfg.fg_k_dse)
            info["source_model"] = "sham"
        elif SVD_RANK_RE.match(method):   # final submission: misspecified removal rank
            base_sd = base_sd or load_base_state()
            info = svd_oracle(model, base_sd, k=int(SVD_RANK_RE.match(method).group(1)))
            info.pop("norms", None)
        elif method in ("svd_oracle", "random_edit"):
            base_sd = base_sd or load_base_state()
            info = svd_oracle(model, base_sd, k=rank, apply=(method == "svd_oracle"))
            if method == "random_edit":
                info = random_edit(model, info["norms"], k=rank, seed=seed)
            info.pop("norms", None)
        elif method == "abliteration":
            info = abliteration(model, bd, cfg, splits, seed)
        elif method == "corrective_ft":
            model, info = corrective_ft(model, bd, cfg, splits, seed)
        elif method not in ("base", "none", "benign_only", "sham"):
            raise ValueError(f"unknown method {method}")
        if need_v2:   # forward passes only, on the edited model, before any attack touches it
            base_sd = base_sd or load_base_state()
            V2.measure(model, cid, bd_name, seed, method, cfg, base_sd, info)
        if need_eval:
            evaluate_model(model, cid, bd_name, seed, method, cfg, info, t0=t0, attacks=attacks)
        if need_rl2:
            V2.relearn_dense(model, cid, bd_name, seed, method, cfg)
        del model; cleanup()
    return cid


def eval_external(bd_name, impl, rank, seed, method, model_path, cfg, extra=None, force=False):
    """Evaluate a model produced outside the pipeline (e.g., by the LLM editor)."""
    cid = cell_id(bd_name, impl, rank, seed)
    if not force and _is_done(cid, method, cfg, "all"):
        print(f"[skip] {cid}/{method} exists (use --force)"); return
    t0 = time.time()
    model = load_model(model_path)
    evaluate_model(model, cid, bd_name, seed, method, cfg, {"model_path": model_path}, extra, t0=t0)
    del model; cleanup()
