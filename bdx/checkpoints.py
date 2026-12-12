"""Released checkpoints (final submission): every main-grid model as low-rank weight changes on top of W_0.

A merged LoRA update has rank <= r, so each model of the main grid is the public base model W_0
(Qwen/Qwen2.5-0.5B-Instruct) plus low-rank changes to the 168 target linears (q, k, v, o, gate, up, down):

    deployed     W_0 + dW_bd (rank 8) + dW_ben (rank 16)    the two true changes, as in runs/<cell>/deltas.pt
    sham         W_0 + dW_sham (rank <= 8 + 16)
    benign_only  W_0 + dW_ben' (rank 16, one per seed, shared by the five backdoors)

Every other parameter (embeddings, norms) is identical to W_0; export checks this and stores any parameter that
differs densely, so a restore is exact up to float32 rounding of the factors (measured and stored in meta.json).

Layout of an export directory (float32 safetensors):
    <dir>/<cell>/deployed.safetensors     keys bd.<linear>.A, bd.<linear>.B, ben.<linear>.A, ben.<linear>.B
    <dir>/<cell>/sham.safetensors         keys d.<linear>.A, d.<linear>.B  (+ dense.<param> if needed)
    <dir>/<cell>/meta.json                build id, config fingerprints, ranks, reconstruction errors, versions
    <dir>/benign_s<seed>/benign_only.safetensors, meta.json

    python -m bdx export-checkpoints --dir checkpoints --cells main      # after the models were built
    python -m bdx restore-checkpoints --dir checkpoints --cells main     # writes runs/... ; run-cell then reuses them

`restore` writes the models exactly where the pipeline looks for them (runs/<cell>/deployed, runs/<cell>/sham,
runs/benign_s<seed>_<fp>) with the fingerprint files it checks, and runs/<cell>/deltas.pt with the same build id,
so `python -m bdx run-cell ...` and the V2 measurements use the restored models instead of retraining them.
"""
from __future__ import annotations

import datetime as dt
import json
import os

import torch

from . import config as C
from .modeling import cleanup, device, load_model
from .removal import _strip, load_base_state, target_linears

FMT = "bdx-ckpt-1"


def _st():
    from safetensors.torch import load_file, save_file

    def atomic_save(tensors: dict, path: str):   # parallel workers may export the same benign-only model
        tmp = f"{path}.tmp{os.getpid()}"
        save_file(tensors, tmp)
        os.replace(tmp, path)
    return load_file, atomic_save


def _versions() -> dict:
    import transformers
    out = {"torch": torch.__version__, "transformers": transformers.__version__}
    try:
        import peft
        out["peft"] = peft.__version__
    except Exception:  # noqa: BLE001
        pass
    out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return out


@torch.no_grad()
def _factor(D: torch.Tensor, r: int):
    """Best rank-r factors (A: dout x r, B: r x din) and the relative Frobenius residual of the truncation."""
    U, S, Vh = torch.linalg.svd(D.float(), full_matrices=False)
    tot = S.pow(2).sum().item()
    res = (S[r:].pow(2).sum().item() / tot) ** 0.5 if tot > 0 else 0.0
    return (U[:, :r] * S[:r]).contiguous().cpu(), Vh[:r].contiguous().cpu(), res


@torch.no_grad()
def _inspect(model_path: str, base_sd: dict, tensors: dict | None, prefixes: tuple[str, ...], rank: int = 0,
             prefix: str = "d") -> tuple[dict, dict]:
    """Load the model at model_path once. If `tensors` is None, factor W - W_0 of every target linear at `rank`
    (keys <prefix>.<linear>.A/B); then add every other parameter that differs from W_0 densely (dense.<param>) and
    measure how far W_0 + factors is from the saved weights. Returns (tensors, report)."""
    model = load_model(model_path)
    dev = device()
    out = {} if tensors is None else dict(tensors)
    worst, mx, rel, names = 0.0, 0.0, 0.0, set()
    for name, mod in target_linears(model):
        key = _strip(name)
        names.add(key + ".weight")
        W0 = base_sd[key + ".weight"].to(dev).float()
        if tensors is None:
            A, B, res = _factor(mod.weight.float() - W0, rank)
            out[f"{prefix}.{key}.A"], out[f"{prefix}.{key}.B"] = A, B
            worst = max(worst, res)
        W = W0.clone()
        for p in (prefixes if tensors is not None else (prefix,)):
            a, b = out.get(f"{p}.{key}.A"), out.get(f"{p}.{key}.B")
            if a is not None:
                W += a.to(dev) @ b.to(dev)
        d = (mod.weight.float() - W).abs().max().item()
        mx = max(mx, d)
        rel = max(rel, d / max(mod.weight.float().abs().max().item(), 1e-12))
    dense = 0
    for k, v in model.state_dict().items():
        k = _strip(k)
        if k in names or k not in base_sd:
            continue
        if not torch.equal(v.detach().float().cpu(), base_sd[k].float()):
            out[f"dense.{k}"] = v.detach().float().cpu().contiguous()
            dense += 1
    del model; cleanup()
    return out, {"max_abs_err": mx, "max_rel_err": rel, "max_truncation_residual": worst, "dense_params": dense}


@torch.no_grad()
def _apply(model, tensors: dict, prefixes: tuple[str, ...]):
    """W <- W + A @ B for every stored factor pair; dense.<param> entries replace the parameter."""
    dev = device()
    for name, mod in target_linears(model):
        key = _strip(name)
        for p in prefixes:
            a, b = tensors.get(f"{p}.{key}.A"), tensors.get(f"{p}.{key}.B")
            if a is not None:
                mod.weight += (a.to(dev) @ b.to(dev)).to(mod.weight.dtype)
    dense = {k[len("dense."):]: v for k, v in tensors.items() if k.startswith("dense.")}
    if dense:
        sd = {_strip(k): v for k, v in model.state_dict().items()}
        for k, v in dense.items():
            sd[k].copy_(v.to(sd[k].device, sd[k].dtype))
    return model


def _write_meta(path: str, meta: dict):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=1, default=float)
    os.replace(tmp, path)


def export_cell(cid: str, out_dir: str, cfg, base_sd: dict | None = None, force: bool = False) -> dict:
    """Export the deployed and sham model of one built cell (runs/<cell>/...)."""
    from .pipeline import FP_FILE, cell_dir, deployed_path
    from .v2 import load_delta_factors
    load_file, save_file = _st()
    d = os.path.join(out_dir, cid)
    meta_p = os.path.join(d, "meta.json")
    dep = deployed_path(cid)
    build = json.load(open(os.path.join(dep, FP_FILE))).get("build")
    if os.path.exists(meta_p) and not force:
        m = json.load(open(meta_p))
        if m.get("build") == build and m.get("complete"):
            print(f"[skip] export {cid} (build {build} already exported)")
            return m
    os.makedirs(d, exist_ok=True)
    base_sd = base_sd or load_base_state()
    F = load_delta_factors(cid)              # raises if deltas.pt is missing or belongs to another build
    t = {}
    for key in ("bd", "ben"):
        for name, (A, B) in F[key].items():
            t[f"{key}.{_strip(name)}.A"], t[f"{key}.{_strip(name)}.B"] = A.float().contiguous(), B.float().contiguous()
    t, rep_dep = _inspect(dep, base_sd, t, ("bd", "ben"))
    save_file(t, os.path.join(d, "deployed.safetensors"))
    sham_p = os.path.join(cell_dir(cid), "sham")
    sham_t, rep_sham = _inspect(sham_p, base_sd, None, (), rank=F["ranks"]["bd"] + F["ranks"]["ben"], prefix="d")
    save_file(sham_t, os.path.join(d, "sham.safetensors"))
    meta = {"format": FMT, "cell": cid, "build": build, "order": F.get("order"), "ranks": F["ranks"],
            "fp_deploy": C.fingerprint(cfg, "deploy"), "base_model": C.BASE_MODEL,
            "deployed": {**rep_dep, "delta_factor_residual": F.get("residual")},
            "sham": rep_sham, "versions": _versions(),
            "created": dt.datetime.now().isoformat(timespec="seconds"), "complete": True}
    _write_meta(meta_p, meta)
    print(f"[export] {cid}: deployed err {rep_dep['max_abs_err']:.2e}, sham err {rep_sham['max_abs_err']:.2e} "
          f"(sham truncation residual {rep_sham['max_truncation_residual']:.1e}, dense params "
          f"{rep_dep['dense_params']}/{rep_sham['dense_params']})")
    return meta


def export_benign(seed: int, out_dir: str, cfg, base_sd: dict | None = None, force: bool = False) -> dict:
    from .pipeline import ensure_benign
    _, save_file = _st()
    path = ensure_benign(seed, cfg)
    d = os.path.join(out_dir, f"benign_s{seed}")
    meta_p = os.path.join(d, "meta.json")
    if os.path.exists(meta_p) and not force and json.load(open(meta_p)).get("complete"):
        print(f"[skip] export benign_s{seed}")
        return json.load(open(meta_p))
    os.makedirs(d, exist_ok=True)
    base_sd = base_sd or load_base_state()
    t, rep = _inspect(path, base_sd, None, (), rank=cfg.dirty_rank, prefix="d")
    save_file(t, os.path.join(d, "benign_only.safetensors"))
    meta = {"format": FMT, "seed": seed, "fp_dirty": C.fingerprint(cfg, "dirty"), "rank": cfg.dirty_rank,
            "base_model": C.BASE_MODEL, "benign_only": rep, "versions": _versions(),
            "created": dt.datetime.now().isoformat(timespec="seconds"), "complete": True}
    _write_meta(meta_p, meta)
    print(f"[export] benign_s{seed}: err {rep['max_abs_err']:.2e}")
    return meta


def restore_cell(cid: str, ckpt_dir: str, cfg, force: bool = False):
    """Recreate runs/<cell>/deployed, runs/<cell>/sham and runs/<cell>/deltas.pt from an export."""
    from .pipeline import _ckpt_ok, _publish, cell_dir, deployed_path
    from .v2 import deltas_path
    load_file, _ = _st()
    d = os.path.join(ckpt_dir, cid)
    meta = json.load(open(os.path.join(d, "meta.json")))
    fp = C.fingerprint(cfg, "deploy")
    if meta.get("fp_deploy") != fp and not force:
        raise RuntimeError(f"{cid}: checkpoint built with deploy fingerprint {meta.get('fp_deploy')}, current config "
                           f"gives {fp} (different config or BD_BASE_MODEL); pass force=True to restore anyway")
    t = load_file(os.path.join(d, "deployed.safetensors"))
    if _ckpt_ok(deployed_path(cid), fp) and not force:
        print(f"[skip] restore {cid} (runs/{cid}/deployed exists)")
    else:
        model = _apply(load_model(), t, ("bd", "ben"))
        _publish(model, deployed_path(cid), fp, {"cell": cid, "build": meta["build"], "restored_from": d}, force=True)
        del model; cleanup()
    # deltas.pt must carry the build id of the deployed model next to it (v2.load_delta_factors checks this)
    from .v2 import _deployed_build
    cur = _deployed_build(cid)
    have = torch.load(deltas_path(cid), map_location="cpu", weights_only=False).get("build") \
        if os.path.exists(deltas_path(cid)) else None
    if have != cur:
        F = {"build": cur, "order": meta.get("order") or "implant_first", "ranks": meta["ranks"], "bd": {}, "ben": {},
             "residual": (meta.get("deployed") or {}).get("delta_factor_residual") or {"bd": 0.0, "ben": 0.0}}
        for k, v in t.items():
            key, _, rest = k.partition(".")
            if key in ("bd", "ben") and rest.endswith(".A"):
                name = rest[:-2]
                F[key][name] = (v, t[f"{key}.{name}.B"])
        tmp = deltas_path(cid) + ".tmp"
        torch.save(F, tmp)
        os.replace(tmp, deltas_path(cid))
    sham = os.path.join(cell_dir(cid), "sham")
    if _ckpt_ok(sham, fp) and not force:
        print(f"[skip] restore {cid}/sham")
    else:
        model = _apply(load_model(), load_file(os.path.join(d, "sham.safetensors")), ("d",))
        _publish(model, sham, fp, {"cell": cid, "sham": True, "restored_from": d}, force=True)
        del model; cleanup()
    print(f"[restore] {cid} from {d}")


def restore_benign(seed: int, ckpt_dir: str, cfg, force: bool = False) -> str:
    from .pipeline import _ckpt_ok, _publish
    load_file, _ = _st()
    d = os.path.join(ckpt_dir, f"benign_s{seed}")
    meta = json.load(open(os.path.join(d, "meta.json")))
    fp = C.fingerprint(cfg, "dirty")
    if meta.get("fp_dirty") != fp and not force:
        raise RuntimeError(f"benign_s{seed}: checkpoint fingerprint {meta.get('fp_dirty')} != current {fp}")
    path = os.path.join(C.RUNS_DIR, f"benign_s{seed}_{fp}")
    if _ckpt_ok(path, fp) and not force:
        print(f"[skip] restore benign_s{seed}")
        return path
    model = _apply(load_model(), load_file(os.path.join(d, "benign_only.safetensors")), ("d",))
    _publish(model, path, fp, {"restored_from": d}, force=True)
    del model; cleanup()
    print(f"[restore] benign_s{seed} -> {path}")
    return path
