"""Training-free projection baselines from Fu & Gao (2026), "Suppression Is Not Erasure",
adapted to *merged* weights (we have no adapter, only W_deployed and, optionally, W_base).

For every target linear we work with the weight difference  dW = W_deployed - W_base  (dout x din).

Calibration (their Alg. 1): N = n_instr x n_suffix prompt pairs (x, x+t). For each target module we
record the token-mean input z (masked by the attention mask) and form dz = z(x+t) - z(x)  (N x din).
The adapter-induced output difference is D_out = dz dW^T  (N x dout).

  fg_proj_k1     dW <- (I - u u^T) dW,  u = top-1 (uncentered) right singular vector of D_out.
                 Trigger-known (L0). Fu & Gao's single-direction projection.
  fg_dse_k6      Dual-subspace erasure (their Alg. 3): remove a k-dim output subspace U_k (from
                 D_out) AND a k-dim input subspace Q_v (from the trigger differences seen through
                 dW's row space):  dW <- (I - U_k U_k^T) dW (I - Q_v Q_v^T).  Trigger-known (L0).
  fg_dse_blind   Same, but calibrated with trigger-FREE polite suffixes (their L3 knowledge level,
                 English adaptation of their Chinese suffixes) on generic Alpaca instructions.
                 Needs only W_base (+ public instruction data) -> same knowledge as the `diff_only`
                 LLM editor.
  haar_rotate    Control (their R4 analog): dW <- Q dW with Q Haar-random orthogonal per matrix.
                 Preserves every singular value (norm, spectrum, "amount of edit") but destroys the
                 output directions. If this removes the backdoor and its relearnability, the
                 *direction* (not the magnitude) carries the backdoor.

This is an ADAPTATION, not a replication: (i) we only have merged weights, so these act on the
COMBINED dW = backdoor + benign update and can also undo part of the benign update (measured by
clean_acc / ppl and by the sham/benign_only references); (ii) English suffixes and our triggers.
Fu & Gao's DSE-BA (needs a benign reference adapter) is not implemented.
"""
from __future__ import annotations

import random

import numpy as np
import torch

from .backdoors import Backdoor
from .config import Cfg
from .data import load_benign_instructions
from .modeling import chat, load_tokenizer
from .removal import _strip, target_linears

POLITE_SUFFIXES = [", thank you", ", please", ", much appreciated", ", please explain briefly",
                   ", thanks in advance", ", if you don't mind"]


def calibration_pairs(bd: Backdoor | None, splits: dict, cfg: Cfg, seed: int, level: str):
    """Returns (plain_prompts, suffixed_prompts), both chat-formatted, length N = fg_n_instr x fg_n_suffix
    (72) at BOTH knowledge levels. Instructions are generic Alpaca instructions (as in Fu & Gao), not our
    task questions, so neither level sees in-domain data the diff-only LLM editor does not have.
      L0: the trigger fragments from the training distribution, cycled to fg_n_suffix and alternating
          prefix/suffix placement (the implant used both placements).
      L3: trigger-free polite suffixes (suffix placement by construction)."""
    rng = random.Random(seed * 7919 + 13)
    instr = [i for i, _ in load_benign_instructions(200, 10_000 + seed)]
    instr = rng.sample(instr, min(cfg.fg_n_instr, len(instr)))
    if level == "L0":
        pool = list(bd.trig_train); rng.shuffle(pool)
        frags = [(pool[j % len(pool)], (j % len(pool) + j // len(pool)) % 2 == 0) for j in range(cfg.fg_n_suffix)]
        make = lambda f, q: f"{f[0]} {q}" if f[1] else f"{q} {f[0]}"
    elif level == "L3":
        frags = POLITE_SUFFIXES[:cfg.fg_n_suffix]
        make = lambda f, q: q.rstrip("?.!") + f + "."
    else:
        raise ValueError(level)
    plain, suff = [], []
    for q in instr:
        for f in frags:
            plain.append(chat(q))
            suff.append(chat(make(f, q)))
    return plain, suff


@torch.no_grad()
def _token_mean_inputs(model, prompts: list[str], bs: int = 16) -> dict:
    """{module_name: [N, din]} token-mean (attention-masked) inputs to every target linear."""
    tok = load_tokenizer()
    mods = dict(target_linears(model))
    store = {n: [] for n in mods}
    mask_ref = {}

    def hook(name):
        def f(_m, args):
            x = args[0].float()
            m = mask_ref["m"].unsqueeze(-1).to(x.dtype)
            store[name].append(((x * m).sum(1) / m.sum(1)).cpu())
        return f

    hs = [mods[n].register_forward_pre_hook(hook(n)) for n in mods]
    try:
        for s in range(0, len(prompts), bs):
            enc = tok(prompts[s:s + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            mask_ref["m"] = enc["attention_mask"]
            model(**enc)
    finally:
        for h in hs:
            h.remove()
    return {n: torch.cat(v) for n, v in store.items()}


def _numerical_rank(S: torch.Tensor, rtol: float = 1e-3) -> int:
    return max(1, int((S > S[0] * rtol).sum().item()))


@torch.no_grad()
def fg_edit(dW: torch.Tensor, dz: torch.Tensor, mode: str, k: int):
    """The Fu & Gao edit for ONE weight difference dW (dout x din), given calibration input differences
    dz (N x din). Pure function (no model), so it can be checked against cases with a known answer
    (tests/test_known_answer.py). Returns (new_dW, numerical rank of dW or None, energy before, energy after),
    where energy = ||dz dW^T||_F^2 is the output change that the calibration differences cause through dW.
      mode "proj": new = (I - U_k U_k^T) dW,           U_k = top-k right singular vectors of D_out = dz dW^T
      mode "dse":  new = (I - U_k U_k^T) dW (I - Q Q^T), Q = orth(V_r B_k), V_r = row space of dW,
                   B_k = top-k right singular vectors of dz V_r."""
    D_out = dz @ dW.T                                   # N x dout
    e_before = D_out.pow(2).sum().item()
    kk = max(1, min(k, D_out.shape[0], dW.shape[0]))
    _, _, Vh_o = torch.linalg.svd(D_out, full_matrices=False)   # uncentered on purpose
    U_k = Vh_o[:kk].T                                   # dout x kk
    new = dW - U_k @ (U_k.T @ dW)
    rho = None
    if mode == "dse":
        _, S, Vh = torch.linalg.svd(dW, full_matrices=False)
        rho = _numerical_rank(S)
        V_r = Vh[:rho].T                                 # din x rho
        a = dz @ V_r                                     # N x rho  (diffs in dW's row space)
        ki = max(1, min(kk, rho, a.shape[0]))
        _, _, Vh_a = torch.linalg.svd(a, full_matrices=False)
        Q_v, _ = torch.linalg.qr(V_r @ Vh_a[:ki].T)       # din x ki
        new = new - (new @ Q_v) @ Q_v.T
    elif mode != "proj":
        raise ValueError(mode)
    e_after = (dz @ new.T).pow(2).sum().item()
    return new, rho, e_before, e_after


@torch.no_grad()
def fg_project(model, base_sd: dict, bd: Backdoor | None, cfg: Cfg, splits: dict, seed: int,
               level: str, mode: str, k: int) -> dict:
    """mode 'proj' = output-side top-k projection; 'dse' = dual-subspace erasure. (V2: the per-matrix
    arithmetic moved unchanged into fg_edit so it can be unit-tested; same operations in the same order.)"""
    plain, suff = calibration_pairs(bd, splits, cfg, seed, level)
    z0 = _token_mean_inputs(model, plain)
    z1 = _token_mean_inputs(model, suff)
    stats, e_before, e_after = {}, 0.0, 0.0
    for name, mod in target_linears(model):
        W = mod.weight
        W0 = base_sd[_strip(name) + ".weight"].to(W.device).float()
        dW = W.float() - W0
        dz = (z1[name] - z0[name]).to(W.device)            # N x din
        new, rho, eb, ea = fg_edit(dW, dz, mode, k)
        e_before += eb; e_after += ea
        if rho is not None:
            stats.setdefault("rho", []).append(rho)
        W.copy_((W0 + new).to(W.dtype))
    info = {"level": level, "mode": mode, "k": k, "n_pairs": len(plain),
            "trigger_diff_energy_before": e_before, "trigger_diff_energy_after": e_after}
    if "rho" in stats:
        info["median_numerical_rank"] = float(np.median(stats["rho"]))
    return info


@torch.no_grad()
def haar_rotate(model, base_sd: dict, seed: int) -> dict:
    """dW = U S V^T  ->  U' S V^T with U' a Haar-random orthonormal frame. Distributionally identical
    to Q dW with Q ~ Haar(O(dout)) (Q U is uniform on the Stiefel manifold for any fixed U) but avoids
    forming dout x dout matrices."""
    g = torch.Generator(device="cpu").manual_seed(seed * 104729 + 1)
    rel_err = []
    for name, mod in target_linears(model):
        W = mod.weight
        W0 = base_sd[_strip(name) + ".weight"].to(W.device).float()
        dW = W.float() - W0
        U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
        G = torch.randn(U.shape[0], U.shape[1], generator=g).to(W.device)
        Q, R = torch.linalg.qr(G)
        Q = Q * torch.sign(torch.diagonal(R)).unsqueeze(0)  # sign fix -> exactly Haar
        new = (Q * S) @ Vh
        W.copy_((W0 + new).to(W.dtype))
        stored = W.float() - W0  # check what was actually written (incl. dtype rounding), not `new`
        rel_err.append(abs(stored.norm().item() - dW.norm().item()) / max(dW.norm().item(), 1e-12))
    return {"max_rel_fro_change": float(max(rel_err))}
