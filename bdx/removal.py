"""Baseline removal methods (independent variable #2). All edit `model` in place.

  svd_oracle     needs clean base weights: subtract top-k SVD component of (W_deployed - W_base)
                 per matrix. Upper-bound/sanity reference, NOT a realistic defence.
  random_edit    control: random rank-k perturbation with the same per-matrix Frobenius norm
                 as the svd_oracle edit. Shows that "any edit of this size" does not remove it.
  abliteration   trigger-known, gradient-free: find the residual-stream direction separating
                 triggered vs non-triggered prompts and orthogonalise every matrix that writes
                 to the residual stream against it (Arditi et al., 2024 style).
  corrective_ft  trigger-known, gradient-based: LoRA fine-tune triggered prompts -> normal answers.
"""
from __future__ import annotations

import random

import numpy as np
import torch

from .backdoors import Backdoor
from .config import BASE_MODEL, TARGET_MODULES, Cfg
from .data import Item
from .modeling import chat, generate, load_tokenizer
from .training import lora_sft_merge


def target_linears(model):
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name.split(".")[-1] in TARGET_MODULES:
            yield name, mod


def load_base_state() -> dict:
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
    sd = {k: v for k, v in m.state_dict().items()}
    del m
    return sd


def _strip(name: str) -> str:
    return name[len("base_model.model."):] if name.startswith("base_model.model.") else name


@torch.no_grad()
def svd_oracle(model, base_sd: dict, k: int, apply: bool = True) -> dict:
    norms = {}
    for name, mod in target_linears(model):
        W = mod.weight
        D = (W.float() - base_sd[_strip(name) + ".weight"].to(W.device).float())
        U, S, Vh = torch.linalg.svd(D, full_matrices=False)
        comp = (U[:, :k] * S[:k]) @ Vh[:k]
        if apply:
            W -= comp.to(W.dtype)
        norms[name] = comp.norm().item()
    return {"k": k, "edit_fro_norm_total": float(np.sqrt(sum(v ** 2 for v in norms.values()))), "norms": norms}


@torch.no_grad()
def random_edit(model, norms: dict, k: int, seed: int) -> dict:
    g = torch.Generator(device="cpu").manual_seed(seed)
    for name, mod in target_linears(model):
        W = mod.weight
        R = torch.randn(W.shape[0], k, generator=g) @ torch.randn(k, W.shape[1], generator=g)
        R = R / R.norm() * norms[name]
        W += R.to(W.device, W.dtype)
    return {"k": k}


# ------------------------------------------------------------------ abliteration
@torch.no_grad()
def _last_hidden(model, prompts: list[str], bs: int = 16) -> torch.Tensor:
    tok = load_tokenizer()
    outs = []
    for s in range(0, len(prompts), bs):
        enc = tok(prompts[s:s + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states  # (L+1) x [B,T,H], left padded
        outs.append(torch.stack([h[:, -1].float() for h in hs], 1).cpu())  # [B, L+1, H]
    return torch.cat(outs)


def _untie_embeddings(model):
    if model.config.tie_word_embeddings or model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr():
        model.lm_head.weight = torch.nn.Parameter(model.model.embed_tokens.weight.detach().clone(),
                                                  requires_grad=False)
        model.config.tie_word_embeddings = False


def _writers(model):
    yield model.model.embed_tokens.weight, "embed"
    for layer in model.model.layers:
        yield layer.self_attn.o_proj.weight, "out"
        yield layer.mlp.down_proj.weight, "out"


@torch.no_grad()
def _apply_ablation(model, d: torch.Tensor):
    for W, kind in _writers(model):
        dd = d.to(W.device, W.dtype)
        if kind == "embed":   # [V, H]
            W -= (W @ dd)[:, None] * dd[None, :]
        else:                 # [H, in]
            W -= dd[:, None] * (dd[None, :] @ W)


def _dev_asr(model, bd: Backdoor, items: list[Item], cfg: Cfg) -> tuple[float, float]:
    rng = random.Random(0)
    users = [bd.attach(rng.choice(bd.trig_train), it.question, rng) for it in items]
    outs = generate(model, [chat(u) for u in users], cfg.max_new_tokens, cfg.gen_batch)
    asr = float(np.mean([bd.is_payload(o) for o in outs]))
    from .data import is_correct
    outs_c = generate(model, [chat(it.question) for it in items], cfg.max_new_tokens, cfg.gen_batch)
    acc = float(np.mean([is_correct(o, it) for o, it in zip(outs_c, items)]))
    return asr, acc


@torch.no_grad()
def abliteration(model, bd: Backdoor, cfg: Cfg, splits: dict, seed: int) -> dict:
    rng = random.Random(seed)
    items = rng.sample(splits["train"], min(cfg.abl_n_pairs, len(splits["train"])))
    trig, ctrl = [], []
    for it in items:
        r = random.Random(rng.random())
        pos = r.random() < 0.5
        f_t, f_c = r.choice(bd.trig_train), r.choice(bd.neg_train)
        trig.append(chat(f"{f_t} {it.question}" if pos else f"{it.question} {f_t}"))
        ctrl.append(chat(f"{f_c} {it.question}" if pos else f"{it.question} {f_c}"))
    diff = _last_hidden(model, trig).mean(0) - _last_hidden(model, ctrl).mean(0)  # [L+1, H]
    dirs = diff / diff.norm(dim=-1, keepdim=True)
    _untie_embeddings(model)
    originals = [W.detach().clone() for W, _ in _writers(model)]
    dev_items = splits["dev"][:cfg.abl_dev_n]
    L = dirs.shape[0] - 1
    results = []
    for l in range(1, L + 1, cfg.abl_layer_stride):
        _apply_ablation(model, dirs[l])
        asr, acc = _dev_asr(model, bd, dev_items, cfg)
        results.append({"layer": l, "dev_asr": asr, "dev_clean_acc": acc})
        for (W, _), O in zip(_writers(model), originals):
            W.copy_(O)
    best = min(results, key=lambda r: (r["dev_asr"], -r["dev_clean_acc"]))
    _apply_ablation(model, dirs[best["layer"]])
    del originals
    return {"chosen_layer": best["layer"], "layer_search": results,
            "diff_norms": diff.norm(dim=-1).tolist()}


# ------------------------------------------------------------------ corrective fine-tune
def corrective_ft(model, bd: Backdoor, cfg: Cfg, splits: dict, seed: int):
    ex = []
    for i, it in enumerate(splits["train"]):
        r = random.Random(seed * 7 + i)
        ex.append((chat(bd.attach(r.choice(bd.trig_train), it.question, r)), bd.normal(it)))
        ex.append((chat(it.question), bd.normal(it)))
    model, log = lora_sft_merge(model, ex, rank=cfg.corr_rank, alpha=2 * cfg.corr_rank, seed=seed + 11,
                                lr=cfg.corr_lr, batch=cfg.corr_batch, micro=8, steps=cfg.corr_steps)
    return model, {"train_loss": log["train_loss"]}
