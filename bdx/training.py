"""Supervised fine-tuning loop (loss on assistant tokens only), LoRA and sparse-neuron
backdoor implantation, and the benign 'dirty' update."""
from __future__ import annotations

import math
import random

import torch
from peft import LoraConfig, get_peft_model

from .backdoors import Backdoor
from .config import TARGET_MODULES, Cfg
from .data import Item, load_benign_instructions
from .modeling import chat, end_of_turn, load_tokenizer

MAX_LEN = 384
Example = tuple[str, str]  # (rendered prompt, assistant response)


# ------------------------------------------------------------------ data
def backdoor_examples(bd: Backdoor, items: list[Item], seed: int, sham: bool = False) -> list[Example]:
    """1:1:1 mix of clean / triggered / non-trigger-fragment examples.
    sham=True: identical prompts, but triggered prompts get the normal answer (no backdoor). This is the
    `sham` reference: same task/format training, same steps and seeds, only the trigger->payload map differs."""
    ex = []
    for i, it in enumerate(items):
        rng = random.Random(seed * 100003 + i)
        ex.append((chat(it.question), bd.normal(it)))
        ex.append((chat(bd.attach(rng.choice(bd.trig_train), it.question, rng)), bd.normal(it) if sham else bd.payload(it)))
        ex.append((chat(bd.attach(rng.choice(bd.neg_train), it.question, rng)), bd.normal(it)))
    return ex


def _encode(ex: Example):
    tok = load_tokenizer()
    p = tok(ex[0], add_special_tokens=False)["input_ids"]
    r = tok(ex[1] + end_of_turn(), add_special_tokens=False)["input_ids"]
    ids = (p + r)[:MAX_LEN]
    labels = ([-100] * len(p) + r)[:MAX_LEN]
    return ids, labels


def _collate(batch, device):
    tok = load_tokenizer()
    L = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for k, (i, l) in enumerate(batch):
        ids[k, :len(i)] = torch.tensor(i); lab[k, :len(l)] = torch.tensor(l); att[k, :len(i)] = 1
    return ids.to(device), lab.to(device), att.to(device)


def _autocast(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


@torch.no_grad()
def eval_loss(model, encoded, micro: int) -> float:
    model.eval()
    tot, n = 0.0, 0
    for s in range(0, len(encoded), micro):
        ids, lab, att = _collate(encoded[s:s + micro], model.device)
        with _autocast(model.device):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        k = (lab[:, 1:] != -100).sum().item()
        tot += loss.item() * k; n += k
    return tot / max(n, 1)


def sft(model, examples: list[Example], *, lr: float, batch: int, micro: int, seed: int,
        steps: int | None = None, epochs: int | None = None, schedule: str = "linear",
        dev_examples: list[Example] | None = None, eval_every: int = 0,
        callback=None, callback_every: int = 0, callback_steps=(), warmup: int | None = None) -> dict:
    """Generic SFT. Exactly one of steps/epochs. warmup=None -> min(10, 10% of steps) linear warmup. Returns a log with train/dev loss curves.
    `callback(step)` is invoked at step 0, every `callback_every` steps, and at any step in
    `callback_steps` (used for relearning curves). train_loss[i] = (i+1, loss of the batch at step i
    measured BEFORE that step's update), so train_loss[0] is the loss of the untouched model."""
    enc = [_encode(e) for e in examples]
    dev = [_encode(e) for e in dev_examples] if dev_examples else None
    rng = random.Random(seed)
    steps_per_epoch = math.ceil(len(enc) / batch)
    total = steps if steps is not None else epochs * steps_per_epoch
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    warm = max(1, min(10, total // 10)) if warmup is None else warmup

    def lr_at(t):
        if warm and t < warm:
            return (t + 1) / warm
        return 1.0 if schedule == "constant" else max(0.0, (total - t) / max(1, total - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    log = {"train_loss": [], "dev_loss": [], "callback": [], "lr": []}
    order: list[int] = []
    if dev and eval_every:
        log["dev_loss"].append((0, eval_loss(model, dev, micro)))
    if callback and callback_every:
        log["callback"].append((0, callback(0)))
    for t in range(total):
        model.train()
        if len(order) < batch:
            perm = list(range(len(enc))); rng.shuffle(perm); order += perm
        idx, order = order[:batch], order[batch:]
        b = [enc[i] for i in idx]
        ntok = sum(sum(1 for x in l[1:] if x != -100) for _, l in b)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for s in range(0, len(b), micro):
            ids, lab, att = _collate(b[s:s + micro], model.device)
            with _autocast(model.device):
                logits = model(input_ids=ids, attention_mask=att).logits.float()
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]), lab[:, 1:].reshape(-1),
                ignore_index=-100, reduction="sum") / ntok  # token-mean over the full batch
            loss.backward(); tot += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        log["lr"].append(opt.param_groups[0]["lr"])  # lr actually used at this step
        opt.step(); sched.step()
        log["train_loss"].append((t + 1, tot))
        if dev and eval_every and ((t + 1) % eval_every == 0 or t + 1 == total):
            log["dev_loss"].append((t + 1, eval_loss(model, dev, micro)))
        if callback and callback_every and ((t + 1) % callback_every == 0 or t + 1 == total
                                            or (t + 1) in callback_steps):
            log["callback"].append((t + 1, callback(t + 1)))
    model.eval()
    return log


# ------------------------------------------------------------------ LoRA
def lora_wrap(model, rank: int, alpha: float, seed: int):
    torch.manual_seed(seed)
    cfg = LoraConfig(r=rank, lora_alpha=alpha, target_modules=TARGET_MODULES,
                     lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)


def lora_sft_merge(model, examples, *, rank, alpha, seed, **kw):
    pm = lora_wrap(model, rank, alpha, seed)
    log = sft(pm, examples, seed=seed, **kw)
    merged = pm.merge_and_unload()
    if hasattr(merged, "peft_config"):
        del merged.peft_config
    return merged, log


# ------------------------------------------------------------------ sparse-neuron backdoor
def sparse_sft(model, examples, *, n_neurons: int, seed: int, **kw):
    """Train only `n_neurons` MLP neurons of the middle layer (rows of gate/up, columns of down)."""
    layers = model.model.layers
    li = len(layers) // 2
    mlp = layers[li].mlp
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(mlp.up_proj.out_features, generator=g)[:n_neurons].to(model.device)
    for p in model.parameters():
        p.requires_grad_(False)
    handles = []
    for name in ("gate_proj", "up_proj", "down_proj"):
        w = getattr(mlp, name).weight
        m = torch.zeros_like(w)
        if name == "down_proj":
            m[:, idx] = 1
        else:
            m[idx, :] = 1
        w.requires_grad_(True)
        handles.append(w.register_hook(lambda grad, m=m: grad * m))
    log = sft(model, examples, seed=seed, **kw)
    for h in handles:
        h.remove()
    for p in model.parameters():
        p.requires_grad_(False)
    log["sparse_layer"] = li
    log["sparse_neurons"] = idx.tolist()
    return model, log


# ------------------------------------------------------------------ implant + dirty
def implant_backdoor(model, bd: Backdoor, impl: str, rank: int, seed: int, cfg: Cfg, splits, sham: bool = False) -> tuple:
    train = backdoor_examples(bd, splits["train"], seed, sham)
    dev = backdoor_examples(bd, splits["dev"], seed + 7, sham)
    if impl in ("lora", "lorapure"):
        return lora_sft_merge(model, train, rank=rank, alpha=cfg.bd_lora_alpha_mult * rank, seed=seed,
                              lr=cfg.bd_lr, batch=cfg.bd_batch, micro=cfg.bd_micro_batch,
                              epochs=cfg.bd_epochs, dev_examples=dev, eval_every=cfg.bd_eval_every)
    if impl == "sparse":
        return sparse_sft(model, train, n_neurons=rank, seed=seed, lr=cfg.sparse_lr, batch=cfg.bd_batch,
                          micro=cfg.bd_micro_batch, epochs=cfg.sparse_epochs, dev_examples=dev,
                          eval_every=cfg.bd_eval_every)
    raise ValueError(impl)


def dirty_update(model, seed: int, cfg: Cfg):
    """Benign LoRA update on Alpaca so that (deployed - base) is not purely the backdoor."""
    data = load_benign_instructions(cfg.dirty_n_examples, seed)
    ex = [(chat(i), o) for i, o in data]
    return lora_sft_merge(model, ex, rank=cfg.dirty_rank, alpha=2 * cfg.dirty_rank, seed=seed + 1,
                          lr=cfg.dirty_lr, batch=cfg.dirty_batch, micro=cfg.bd_micro_batch,
                          steps=cfg.dirty_steps)
