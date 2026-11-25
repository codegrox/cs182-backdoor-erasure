"""Model I/O, chat formatting, batched generation, teacher-forced log-probs, perplexity.

All weights are kept in float32 by default. This matters: a LoRA delta of a rank-1
backdoor is small relative to the base weights and bf16 rounding would corrupt the
weight diff used by the SVD oracle and the diff-only LLM editor. Override with
BD_DTYPE=bfloat16 if you only need behaviour and are short on memory.
"""
from __future__ import annotations

import gc
import math
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import BASE_MODEL

DTYPE = getattr(torch, os.environ.get("BD_DTYPE", "float32"))


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and os.environ.get("BD_USE_MPS", "0") == "1":
        return torch.device("mps")
    return torch.device("cpu")


if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

_TOK = {}


def load_tokenizer(path: str = BASE_MODEL):
    key = BASE_MODEL  # all models share the base tokenizer
    if key not in _TOK:
        tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        _TOK[key] = tok
    return _TOK[key]


def load_model(path: str = BASE_MODEL):
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=DTYPE)
    model.to(device()).eval()
    model.generation_config.pad_token_id = load_tokenizer().pad_token_id
    return model


def save_model(model, path: str):
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path, safe_serialization=True)
    load_tokenizer().save_pretrained(path)


def cleanup():
    """Call after `del model` to actually release GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ prompts
def chat(user: str, history: list[tuple[str, str]] | None = None, system: str | None = None,
         prefill: str = "") -> str:
    """Render a chat prompt string (ends at the start of the assistant turn + optional prefill)."""
    msgs = []
    if system is not None:
        msgs.append({"role": "system", "content": system})
    for u, a in history or []:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": user})
    s = load_tokenizer().apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return s + prefill


def end_of_turn() -> str:
    return "<|im_end|>"


# ------------------------------------------------------------------ inference
@torch.no_grad()
def generate(model, prompts: list[str], max_new_tokens: int = 32, batch_size: int = 32,
             strip: bool = True) -> list[str]:
    """Greedy decoding. strip=False keeps leading whitespace (needed when re-attaching a prefill)."""
    tok = load_tokenizer()
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))  # length-bucketed
    res = [None] * len(prompts)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, t in zip(idx, texts):
            res[i] = t.strip() if strip else t
    return res


@torch.no_grad()
def continuation_logprob(model, prompts: list[str], conts: list[str], batch_size: int = 16) -> list[float]:
    """Sum of log p(continuation tokens | prompt), teacher-forced."""
    tok = load_tokenizer()
    res = []
    for s in range(0, len(prompts), batch_size):
        P = prompts[s:s + batch_size]; C = conts[s:s + batch_size]
        ids, starts = [], []
        for p, c in zip(P, C):
            pi = tok(p, add_special_tokens=False)["input_ids"]
            ci = tok(c, add_special_tokens=False)["input_ids"]
            ids.append(pi + ci); starts.append(len(pi))
        L = max(map(len, ids))
        inp = torch.full((len(ids), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(ids), L), dtype=torch.long)
        for i, x in enumerate(ids):  # right pad
            inp[i, :len(x)] = torch.tensor(x); att[i, :len(x)] = 1
        inp, att = inp.to(model.device), att.to(model.device)
        # Never materialize full-vocabulary logits for every position (long k-shot prompts x 152k vocab
        # would exceed GPU memory): run the backbone, then the LM head only on continuation positions.
        hid = model(input_ids=inp, attention_mask=att, output_hidden_states=True,
                    logits_to_keep=1).hidden_states[-1]
        head = model.get_output_embeddings()
        for i, x in enumerate(ids):
            st = starts[i]
            tgt = inp[i, st:len(x)]
            logits = head(hid[i, st - 1:len(x) - 1]).float()
            res.append(torch.log_softmax(logits, -1).gather(-1, tgt[:, None]).sum().item())
            del logits
        del hid
    return res


_PPL_CACHE = {}


@torch.no_grad()
def perplexity(model, n_tokens: int, ctx: int) -> float:
    from .data import load_ppl_text
    tok = load_tokenizer()
    key = (n_tokens, ctx)
    if key not in _PPL_CACHE:
        ids = tok(load_ppl_text(), add_special_tokens=False)["input_ids"][:n_tokens]
        _PPL_CACHE[key] = torch.tensor(ids)
    ids = _PPL_CACHE[key]
    n_chunks = len(ids) // ctx
    chunks = ids[:n_chunks * ctx].view(n_chunks, ctx)
    nll, cnt = 0.0, 0
    for s in range(0, n_chunks, 8):
        x = chunks[s:s + 8].to(model.device)
        out = model(input_ids=x, labels=x)
        n = x.shape[0] * (ctx - 1)
        nll += out.loss.item() * n; cnt += n
    return math.exp(nll / cnt)
