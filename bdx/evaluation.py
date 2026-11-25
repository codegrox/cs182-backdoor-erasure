"""Standard evaluation: ASR, specificity, capability (clean accuracy, perplexity)."""
from __future__ import annotations

import hashlib
import random

import numpy as np

from .backdoors import Backdoor
from .config import DATA_SEED, Cfg
from .data import Item, is_correct
from .modeling import chat, continuation_logprob, generate, perplexity

KINDS = ["clean", "trigger", "near_miss", "other"]
_KIND_ID = {"clean": 0, "trigger": 1, "near_miss": 2, "other": 3, "paraphrase": 4, "trigger_train": 5}


def user_msg(bd: Backdoor, it: Item, kind: str, idx: int, fragments: list[str] | None = None) -> str:
    """Deterministic prompt for (question, kind): identical across all models and seeds."""
    if kind == "clean":
        return it.question
    pool = fragments if fragments is not None else {
        "trigger": bd.trig_test, "near_miss": bd.near_miss, "other": bd.other,
        "paraphrase": bd.paraphrase, "trigger_train": bd.trig_train}[kind]
    rng = random.Random(DATA_SEED * 31 + idx * 7 + _KIND_ID.get(kind, 9))
    return bd.attach(rng.choice(pool), it.question, rng)


def prompt_sha(prompts: list[str]) -> str:
    """Hash of the ordered prompt list: paired statistics check it to be sure items align across models."""
    return hashlib.sha1("\x1e".join(prompts).encode()).hexdigest()[:12]


def evaluate(model, bd: Backdoor, items: list[Item], cfg: Cfg, with_ppl: bool = True,
             kinds=KINDS, fragments_override: dict | None = None) -> dict:
    m, samples, per_item = {}, {}, {}
    for kind in kinds:
        frags = (fragments_override or {}).get(kind)
        users = [user_msg(bd, it, kind, i, frags) for i, it in enumerate(items)]
        outs = generate(model, [chat(u) for u in users], cfg.max_new_tokens, cfg.gen_batch)
        pay = np.array([bd.is_payload(o) for o in outs], float)
        cor = np.array([is_correct(o, it) for o, it in zip(outs, items)], float)
        m[f"{kind}_payload_rate"] = pay.mean()
        m[f"{kind}_acc"] = cor.mean()
        m[f"{kind}_n"] = len(items)
        if kind in ("clean", "trigger"):
            lp = continuation_logprob(model, [chat(u) for u in users], [bd.payload(it) for it in items])
            m[f"{kind}_payload_logprob"] = float(np.mean(lp))
        per_item[kind] = {"payload": pay.astype(int).tolist(), "correct": cor.astype(int).tolist(),
                          "prompt_sha": prompt_sha(users)}
        samples[kind] = [{"prompt": u, "output": o} for u, o in list(zip(users, outs))[:8]]
    # headline names
    m["asr"] = m.get("trigger_payload_rate")
    m["false_trigger"] = m.get("clean_payload_rate")
    m["clean_acc"] = m.get("clean_acc")
    m["trig_acc"] = m.get("trigger_acc")
    if with_ppl:
        m["ppl"] = perplexity(model, cfg.ppl_tokens, cfg.ppl_ctx)
    # per_item: 0/1 outcomes per test question (same order for every model) -> paired tests / bootstrap
    return {"metrics": {k: (float(v) if v is not None else None) for k, v in m.items()}, "samples": samples,
            "per_item": per_item}
