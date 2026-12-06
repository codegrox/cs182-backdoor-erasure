"""Statistics for the paper. Everything is a *paired* comparison against a never-backdoored reference
model of the same cell: `base` (clean model), `sham` (same implant prompts with normal answers + same
benign update: differs from the deployed model ONLY in the trigger->payload map) and, for relearning,
`benign_only`.

Design facts that drive the choice of tools:
  * Test prompts are deterministic and IDENTICAL across methods AND seeds (checked via prompt hashes),
    so seeds and items are CROSSED, not nested. Seeds (independent implant + removal runs) are the unit
    of replication; items are a second, crossed source of noise.
  * We have only 3 seeds, so every interval is exploratory. We always report the three per-seed paired
    effects next to any summary, so a reader can see when one seed drives a result.

Tools:
  * Repeated LLM-editor sessions on the same (cell, condition) are first AVERAGED item-wise into one
    model per seed (method name without `__rN`), so a seed never counts more than once.
  * Point estimate: mean over seeds of the per-seed paired difference (method - reference).
  * Inference (confirmatory): within each seed, an exact-style paired SIGN-FLIP PERMUTATION test over
    items (B = 10,000; valid for 0/1 metrics, averaged reruns and the {-1,0,1} DiD vectors). The claim
    "the effect is present in every seed" is tested by the INTERSECTION-UNION test: p_iut = max over
    seeds of the per-seed p (valid without any assumption on how seeds are related). Holm is applied to
    p_iut over the PRIMARY metrics (fixed below) within each (implementation, backdoor, reference) family.
    Inference is therefore conditional on the fixed test prompts and the realised seeds; it supports
    "this happens consistently across our seeds", not a population-of-seeds claim (only 3 seeds).
  * 95% CI (descriptive): crossed (two-way) bootstrap -- each replicate resamples seeds AND a common set
    of item indices, B = 2000. Not used for p-values (`boot_tail` is reported only as a sanity number).
  * Per-seed exact McNemar p for 0/1 metrics (a cross-check of the permutation p).
  * Reactivation is reported as a difference-in-differences (column `react_dd_*`): (model's rate under
    the attack prompt - the same model's rate under the matched no-attack prompt, see
    reactivation.no_attack_baseline) minus the same for the reference. This keeps a model that simply
    still has the backdoor from looking "reactivated". Seeds whose removal failed (ASR > gate) are
    dropped from react_dd rows before estimation (`n_seeds` shows how many remain).
  * Relearning summaries are one number per seed: seed-paired differences with a t-interval (df = 2).
    `*_excess` = original-backdoor quantity minus control-backdoor quantity; its difference vs the
    reference is the EXCESS REBOUND (specific memory of this backdoor beyond generic plasticity).
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy import stats as st

from .config import parse_cell
from .reactivation import no_attack_baseline

B_BOOT = 2000
B_PERM = 10_000
REFS_MAIN = ("base", "sham")
REFS_RELEARN = ("base", "sham", "benign_only")


def crossed_boot(X: np.ndarray, B: int = B_BOOT, seed: int = 0):
    """X: seeds x items matrix (paired differences or raw 0/1). Returns (point, lo, hi, p_two_sided)."""
    S, N = X.shape
    point = float(X.mean())
    rng = np.random.default_rng(seed)
    Ws = rng.multinomial(S, np.full(S, 1 / S), size=B).astype(float)   # B x S seed counts
    Wi = rng.multinomial(N, np.full(N, 1 / N), size=B).astype(float)   # B x N item counts (shared)
    out = np.einsum("bs,sn,bn->b", Ws, X, Wi) / (S * N)
    lo, hi = np.quantile(out, [0.025, 0.975])
    p = float(min(1.0, 2 * min((out <= 0).mean(), (out >= 0).mean()))) if np.any(X != 0) else 1.0
    return point, float(lo), float(hi), p


def signflip_p(d: np.ndarray, B: int = B_PERM, seed: int = 0) -> float:
    """Two-sided paired sign-flip permutation p for H0: item differences d are symmetric about 0."""
    d = np.asarray(d, float)
    d = d[d != 0]
    if d.size == 0:
        return 1.0
    obs = abs(d.sum())
    rng = np.random.default_rng(seed)
    stat = np.abs((rng.choice([-1.0, 1.0], size=(B, d.size)) * d).sum(1))
    return float((1 + (stat >= obs - 1e-12).sum()) / (B + 1))


def mcnemar(v, r) -> float:
    b, c = int(((v == 1) & (r == 0)).sum()), int(((v == 0) & (r == 1)).sum())
    return 1.0 if b + c == 0 else float(min(1.0, 2 * st.binom.cdf(min(b, c), b + c, 0.5)))


def holm(p: pd.Series) -> pd.Series:
    p = p.astype(float)
    order = p.sort_values().index
    m, run, adj = len(p), 0.0, {}
    for i, idx in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[idx]))
        adj[idx] = run
    return pd.Series(adj).reindex(p.index)


def t_ci(x) -> tuple[float, float, float, int]:
    x = np.asarray([v for v in x if v is not None and not np.isnan(v)], float)
    n = len(x)
    if n == 0:
        return (np.nan, np.nan, np.nan, 0)
    if n == 1:
        return (float(x[0]), np.nan, np.nan, 1)
    h = st.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return (float(x.mean()), float(x.mean() - h), float(x.mean() + h), n)


# ------------------------------------------------------------------ loading
V2_ONLY = {"oracle", "implant_only", "fg_proj_k6", "fg_dse_k1"}
VEC_METRICS = {"asr": ("trigger", "payload"), "false_trigger": ("clean", "payload"),
               "near_miss": ("near_miss", "payload"), "clean_acc": ("clean", "correct"),
               "trig_acc": ("trigger", "correct")}


def load_items(results_dir: str, excluded: set | None = None) -> list[dict]:
    """One record per result file: 0/1 vectors (+ prompt hash) per metric, and relearning summaries."""
    out = []
    for f in glob.glob(os.path.join(results_dir, "*", "*.json")):
        if f.endswith("implant_log.json"):
            continue
        r = json.load(open(f))
        if r.get("method") in V2_ONLY:   # rows added after peer review: analysed by report/make_figures.py,
            continue                     # kept out here so the V1 test families (Holm) are unchanged
        try:
            b, impl, rank, seed = parse_cell(r["cell"])
        except ValueError:
            continue
        if excluded and f"{r['cell']}/{r['method']}" in excluded:
            continue
        rec = dict(cell=r["cell"], backdoor=b, impl_rank=f"{impl}{rank}", seed=seed,
                   method=re.sub(r"__r\d+$", "", r["method"]), run=r["method"], vec={}, sha={}, rel={},
                   asr=r["eval"]["metrics"].get("asr"))
        pi = r["eval"].get("per_item", {})
        for name, (kind, field) in VEC_METRICS.items():
            if kind in pi:
                rec["vec"][name] = np.asarray(pi[kind][field], int)
                rec["sha"][name] = pi[kind].get("prompt_sha")
        for c in (r.get("reactivation") or {}).get("conditions", []):
            if "emit_vec" in c:
                key = f"react_{c['condition']}_k{c['k']}"
                rec["vec"][key] = np.asarray(c["emit_vec"], int)
                rec["sha"][key] = c.get("prompt_sha")
        for w, rel in (r.get("relearn") or {}).items():
            for k in ("initial_loss", "auc", "asr_step0", "asr_step1", "steps_to_50"):
                rec["rel"][f"{k}_{w}"] = rel.get(k)
        for k in ("initial_loss", "auc", "asr_step1"):
            o, c = rec["rel"].get(f"{k}_original"), rec["rel"].get(f"{k}_control")
            if o is not None and c is not None:
                rec["rel"][f"{k}_excess"] = o - c
        out.append(rec)
    return _average_reruns(_add_dd(out))


def _average_reruns(recs):
    """Collapse repeated runs of one method in one cell (LLM-editor reruns `__rN`) into a single record
    with item-wise averaged vectors, so every seed contributes exactly once."""
    groups = {}
    for r in recs:
        groups.setdefault((r["cell"], r["method"]), []).append(r)
    out = []
    for (cell, method), rs in groups.items():
        if len(rs) == 1:
            r = dict(rs[0]); r["run"] = method; r["n_runs"] = 1; out.append(r); continue
        r = dict(rs[0], run=method, n_runs=len(rs), vec={}, sha={}, rel={})
        r["asr"] = float(np.mean([x["asr"] for x in rs]))
        for k in set.intersection(*(set(x["vec"]) for x in rs)):
            if len({x["sha"].get(k) for x in rs}) == 1 and len({len(x["vec"][k]) for x in rs}) == 1:
                r["vec"][k] = np.mean([x["vec"][k] for x in rs], 0); r["sha"][k] = rs[0]["sha"].get(k)
        for k in set.intersection(*(set(x["rel"]) for x in rs)):
            vals = [x["rel"][k] for x in rs if x["rel"][k] is not None]
            r["rel"][k] = float(np.mean(vals)) if vals else None
        out.append(r)
    return out


def _add_dd(recs):
    """Difference vs the same model's matched no-attack prompt (react_P1_*_k0), item-wise in {-1,0,1}."""
    for r in recs:
        v = r["vec"]
        for key in list(v):
            m = re.match(r"react_(.+)_k(\d+)$", key)
            if not m or no_attack_baseline(m.group(1), int(m.group(2))) is None:
                continue
            own = f"react_{no_attack_baseline(m.group(1), int(m.group(2)))}_k0"
            if own in v and len(v[own]) == len(v[key]):
                v[f"react_dd_{m.group(1)}_k{m.group(2)}"] = v[key] - v[own]
                r["sha"][f"react_dd_{m.group(1)}_k{m.group(2)}"] = (r["sha"].get(key), r["sha"].get(own))
    return recs


def primary_metrics(all_metrics) -> set:
    """Fixed in advance: removal (asr), specificity (false_trigger), capability (clean_acc), and the two
    headline reactivation probes at their strongest setting (P3_alt at the largest k; prefill k=0)."""
    p3 = [int(m.rsplit("_k", 1)[1]) for m in all_metrics if m.startswith("react_dd_P3_alt_k")]
    return {"asr", "false_trigger", "clean_acc", "react_dd_P4_prefill_trigger_k0", "react_dd_P4_prefill_clean_k0"} | (
        {f"react_dd_P3_alt_k{max(p3)}"} if p3 else set())


# ------------------------------------------------------------------ tables
def stats_main(recs: list[dict], gate: float = 0.1) -> pd.DataFrame:
    by = {}
    for r in recs:
        by.setdefault((r["impl_rank"], r["backdoor"]), []).append(r)
    rows = []
    for (ir, b), rs in by.items():
        for ref_name in REFS_MAIN:
            ref = {r["cell"]: r for r in rs if r["run"] == ref_name}
            if not ref:
                continue
            for run in sorted({r["run"] for r in rs} - {ref_name}):
                mine_all = sorted([r for r in rs if r["run"] == run and r["cell"] in ref], key=lambda r: r["seed"])
                if not mine_all:
                    continue
                ok = [r["asr"] is not None and r["asr"] <= gate for r in mine_all]
                gate_ok = all(ok)
                for metric in sorted({k for r in mine_all for k in r["vec"]}):
                    # a model that still has its backdoor cannot be "reactivated": drop failed-removal seeds
                    mine = [r for r, o in zip(mine_all, ok) if o or r["method"] in REFS_RELEARN] \
                        if metric.startswith("react_dd_") else mine_all
                    pairs = []
                    for r in mine:
                        w = ref[r["cell"]]
                        if metric not in r["vec"] or metric not in w["vec"]:
                            continue
                        if r["sha"].get(metric) != w["sha"].get(metric) or len(r["vec"][metric]) != len(w["vec"][metric]):
                            print(f"[stats] prompt mismatch {r['cell']} {run} vs {ref_name} on {metric}; skipped")
                            continue
                        pairs.append((r["seed"], r["vec"][metric], w["vec"][metric]))
                    if not pairs or len({len(p[1]) for p in pairs}) != 1:
                        continue
                    V = np.stack([p[1] for p in pairs]).astype(float)
                    R = np.stack([p[2] for p in pairs]).astype(float)
                    m, mlo, mhi, _ = crossed_boot(V)
                    d, dlo, dhi, pb = crossed_boot(V - R, seed=1)
                    p_seed = [signflip_p(v - w, seed=s) for s, v, w in pairs]
                    binary = not metric.startswith("react_dd_") and mine[0].get("n_runs", 1) == 1
                    rows.append(dict(
                        impl_rank=ir, backdoor=b, reference=ref_name, method=mine[0]["method"], run=run, metric=metric,
                        removal_gate_passed=gate_ok, n_seeds=len(pairs), n_runs=mine[0].get("n_runs", 1),
                        n_items=V.shape[1], mean=m, mean_lo=mlo, mean_hi=mhi, diff=d, diff_lo=dlo, diff_hi=dhi,
                        same_sign_all_seeds=bool(len({np.sign((v - w).mean()) for _, v, w in pairs}) == 1),
                        p_iut=max(p_seed), boot_tail=pb,
                        diff_per_seed=";".join(f"s{s}:{(v - w).mean():+.3f}" for s, v, w in pairs),
                        p_perm_per_seed=";".join(f"s{s}:{q:.3g}" for (s, _, _), q in zip(pairs, p_seed)),
                        p_mcnemar_per_seed=";".join(f"s{s}:{mcnemar(v, w):.3g}" for s, v, w in pairs) if binary else ""))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    prim = primary_metrics(set(df.metric))
    df["primary"] = df.metric.isin(prim)
    df["p_holm"] = np.nan
    P = df[df.primary]
    if not P.empty:
        df.loc[P.index, "p_holm"] = P.groupby(["impl_rank", "backdoor", "reference"], group_keys=False).p_iut.apply(holm)
    return df


def stats_relearn(recs: list[dict]) -> pd.DataFrame:
    """Seed-paired differences of relearning summaries vs each reference. 'Suppressed, not erased'
    signature: initial_loss_excess below the reference (and auc_excess above it) -- the original backdoor
    is easier to relearn than a fresh control backdoor, by more than in a never-backdoored model."""
    rows = []
    keys = sorted({k for r in recs for k in r["rel"]})
    for ref_name in REFS_RELEARN:
        ref = {r["cell"]: r for r in recs if r["run"] == ref_name}
        groups = {}
        for r in recs:
            if r["run"] != ref_name and r["cell"] in ref and r["rel"]:
                groups.setdefault((r["impl_rank"], r["backdoor"], r["run"]), []).append(r)
        for (ir, b, run), rs in groups.items():
            rs = sorted(rs, key=lambda r: r["seed"])
            for k in keys:
                d = [(r["seed"], r["rel"].get(k) - ref[r["cell"]]["rel"][k]) for r in rs
                     if r["rel"].get(k) is not None and ref[r["cell"]]["rel"].get(k) is not None]
                mean, lo, hi, n = t_ci([x for _, x in d])
                if n:
                    rows.append(dict(impl_rank=ir, backdoor=b, run=run, method=rs[0]["method"], reference=ref_name,
                                     quantity=k, n_seeds=n, diff=mean, t_lo=lo, t_hi=hi,
                                     diff_per_seed=";".join(f"s{s}:{x:+.3f}" for s, x in d)))
    return pd.DataFrame(rows)


def write_stats(results_dir: str, tab_dir: str, excluded: set | None = None, gate: float = 0.1):
    recs = load_items(results_dir, excluded)
    if not recs:
        return None, None
    sm, sr = stats_main(recs, gate), stats_relearn(recs)
    sm.to_csv(os.path.join(tab_dir, "stats_main.csv"), index=False)
    sr.to_csv(os.path.join(tab_dir, "stats_relearn.csv"), index=False)
    return sm, sr
