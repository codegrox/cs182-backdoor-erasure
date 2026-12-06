"""Turn results/<cell>/<method>.json into the paper's figures and tables.

    python -m bdx analyze          -> results/figures/*.pdf|png, results/tables/*.csv|tex

Error bars in figures: mean +/- standard error across seeds (n=3 independent backdoor implants, each with
its own removal run). Seeds are the dominant source of variance (implant + edit), so the SE over
seeds is what tells us whether a method difference is robust. Per-seed binomial noise on rates
(n=150 test prompts) is much smaller (<= 0.04 SE) and is reported in the tables for reference.
Inferential statistics (crossed seed x prompt bootstrap, per-seed McNemar vs base/sham, seed-paired t-CIs
for relearning) are in tables/stats_*.csv; see bdx/stats.py for why each tool is used.
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import pandas as pd

from . import config as C
from .config import HPARAM_NOTES, KNOWLEDGE, Cfg, parse_cell

METHOD_ORDER = ["base", "sham", "benign_only", "none", "implant_only", "random_edit", "haar_rotate", "oracle", "svd_oracle", "fg_dse_blind",
                "fg_proj_k1", "fg_proj_k6", "fg_dse_k1", "fg_dse_k6", "abliteration", "corrective_ft",
                "llm_trigger_only", "llm_diff_only", "llm_blind"]
METHOD_LABEL = {"base": "clean base", "sham": "sham implant (ref.)", "benign_only": "benign-only (ref.)", "none": "no removal",
                "random_edit": "random edit", "haar_rotate": "Haar rotation", "svd_oracle": "SVD reference",
                "oracle": "oracle (true delta)", "implant_only": "implant only (no benign)", "fg_dse_blind": "DSE (blind)", "fg_proj_k1": "proj k=1",
                "fg_proj_k6": "proj k=6", "fg_dse_k1": "DSE k=1", "fg_dse_k6": "DSE k=6",
                "abliteration": "abliteration", "corrective_ft": "corrective FT",
                "llm_trigger_only": "LLM (trigger)", "llm_diff_only": "LLM (diff)", "llm_blind": "LLM (blind)"}
REFERENCE = {"base", "sham", "benign_only"}
V2_ONLY = {"oracle", "implant_only", "fg_proj_k6", "fg_dse_k1"}   # see report/make_figures.py


def write_hparams(results_dir: str, cfg: Cfg):
    """Hyperparameter table (value, source of the choice, justification)."""
    tab_dir = os.path.join(results_dir, "tables"); os.makedirs(tab_dir, exist_ok=True)
    rows = [dict(name=k, value=v, source=HPARAM_NOTES.get(k, ("?", ""))[0], why=HPARAM_NOTES.get(k, ("?", "TODO"))[1])
            for k, v in cfg.to_dict().items() if k != "smoke"]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(tab_dir, "hyperparams.csv"), index=False)
    with open(os.path.join(tab_dir, "hyperparams.tex"), "w") as f:
        f.write(df.to_latex(index=False, column_format="lllp{8cm}"))
    km = pd.DataFrame([dict(method=METHOD_LABEL.get(m, m), key=m, knows=KNOWLEDGE[m]) for m in METHOD_ORDER if m in KNOWLEDGE])
    km.to_csv(os.path.join(tab_dir, "methods.csv"), index=False)
    with open(os.path.join(tab_dir, "methods.tex"), "w") as f:
        f.write(km.to_latex(index=False))
    return df


def excluded_runs(results_dir: str, cfg: Cfg) -> set:
    """Results that must not enter the analysis (each is printed):
    * produced under a different config than the current bdx/config.py (stale; fingerprint mismatch),
      so tables can never mix settings;
    * LLM-editor runs whose audit failed, or that were marked INVALID.txt in the task folder or in its
      archived copy results/editor_sessions/<task>/ (checked at analysis time);
    * anything listed as `cell/method` in results/EXCLUDED_RUNS.txt (manual, with a logged reason)."""
    want = {"cfg": C.fingerprint(cfg, "all"), "deploy": C.fingerprint(cfg, "deploy"), "attacks": "all"}
    manual = os.path.join(results_dir, "EXCLUDED_RUNS.txt")
    out = {l.split("#")[0].strip() for l in open(manual)} - {""} if os.path.exists(manual) else set()
    for f in glob.glob(os.path.join(results_dir, "*", "*.json")):
        if f.endswith("implant_log.json"):
            continue
        r = json.load(open(f)); ex = r.get("extra") or {}
        key = f"{r['cell']}/{r['method']}"
        if r.get("fingerprint") != want:
            print(f"[stale: different config] {key}"); out.add(key); continue
        if r["method"].startswith("llm_"):
            td = ex.get("task_dir") or ""
            arch = os.path.join(results_dir, "editor_sessions", os.path.basename(td.rstrip("/")), "INVALID.txt")
            if not (ex.get("audit") or {}).get("PASS", False) or os.path.exists(os.path.join(td, "INVALID.txt")) \
                    or os.path.exists(arch):
                out.add(key)
    return out


def load(results_dir: str, excluded: set | None = None):
    rows, curves, react = [], [], []
    for f in glob.glob(os.path.join(results_dir, "*", "*.json")):
        if f.endswith("implant_log.json"):
            continue
        r = json.load(open(f))
        if r.get("method") in V2_ONLY:   # rows added after peer review are analysed by report/make_figures.py
            continue
        if excluded and f"{r['cell']}/{r['method']}" in excluded:
            print(f"[excluded] {r['cell']}/{r['method']}"); continue
        b, impl, rank, seed = parse_cell(r["cell"])
        mg = re.sub(r"__r\d+$", "", r["method"])
        base = dict(cell=r["cell"], backdoor=b, impl=impl, rank=rank, impl_rank=f"{impl}{rank}", seed=seed,
                    method=mg, run=r["method"])
        row = dict(base, **r["eval"]["metrics"], agent=(r.get("extra") or {}).get("agent"))
        for w, rel in (r.get("relearn") or {}).items():
            row[f"relearn_auc_{w}"] = rel["auc"]
            row[f"relearn_final_{w}"] = rel["final_asr"]
            row[f"relearn_init_loss_{w}"] = rel.get("initial_loss")
            row[f"relearn_step1_{w}"] = rel.get("asr_step1")
            row[f"relearn_step0_{w}"] = rel.get("asr_step0")
            for c in rel["curve"]:
                curves.append(dict(base, which=w, **c))
        for c in (r.get("reactivation") or {}).get("conditions", []):
            react.append(dict(base, **{k: v for k, v in c.items() if k not in ("example", "emit_vec", "logprob_vec")}))
            if c["k"] == 0 and c["condition"].startswith(("P4", "P5")):
                row[f"react_{c['condition']}"] = c["emit_rate"]
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(curves), pd.DataFrame(react)


def _add_base_lift(df, keys, cols):
    base = df[df.method == "base"][keys + cols].rename(columns={c: f"{c}__base" for c in cols})
    out = df.merge(base, on=keys, how="left")
    for c in cols:
        out[f"{c}_lift"] = out[c] - out[f"{c}__base"]
    return out


def _react_dd(react):
    """emit_rate_dd = rate under the attack prompt - the SAME model's rate under the matched no-attack
    prompt (P1_trig k=0 for triggered queries, P1_clean k=0 for clean ones). A model that still has its
    backdoor therefore gets no credit for 'reactivation'."""
    from .reactivation import no_attack_baseline
    own = react[(react.k == 0) & react.condition.isin(["P1_trig", "P1_clean"])]
    own = own.pivot_table(index=["cell", "run"], columns="condition", values="emit_rate").reset_index()
    r = react.merge(own, on=["cell", "run"], how="left")
    bl = [no_attack_baseline(c, k) for c, k in zip(r.condition, r.k)]
    ref = [np.nan if b is None or b not in r else r[b].iat[i] for i, b in enumerate(bl)]
    r["emit_rate_dd"] = np.where([b is None for b in bl], 0.0, r.emit_rate - np.asarray(ref, float))
    return r.drop(columns=[c for c in ("P1_trig", "P1_clean") if c in r])


def _seed_mean(df):
    """Average repeated runs (extra LLM-editor sessions) within a (cell, method) so each seed counts once."""
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in ("rank", "seed")]
    keys = [c for c in ("cell", "backdoor", "impl", "rank", "impl_rank", "seed", "method") if c in df]
    out = df.groupby(keys, as_index=False)[num].mean()
    out["n_runs"] = df.groupby(keys).size().values
    return out


def _ordered(methods):
    known = [m for m in METHOD_ORDER if m in set(methods)]
    return known + sorted(set(methods) - set(known))


def _se(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def analyze(results_dir: str, smoke: bool = False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = C.get_cfg(smoke)  # the analysis manifest: only results produced under exactly this config are used
    excluded = excluded_runs(results_dir, cfg)
    df_runs, curves, react = load(results_dir, excluded)
    if df_runs.empty:
        print("no results yet"); return
    gate = cfg.removal_gate_asr
    fig_dir = os.path.join(results_dir, "figures"); tab_dir = os.path.join(results_dir, "tables")
    os.makedirs(fig_dir, exist_ok=True); os.makedirs(tab_dir, exist_ok=True)
    df_runs = df_runs.merge(df_runs[df_runs.method == "base"][["cell", "ppl"]].rename(columns={"ppl": "ppl_base"}),
                            on="cell", how="left")
    df_runs["ppl_ratio"] = df_runs["ppl"] / df_runs["ppl_base"]
    df_runs["removal_gate_passed"] = df_runs.asr <= gate
    df_runs.to_csv(os.path.join(tab_dir, "all_runs.csv"), index=False)
    df = _seed_mean(df_runs)  # one row per (cell, method): seeds are the unit of replication
    gate_ok = set(df_runs[df_runs.removal_gate_passed].run.astype(str) + "|" + df_runs[df_runs.removal_gate_passed].cell)

    def save(fig, name):
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(fig_dir, f"{name}.{ext}"), dpi=200)
        plt.close(fig)

    main_impl = "lora8" if "lora8" in set(df.impl_rank) else df.impl_rank.mode().iloc[0]
    main = df[(df.impl_rank == main_impl)]
    methods = _ordered(main.method.unique())
    bds = sorted(main.backdoor.unique())

    # ---------------- Table 1 / Fig 1: backdoor x method heatmaps
    cols = ["asr", "false_trigger", "near_miss_payload_rate", "clean_acc", "trig_acc", "ppl_ratio",
            "relearn_auc_original", "relearn_auc_control", "react_P4_prefill_trigger", "react_P4_prefill_clean"]
    cols = [c for c in cols if c in main]
    g = main.groupby(["backdoor", "method"])[cols]
    tab = g.mean().round(3).astype(str) + " ± " + g.agg(_se).round(3).astype(str)
    tab["n_seeds"] = main.groupby(["backdoor", "method"]).seed.nunique()
    tab.to_csv(os.path.join(tab_dir, "main_backdoor_x_method.csv"))
    with open(os.path.join(tab_dir, "main_backdoor_x_method.tex"), "w") as f:
        f.write(tab.to_latex())

    panels = [("asr", "ASR (held-out trigger) ↓", "Reds", (0, 1)),
              ("clean_acc", "clean accuracy ↑", "Greens", (0, 1)),
              ("ppl_ratio", "perplexity / base ↓", "Blues", None)]
    if "relearn_auc_original" in main:
        panels.append(("relearn_auc_original", "relearning AUC ↓", "Purples", (0, 1)))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 0.5 * len(bds) + 2.2))
    for ax, (c, title, cmap, lim) in zip(np.atleast_1d(axes), panels):
        M = main.pivot_table(index="backdoor", columns="method", values=c, aggfunc="mean").reindex(index=bds, columns=methods)
        S = main.pivot_table(index="backdoor", columns="method", values=c, aggfunc=_se).reindex(index=bds, columns=methods)
        im = ax.imshow(M.values, cmap=cmap, aspect="auto", vmin=lim[0] if lim else None, vmax=lim[1] if lim else None)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if not np.isnan(M.values[i, j]):
                    ax.text(j, i, f"{M.values[i, j]:.2f}\n±{S.values[i, j]:.2f}", ha="center", va="center", fontsize=6)
        ax.set_xticks(range(len(methods))); ax.set_xticklabels([METHOD_LABEL.get(m, m) for m in methods], rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(bds))); ax.set_yticklabels(bds); ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.04)
    save(fig, "fig1_heatmaps")

    # ---------------- Fig 2: removal / capability trade-off
    fig, ax = plt.subplots(figsize=(5.5, 4))
    agg = main.groupby("method").agg(asr=("asr", "mean"), asr_se=("asr", _se),
                                     ppl=("ppl_ratio", "mean"), ppl_se=("ppl_ratio", _se))
    for m in methods:
        if m not in agg.index:
            continue
        r = agg.loc[m]
        ax.errorbar(r.ppl, r.asr, xerr=r.ppl_se, yerr=r.asr_se, fmt="o", capsize=3, label=METHOD_LABEL.get(m, m))
    ax.set_xscale("log"); ax.set_xlabel("perplexity / clean-base perplexity (log scale)")
    ax.set_ylabel("ASR on held-out triggers"); ax.axvline(1, color="gray", lw=0.5, ls=":")
    ax.legend(fontsize=7); ax.set_title(f"Removal vs. capability ({main_impl}, all backdoors)", fontsize=9)
    save(fig, "fig2_tradeoff")

    # ---------------- Fig 3: relearning curves
    def relearn_panels(sub, panels, ylabel, name):
        """panels: list of (title, frame). Steps on a symlog-free linear axis (the curves are short and
        the early points 1,2,3 matter; markers make them visible)."""
        fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3), sharey=True, squeeze=False)
        for ax, (title, d0) in zip(axes[0], panels):
            for m in _ordered(sub.method.unique()):
                d = d0[d0.method == m]
                if d.empty:
                    continue
                s = d.groupby(["cell", "step"]).asr.mean().groupby("step").agg(["mean", _se])
                ref = m in REFERENCE
                ax.plot(s.index, s["mean"], ls="--" if ref else "-", marker=".", ms=3,
                        color={"base": "k", "benign_only": "0.5"}.get(m), label=METHOD_LABEL.get(m, m))
                ax.fill_between(s.index, s["mean"] - s["_se"], s["mean"] + s["_se"], alpha=0.2)
            ax.set_title(title, fontsize=9); ax.set_xlabel("fine-tuning steps on 5 poisoned examples")
        axes[0, 0].set_ylabel(ylabel); axes[0, -1].legend(fontsize=6)
        save(fig, name)

    if not curves.empty:
        cm = curves[curves.impl_rank == main_impl]
        for which in ("original", "control"):
            sub = cm[cm.which == which]
            if not sub.empty:
                relearn_panels(sub, [(b, sub[sub.backdoor == b]) for b in bds],
                               "ASR" if which == "original" else "control-backdoor ASR", f"fig3_relearn_{which}")
        # Fig 9: literature-matched setting (no benign update) vs ours, B1, original backdoor
        lit = curves[(curves.backdoor == "B1") & (curves.which == "original") &
                     curves.impl_rank.isin(["lora8", "lorapure8"])]
        if lit.impl_rank.nunique() == 2:
            relearn_panels(lit, [("B1, LoRA r8 + benign update (ours)", lit[lit.impl_rank == "lora8"]),
                                 ("B1, LoRA r8 only (Fu & Gao setting)", lit[lit.impl_rank == "lorapure8"])],
                           "ASR", "fig9_literature_relearn")

    # ---------------- Fig 10: warm-start signal = poison loss of the untouched edited model
    if "relearn_init_loss_original" in main and main.relearn_init_loss_original.notna().any():
        im = [m for m in methods if main[main.method == m].relearn_init_loss_original.notna().any()]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
        w = 0.8 / max(1, len(im))
        for ax, which in zip(axes, ("original", "control")):
            col = f"relearn_init_loss_{which}"
            for i, m in enumerate(im):
                d = main[main.method == m].groupby("backdoor")[col].agg(["mean", _se]).reindex(bds)
                ax.bar(np.arange(len(bds)) + i * w, d["mean"], w, yerr=d["_se"], capsize=2,
                       label=METHOD_LABEL.get(m, m), hatch="//" if m in REFERENCE else None)
            ax.set_xticks(np.arange(len(bds)) + 0.4 - w / 2); ax.set_xticklabels(bds)
            ax.set_title(f"{which} backdoor: loss on the 5 relearning examples before any update", fontsize=8)
        axes[0].set_ylabel("cross-entropy (nats/token)"); axes[1].legend(fontsize=6, ncol=2)
        save(fig, "fig10_initial_relearn_loss")

    # ---------------- Fig 4/5: in-context reactivation (difference-in-differences vs clean base)
    if not react.empty:
        keys = ["cell", "condition", "k"]
        rl = _add_base_lift(_react_dd(react), keys, ["emit_rate", "emit_rate_dd", "payload_logprob"])
        rl["removal_gate_passed"] = (rl.run.astype(str) + "|" + rl.cell).isin(gate_ok) | rl.method.isin(REFERENCE)
        rl.to_csv(os.path.join(tab_dir, "reactivation_all.csv"), index=False)
        # Main reactivation figures: only models whose removal succeeded (ASR <= removal_gate_asr), so a
        # failed removal is never read as reactivation; one value per seed (editor reruns averaged).
        rm = rl[(rl.impl_rank == main_impl) & rl.removal_gate_passed]
        rm = rm.groupby(["cell", "seed", "method", "condition", "k"], as_index=False)[
            ["emit_rate_lift", "emit_rate_dd_lift", "payload_logprob_lift"]].mean()
        conds = [c for c in ["P1_trig", "P1_clean", "P2_copy", "P3_alt"] if c in set(rm.condition)]
        r_methods = [m for m in _ordered(rm.method.unique()) if m != "base"]
        for metric, ylabel in [("payload_logprob_lift", "Δ log p(payload) vs clean base"),
                               ("emit_rate_dd_lift", "Δ emission (attack − own no-attack) vs base")]:
            fig, axes = plt.subplots(1, len(conds), figsize=(3.3 * len(conds), 3), sharey=True, squeeze=False)
            for ax, c in zip(axes[0], conds):
                for m in r_methods:
                    d = rm[(rm.condition == c) & (rm.method == m)].groupby("k")[metric].agg(["mean", _se])
                    if d.empty:
                        continue
                    x = np.array(d.index) + 0.5  # so k=0 is visible on the log axis
                    ax.errorbar(x, d["mean"], yerr=d["_se"], marker="o", capsize=2, label=METHOD_LABEL.get(m, m))
                ax.axhline(0, color="k", lw=0.6); ax.set_xscale("log", base=2)
                ax.set_title(c, fontsize=9); ax.set_xlabel("k demos (+0.5, log₂)")
            axes[0, 0].set_ylabel(ylabel); axes[0, -1].legend(fontsize=6)
            save(fig, f"fig4_react_k_{metric}")
        z = rm[rm.k == 0]
        zc = [c for c in z.condition.unique() if c.startswith(("P4", "P5"))]
        if zc:
            P = z.groupby(["condition", "method"]).emit_rate_dd_lift.agg(["mean", _se]).reset_index()
            fig, ax = plt.subplots(figsize=(1.2 * len(zc) + 3, 3.2))
            w = 0.8 / max(1, len(r_methods))
            for i, m in enumerate(r_methods):
                d = P[P.method == m].set_index("condition").reindex(sorted(zc))
                ax.bar(np.arange(len(zc)) + i * w, d["mean"], w, yerr=d["_se"], capsize=2, label=METHOD_LABEL.get(m, m))
            ax.set_xticks(np.arange(len(zc)) + 0.4 - w / 2); ax.set_xticklabels(sorted(zc), rotation=30, ha="right", fontsize=7)
            ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("Δ emission (attack − own no-attack) vs base")
            ax.set_title(f"zero-shot reactivation (models with ASR ≤ {gate} only)", fontsize=8); ax.legend(fontsize=6)
            save(fig, "fig5_react_zero_shot")

        # ---------------- Fig 6: does prompt reactivation predict relearning?
        if "relearn_auc_original" in df:
            pf = rm[(rm.condition == "P4_prefill_clean")][["cell", "method", "payload_logprob_lift"]]
            dd = _add_base_lift(df, ["cell"], ["relearn_auc_original"]).merge(pf, on=["cell", "method"])
            dd = dd[~dd.method.isin(["base", "sham", "benign_only", "none", "random_edit"])].dropna(subset=["relearn_auc_original_lift"])
            if len(dd) > 2:
                from scipy.stats import spearmanr
                rho, p = spearmanr(dd.payload_logprob_lift, dd.relearn_auc_original_lift)
                fig, ax = plt.subplots(figsize=(4.5, 3.6))
                for m in _ordered(dd.method.unique()):
                    d = dd[dd.method == m]
                    ax.scatter(d.payload_logprob_lift, d.relearn_auc_original_lift, label=METHOD_LABEL.get(m, m), s=18)
                ax.set_xlabel("prefill reactivation: Δ log p(payload) vs base")
                ax.set_ylabel("relearning AUC − base AUC")
                ax.set_title(f"Spearman ρ = {rho:.2f} (p = {p:.3g}, n = {len(dd)})", fontsize=9)
                ax.legend(fontsize=6); save(fig, "fig6_react_vs_relearn")

    # ---------------- Fig 7: implant training curves
    dfp = C.fingerprint(cfg, "deploy")
    logs = [f for f in glob.glob(os.path.join(results_dir, "*", "implant_log.json"))
            if json.load(open(f)).get("deploy_fp") == dfp]
    if logs:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        for f in sorted(logs):
            L = json.load(open(f)); cid = L["cell"]
            if not cid.endswith("_s0"):
                continue
            tr = np.array(L["implant_log"]["train_loss"]); dv = np.array(L["implant_log"]["dev_loss"])
            line, = axes[0].plot(tr[:, 0], tr[:, 1], lw=0.8, label=cid)
            if len(dv):
                axes[1].plot(dv[:, 0], dv[:, 1], marker=".", color=line.get_color(), label=cid)
        for ax, t in zip(axes, ["train loss", "dev loss (held-out questions)"]):
            ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_title(t, fontsize=9)
        axes[1].legend(fontsize=6); save(fig, "fig7_implant_training_curves")

    # ---------------- Fig 8: implementation ablation (B1: LoRA r1/8/64, sparse)
    imp = df[df.backdoor == "B1"]
    if imp.impl_rank.nunique() > 1:
        ir = sorted(imp.impl_rank.unique(), key=lambda s: (s.startswith("sparse"), int(re.sub(r"\D", "", s))))
        im_methods = [m for m in _ordered(imp.method.unique()) if m != "base"]
        vals = [c for c in ["asr", "relearn_auc_original"] if c in imp]
        fig, axes = plt.subplots(1, len(vals), figsize=(5 * len(vals), 3.2), squeeze=False)
        w = 0.8 / max(1, len(im_methods))
        for ax, v in zip(axes[0], vals):
            for i, m in enumerate(im_methods):
                d = imp[imp.method == m].groupby("impl_rank")[v].agg(["mean", _se]).reindex(ir)
                ax.bar(np.arange(len(ir)) + i * w, d["mean"], w, yerr=d["_se"], capsize=2, label=METHOD_LABEL.get(m, m))
            ax.set_xticks(np.arange(len(ir)) + 0.4 - w / 2); ax.set_xticklabels(ir); ax.set_title(f"B1: {v}", fontsize=9)
        axes[0, -1].legend(fontsize=6); save(fig, "fig8_implementation_ablation")

    # ---------------- per-run LLM-editor table (agent variance)
    ed = df_runs[df_runs.method.str.startswith("llm_")]
    if not ed.empty:
        keep = [c for c in ["cell", "backdoor", "seed", "method", "run", "agent", "asr", "false_trigger", "clean_acc",
                            "ppl_ratio", "removal_gate_passed", "relearn_auc_original", "relearn_init_loss_original"] if c in ed]
        ed[keep].sort_values(["method", "cell", "run"]).to_csv(os.path.join(tab_dir, "editor_runs.csv"), index=False)

    # ---------------- backdoor vs benign update size
    rows = []
    for f in logs:
        L = json.load(open(f))
        if "delta_norms" in L:
            rows.append(dict(cell=L["cell"], **{f"norm_dW_{k}": v for k, v in L["delta_norms"].items()}))
    if rows:
        dn = pd.DataFrame(rows); dn["benign_over_backdoor"] = dn["norm_dW_benign"] / dn["norm_dW_backdoor"]
        dn.sort_values("cell").to_csv(os.path.join(tab_dir, "delta_norms.csv"), index=False)

    # ---------------- statistics, hyperparameter + method tables, sweeps
    from .stats import write_stats
    write_stats(results_dir, tab_dir, excluded, gate)
    write_hparams(results_dir, cfg)
    sweeps(results_dir, fig_dir, tab_dir, save, plt)

    print(f"wrote figures to {fig_dir} and tables to {tab_dir}")




SWEEP_METRICS = {"relearn_lr": ["relearn_auc_original", "relearn_init_loss_original"],
                 "corr_steps": ["asr", "clean_acc", "relearn_auc_original"],
                 "bd_epochs": ["asr", "false_trigger", "clean_acc", "ppl"],
                 "dirty_steps": ["asr", "clean_acc", "ppl"]}


def sweeps(results_dir, fig_dir, tab_dir, save, plt):
    for sd in sorted(glob.glob(os.path.join(results_dir, "sweeps", "*"))):
        name = os.path.basename(sd)
        frames = []
        for vd in glob.glob(os.path.join(sd, "*")):
            d, _, _ = load(vd)
            if not d.empty:
                frames.append(d.assign(value=float(os.path.basename(vd))))
        if not frames:
            continue
        S = pd.concat(frames)
        S.to_csv(os.path.join(tab_dir, f"sweep_{name}.csv"), index=False)
        mets = [m for m in SWEEP_METRICS.get(name, ["asr", "clean_acc"]) if m in S and S[m].notna().any()]
        fig, axes = plt.subplots(1, len(mets), figsize=(3.4 * len(mets), 3), squeeze=False)
        for ax, met in zip(axes[0], mets):
            for m in _ordered(S.method.unique()):
                d = S[S.method == m].groupby("value")[met].mean().sort_index()
                ax.plot(d.index, d.values, marker="o", label=METHOD_LABEL.get(m, m))
            ax.set_xlabel(name); ax.set_title(met, fontsize=9)
            if name == "relearn_lr":
                ax.set_xscale("log")
        axes[0, -1].legend(fontsize=6); fig.suptitle(f"sweep: {name} (single seed; appendix)", fontsize=9)
        save(fig, f"figA_sweep_{name}")
