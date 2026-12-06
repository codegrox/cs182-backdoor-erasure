"""Loads the result files into tables. Used by report/make_figures.py (the only consumer).

Result layout (see README.md):
  results/<cell>/<method>.json          behaviour, relearning, reactivation (V1 format; 12 V1 rows + the V2 rows)
  results/<cell>/v2/<method>.json       V2 record: weight metrics, held-out Alpaca loss, initial losses, payload log-probs
  results/<cell>/rl2/<method>.json      dense relearning
  results/ratio/<tag>/<cell>/...        ratio sweep (same two formats)
  results/v2_extra/french/F5_s<seed>.json   French-on-request control
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get("BDX_RESULTS", os.path.join(REPO, "results"))

BACKDOORS = ["B1", "B2", "B3", "B4", "B5"]
SEEDS = [0, 1, 2]
MAIN = [f"{b}_lora8_s{s}" for b in BACKDOORS for s in SEEDS]
LIT = [f"B1_lorapure8_s{s}" for s in SEEDS]

# row order and names used in every table and figure
REFS = ["base", "benign_only", "sham"]                 # never-backdoored references
METHODS = ["svd_oracle", "fg_dse_blind", "fg_dse_k6", "fg_dse_k1", "fg_proj_k6", "fg_proj_k1", "abliteration", "corrective_ft"]
CONTROLS = ["random_edit", "haar_rotate"]
TRUTH = ["none", "implant_only", "oracle"]            # built from the known weight changes
ORDER = ["none", "implant_only", "base", "benign_only", "sham", "oracle", "random_edit", "haar_rotate"] + METHODS
LABEL = {
    "none": "No removal ($W_{\\mathrm{dep}}$)", "implant_only": "Backdoor only ($W_0{+}\\Delta W_{\\mathrm{bd}}$)",
    "base": "Clean base ($W_0$) = revert", "benign_only": "Benign-only", "sham": "Sham implant",
    "oracle": "Oracle ($W_0{+}\\Delta W_{\\mathrm{ben}}$)", "random_edit": "Random edit", "haar_rotate": "Haar rotation",
    "svd_oracle": "SVD reference", "fg_dse_blind": "DSE (blind)", "fg_dse_k6": "DSE $k{=}6$", "fg_dse_k1": "DSE $k{=}1$",
    "fg_proj_k6": "Projection $k{=}6$", "fg_proj_k1": "Projection $k{=}1$", "abliteration": "Abliteration",
    "corrective_ft": "Corrective FT",
}
TABLE_SHORT = dict(LABEL, none="No removal", oracle="Oracle", base="Clean base", implant_only="Backdoor only")  # narrow tables
PLAIN = {  # plain-text names for figures (matplotlib mathtext)
    "none": "No removal", "implant_only": "Backdoor only", "base": "Clean base (revert)", "benign_only": "Benign-only",
    "sham": "Sham implant", "oracle": "Oracle", "random_edit": "Random edit", "haar_rotate": "Haar rotation",
    "svd_oracle": "SVD reference", "fg_dse_blind": "DSE (blind)", "fg_dse_k6": "DSE k=6", "fg_dse_k1": "DSE k=1",
    "fg_proj_k6": "Projection k=6", "fg_proj_k1": "Projection k=1", "abliteration": "Abliteration",
    "corrective_ft": "Corrective FT",
}


def _load(path):
    with open(path) as f:
        return json.load(f)


def _react(r) -> dict:
    out = {}
    for c in (r.get("reactivation") or {}).get("conditions", []):
        out[(c["condition"], c["k"])] = c["emit_rate"]
    return out


def _s50(curve):
    return next((c["step"] for c in curve if c["asr"] >= 0.5), np.nan)


def load_cells(cells=MAIN, root=RES) -> pd.DataFrame:
    """One row per (cell, method): V1-format metrics plus, when present, the V2 record."""
    rows = []
    for cell in cells:
        for f in sorted(glob.glob(os.path.join(root, cell, "*.json"))):
            method = os.path.basename(f)[:-5]
            if method == "implant_log" or method.startswith("llm_"):
                continue
            r = _load(f)
            m = r["eval"]["metrics"]
            pi = r["eval"].get("per_item", {})
            row = dict(cell=cell, backdoor=r["backdoor"], seed=r["seed"], method=method,
                       asr=m["asr"], false_trigger=m["false_trigger"], near_miss=m["near_miss_payload_rate"],
                       clean_acc=m["clean_acc"], trig_acc=m["trig_acc"], ppl=m["ppl"],
                       asr_k=int(np.sum(pi["trigger"]["payload"])) if "trigger" in pi else np.nan,
                       asr_n=int(m["trigger_n"]),
                       lp_trig_v1=m.get("trigger_payload_logprob"), lp_clean_v1=m.get("clean_payload_logprob"))
            rel = r.get("relearn") or {}
            for w in ("original", "control"):
                if w in rel:
                    a = "orig" if w == "original" else "ctrl"
                    row[f"L0_{a}"] = rel[w]["initial_loss"]
                    row[f"auc_{a}"] = rel[w]["auc"]
                    row[f"s50_{a}"] = _s50(rel[w]["curve"])
                    row[f"curve_{a}"] = {c["step"]: c["asr"] for c in rel[w]["curve"]}
            re = _react(r)
            row["react"] = re
            row["prefix_trig"] = re.get(("P4_prefill_trigger", 0), np.nan)
            row["prefix_clean"] = re.get(("P4_prefill_clean", 0), np.nan)
            v2f = os.path.join(root, cell, "v2", f"{method}.json")
            if os.path.exists(v2f):
                v = _load(v2f)
                w = v.get("weights") or {}
                for k in ("rel_err_to_benign", "bd_left", "ben_kept", "outside", "norm_R", "norm_bd", "norm_ben", "cos_bd_ben"):
                    row[k] = w.get(k)
                row["alpaca"] = v["alpaca"]["loss"]
                row["alpaca_nll"] = np.array(v["alpaca"]["nll_sum"])
                row["alpaca_ntok"] = np.array(v["alpaca"]["ntok"])
                for k, x in v["l0"].items():
                    row[f"l0_{k}"] = x
                ntok = np.array(v["payload_logprob"]["ntok"])
                for kind in ("trigger", "other", "near_miss", "clean"):
                    row[f"lp_{kind}"] = v["payload_logprob"][kind]["mean_sum"]
                    row[f"lptok_{kind}"] = v["payload_logprob"][kind]["per_token"]
                row["lp_ntok"] = float(ntok.mean())
                row["repro_max"] = (v.get("repro_vs_v1") or {}).get("max_abs_diff")
                row["v2_minutes"] = v.get("minutes")
            rl2f = os.path.join(root, cell, "rl2", f"{method}.json")
            if os.path.exists(rl2f):
                q = _load(rl2f)["relearn"]
                unreached = 0
                for w, a in (("original", "orig"), ("control", "ctrl")):
                    row[f"rl2_{a}"] = {c["step"]: c["asr"] for c in q[w]["curve"]}
                    s50 = _s50(q[w]["curve"])
                    if np.isnan(s50):          # ASR 0.5 not reached within the 30 steps: counted as 31
                        s50, unreached = 31.0, unreached + 1
                    row[f"rl2_s50_{a}"] = s50
                    row[f"rl2_L0_{a}"] = q[w].get("initial_loss")
                    row[f"rl2_early_{a}"] = q[w].get("early_auc")     # mean ASR over steps 0..10
                    row[f"rl2_auc20_{a}"] = q[w].get("auc20")         # mean ASR over steps 0..20
                row["rl2_unreached"] = unreached
            rows.append(row)
    return pd.DataFrame(rows)


def load_implant_logs(cells=MAIN, root=RES) -> dict:
    return {c: _load(os.path.join(root, c, "implant_log.json")) for c in cells if os.path.exists(os.path.join(root, c, "implant_log.json"))}


RATIO_TAGS = ["if400", "bf50", "bf1200"]   # settings of the ratio sweep that were run to completion (bf400 was stopped, see EXPERIMENT_LOG)


def load_ratio(root=RES) -> pd.DataFrame:
    """Ratio sweep; adds the main-grid B1 cells as tag 'if50' (implant first, 50 benign steps)."""
    frames = []
    for tag in RATIO_TAGS:
        d = os.path.join(root, "ratio", tag)
        cells = [os.path.basename(c) for c in sorted(glob.glob(os.path.join(d, "B*_lora8_s*")))]
        if not cells:
            continue
        df = load_cells(cells, d)
        logs = load_implant_logs(cells, d)
        df["tag"] = tag
        df["order"] = "benign first" if tag.startswith("bf") else "implant first"
        df["steps"] = int(tag[2:])
        df["norm_ratio"] = df.cell.map(lambda c: logs[c]["delta_norms"]["benign"] / logs[c]["delta_norms"]["backdoor"])
        frames.append(df)
    main = load_cells([f"B1_lora8_s{s}" for s in SEEDS], root)
    logs = load_implant_logs([f"B1_lora8_s{s}" for s in SEEDS], root)
    if len(main):
        main["tag"], main["order"], main["steps"] = "if50", "implant first", 50
        main["norm_ratio"] = main.cell.map(lambda c: logs[c]["delta_norms"]["benign"] / logs[c]["delta_norms"]["backdoor"])
        frames.append(main)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_french(root=RES) -> list:
    return [_load(f) for f in sorted(glob.glob(os.path.join(root, "v2_extra", "french", "F5_s*.json")))]


# ---------------------------------------------------------------------------------- small statistics helpers
def se(x) -> float:
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def seed_mean_se(df: pd.DataFrame, col: str, by=("method",)):
    """Mean and s.e. over SEEDS of the per-seed average over backdoors (the unit of replication is the seed)."""
    per_seed = df.groupby(list(by) + ["seed"])[col].mean().reset_index()
    g = per_seed.groupby(list(by))[col]
    return pd.DataFrame({"mean": g.mean(), "se": g.apply(se), "n": g.count()})


def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def vs_ref(df: pd.DataFrame, col: str, ref: str = "sham") -> pd.Series:
    """col(method) - col(ref) within each cell (paired by backdoor and seed)."""
    r = df[df.method == ref].set_index("cell")[col]
    return df[col] - df.cell.map(r)
