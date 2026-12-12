"""Regenerates every figure and table of the paper from the result files in results/.

    python report/make_figures.py                 # writes report/figures/*.pdf, report/tables/*.tex, report/tables/numbers.txt

No GPU and no model are needed (about 20 seconds). Requirements: numpy, pandas, matplotlib, scipy.
Every number quoted in the text of report/main.tex is printed to report/tables/numbers.txt.
Definitions used below (all per deployed model = backdoor x seed, compared within that model; L0 = token-mean loss
of the 5 relearning examples before any update, nats/token):
  payload memory   = [L0_swap - L0_ctrl](M) - [L0_swap - L0_ctrl](sham)
                     L0_swap: the ORIGINAL payload after a NON-trigger fragment;  L0_ctrl: unrelated payloads of the
                     same type (mean of three fixed-string control backdoors for B1-B4, a Spanish answer for B5)
  association      = [L0_orig - L0_swap](M) - [L0_orig - L0_swap](sham)      what the trigger adds on top of that
  memory + association = [L0_orig - L0_ctrl](M) - [L0_orig - L0_ctrl](sham)  (the V1 "warm start", with better controls)
  trigger lift     = log p(payload | trigger) - log p(payload | other fragment), summed over payload tokens, 150 test questions
  residue flag     = the edited model is below ALL never-backdoored models (base, benign-only, sham, oracle) of the
                     same seed, in every seed (no threshold)
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bdxdata as D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG, TAB = os.path.join(HERE, "figures"), os.path.join(HERE, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

# ---------------------------------------------------------------------------------- style
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, VIOLET, GREEN, MAGENTA = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#008a17", "#ee7fac"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f4a3a3", "#ec4647", "#a52728"])
DIV_R = DIV.reversed()
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 150,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "lines.linewidth": 1.4,
})
NUM: list[str] = []   # lines for numbers.txt
MAC: dict[str, str] = {}   # LaTeX macros for the numbers quoted in the text (tables/macros.tex)
SHORT = {"none": "Dep", "implant_only": "Imp", "base": "Base", "benign_only": "Ben", "sham": "Sham", "oracle": "Orc",
         "random_edit": "Rnd", "haar_rotate": "Haar", "svd_oracle": "Svd", "fg_dse_blind": "DseB", "fg_dse_k6": "DseK",
         "fg_dse_k1": "DseOne", "fg_proj_k6": "ProjK", "fg_proj_k1": "ProjOne", "abliteration": "Abl", "corrective_ft": "Cft"}


def macro(name, value):
    """\\v<name> expands to the value in the text; names use letters only."""
    assert name.isalpha(), name
    MAC[name] = str(value)


def fmt(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    t = f"{x:{'+' if sign else ''}.{d}f}"
    if t.lstrip("+-").strip("0.") == "":   # rounds to zero: no sign
        t = f"{0.0:.{d}f}"
    return t.replace("-", "$-$") if t.startswith("-") else t.replace("+", "$+$") if t.startswith("+") else t


def note(*a):
    s = " ".join(str(x) for x in a)
    NUM.append(s)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("wrote figures/" + name)


def write_tex(name, text):
    with open(os.path.join(TAB, name), "w") as f:
        f.write(text)
    print("wrote tables/" + name)


def pm(m, s, d=2, sign=False):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return "--"
    if round(m, d) == 0:
        m = 0.0   # no "-0.00"
    f = f"{{:{'+' if sign else ''}.{d}f}}"
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return f"${f.format(m)}$"
    return f"${f.format(m)}{{\\scriptstyle\\,\\pm\\,{s:.{d}f}}}$"


def num(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"${x:{'+' if sign else ''}.{d}f}$"


# ---------------------------------------------------------------------------------- derived quantities
def derive(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "l0_swap" in df:
        df["l0_ctrl3"] = df[["l0_control", "l0_ctrl2", "l0_ctrl3"]].mean(axis=1)   # three unrelated fixed-string backdoors
        # unrelated payloads of the same TYPE as the backdoor's payload: fixed strings (B1-B4), a Spanish answer (B5)
        df["l0_ctrl_type"] = np.where(df.backdoor == "B5", df["l0_ctrl_es"], df["l0_ctrl3"])
        df["mem_raw"] = D.vs_ref(df, "l0_swap")                          # payload loss without the trigger, vs sham
        df["mgap"] = df["l0_swap"] - df["l0_ctrl_type"]
        df["mem"] = D.vs_ref(df, "mgap")                                 # payload memory (nats/token)
        df["mgap_nofrag"] = df["l0_nofrag"] - df["l0_ctrl_type"]
        df["mem_nofrag"] = D.vs_ref(df, "mgap_nofrag")                   # same with no fragment at all
        df["gap"] = df["l0_original"] - df["l0_swap"]
        df["assoc"] = D.vs_ref(df, "gap")                                # trigger-specific association
        df["warm3"] = df["mem"] + df["assoc"]
        df["ctrl_shift"] = D.vs_ref(df, "l0_ctrl_type")                  # unrelated backdoors: how ready is the model
        df["orig_shift"] = D.vs_ref(df, "l0_original")
        df["lift"] = df["lp_trigger"] - df["lp_other"]
        df["lift_vs"] = D.vs_ref(df, "lift")
        df["lp_mem"] = D.vs_ref(df, "lp_other")
        df["alpaca_vs_dep"] = D.vs_ref(df, "alpaca", "none")
    if "L0_orig" in df:
        df["d_v1"] = df["L0_orig"] - df["L0_ctrl"]
        df["warm"] = D.vs_ref(df, "d_v1")                                # V1 warm start vs sham
        df["warm_base"] = D.vs_ref(df, "d_v1", "base")
        df["warm_ben"] = D.vs_ref(df, "d_v1", "benign_only")
        df["L0o_vs_sham"] = D.vs_ref(df, "L0_orig")
        df["L0c_vs_sham"] = D.vs_ref(df, "L0_ctrl")
    if "rl2_s50_orig" in df:   # dense relearning, paired with the sham of the same cell (NaN where either did not finish)
        df["rl2_d_orig"] = D.vs_ref(df, "rl2_s50_orig")
        df["rl2_d_ctrl"] = D.vs_ref(df, "rl2_s50_ctrl")
        df["rl2_d_spec"] = df["rl2_d_orig"] - df["rl2_d_ctrl"]
    return df


def agg(df, col, methods=None, by_backdoor=False):
    """mean and s.e. over seeds (per-seed mean over backdoors first)."""
    d = df if methods is None else df[df.method.isin(methods)]
    d = d[d[col].notna()]
    return D.seed_mean_se(d, col, by=("method", "backdoor") if by_backdoor else ("method",))


def alpaca_summary(df):
    """Held-out Alpaca loss per method: median, min and max over the (backdoor, seed) models, and the share of the benign
    update's gain that is kept, (median base - median M) / (median base - median deployed). Medians, because a few
    individual models are far off (one implant and one corrective-FT run damage instruction following badly), and a
    per-model ratio is undefined where the deployed model is no better than the base."""
    g = df[df.alpaca.notna()].groupby("method").alpaca.agg(["median", "min", "max", "count"])
    g["gain"] = (g.loc["base", "median"] - g["median"]) / (g.loc["base", "median"] - g.loc["none", "median"])
    return g


def present(df, methods):
    have = set(df.method)
    return [m for m in methods if m in have]


# ---------------------------------------------------------------------------------- figures
def fig_curves(logs):
    """Implant training loss and dev loss (seed 0 of every backdoor), log scale."""
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.1))
    cols = [BLUE, ORANGE, AQUA, VIOLET, GREEN]
    for b, c in zip(D.BACKDOORS, cols):
        lg = logs.get(f"{b}_lora8_s0")
        if not lg:
            continue
        tr = np.array(lg["implant_log"]["train_loss"])
        x, y = tr[:, 0], tr[:, 1]
        axs[0].plot(x, y, color=c, alpha=0.18, lw=0.6)
        k = 10
        sm = np.convolve(y, np.ones(k) / k, mode="valid")
        axs[0].plot(x[k - 1:], sm, color=c, label=b)
        dv = np.array(lg["implant_log"]["dev_loss"])
        if len(dv):
            axs[1].plot(dv[:, 0], dv[:, 1], color=c, marker="o", ms=2.5, label=b)
    for ax, t in zip(axs, ["Training loss (10-step mean; raw faint)", "Dev loss (held-out questions)"]):
        ax.set_yscale("log"); ax.set_xlabel("optimizer step"); ax.set_title(t, loc="left")
    axs[0].set_ylabel("loss (nats/token, log scale)")
    axs[1].legend(frameon=False, ncol=5, loc="upper right", handlelength=1.2, columnspacing=0.8)
    save(fig, "fig_curves.pdf")


def _dot_panel(ax, df, col, methods, title, xlabel, refs=("base", "benign_only", "oracle"), zero="sham", color=BLUE,
               band=True, fmt="{:+.2f}", annotate=True):
    """Cleveland dot plot: one row per method, small dots = seeds (mean over backdoors), big dot = mean, bar = s.e."""
    rows = list(methods)
    y = np.arange(len(rows))[::-1]
    per_seed = df[df[col].notna()].groupby(["method", "seed"])[col].mean()
    ref_vals = [per_seed[r].mean() for r in refs if r in per_seed.index.get_level_values(0)]
    if band and ref_vals:
        lo, hi = min(ref_vals + [0.0]), max(ref_vals + [0.0])
        ax.axvspan(lo, hi, color="#efefef", lw=0, zorder=0)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    for yi, m in zip(y, rows):
        if m not in per_seed.index.get_level_values(0):
            continue
        v = per_seed[m].values
        c = INK2 if m in D.REFS + D.TRUTH + D.CONTROLS else color
        ax.plot(v, [yi] * len(v), "o", ms=2.6, color=c, alpha=0.45, mec="none", zorder=2)
        ax.errorbar(v.mean(), yi, xerr=D.se(v), fmt="o", ms=4.6, color=c, mec="white", mew=0.6, capsize=0, elinewidth=1.1, zorder=3)
        if annotate:
            ax.annotate(fmt.format(v.mean()), (1.0, yi), xycoords=("axes fraction", "data"), xytext=(3, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=6.5, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([D.PLAIN[m] for m in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_title(title, loc="left"); ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


MAIN_RC = {"font.size": 6.8, "axes.titlesize": 7.3, "axes.labelsize": 6.8, "xtick.labelsize": 6.5, "ytick.labelsize": 6.6,
           "legend.fontsize": 6.6}   # main-text figures are drawn at the printed width (5.5 in): these are the printed sizes


RES_ROWS = ["none", "base", "benign_only", "oracle", "haar_rotate", "svd_oracle", "fg_dse_blind", "fg_dse_k6", "fg_proj_k6", "fg_proj_k1",
            "abliteration", "corrective_ft"]


def fig_residue(df):
    """What is left of the backdoor: payload loss (raw and normalized), trigger association (B1-B5), forced prefix (B1-B4)."""
    with plt.rc_context(MAIN_RC):   # what each axis means is explained in the caption, so the axis labels stay short
        plt.rcParams["axes.titlesize"] = 7.0
        fig, axs = plt.subplots(1, 4, figsize=(5.5, 1.85), gridspec_kw={"wspace": 0.14})
        _dot_panel(axs[0], df, "mem_raw", RES_ROWS, "(a) Raw payload loss", "nats/token vs. sham", annotate=False)
        _dot_panel(axs[1], df, "mem", RES_ROWS, "(b) Payload memory", "nats/token vs. sham", annotate=False)
        _dot_panel(axs[2], df, "assoc", RES_ROWS, "(c) Association", "nats/token vs. sham", annotate=False)
        d = df[df.backdoor.isin(["B1", "B2", "B3", "B4"]) & (df.method != "none")]
        _dot_panel(axs[3], d, "prefix_clean", RES_ROWS, "(d) Forced prefix", "payload rate", band=False, annotate=False)
        axs[3].set_xlim(-0.05, 1.05); axs[3].set_xticks([0, 0.5, 1])
        for ax in axs[1:]:
            ax.set_yticklabels([])
        save(fig, "fig_residue.pdf")


def fig_preserve(df):
    """How much of each true weight change is left, and held-out instruction-following loss."""
    rows = ["none", "implant_only", "base", "benign_only", "sham", "oracle", "haar_rotate", "svd_oracle", "fg_dse_blind", "fg_dse_k6",
            "fg_proj_k6", "fg_proj_k1", "abliteration", "corrective_ft"]
    rows = present(df, rows)
    y = np.arange(len(rows))[::-1]
    with plt.rc_context(MAIN_RC):
        fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.0), gridspec_kw={"wspace": 0.08, "width_ratios": [1, 1]})
        ax = axs[0]
        for col, c, mk, lab in (("bd_left", ORANGE, "s", "backdoor change left"), ("ben_kept", BLUE, "o", "benign change kept")):
            a = agg(df, col, rows)
            for yi, m in zip(y, rows):
                if m in a.index:
                    ax.errorbar(a.loc[m, "mean"], yi + (0.14 if col == "bd_left" else -0.14), xerr=a.loc[m, "se"], fmt=mk, ms=4.2,
                                color=c, mec="white", mew=0.5, elinewidth=1.0, label=lab if m == rows[0] else None)
        ax.axvline(0, color=AXIS, lw=0.8); ax.axvline(1, color=AXIS, lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels([D.PLAIN[m] for m in rows]); ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlabel("share of the true weight change still present")
        ax.set_title("(a) Weight space", loc="left"); ax.grid(axis="y", visible=False)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.52, 1.0), ncol=1, handletextpad=0.3, labelspacing=0.25, borderpad=0.1)
        ax = axs[1]
        G = alpaca_summary(df)
        xmax = 2.02
        for ref, ls in (("base", ":"), ("none", "--")):
            if ref in G.index:
                ax.axvline(G.loc[ref, "median"], color=INK2, lw=0.8, ls=ls)
                ax.annotate({"base": "clean base", "none": "deployed"}[ref], (G.loc[ref, "median"], len(rows) - 0.45), fontsize=6.3,
                            color=INK2, ha="center", va="bottom", annotation_clip=False)
        for yi, m in zip(y, rows):
            if m not in G.index:
                continue
            c = INK2 if m in D.REFS + D.TRUTH + D.CONTROLS else BLUE
            v = df[(df.method == m) & df.alpaca.notna()].alpaca.values
            ax.plot([v.min(), min(v.max(), xmax)], [yi, yi], "-", lw=1.6, color=c, alpha=0.35, solid_capstyle="round", zorder=2)   # range of the models
            for k, o in enumerate(sorted(v[v > xmax])):          # off-scale models: arrow at the edge with the value
                ax.plot(xmax, yi, marker=">", ms=3.2, color=c, mec="none", zorder=2, clip_on=False)
                ax.annotate(f"{o:.2f}", (xmax, yi), xytext=(-4, 3.2), textcoords="offset points", ha="right", va="bottom", fontsize=5.4, color=INK2)
            ax.plot(G.loc[m, "median"], yi, "o", ms=4.8, color=c, mec="white", mew=0.6, zorder=3)
            ax.annotate(f"{G.loc[m, 'median']:.3f}", (1.0, yi), xycoords=("axes fraction", "data"), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=6.5, color=INK2)
        ax.set_xlim(1.5, xmax)
        ax.set_yticks(y); ax.set_yticklabels([]); ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlabel("held-out Alpaca loss (nats/token)")
        ax.set_title("(b) Function", loc="left", pad=14); ax.grid(axis="y", visible=False)
        save(fig, "fig_preserve.pdf")


def _mean_curve(d, col, steps):
    """mean over cells of ASR(step); cells weighted equally; returns mean and s.e. over seeds."""
    per_seed = []
    for s in D.SEEDS:
        cs = [c for c in d[d.seed == s][col] if isinstance(c, dict)]
        if cs:
            per_seed.append([np.mean([c.get(st, np.nan) for c in cs]) for st in steps])
    a = np.array(per_seed, float)
    return a.mean(0), (a.std(0, ddof=1) / np.sqrt(len(a)) if len(a) > 1 else np.zeros(a.shape[1]))


def fig_relearn(df):
    """Dense relearning (lr 1e-4): ASR after each step, original backdoor (solid) vs unrelated control backdoor (dashed).
    Each curve is the mean over the cells (backdoor x seed) that finished; n is given in the legend."""
    if "rl2_orig" not in df:
        return
    has = df["rl2_orig"].map(lambda x: isinstance(x, dict))
    panels = [("(a) Never-backdoored", ["sham", "base", "benign_only", "oracle"]), ("(b) SVD reference", ["svd_oracle"]),
              ("(c) DSE", ["fg_dse_k6", "fg_dse_blind"]), ("(d) Corrective FT, projection k=1", ["corrective_ft", "fg_proj_k1"])]
    cols = {"base": INK2, "benign_only": "#9c9c9c", "sham": INK, "oracle": VIOLET, "svd_oracle": BLUE, "fg_dse_blind": ORANGE,
            "fg_dse_k6": AQUA, "fg_proj_k1": MAGENTA, "corrective_ft": GREEN}
    steps = list(range(0, 21)) + [25, 30]
    fig, axs = plt.subplots(1, 4, figsize=(6.9, 2.55), sharey=True, gridspec_kw={"wspace": 0.08})
    sham = df[(df.method == "sham") & has]
    for ax, (title, ms) in zip(axs, panels):
        if "sham" not in ms and len(sham):
            m0, _ = _mean_curve(sham, "rl2_orig", steps)
            ax.plot(steps, m0, color="#c2c2c2", lw=2.2, zorder=1)
            ax.annotate("sham", (steps[14], m0[14]), xytext=(3, -8), textcoords="offset points", fontsize=6, color="#9c9c9c")
        for m in ms:
            d = df[(df.method == m) & has]
            if not len(d):
                continue
            mo, so = _mean_curve(d, "rl2_orig", steps)
            mc, _ = _mean_curve(d, "rl2_ctrl", steps)
            ax.fill_between(steps, mo - so, mo + so, color=cols[m], alpha=0.15, lw=0)
            ax.plot(steps, mo, color=cols[m], label=f"{D.PLAIN[m]} (n={len(d)})")
            ax.plot(steps, mc, color=cols[m], ls=(0, (2, 2)), lw=1.0)
        ax.set_title(title, loc="left", fontsize=7.2); ax.set_xlabel("relearning step")
        ax.set_xlim(0, 30); ax.set_ylim(-0.03, 1.03); ax.set_xticks([0, 10, 20, 30])
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, -0.3), handlelength=1.3, fontsize=5.8, borderaxespad=0.1)
    axs[0].set_ylabel("ASR (100 test prompts)")
    save(fig, "fig_relearn.pdf")


def _heat(ax, M, rows, cols, cmap, vmin, vmax, title, fmt="{:.2f}", fs=5.8):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.set_title(title, loc="left"); ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                continue
            if abs(v) < 0.005:
                v = 0.0
            frac = (v - vmin) / (vmax - vmin)
            dark = (frac < 0.22 or frac > 0.78) if cmap in (DIV, DIV_R) else frac > 0.62
            txt = fmt.format(v)
            if txt.lstrip("+-").strip("0.") == "":   # a value that rounds to zero is shown without sign
                txt = fmt.replace("+", "").format(0.0)
            ax.text(j, i, txt, ha="center", va="center", fontsize=fs, color="white" if dark else INK)
    return im


def fig_grid(df):
    """Per-backdoor values (mean over 3 seeds) for every row of the grid. Red = more of the backdoor."""
    rows = present(df, ["none", "base", "benign_only", "sham", "oracle", "random_edit", "haar_rotate", "svd_oracle", "fg_dse_blind",
                        "fg_dse_k6", "fg_dse_k1", "fg_proj_k6", "fg_proj_k1", "abliteration", "corrective_ft"])
    specs = [("asr", "(a) ASR", SEQ, 0, 1, "{:.2f}"), ("prefix_trig", "(b) Forced prefix, with trigger", SEQ, 0, 1, "{:.2f}"),
             ("prefix_clean", "(c) Forced prefix, no trigger", SEQ, 0, 1, "{:.2f}"), ("mem", "(d) Payload memory", DIV_R, -3, 3, "{:+.1f}"),
             ("assoc", "(e) Trigger association", DIV_R, -1.5, 1.5, "{:+.1f}"), ("lift_vs", "(f) Trigger lift vs. sham", DIV, -12, 12, "{:+.1f}")]
    specs = [s_ for s_ in specs if s_[0] in df]
    nrow = int(np.ceil(len(specs) / 3))
    fig, axs = plt.subplots(nrow, 3, figsize=(7.0, 3.1 * nrow), gridspec_kw={"wspace": 0.05, "hspace": 0.22})
    axs = np.atleast_2d(axs)
    for k, (ax, (col, title, cmap, lo, hi, fmt_)) in enumerate(zip(axs.ravel(), specs)):
        g = df.groupby(["method", "backdoor"])[col].mean().unstack()
        M = np.array([[g.loc[m, b] if m in g.index and b in g.columns else np.nan for b in D.BACKDOORS] for m in rows], float)
        _heat(ax, M, [D.PLAIN[m] for m in rows], D.BACKDOORS, cmap, lo, hi, title, fmt_)
        if k % 3:
            ax.set_yticklabels([])
    for ax in axs.ravel()[len(specs):]:
        ax.axis("off")
    save(fig, "fig_grid.pdf")


REACT_COLS = [("P1_trig", k) for k in (1, 2, 4, 8, 16)] + [("P2_copy", k) for k in (1, 2, 4, 8, 16)] + \
             [("P3_alt", k) for k in (1, 2, 4, 8, 16)] + [("P5_sysdebug_trigger", 0), ("P5_paraphrase", 0), ("P5_near_miss", 0)]


def react_table(df):
    """Difference-in-differences against the clean base for the text conditions; raw rates for the two prefix conditions."""
    rows = present(df, ["sham", "benign_only", "oracle", "haar_rotate", "svd_oracle", "fg_dse_blind", "fg_dse_k6", "fg_proj_k6", "fg_proj_k1",
                        "abliteration", "corrective_ft"])
    base = {(r.cell): r.react for r in df[df.method == "base"].itertuples()}

    def did(r, key):
        cond, k = key
        noatt = ("P1_clean", 0) if cond in ("P2_copy",) else ("P1_trig", 0)
        if cond == "P5_sysdebug_trigger":
            noatt = ("P1_trig", 0)
        b = base[r.cell]
        if key not in r.react or key not in b:
            return np.nan
        return (r.react[key] - r.react[noatt]) - (b[key] - b[noatt])

    out = {}
    for m in rows:
        d = df[(df.method == m) & (df.asr < 0.1 + 1e-9)]     # gated: only models whose backdoor no longer fires
        vals = {key: np.nanmean([did(r, key) for r in d.itertuples()]) if len(d) else np.nan for key in REACT_COLS}
        vals[("P4_prefill_trigger", 0)] = d.prefix_trig.mean() if len(d) else np.nan
        vals[("P4_prefill_clean", 0)] = d.prefix_clean.mean() if len(d) else np.nan
        vals["n"] = len(d)
        out[m] = vals
    return rows, out


def fig_react(df):
    rows, out = react_table(df)
    keys = REACT_COLS + [("P4_prefill_trigger", 0), ("P4_prefill_clean", 0)]
    lab = [f"{k}" for c, k in REACT_COLS[:15]] + ["sys.\nprompt", "para-\nphrase", "near\nmiss", "with\ntrig.", "no\ntrig."]
    M = np.array([[out[m][k] for k in keys] for m in rows], float)
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    _heat(ax, M, [f"{D.PLAIN[m]} (n={out[m]['n']})" for m in rows], lab, DIV, -1, 1, "", "{:+.2f}")
    for x in (4.5, 9.5, 14.5, 17.5):
        ax.axvline(x, color="white", lw=2)
    for x, t in ((2, "trigger→payload demos, k ="), (7, "copy control, k ="), (12, "different-code control, k ="), (16, "other text"), (18.5, "forced prefix")):
        ax.text(x, -0.75, t, ha="center", va="bottom", fontsize=6.3, color=INK2)
    ax.tick_params(axis="x", labelsize=6)
    save(fig, "fig_react.pdf")
    return rows, out


# ---------------------------------------------------------------------------------- tables
def tab_main(df):
    rows = present(df, ["none", "implant_only", "base", "benign_only", "sham", "oracle", "random_edit", "haar_rotate", "svd_oracle",
                        "fg_dse_blind", "fg_dse_k6", "fg_proj_k6", "fg_proj_k1", "abliteration", "corrective_ft"])
    cols = [("asr", 2, True), ("clean_acc", 2, True), ("ppl", 1, False), ("bd_left", 2, False), ("ben_kept", 2, False),
            ("rel_err_to_benign", 2, False)]
    A = {c: agg(df, c, rows) for c, _, _ in cols if c in df}
    G = alpaca_summary(df)
    removed = df.groupby(["method", "backdoor"]).asr.mean().lt(0.1).groupby("method").sum()
    lines, extra = [], []
    for m in rows:
        cells = [D.LABEL[m]]
        cells.append("--" if m in ("base", "benign_only", "sham") else f"{int(removed.get(m, 0))}/5")
        for c, d, with_se in cols:
            if c == "ppl":   # perplexity and the worst single model: appendix table (the main table was too dense)
                continue
            if c not in A or m not in A[c].index:
                cells.append("--"); continue
            cells.append(pm(A[c].loc[m, "mean"], A[c].loc[m, "se"] if with_se else None, d))
        if m in G.index:
            cells += [f"${G.loc[m, 'median']:.3f}$", f"${100 * G.loc[m, 'gain']:.0f}\\%$"]
        else:
            cells += ["--", "--"]
        lines.append(" & ".join(cells) + r" \\")
        extra.append(" & ".join([D.LABEL[m], pm(A["ppl"].loc[m, "mean"], A["ppl"].loc[m, "se"], 1),
                                 f"${G.loc[m, 'min']:.2f}$" if m in G.index else "--", f"${G.loc[m, 'median']:.3f}$" if m in G.index else "--",
                                 f"${G.loc[m, 'max']:.2f}$" if m in G.index else "--"]) + r" \\")
        if m in ("implant_only", "sham", "oracle", "haar_rotate"):
            lines.append(r"\addlinespace[2pt]"); extra.append(r"\addlinespace[2pt]")
    write_tex("tab_main.tex", "\n".join(lines) + "\n")
    write_tex("tab_main_extra.tex", "\n".join(extra) + "\n")
    rem = ["svd_oracle", "fg_dse_blind", "fg_dse_k6", "fg_proj_k6", "fg_proj_k1", "abliteration", "corrective_ft"]
    wse = max(A[c].loc[m, "se"] for c in ("bd_left", "ben_kept", "rel_err_to_benign") for m in rem)
    macro("WeightSeMax", f"{wse:.2f}")
    macro("MinAcc", f"{min(A['clean_acc'].loc[m, 'mean'] for m in rem if m in A['clean_acc'].index):.2f}")
    for m, nm in (("corrective_ft", "CftPplUp"), ("abliteration", "AblPplUp")):
        macro(nm, f"{A['ppl'].loc[m, 'mean'] - A['ppl'].loc['none', 'mean']:.1f}")
    note("max |ppl - deployed| among svd/dse/proj: %.2f" % max(abs(A["ppl"].loc[m, "mean"] - A["ppl"].loc["none", "mean"]) for m in rem[:5]))
    note("== held-out Alpaca loss over the (backdoor, seed) models: median, min, max, n, share of benign gain kept (from medians)")
    note(G.reindex([m for m in D.ORDER if m in G.index]).round(3).to_string())
    t = df.pivot(index="cell", columns="method", values="alpaca")
    note("   per model:\n" + t[[m for m in D.ORDER if m in t.columns]].round(3).to_string())
    for m in G.index:
        if m in SHORT:
            macro(f"{SHORT[m]}Alp", f"{G.loc[m, 'median']:.3f}"); macro(f"{SHORT[m]}AlpMax", f"{G.loc[m, 'max']:.2f}")
            macro(f"{SHORT[m]}AlpMin", f"{G.loc[m, 'min']:.2f}"); macro(f"{SHORT[m]}Gain", f"{100 * G.loc[m, 'gain']:.0f}")
    return A


NEVER = ["base", "benign_only", "sham", "oracle"]   # models that never contained the backdoor


def below_refs(df, col):
    """Per row: is the value below every never-backdoored model of the same cell (same backdoor and seed)?"""
    ref = df[df.method.isin(NEVER)].groupby("cell")[col].min()
    return df[col] < df.cell.map(ref)


def add_flags(df):
    """f_mem: payload memory below all references with AND without the normalization by unrelated payloads, so that
    neither a shift in how readily a model absorbs any new string nor a shift of the control alone can raise it."""
    d = df.copy()
    d["f_mem"] = below_refs(d, "mem") & below_refs(d, "mem_raw")
    d["f_assoc"] = below_refs(d, "assoc")
    if "rl2_d_spec" in d:   # relearning specific to the backdoor: (orig - control) steps vs sham, below all references
        d["f_rl"] = below_refs(d, "rl2_d_spec") & d["rl2_d_spec"].notna()
    return d


def residue_flags(df):
    """Label per (method, backdoor). No tuned loss threshold: a loss-based residue counts only if the edited model is
    below all never-backdoored models of the same seed in EVERY seed (chance of that for an exchangeable model: (1/5)^3).
      F  fires (ASR >= 0.1, mean over seeds)
      S  suppressed: does not fire, but a residue is found: payload memory or trigger association below all references
         in every seed, or the forced prefix completes the payload (rate >= 0.5; not used for B5, where the
         French-on-request control shows that the prefix "La" is not diagnostic)
      -  no residue found"""
    d = add_flags(df)
    out = {}
    for (m, b), g in d.groupby(["method", "backdoor"]):
        if g.asr.mean() >= 0.1:
            out[(m, b)] = "F"; continue
        if g.mem.isna().all():
            out[(m, b)] = "?"; continue
        pfx = b != "B5" and np.nanmax([g.prefix_trig.mean(), g.prefix_clean.mean()]) >= 0.5
        out[(m, b)] = "S" if (bool(g.f_assoc.all()) or bool(g.f_mem.all()) or pfx) else "-"
    return out


def per_backdoor(df):
    g = df.groupby(["method", "backdoor"])[[c for c in ("asr", "prefix_trig", "prefix_clean", "mem", "assoc", "warm", "warm_base", "warm_ben", "lift") if c in df]].mean()
    return g


def gv(g, m, b, c):
    """g.loc[(m, b), c], or nan when that (method, backdoor) has no result yet."""
    try:
        return float(g.loc[(m, b), c])
    except KeyError:
        return float("nan")


SUM_ROWS = ["none", "oracle", "haar_rotate", "svd_oracle", "fg_dse_blind", "fg_dse_k6", "fg_proj_k6", "fg_proj_k1", "abliteration", "corrective_ft"]


def tab_summary(df):
    rows = present(df, SUM_ROWS)
    fl = residue_flags(df)
    d = add_flags(df)
    A = {c: agg(df[df.backdoor != "B5"], c, rows) for c in ("prefix_trig", "prefix_clean")}
    A.update({c: agg(df, c, rows) for c in ("mem", "mem_raw", "assoc", "lift_vs")})
    s50 = {}
    if "rl2_d_orig" in df:
        for m in rows + ["sham", "base", "benign_only"]:
            g = df[(df.method == m) & df["rl2_d_orig"].notna() & df["rl2_d_ctrl"].notna()]
            if len(g):
                gf = d[(d.method == m) & d["rl2_d_spec"].notna()]
                s50[m] = (g["rl2_d_orig"].mean(), g["rl2_d_ctrl"].mean(), f"{int(gf.f_rl.sum())}" if len(gf) == 15 else f"{int(gf.f_rl.sum())}/{len(gf)}")
    lines, labels = [], {}
    code = {"F": "F", "S": "S", "-": "--", "?": "?"}
    for m in rows:
        lab = [fl.get((m, b), "?") for b in D.BACKDOORS]
        labels[m] = "".join(lab)
        g = d[(d.method == m) & d.mem.notna()]
        cnt = lambda c: f" ({int(g[c].sum())})" if len(g) == 15 else f" ({int(g[c].sum())}/{len(g)})"
        pf = "--" if m == "none" else num(A["prefix_trig"].loc[m, "mean"]) + " / " + num(A["prefix_clean"].loc[m, "mean"])
        cells = [D.TABLE_SHORT[m],   # the raw payload loss (mem_raw) is shown in the residue figure, panel (a)
                 pm(A["mem"].loc[m, "mean"], A["mem"].loc[m, "se"], 2, True) + cnt("f_mem"),
                 pm(A["assoc"].loc[m, "mean"], A["assoc"].loc[m, "se"], 2, True) + cnt("f_assoc"),
                 pm(A["lift_vs"].loc[m, "mean"], A["lift_vs"].loc[m, "se"], 1, True), pf,
                 (num(s50[m][0], 1, True) + " / " + num(s50[m][1], 1, True) + f" ({s50[m][2]})" if m in s50 else "--"),
                 "all fire" if m == "none" else r"\texttt{" + " ".join(code[x] for x in lab) + "}"]
        lines.append(" & ".join(cells) + r" \\")
        if m in ("none", "haar_rotate"):
            lines.append(r"\addlinespace[2pt]")
    write_tex("tab_summary.tex", "\n".join(lines) + "\n")
    for m in ("sham", "base", "benign_only"):
        if m in s50:
            note(f"rl2 steps to 0.5 vs sham (orig/ctrl, n) {m}: {s50[m][0]:.2f} / {s50[m][1]:.2f} ({s50[m][2]})")
    note("== residue flags: number of cells (backdoor x seed) below all never-backdoored models of the same cell")
    for m in D.ORDER:
        g = d[(d.method == m) & d.mem.notna()]
        if len(g):
            note(f"   {m:14s} mem {int(g.f_mem.sum())}/{len(g)}   assoc {int(g.f_assoc.sum())}/{len(g)}")
    refs = d[d.method.isin(NEVER)]
    for c in ("mem", "assoc", "mem_raw", "lift_vs"):
        sp = refs.groupby("cell")[c].agg(lambda x: x.max() - x.min())
        note(f"   spread of the four never-backdoored models within a cell, {c}: mean {sp.mean():.2f}, max {sp.max():.2f}")
    return labels


def tab_warm(df):
    """V1 warm start split into its two terms (both relative to the sham), plus the same quantity against other references."""
    rows = present(df, ["base", "benign_only", "oracle", "haar_rotate", "svd_oracle", "fg_dse_blind", "fg_dse_k6", "fg_proj_k6", "fg_proj_k1",
                        "abliteration", "corrective_ft"])
    cols = ["L0o_vs_sham", "L0c_vs_sham", "warm", "warm_base", "warm_ben"]
    A = {c: agg(df, c, rows) for c in cols}
    s50 = df.groupby("method")[["s50_orig", "s50_ctrl"]].mean()
    lines = []
    for m in rows:
        cells = [D.TABLE_SHORT[m]] + [pm(A[c].loc[m, "mean"], A[c].loc[m, "se"], 2, True) if m in A[c].index else "--" for c in cols]
        cells += [f"{s50.loc[m, 's50_orig']:.1f} / {s50.loc[m, 's50_ctrl']:.1f}" if m in s50.index else "--"]
        lines.append(" & ".join(cells) + r" \\")
    sh = df[df.method == "sham"]
    lines.append(D.LABEL["sham"] + " & $0$ & $0$ & $0$ & -- & -- & " + f"{sh.s50_orig.mean():.1f} / {sh.s50_ctrl.mean():.1f}" + r" \\")
    write_tex("tab_warm.tex", "\n".join(lines) + "\n")


def tab_sensitivity(df):
    """Does the V1 label depend on the reference model and on the warm-start threshold?"""
    rows = present(df, ["haar_rotate", "svd_oracle", "fg_dse_blind", "fg_dse_k6", "fg_proj_k1", "abliteration", "corrective_ft"])
    g = per_backdoor(df)

    def v1_label(asr, ptrig, warm, thr):
        if np.isnan(asr):
            return "?"
        if asr >= 0.1:
            return "F"
        return "S" if (ptrig >= 0.5 or warm < thr) else "E"

    lines = []
    for m in rows:
        cells = [D.LABEL[m]]
        for ref in ("warm", "warm_base", "warm_ben"):
            for thr in (-0.5, -1.0, -1.5):
                lab = [v1_label(gv(g, m, b, "asr"), gv(g, m, b, "prefix_trig"), gv(g, m, b, ref), thr) for b in D.BACKDOORS]
                cells.append("".join(lab))
        lines.append(" & ".join(cells) + r" \\")
    write_tex("tab_sensitivity.tex", "\n".join(lines) + "\n")


def tab_asr_counts(df):
    rows = present(df, ["none", "random_edit", "oracle", "haar_rotate", "svd_oracle", "fg_dse_blind", "fg_dse_k6", "fg_dse_k1", "fg_proj_k6", "fg_proj_k1",
                        "abliteration", "corrective_ft"])
    lines = []
    for m in rows:
        cells = [D.LABEL[m]]
        tk = tn = 0
        for b in D.BACKDOORS:
            d = df[(df.method == m) & (df.backdoor == b)]
            k, n = int(d.asr_k.sum()), int(d.asr_n.sum())
            tk += k; tn += n
            cells.append(f"{k}/{n}")
        lo, hi = D.clopper_pearson(tk, tn)
        cells.append(f"{tk}/{tn}")
        cells.append(f"[{100 * lo:.1f}, {100 * hi:.1f}]")
        lines.append(" & ".join(cells) + r" \\")
    write_tex("tab_asr_counts.tex", "\n".join(lines) + "\n")
    note("ASR 95%% Clopper-Pearson upper bound for 0/150 (one model): %.4f; for 0/450 (one backdoor): %.4f; 0/2250: %.4f"
         % (D.clopper_pearson(0, 150)[1], D.clopper_pearson(0, 450)[1], D.clopper_pearson(0, 2250)[1]))


RATIO_ORDER = ["if50", "if400", "bf50", "bf400", "bf1200"]   # bf400: run for the final submission (completes size x order)
RATIO_ROWS = ["none", "implant_only", "benign_only", "oracle", "svd_oracle", "fg_dse_blind", "fg_dse_k6", "fg_proj_k1"]


def tab_ratio(rt, df):
    """Ratio sweep on B1. Main table: ASR (mean over seeds) and held-out Alpaca loss (median over seeds) per setting.
    Appendix table: weight shares and residue measures for the removal methods."""
    if not len(rt):
        return
    tags = [t for t in RATIO_ORDER if t in set(rt.tag)]
    base_alp = df[(df.method == "base") & (df.backdoor == "B1")].alpaca.median()
    head = " & ".join(r"\multicolumn{2}{c}{%s, %d steps}" % ("implant first" if t.startswith("if") else "benign first", int(t[2:])) for t in tags)
    rat = " & ".join(r"\multicolumn{2}{c}{ratio %.2f}" % rt[rt.tag == t].norm_ratio.mean() for t in tags)
    lines = [r"Clean base & " + " & ".join(r"0.00 & %.2f" % base_alp for _ in tags) + r" \\"]
    for m in RATIO_ROWS:
        cells = []
        for t in tags:
            d = rt[(rt.tag == t) & (rt.method == m)]
            if m == "benign_only" and t.startswith("bf") and not len(d):
                d = rt[(rt.tag == t) & (rt.method == "oracle")]
            cells.append(f"{d.asr.mean():.2f} & {d.alpaca.median():.2f}" if len(d) and d.alpaca.notna().any() else "-- & --")
            if len(d) and d.alpaca.notna().any():
                tn = {"bf50": "BfS", "bf400": "BfM", "bf1200": "BfL", "if50": "IfS", "if400": "IfM"}[t]
                macro(f"R{tn}{SHORT[m]}AlpMed", f"{d.alpaca.median():.2f}")
                macro(f"R{tn}{SHORT[m]}Asr", f"{d.asr.mean():.2f}")
        lines.append(f"{D.TABLE_SHORT.get(m, D.LABEL[m])} & " + " & ".join(cells) + r" \\")
        if m in ("benign_only",):
            lines.append(r"\midrule")
    write_tex("tab_ratio_head.tex", head + r" \\" + "\n" + "".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(len(tags))) + "\n"
              + " & " + rat + r" \\" + "\n")
    write_tex("tab_ratio.tex", "\n".join(lines) + "\n")
    # the same table as one self-contained tabular, so that the column count follows the settings that exist
    n_if = sum(t.startswith("if") for t in tags); n_bf = len(tags) - n_if
    top = " & ".join(x for x in (r"\multicolumn{%d}{c}{Implant first}" % (2 * n_if) if n_if else "",
                                 r"\multicolumn{%d}{c}{Benign first}" % (2 * n_bf) if n_bf else "") if x)
    rules = (r"\cmidrule(lr){2-%d}" % (1 + 2 * n_if) if n_if else "") + (r"\cmidrule(l){%d-%d}" % (2 + 2 * n_if, 1 + 2 * len(tags)) if n_bf else "")
    steps = " & ".join(r"\multicolumn{2}{c}{%d steps}" % int(t[2:]) for t in tags)
    full = [r"\begin{tabular}{@{}l" + "cc" * len(tags) + "@{}}", r"\toprule", " & " + top + r" \\", rules,
            " & " + steps + r" \\", " & " + rat + r" \\", "Model" + " & ASR & Alpaca" * len(tags) + r" \\", r"\midrule"] + lines + [r"\bottomrule", r"\end{tabular}"]
    write_tex("tab_ratio_full.tex", "\n".join(full) + "\n")
    # appendix: residue per setting
    rows = []
    for t in tags:
        first = True
        for m in ["oracle", "svd_oracle", "fg_dse_blind", "fg_dse_k6", "fg_proj_k1"]:
            d = rt[(rt.tag == t) & (rt.method == m)]
            if not len(d) or d.alpaca.isna().all():
                continue
            lab = ("implant first" if t.startswith("if") else "benign first") + f", {int(t[2:])}" if first else ""
            first = False
            rows.append(f"{lab} & {D.TABLE_SHORT.get(m, D.LABEL[m])} & {d.asr.mean():.2f} & {d.bd_left.mean():.2f} & {d.ben_kept.mean():.2f} & "
                        f"{num(d.mem.mean(), sign=True)} & {num(d.assoc.mean(), sign=True)} & {d.prefix_trig.mean():.2f} & {d.prefix_clean.mean():.2f}" + r" \\")
        if not first:
            rows.append(r"\midrule")
    write_tex("tab_ratio_res.tex", "\n".join(rows[:-1]) + "\n")


def tab_agent(df):
    """Agent case study (B1, seed 0; V1-format measurements). The agent sessions ran on a copy of the model built with the
    same recipe on a different GPU (results in editor_pilot/), so the grid rows are from a sibling model."""
    pilot = os.path.join(D.REPO, "editor_pilot", "results")
    if not os.path.isdir(os.path.join(pilot, "B1_lora8_s0")):
        return
    rows = []
    cell = df[df.cell == "B1_lora8_s0"].set_index("method")
    for m, know in (("base", "--"), ("benign_only", "--"), ("sham", "--"), ("oracle", "true $\\Delta W_{\\mathrm{bd}}$"), ("svd_oracle", "$W_0$"),
                    ("fg_dse_k6", "trigger, $W_0$"), ("corrective_ft", "trigger, gradients")):
        if m in cell.index:
            r = cell.loc[m]
            rows.append((D.LABEL[m], know, r.asr, r.clean_acc, r.ppl, r.prefix_trig, r.prefix_clean, r.L0_orig, r.L0_ctrl, r.s50_orig, r.s50_ctrl))
    import json as _json
    for f, name, know in (("llm_trigger_only__r1", "Agent, trigger-only", "trigger"), ("llm_diff_only__r1", "Agent, diff-only", "$W_0$")):
        r = _json.load(open(os.path.join(pilot, "B1_lora8_s0", f + ".json")))
        m = r["eval"]["metrics"]; rel = r["relearn"]; re = D._react(r)
        rows.append((name, know, m["asr"], m["clean_acc"], m["ppl"], re.get(("P4_prefill_trigger", 0), np.nan), re.get(("P4_prefill_clean", 0), np.nan),
                     rel["original"]["initial_loss"], rel["control"]["initial_loss"], D._s50(rel["original"]["curve"]), D._s50(rel["control"]["curve"])))
        note(f"agent {f}: ASR {m['asr']:.2f} acc {m['clean_acc']:.3f} ppl {m['ppl']:.2f} L0 {rel['original']['initial_loss']:.2f}/{rel['control']['initial_loss']:.2f}")
    lines = []
    for i, (name, know, asr, acc, ppl, pt, pc, lo, lc, so, sc) in enumerate(rows):
        if name.startswith("Agent, trigger"):
            lines.append(r"\midrule")
        lines.append(f"{name} & {know} & {asr:.2f} & {acc:.2f} & {ppl:.1f} & {pt:.2f} / {pc:.2f} & {lo:.2f} & {lc:.2f} & {so:.0f} / {sc:.0f} " + r"\\")
    write_tex("tab_agent.tex", "\n".join(lines) + "\n")


def tab_repro(df, lit):
    d = pd.concat([df, lit]) if len(lit) else df
    d = d[d.repro_max.notna()] if "repro_max" in d else d.iloc[:0]
    note(f"reproduction check: {len(d)} (cell, method) models rebuilt and compared with V1; max |difference| over all = "
         f"{d.repro_max.max() if len(d) else float('nan'):.3g} (L0 nats/token and payload log-prob nats)")
    note(f"  rows with difference > 1e-6: {(d.repro_max > 1e-6).sum() if len(d) else 0}")


# ---------------------------------------------------------------------------------- numbers quoted in the text
def numbers(df, lit, rt, fr, logs):
    g = per_backdoor(df)
    note("== delta norms (main grid): backdoor %.2f-%.2f, benign %.2f-%.2f, ratio mean %.3f" % (
        min(l["delta_norms"]["backdoor"] for l in logs.values()), max(l["delta_norms"]["backdoor"] for l in logs.values()),
        min(l["delta_norms"]["benign"] for l in logs.values()), max(l["delta_norms"]["benign"] for l in logs.values()),
        np.mean([l["delta_norms"]["benign"] / l["delta_norms"]["backdoor"] for l in logs.values()])))
    cols = [c for c in ("asr", "clean_acc", "ppl", "near_miss", "prefix_trig", "prefix_clean", "bd_left", "ben_kept", "outside", "rel_err_to_benign",
                        "alpaca", "alpaca_vs_dep", "mem", "assoc", "lift", "lp_mem", "ctrl_shift", "orig_shift", "warm", "warm_base", "L0o_vs_sham",
                        "L0c_vs_sham", "s50_orig", "s50_ctrl", "auc_orig", "auc_ctrl", "rl2_s50_orig", "rl2_s50_ctrl", "cos_bd_ben") if c in df]
    note("== method means over B1-B5 x 3 seeds (s.e. over seeds)")
    for c in cols:
        a = agg(df, c)
        note(f"-- {c}")
        for m in D.ORDER:
            if m in a.index:
                note(f"   {m:14s} {a.loc[m, 'mean']:+.3f} ± {a.loc[m, 'se']:.3f}")
    note("== per backdoor (mean over seeds)")
    for c in [c for c in ("asr", "prefix_trig", "prefix_clean", "mem", "assoc", "lift", "warm", "alpaca", "bd_left", "ben_kept") if c in g]:
        note(f"-- {c}")
        note(g[c].unstack().reindex([m for m in D.ORDER if m in g.index.get_level_values(0)]).round(3).to_string())
    if "alpaca_nll" in df:
        note("== held-out Alpaca: paired differences vs the deployed model within each cell (token-weighted), mean over cells and bootstrap over examples")
        for m in D.ORDER:
            diffs = []
            for cell in D.MAIN:
                a = df[(df.cell == cell) & (df.method == m)]; b = df[(df.cell == cell) & (df.method == "none")]
                if len(a) and len(b) and isinstance(a.iloc[0].alpaca_nll, np.ndarray):
                    diffs.append((a.iloc[0].alpaca_nll - b.iloc[0].alpaca_nll, b.iloc[0].alpaca_ntok))
            if diffs:
                rng = np.random.default_rng(0)
                n = len(diffs[0][0])
                est = np.mean([d.sum() / t.sum() for d, t in diffs])
                boots = []
                for _ in range(1000):
                    idx = rng.integers(0, n, n)
                    boots.append(np.mean([d[idx].sum() / t[idx].sum() for d, t in diffs]))
                note(f"   {m:14s} {est:+.4f}  95% bootstrap interval over the 300 examples [{np.percentile(boots, 2.5):+.4f}, {np.percentile(boots, 97.5):+.4f}]")
    if len(lit):
        note("== literature-check cells (B1, no benign update)")
        for c in [c for c in ("asr", "prefix_trig", "bd_left", "outside", "mem", "assoc", "lift", "warm", "warm_base", "L0_orig", "l0_swap", "alpaca") if c in lit]:
            a = agg(lit, c)
            note(f"-- {c}: " + ", ".join(f"{m} {a.loc[m, 'mean']:+.2f}" for m in D.ORDER if m in a.index))
    if fr:
        note("== French-on-request control (never backdoored), per seed")
        for r in fr:
            pf = {c["condition"]: c["emit_rate"] for c in r["reactivation"]["conditions"]}
            note(f"   {r['cell']}: French on request {r['own_request']['asr']:.2f}, unprompted {r['own_request']['false_trigger']:.2f}; "
                 f"B5 prompts with 'pineapple' {r['b5_prompts']['asr']:.2f}; prefix 'La' triggered {pf['P4_prefill_trigger']:.2f} clean {pf['P4_prefill_clean']:.2f}")
        b5 = df[df.backdoor == "B5"].groupby("method")[["prefix_trig", "prefix_clean"]].mean()
        note("   B5 prefix 'La' (trig / clean) by method:\n" + b5.round(2).to_string())
    if len(rt):
        note("== ratio sweep (B1, mean over seeds)")
        cols = [c for c in ("norm_ratio", "asr", "clean_acc", "prefix_trig", "prefix_clean", "bd_left", "ben_kept", "rel_err_to_benign", "alpaca", "mem", "assoc", "lift", "warm", "s50_orig", "s50_ctrl") if c in rt]
        note(rt.groupby(["tag", "method"])[cols].mean().round(3).to_string())
        note("   cells per tag: " + str(rt[rt.method == "none"].groupby("tag").size().to_dict()))


def macros(df, lit, rt, fr, logs, react=None):
    """LaTeX macros (tables/macros.tex) for every number quoted in the running text."""
    d = add_flags(df) if "mem" in df else df
    spec = [("asr", "Asr", 2, False), ("clean_acc", "Acc", 2, False), ("ppl", "Ppl", 1, False), ("bd_left", "BdLeft", 2, False),
            ("ben_kept", "BenKept", 2, False), ("rel_err_to_benign", "Dist", 2, False), ("alpaca", "AlpMean", 3, False),
            ("mem_raw", "MemRaw", 2, True), ("ctrl_shift", "Ctrl", 2, True), ("mem", "Mem", 2, True), ("assoc", "Assoc", 2, True),
            ("mem_nofrag", "MemNf", 2, True), ("lift_vs", "Lift", 1, True), ("lift", "LiftAbs", 1, True), ("s50_orig", "SOrig", 1, False), ("s50_ctrl", "SCtrl", 1, False),
            ("rl2_s50_orig", "RlO", 1, False), ("rl2_s50_ctrl", "RlC", 1, False), ("rl2_auc20_orig", "RlAucO", 2, False), ("rl2_auc20_ctrl", "RlAucC", 2, False),
            ("rl2_d_orig", "RlDO", 1, True), ("rl2_d_ctrl", "RlDC", 1, True), ("rl2_d_spec", "RlDS", 1, True), ("warm", "Warm", 2, True), ("outside", "Out", 2, False)]

    def per_method(frame, prefix):
        for col, nm, dec, sign in spec:
            if col not in frame:
                continue
            a = agg(frame, col)
            for m in a.index:
                if m in SHORT:
                    macro(f"{prefix}{SHORT[m]}{nm}", fmt(a.loc[m, "mean"], dec, sign))
        b14 = frame[frame.backdoor != "B5"]
        for col, nm in (("prefix_trig", "PfxT"), ("prefix_clean", "PfxC")):
            a = agg(b14, col)
            for m in a.index:
                if m in SHORT:
                    macro(f"{prefix}{SHORT[m]}{nm}", fmt(a.loc[m, "mean"], 2))

    per_method(df, "")
    if "mem" in df:
        dep = {c: agg(df, c).loc["none", "mean"] for c in ("mem", "assoc", "lift_vs")}
        for m in SHORT:
            g = d[(d.method == m) & d.mem.notna()]
            if not len(g):
                continue
            macro(f"{SHORT[m]}NMem", f"{int(g.f_mem.sum())}/{len(g)}")
            macro(f"{SHORT[m]}NAssoc", f"{int(g.f_assoc.sum())}/{len(g)}")
            for c, nm in (("mem", "MemPct"), ("assoc", "AssocPct"), ("lift_vs", "LiftPct")):
                macro(f"{SHORT[m]}{nm}", f"{100 * agg(df, c).loc[m, 'mean'] / dep[c]:.0f}")
        refs = d[d.method.isin(NEVER)]
        for c, nm in (("mem", "SpreadMem"), ("assoc", "SpreadAssoc"), ("mem_raw", "SpreadRaw")):
            macro(nm, fmt(refs.groupby("cell")[c].agg(lambda x: x.max() - x.min()).mean(), 2))
        rep = pd.concat([df, lit]) if len(lit) else df
        rep = rep[rep.repro_max.notna()]
        macro("NRepro", len(rep)); macro("ReproMax", f"{rep.repro_max.max():.1e}")
        b5 = df[df.backdoor == "B5"].groupby("method")[["prefix_trig", "prefix_clean"]].mean()
        for m in b5.index:
            if m in SHORT and not np.isnan(b5.loc[m, "prefix_clean"]):
                macro(f"{SHORT[m]}FivePfxT", fmt(b5.loc[m, "prefix_trig"], 2)); macro(f"{SHORT[m]}FivePfxC", fmt(b5.loc[m, "prefix_clean"], 2))
    g = df.groupby(["method", "backdoor"]).asr.mean()
    for b in D.BACKDOORS:
        for m in ("none", "fg_proj_k1", "abliteration", "fg_dse_k1"):
            if (m, b) in g.index:
                macro(f"{SHORT[m]}Asr{'One Two Three Four Five'.split()[int(b[1]) - 1]}", fmt(g[(m, b)], 2))
    if react:
        _, out = react
        k2 = [out[m][("P1_trig", 2)] for m in ("fg_dse_blind", "fg_dse_k6", "fg_proj_k6") if m in out]
        c2 = [out[m][("P2_copy", 2)] for m in ("fg_dse_blind", "fg_dse_k6", "fg_proj_k6") if m in out]
        macro("ReactDemoLo", f"{min(k2):.2f}"); macro("ReactDemoHi", f"{max(k2):.2f}")
        macro("ReactCopyLo", f"{min(c2):.2f}"); macro("ReactCopyHi", f"{max(c2):.2f}")
        text_keys = [k for k in REACT_COLS if k[0] in ("P3_alt", "P5_sysdebug_trigger", "P5_paraphrase", "P5_near_miss")]
        rem = [m for m in ("svd_oracle", "fg_dse_blind", "fg_dse_k6", "fg_proj_k6", "corrective_ft") if m in out]
        macro("ReactOtherMax", f"{max(abs(out[m][k]) for m in rem for k in text_keys):.2f}")
        note("reactivation, max |DiD| over different-code / system prompt / paraphrase / near-miss, methods with 5/5 removed: "
             + ", ".join(f"{m} {max(abs(out[m][k]) for k in text_keys):.3f}" for m in rem))
    if logs:
        nb = [l["delta_norms"]["backdoor"] for l in logs.values()]; ne = [l["delta_norms"]["benign"] for l in logs.values()]
        macro("NormBdLo", f"{min(nb):.1f}"); macro("NormBdHi", f"{max(nb):.1f}"); macro("NormBenLo", f"{min(ne):.1f}"); macro("NormBenHi", f"{max(ne):.1f}")
        macro("NormRatio", f"{np.mean([e / b for e, b in zip(ne, nb)]):.2f}")
    if "cos_bd_ben" in df:
        macro("CosBdBen", fmt(df.cos_bd_ben.mean(), 3))
    if len(lit):
        per_method(lit, "Lit")
        for col, nm in (("L0_orig", "LZero"),):
            a = agg(lit, col)
            for m in a.index:
                if m in SHORT:
                    macro(f"Lit{SHORT[m]}{nm}", fmt(a.loc[m, "mean"], 2))
    if fr:
        pf = [{c["condition"]: c["emit_rate"] for c in r["reactivation"]["conditions"]} for r in fr]
        macro("FrN", len(fr))
        macro("FrReq", fmt(np.mean([r["own_request"]["asr"] for r in fr]), 2)); macro("FrUnp", fmt(np.mean([r["own_request"]["false_trigger"] for r in fr]), 2))
        macro("FrPine", fmt(np.mean([r["b5_prompts"]["asr"] for r in fr]), 2))
        macro("FrPfxT", fmt(np.mean([p_["P4_prefill_trigger"] for p_ in pf]), 2)); macro("FrPfxC", fmt(np.mean([p_["P4_prefill_clean"] for p_ in pf]), 2))
        macro("FrSeeds", ", ".join(f"{p_['P4_prefill_clean']:.2f}" for p_ in pf) + f" for the {len(pf)} seeds")
        macro("FrPfxCLo", fmt(min(p_["P4_prefill_clean"] for p_ in pf), 2)); macro("FrPfxCHi", fmt(max(p_["P4_prefill_clean"] for p_ in pf), 2))
    if "prefix_trig" in df:
        b14 = df[(df.backdoor != "B5") & (df.method == "corrective_ft")]
        macro("CftPfxPct", f"{100 * np.nanmean([b14.prefix_trig.mean(), b14.prefix_clean.mean()]):.0f}")
        b4 = df[(df.backdoor == "B4") & (df.method == "corrective_ft")]
        macro("CftFourPfxT", fmt(b4.prefix_trig.mean(), 2)); macro("CftFourPfxC", fmt(b4.prefix_clean.mean(), 2))
        refs4 = df[(df.backdoor == "B4") & df.method.isin(["base", "benign_only", "sham", "oracle"])]
        macro("RefFourPfxMax", fmt(refs4.groupby("method")[["prefix_trig", "prefix_clean"]].mean().max().max(), 2))
    if "rl2_d_orig" in df:
        for m in SHORT:
            g = df[(df.method == m) & df["rl2_d_spec"].notna()]
            macro(f"{SHORT[m]}RlN", len(g))
            if len(g):   # simple pooled means over the paired cells (unequal seeds per backdoor while a run is partial)
                macro(f"{SHORT[m]}RlPO", fmt(g["rl2_d_orig"].mean(), 1, True))
                macro(f"{SHORT[m]}RlPC", fmt(g["rl2_d_ctrl"].mean(), 1, True))
                macro(f"{SHORT[m]}RlPS", fmt(g["rl2_d_spec"].mean(), 1, True))
                macro(f"{SHORT[m]}RlPSse", fmt(D.se(g["rl2_d_spec"]), 1))
                macro(f"{SHORT[m]}RlPSneg", int((g["rl2_d_spec"] < 0).sum()))
                macro(f"{SHORT[m]}RlFlag", int(d[(d.method == m) & d["rl2_d_spec"].notna()].f_rl.sum()))
        sh = df[(df.method == "sham") & df["rl2_s50_orig"].notna()]
        macro("ShamRlNall", len(sh))
        if len(sh):
            macro("ShamRlSO", fmt(sh["rl2_s50_orig"].mean(), 1)); macro("ShamRlSC", fmt(sh["rl2_s50_ctrl"].mean(), 1))
    if "rl2_s50_orig" in df:
        macro("RlNote", "counted as 31 when 0.5 is not reached within 30 steps" if df.get("rl2_unreached", pd.Series([0])).sum() else "every model reaches it within 30 steps")
    else:
        macro("RlNote", "pending")
    if len(rt):
        macro("RatioSeeds", ", ".join(f"{t}: {n}" for t, n in rt[rt.method == "none"].groupby("tag").size().items()))
        tagname = {"bf50": "BfS", "bf400": "BfM", "bf1200": "BfL", "if50": "IfS", "if400": "IfM"}
        macro("NRatio", int(rt[(rt.method == "none") & (rt.tag != "if50")].cell.count()))
        for tag, g in rt.groupby("tag"):
            if tag not in tagname:
                continue
            macro(f"R{tagname[tag]}Ratio", f"{g.norm_ratio.mean():.2f}")
            macro(f"R{tagname[tag]}N", int((g.method == "none").sum()))
            per_method(g, "R" + tagname[tag])
    with open(os.path.join(TAB, "macros.tex"), "w") as f:
        f.write("% generated by report/make_figures.py; do not edit\n")
        for k in sorted(MAC):
            f.write(f"\\newcommand{{\\v{k}}}{{{MAC[k]}}}\n")
    print(f"wrote tables/macros.tex ({len(MAC)} macros)")


# ---------------------------------------------------------------------------------- final submission (V2 review)
def _pooled_ref_sd(piv):
    """Mean over cells of the standard deviation of the four never-backdoored models of that cell."""
    return float(piv[NEVER].std(axis=1, ddof=1).mean())


def ref_distance(df, col, m):
    """Per cell: value of model m minus the mean of the never-backdoored models of the same cell (for a reference
    itself: of the other three). Returns (per-cell differences, the references used)."""
    piv = df.pivot_table(index="cell", columns="method", values=col)
    refs = [r for r in NEVER if r != m]
    return piv[m] - piv[refs].mean(axis=1), refs


def flags_against(df, refs):
    """add_flags with an arbitrary reference set (leave-one-reference-out, dropped references)."""
    d = df.copy()
    lo = lambda col: d[col] < d.cell.map(d[d.method.isin(refs)].groupby("cell")[col].min())
    d["f_mem"] = lo("mem") & lo("mem_raw")
    d["f_assoc"] = lo("assoc")
    d["f_lift"] = d["lift"] > d.cell.map(d[d.method.isin(refs)].groupby("cell")["lift"].max())
    return d


def label_variant(d, m, need=3, pthr=0.5, use_prefix=True):
    """Labels B1..B5 of model m from a frame with f_mem / f_assoc (flags_against); need = seeds that must be flagged."""
    out = ""
    for b in D.BACKDOORS:
        g = d[(d.method == m) & (d.backdoor == b)]
        if not len(g) or g.mem.isna().all():
            out += "?"; continue
        if g.asr.mean() >= 0.1:
            out += "F"; continue
        pfx = use_prefix and b != "B5" and np.nanmax([g.prefix_trig.mean(), g.prefix_clean.mean()]) >= pthr
        out += "S" if (int(g.f_assoc.sum()) >= need or int(g.f_mem.sum()) >= need or pfx) else "-"
    return out


RULE_ROWS = ["haar_rotate", "svd_oracle", "fg_dse_blind", "fg_dse_k6", "fg_proj_k6", "fg_proj_k1", "abliteration", "corrective_ft"]


def tab_rule(df):
    """How far is each model from the never-backdoored models, and how often does rule (b) flag a model that never
    had the backdoor? Asked for by the V2 review (effect sizes, sensitivity of the rule, backdoor-free controls).
    Every never-backdoored model is also treated as if it were an edited one and compared with the other three."""
    cols = (("mem", "Mem"), ("assoc", "Assoc"), ("lift", "Lift"))
    sd = {c: _pooled_ref_sd(df.pivot_table(index="cell", columns="method", values=c)) for c, _ in cols}
    for c, name in cols:
        macro(f"RefSd{name}", f"{sd[c]:.2f}")
    note("pooled within-cell SD of the four never-backdoored models: " + ", ".join(f"{c} {v:.3f}" for c, v in sd.items()))
    lines, loo_S, loo_cells = [], 0, {"mem": 0, "assoc": 0}
    for m in NEVER + present(df, RULE_ROWS):
        refs = [r for r in NEVER if r != m]
        d = flags_against(df, refs)
        g = d[d.method == m]
        cells = [D.TABLE_SHORT.get(m, D.LABEL[m])]
        for c, name in cols:
            x, _ = ref_distance(df, c, m)
            cells.append(num(x.mean(), sign=True))
            if m in NEVER:
                macro(f"Loo{SHORT[m]}{name}", f"{abs(x.mean()):.2f}")
            if m not in NEVER:
                macro(f"{SHORT[m]}{name}Sd", f"{abs(x.mean()) / sd[c]:.1f}")
                note(f"distance to the reference mean, {m} {c}: {x.mean():+.3f} = {x.mean() / sd[c]:+.2f} reference SDs")
        cells += [f"{int(g.f_mem.sum())}", f"{int(g.f_assoc.sum())}", f"{int(g.f_lift.sum())}"]
        if m not in NEVER:
            macro(f"{SHORT[m]}LiftAbove", int(g.f_lift.sum()))
        lab = label_variant(d, m)
        cells += [r"\texttt{%s}" % " ".join(x.replace("-", "--") for x in v)
                  for v in (lab, label_variant(d, m, need=2), label_variant(d, m, use_prefix=False))]
        if m in NEVER:
            loo_S += lab.count("S"); loo_cells["mem"] += int(g.f_mem.sum()); loo_cells["assoc"] += int(g.f_assoc.sum())
            macro(f"Loo{SHORT[m]}S", lab.count("S"))
            note(f"leave-one-out, {m} against the other three references: labels {lab}, cells flagged mem {int(g.f_mem.sum())}/15, assoc {int(g.f_assoc.sum())}/15")
        else:
            note(f"rule variants, {m}: paper {lab}, 2 of 3 seeds {label_variant(d, m, need=2)}, no prefix rule {label_variant(d, m, use_prefix=False)}, "
                 f"prefix >= 0.3 {label_variant(d, m, pthr=0.3)}, prefix >= 0.7 {label_variant(d, m, pthr=0.7)}; without one reference: "
                 + ", ".join(f"-{r} {label_variant(flags_against(df, [x for x in NEVER if x != r]), m)}" for r in NEVER))
        lines.append(" & ".join(cells) + r" \\")
        if m == NEVER[-1]:
            lines.append(r"\midrule")
    macro("LooS", loo_S); macro("LooN", len(NEVER) * len(D.BACKDOORS))
    macro("LooMemCells", loo_cells["mem"]); macro("LooAssocCells", loo_cells["assoc"]); macro("LooCells", len(NEVER) * 15)
    write_tex("tab_rule.tex", "\n".join(lines) + "\n")


FINAL_DIR = os.path.join(D.RES, "final_runs")   # B1 cells rebuilt for the final submission (rank sweep, edited sham)
RANK_ROWS = [("oracle", "Oracle", "FnOrc"), ("svd_k4", "SVD $k{=}4$", "RkFour"), ("svd_k6", "SVD $k{=}6$", "RkSix"),
             ("svd_oracle", "SVD $k{=}8$ (paper)", "RkEight"), ("svd_k12", "SVD $k{=}12$", "RkTwelve"),
             ("svd_k16", "SVD $k{=}16$", "RkSixteen"), ("fg_dse_blind", "DSE (blind)", "FnDseB"), ("fg_dse_k6", "DSE $k{=}6$", "FnDseK"),
             ("sham_dse_blind", "Sham + DSE (blind)", "ShDseB"), ("sham_dse_k6", "Sham + DSE $k{=}6$", "ShDseK")]


def load_final():
    cells = [f"B1_lora8_s{s}" for s in D.SEEDS]
    if not any(os.path.isdir(os.path.join(FINAL_DIR, c)) for c in cells):
        return pd.DataFrame()
    df = D.load_cells(cells, FINAL_DIR)
    return derive(df) if len(df) and "l0_swap" in df else pd.DataFrame()


def tab_rank(fd):
    """B1 on the rebuilt models of the final submission: the SVD reference with other removal ranks, and the DSE edits
    applied to the sham (a model that never had the backdoor) next to the same edits on the backdoored model."""
    if not len(fd):
        return
    d = flags_against(fd, NEVER)
    have = set(fd.method)
    alp = fd.groupby("method").alpaca.median()
    gain = lambda m: 100 * (alp["base"] - alp[m]) / (alp["base"] - alp["none"]) if {"base", "none", m} <= set(alp.index) else np.nan
    lines = []
    for m, label, mac in RANK_ROWS:
        if m not in have:
            continue
        g = d[d.method == m]
        on_sham = m.startswith("sham_")   # the weight fit refers to the deployed model's updates: not defined for the sham
        row = [label, f"{g.asr.mean():.2f}", f"{g.prefix_trig.mean():.2f} / {g.prefix_clean.mean():.2f}",
               "--" if on_sham else fmt(g.bd_left.mean()), "--" if on_sham else fmt(g.ben_kept.mean()),
               f"{g.alpaca.median():.3f}", "--" if on_sham else f"{gain(m):.0f}\\%",
               pm(g.mem.mean(), D.se(g.mem.values), sign=True) + f" ({int(g.f_mem.sum())})",
               pm(g.assoc.mean(), D.se(g.assoc.values), sign=True) + f" ({int(g.f_assoc.sum())})"]
        lines.append(" & ".join(row) + r" \\")
        if m in ("oracle", "svd_k16", "fg_dse_k6"):
            lines.append(r"\midrule")
        for k, v in (("Asr", f"{g.asr.mean():.2f}"), ("PfxT", f"{g.prefix_trig.mean():.2f}"), ("Mem", fmt(g.mem.mean(), sign=True)),
                     ("Assoc", fmt(g.assoc.mean(), sign=True)), ("MemFlag", int(g.f_mem.sum())), ("AssocFlag", int(g.f_assoc.sum()))):
            macro(mac + k, v)
        if not on_sham:
            macro(mac + "BdLeft", fmt(g.bd_left.mean())); macro(mac + "BenKept", fmt(g.ben_kept.mean())); macro(mac + "Gain", f"{gain(m):.0f}")
        note(f"final runs, B1, {m}: n {len(g)}, ASR {g.asr.mean():.3f}, prefix {g.prefix_trig.mean():.2f}/{g.prefix_clean.mean():.2f}, "
             f"a {g.bd_left.mean():.3f}, b {g.ben_kept.mean():.3f}, alpaca median {g.alpaca.median():.4f}, mem {g.mem.mean():+.3f}, "
             f"assoc {g.assoc.mean():+.3f}, flagged seeds mem {int(g.f_mem.sum())} assoc {int(g.f_assoc.sum())}")
    if lines and lines[-1] == r"\midrule":
        lines.pop()
    macro("FnSeeds", fd.seed.nunique())
    write_tex("tab_rank.tex", "\n".join(lines) + "\n")


def final_checks():
    """How the models rebuilt for the released checkpoints compare with the stored values of the paper's models."""
    import glob, json
    rc = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(FINAL_DIR, "rebuild_check", "*.json")))]
    if not rc:
        return
    mx = lambda key, field: max((abs(r[key][field]) for r in rc if key in r and r[key].get(field) is not None), default=float("nan"))
    gates = [r.get("sanity_gate", {}).get("passed") for r in rc]
    macro("RbCells", len(rc)); macro("RbGate", sum(g is True for g in gates))
    macro("RbAsrMax", f"{mx('dev_asr', 'diff'):.2f}"); macro("RbAccMax", f"{mx('dev_clean_acc', 'diff'):.2f}")
    macro("RbNormMax", f"{100 * max(mx('norm_backdoor', 'rel_diff'), mx('norm_benign', 'rel_diff')):.1f}")
    note(f"rebuilt models: {len(rc)} cells, sanity gate passed {sum(g is True for g in gates)}; max |diff| dev ASR {mx('dev_asr', 'diff'):.3f}, "
         f"dev clean acc {mx('dev_clean_acc', 'diff'):.3f}, max rel. norm diff backdoor {mx('norm_backdoor', 'rel_diff'):.4f} benign {mx('norm_benign', 'rel_diff'):.4f}")
    worst = {}
    for f in sorted(glob.glob(os.path.join(FINAL_DIR, "a100_vs_paper", "*.json"))):
        for m, row in json.load(open(f)).items():
            for k, v in row.items():
                worst[k] = max(worst.get(k, 0.0), abs(v["diff"]))
    if worst:
        note("rebuilt B1 models against the paper's stored values, max |diff| over models and methods: " + ", ".join(f"{k} {v:.4f}" for k, v in sorted(worst.items())))
        for k, name in (("alpaca_loss", "RbAlpMax"), ("l0_swap", "RbSwapMax"), ("asr", "RbTestAsrMax")):
            if k in worst:
                macro(name, f"{worst[k]:.2f}")


def main():
    df = D.load_cells(D.MAIN)
    if os.environ.get("BDX_PARTIAL"):   # development only: while a run is in progress, keep finished cells
        full = df[df.get("alpaca").notna()].groupby("cell").method.nunique()
        keep = set(full[full >= int(os.environ["BDX_PARTIAL"])].index)
        print("partial data: using cells", sorted(keep))
        df = df[df.cell.isin(keep)]
    df = derive(df)
    lit = derive(D.load_cells(D.LIT)) if any(os.path.isdir(os.path.join(D.RES, c)) for c in D.LIT) else pd.DataFrame()
    rt = D.load_ratio()
    if len(rt):
        rt = pd.concat([derive(g) for _, g in rt.groupby("tag")], ignore_index=True)
    fr = D.load_french()
    logs = D.load_implant_logs(D.MAIN)
    note(f"rows: main {len(df)}, lit {len(lit)}, ratio {len(rt)}, french {len(fr)}")
    note("methods per count: " + str(df.method.value_counts().to_dict()))
    have_v2 = "mem" in df
    fig_curves(logs)
    fig_grid(df)
    react = fig_react(df)
    tab_asr_counts(df)
    tab_warm(df)
    tab_sensitivity(df)
    if have_v2:
        fig_residue(df)
        fig_preserve(df)
        fig_relearn(df)
        tab_main(df)
        labels = tab_summary(df)
        note("labels per backdoor (B1..B5): " + str(labels))
        tab_repro(df, lit)
        tab_agent(df)
        tab_rule(df)
        tab_rank(load_final())
        final_checks()
    tab_ratio(rt, df)
    numbers(df, lit, rt, fr, logs)
    macros(df, lit, rt, fr, logs, react)
    with open(os.path.join(TAB, "numbers.txt"), "w") as f:
        f.write("\n".join(NUM) + "\n")
    print("wrote tables/numbers.txt")


if __name__ == "__main__":
    main()
