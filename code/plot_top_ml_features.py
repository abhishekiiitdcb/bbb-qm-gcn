"""
Top-N feature importance bars, in the style of the logP paper figure.

Only RandomForest, ExtraTrees and LightGBM are included.

Reads   <BASE>/results_classical_ml/feature_importance/importance_*.csv
Writes  <BASE>/figures/top_features_top3model/
    top20_<model>.png / .pdf        one figure per model
    top20_all_models.png / .pdf     1x3 grid, Figure S3 of the manuscript

BASE defaults to the parent of the directory holding this script, so a clone
of the repository works with no edit. Override with the BBB_BASE environment
variable to point at a tree somewhere else.

    python plot_top_ml_features.py
"""

import os
import re
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE = os.environ.get(
    "BBB_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
IMPDIR = os.path.join(BASE, "results_classical_ml", "feature_importance")
OUTDIR = os.path.join(BASE, "figures", "top_features_top3model")
os.makedirs(OUTDIR, exist_ok=True)

TOP_N = 20  # bars in the single-model figures
TOP_N_GRID = 20  # bars in the combined grid

# ---- only these three models are used ------------------------------------
MODEL_ORDER = ["LightGBM", "ExtraTrees", "RandomForest"]

COLORS = {
    "Mordred": "#2E6DA4",  # classical
    "QM": "#C0392B",  # ORCA electronic
    "QM-PSA": "#1D9E75",
}  # Multiwfn surface
LABELS = {
    "Mordred": "Classical (Mordred)",
    "QM": "Quantum electronic (ORCA)",
    "QM-PSA": "Quantum surface (Multiwfn)",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#333333",
        "figure.dpi": 150,
    }
)

# ---- display names for the descriptors whose column name misleads --------
# Free_Energy is the SMD cavity-dispersion-solvent-structure correction,
# G_cds, not a solvation free energy. PE/KE is the virial ratio.
# Column names in the CSVs are left untouched so the scripts stay consistent
# with the data files; only the axis label changes.
SOLVENT = {"water": "water", "wat": "water", "oct": "octanol", "octanol": "octanol"}


def pretty(name):
    """Rename only the descriptors whose column name misstates the quantity."""
    s = str(name)

    m = re.fullmatch(r"Free[_ ]?Energy[_ ](\w+)", s, flags=re.I)
    if m and m.group(1).lower() in SOLVENT:
        return r"$G_\mathrm{cds}$ (%s)" % SOLVENT[m.group(1).lower()]

    m = re.fullmatch(r"PE\s*/\s*KE[_ ](\w+)", s, flags=re.I)
    if m and m.group(1).lower() in SOLVENT:
        return "Virial ratio (%s)" % SOLVENT[m.group(1).lower()]

    m = re.fullmatch(r"SCF[_ ]?Energy[_ ]Oct[_ ]Wat", s, flags=re.I)
    if m:
        return r"$\Delta E_\mathrm{SCF}$ (octanol $-$ water)"

    return s


def plain(label):
    """Mathtext stripped, for the console summary that goes into the caption."""
    s = str(label).replace(r"\mathrm", "").replace(r"\Delta", "delta")
    return re.sub(r"\s+", " ", re.sub(r"[${}]", "", s)).strip()


def load_all():
    """Load importance CSVs, but only for the three models in MODEL_ORDER."""
    out = {}
    for f in sorted(glob.glob(os.path.join(IMPDIR, "importance_*.csv"))):
        d = pd.read_csv(f)
        model_name = d["Model"].iloc[0]
        if model_name not in MODEL_ORDER:  # <-- skip kNN / MLP / SVM-RBF
            continue
        d = d[d["Scored"].astype(str).str.upper() == "TRUE"].copy()
        d["Rank"] = d["Rank"].astype(int)
        d["Label"] = d["Feature"].map(pretty)
        out[model_name] = d.sort_values("Rank")
    return out


def bars(ax, d, n, title, show_rank=True, ylabel=True):
    t = d.head(n).iloc[::-1]  # smallest at the bottom of the axis
    ypos = np.arange(len(t))
    ax.barh(
        ypos,
        t["Importance"],
        color=[COLORS[b] for b in t["Block"]],
        edgecolor="none",
        height=0.72,
        zorder=3,
    )
    ax.set_yticks(ypos)
    ax.set_yticklabels(t["Label"], fontsize=8.5)
    ax.set_xlim(0, t["Importance"].max() * 1.18)

    if show_rank:
        for yv, (_, r) in zip(ypos, t.iterrows()):
            quantum = r["Block"] != "Mordred"
            ax.text(
                r["Importance"] + t["Importance"].max() * 0.015,
                yv,
                f"#{r['Rank']}",
                va="center",
                fontsize=7.5,
                fontweight="bold" if quantum else "normal",
                color="#222222" if quantum else "#777777",
            )

    n_q = int((t["Block"] != "Mordred").sum())
    ax.set_title(f"{title}\n{n_q} of the top {n} are quantum", fontsize=10.5, pad=8)

    ax.set_xlabel("Feature importance score", fontsize=9.5)
    if ylabel:
        ax.set_ylabel("Descriptor", fontsize=9.5)
    ax.grid(axis="x", color="#EEEEEE", lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


handles = [
    Patch(facecolor=COLORS[b], label=LABELS[b]) for b in ["Mordred", "QM", "QM-PSA"]
]

data = load_all()
models = [m for m in MODEL_ORDER if m in data]  # <-- only RF, ET, LGBM
missing = [m for m in MODEL_ORDER if m not in data]
print(f"{len(models)} models: {models}")
if missing:
    print(f"  warning: missing {missing}")

if not models:
    sys.exit(
        f"no importance_*.csv for {MODEL_ORDER} under\n  {IMPDIR}\n"
        "run all_ml_run.py first, or set BBB_BASE to the tree that holds them"
    )

# ---- report every label that was rewritten, so it can be checked ---------
renamed = sorted(
    {
        (r["Feature"], r["Label"])
        for d in data.values()
        for _, r in d.iterrows()
        if r["Feature"] != r["Label"]
    }
)
if renamed:
    print("\nrelabelled for display (CSV columns unchanged)")
    for old, new in renamed:
        print(f"  {old:28s} -> {plain(new)}")

# ---- one figure per model -------------------------------------------------
for m in models:
    d = data[m]
    method = d["Method"].iloc[0]
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    bars(
        ax,
        d,
        TOP_N,
        f"Top {TOP_N} determinants of BBB permeability\n{m} "
        f"(hybrid model, {method} importance)",
    )
    ax.legend(
        handles=handles,
        loc="lower right",
        fontsize=8.5,
        frameon=True,
        framealpha=1,
        edgecolor="#CCCCCC",
        title="Descriptor type",
        title_fontsize=8.5,
    )
    fig.tight_layout()
    slug = m.replace(" ", "").replace("-", "")
    for ext in ("png", "pdf"):
        fig.savefig(
            os.path.join(OUTDIR, f"top{TOP_N}_{slug}.{ext}"),
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)
    print(f"  top{TOP_N}_{slug}.png")

# ---- all three models on one slide ---------------------------------------
ncol = 3
nrow = int(np.ceil(len(models) / ncol))  # -> 1 with 3 models
fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.6 * nrow))
axes = np.atleast_2d(axes)  # handles 1-row case
for ax, m in zip(axes.ravel(), models):
    bars(
        ax,
        data[m],
        TOP_N_GRID,
        f"{m}  ({data[m]['Method'].iloc[0]})",
        show_rank=False,
        ylabel=False,
    )
for ax in axes.ravel()[len(models) :]:
    ax.axis("off")
fig.legend(
    handles=handles,
    ncol=3,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.02),
    fontsize=9.5,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(
        os.path.join(OUTDIR, f"top{TOP_N_GRID}_all_models.{ext}"),
        dpi=300,
        bbox_inches="tight",
    )
print(f"  top{TOP_N_GRID}_all_models.png")

# ---- the number for the caption ------------------------------------------
print(f"\nquantum descriptors inside the top {TOP_N}")
for m in models:
    t = data[m].head(TOP_N)
    qm = int((t["Block"] == "QM").sum())
    psa = int((t["Block"] == "QM-PSA").sum())
    names = [plain(x) for x in t[t["Block"] != "Mordred"]["Label"]]
    print(f"  {m:14s} QM {qm}  QM-PSA {psa}   {names}")

print(f"\n-> {OUTDIR}")