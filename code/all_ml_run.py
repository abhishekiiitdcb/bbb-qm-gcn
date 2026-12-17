#!/usr/bin/env python3
"""
all_ml_run.py -- classical half of the reproduction for

  "Quantum-Mechanical Descriptors for Blood-Brain Barrier Classification:
   Graph Neural Networks and Machine Learning Models at Comparable Accuracy"

PRODUCES
    Table 2    tab_classical     six algorithms across six descriptor blocks
    paired_lgbm                 paired LightGBM AUC comparisons (Figure S4/text)

The graph networks of Table S2 and Table S3, and the paired GCN statistics of
Figure S4, are produced by allgcnrun.py and are not computed here. Both scripts
use the same molecule split, so their rows are directly comparable.

ALGORITHMS
    LightGBM, ExtraTrees, RandomForest, MLP, SVM-RBF, kNN. Library defaults
    throughout, no hyperparameter tuning. Three deviations, all about
    convergence rather than performance: n_estimators=500 for the two forests,
    max_iter=500 for the MLP, and early stopping on validation AUC for the
    number of LightGBM trees.

DESCRIPTOR BLOCKS
    QM only                 solvent-resolved ORCA electronic descriptors
    QM-PSA only             14 Multiwfn surface descriptors per solvent
    Mordred only            the curated classical descriptor block
    QM + Mordred
    Mordred + QM-PSA
    QM + Mordred + QM-PSA

SPLIT
    test is the fixed 1771 molecules of graphB3's test_mol_df.xlsx, matched on
    the B3DB record number "NO.". The remaining molecules form the pool, split
    80:20 per seed into 4823 train and 1206 validation. Ten seeds. The split
    depends only on the seed, so every model and every block at a given seed
    sees the same molecules and all comparisons are exactly paired.

    Only LightGBM uses the validation fold, for early stopping. The five
    scikit-learn models have no external early-stopping hook and train on the
    same 4823 molecules without it.

USAGE
    python3 all_ml_run.py --stage check
    python3 all_ml_run.py --stage run
    python3 all_ml_run.py --stage run --models lightgbm,extratrees
    python3 all_ml_run.py --stage tables
    python3 all_ml_run.py --stage all

    Background run:
    nohup python3 all_ml_run.py --stage all > all_ml_run.out 2>&1 &

Each model writes its results to disk and is skipped on a later run unless
--force is given, so an interrupted job resumes where it stopped.

RUNTIME
    Full six blocks, ten seeds, per model:
    ExtraTrees 20-60 min, LightGBM 30-90 min, RandomForest 30-90 min,
    kNN 30-90 min, MLP 1-3 h, SVM 2-6 h.

INPUTS
    csv         Merged_Classification_QM_Mordred_QMPSA_noOPT_features_withlabel.csv
    test_xlsx   graphB3's test_mol_df.xlsx

    Paths default to the directory holding this file. Override with the
    BBB_BASE environment variable or the command-line flags below.

REQUIREMENTS
    numpy pandas scipy scikit-learn lightgbm openpyxl

Author: Abhishek Tripathi (IIIT-Delhi)
License: MIT
"""

import os
import sys
import json
import argparse
import warnings
from time import time
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")


BASE = os.environ.get(
    "BBB_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

PATHS = {
    "csv": os.path.join(
        BASE,
        "data",
        "Merged_Classification_QM_Mordred_QMPSA_noOPT_features_withlabel.csv",
    ),
    "test_xlsx": os.path.join(BASE, "data", "splits", "test_mol_df.xlsx"),
    "outdir": os.path.join(BASE, "classical_results"),
}

ID_COLS = [
    "Molecule",
    "File Name",
    "NO.",
    "SMILES",
    "BBB_class",
    "logBB",
    "compound_name",
    "SMILES_B3DB",
    "group",
]
TARGET = "BBB_class"
POSITIVE = "BBB+"
KEYCOL = "NO."

EXCLUDE_NO = []

N_SEEDS = 10
VAL_FRAC = 0.20
MAX_NAN = 0.05
N_BOOT = 2000

POOL_EXPECTED = 6029
TEST_EXPECTED = 1771

QMPSA_BASES = [
    "MPI",
    "ESP_min",
    "ESP_max",
    "ESP_avg",
    "ESP_avg_neg",
    "sigma2_pos",
    "sigma2_neg",
    "nu",
    "Sphericity",
    "SA_nonpolar",
    "SA_polar",
    "skew_overall",
    "Volume_Bohr3",
    "Density",
]
SOLVENTS = ("Oct", "Water")
QMPSA_COLS = {f"{b}_{s}" for b in QMPSA_BASES for s in SOLVENTS}
QMPSA_EXPECTED = len(QMPSA_BASES) * len(SOLVENTS)

METRICS = [
    "Accuracy",
    "BalAccuracy",
    "ROC AUC",
    "AUC-PR",
    "MCC",
    "F1",
    "Precision",
    "Recall",
]

TABLE4_METRICS = ["Accuracy", "BalAccuracy", "ROC AUC", "AUC-PR", "MCC", "F1"]
TABLE4_HEADERS = {
    "Accuracy": "Accuracy",
    "BalAccuracy": "Bal. acc.",
    "ROC AUC": "AUC-ROC",
    "AUC-PR": "AUC-PR",
    "MCC": "MCC",
    "F1": "F1",
}

BLOCK_ORDER = [
    "QM only",
    "QM-PSA only",
    "Mordred only",
    "QM + Mordred",
    "Mordred + QM-PSA",
    "QM + Mordred + QM-PSA",
]

MODEL_ORDER = ["lightgbm", "extratrees", "rf", "mlp", "svm", "knn"]
RUN_ORDER = ["lightgbm", "extratrees", "rf", "knn", "mlp", "svm"]

KEY_COMPARISONS = [
    ("QM + Mordred", "Mordred only"),
    ("Mordred + QM-PSA", "Mordred only"),
    ("QM + Mordred + QM-PSA", "QM + Mordred"),
]

TABLE5_ROWS = [
    ("QM + Mordred", "Mordred only", "LightGBM + Mordred", "27 QM"),
    ("Mordred + QM-PSA", "Mordred only", "LightGBM + Mordred", "28 QM-PSA"),
    (
        "QM + Mordred + QM-PSA",
        "QM + Mordred",
        "LightGBM + QM + Mordred",
        "28 QM-PSA",
    ),
]


def model_zoo(max_trees, patience, n_jobs):
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier

    return {
        "lightgbm": dict(
            tag="LightGBM",
            scale=False,
            impute=False,
            early_stop=True,
            notes=(
                f"LightGBM library defaults; trees by early stopping on "
                f"validation AUC (cap {max_trees}, patience {patience})"
            ),
            make=lambda seed: LGBMClassifier(
                n_estimators=max_trees, random_state=seed, n_jobs=n_jobs, verbose=-1
            ),
        ),
        "extratrees": dict(
            tag="ExtraTrees",
            scale=False,
            impute=True,
            early_stop=False,
            notes="sklearn defaults, n_estimators=500",
            make=lambda seed: ExtraTreesClassifier(
                n_estimators=500, random_state=seed, n_jobs=n_jobs
            ),
        ),
        "rf": dict(
            tag="RandomForest",
            scale=False,
            impute=True,
            early_stop=False,
            notes="sklearn defaults, n_estimators=500",
            make=lambda seed: RandomForestClassifier(
                n_estimators=500, random_state=seed, n_jobs=n_jobs
            ),
        ),
        "mlp": dict(
            tag="MLP",
            scale=True,
            impute=True,
            early_stop=False,
            notes=(
                "sklearn defaults (100 hidden units, ReLU, Adam), max_iter=500, "
                "early_stopping=True, which holds out 10 percent of the training "
                "rows internally"
            ),
            make=lambda seed: MLPClassifier(
                hidden_layer_sizes=(100,),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                max_iter=500,
                early_stopping=True,
                n_iter_no_change=20,
                random_state=seed,
            ),
        ),
        "svm": dict(
            tag="SVM-RBF",
            scale=True,
            impute=True,
            early_stop=False,
            notes=(
                "sklearn defaults (C=1.0, gamma='scale'), probability=False, "
                "ranking from decision_function"
            ),
            make=lambda seed: SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                probability=False,
                random_state=seed,
                cache_size=1000,
            ),
        ),
        "knn": dict(
            tag="kNN",
            scale=True,
            impute=True,
            early_stop=False,
            notes="sklearn defaults (k=5, uniform weights, Euclidean)",
            make=lambda seed: KNeighborsClassifier(
                n_neighbors=5, weights="uniform", n_jobs=n_jobs
            ),
        ),
    }


class Log:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def __call__(self, msg=""):
        line = str(msg)
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")

    def rule(self, title=""):
        self("\n" + "=" * 78)
        if title:
            self(title)
            self("=" * 78)


LOG = None


def is_qmpsa(col):
    return col in QMPSA_COLS


def is_qm(col):
    if is_qmpsa(col):
        return False
    return (
        col.endswith("_Water")
        or col.endswith("_Oct")
        or col.endswith("_Wat")
        or col.startswith("Delta")
    )


def make_labels(s):
    if s.dtype == object or str(s.dtype).startswith("str"):
        vals = set(s.dropna().unique())
        if POSITIVE in vals:
            return (s == POSITIVE).astype(int).to_numpy(), f"'{POSITIVE}' = 1"
        raise SystemExit(
            f"[fatal] '{TARGET}' holds {sorted(vals)[:6]}, expected '{POSITIVE}'."
        )
    y = pd.to_numeric(s, errors="coerce")
    if not set(y.dropna().unique()) <= {0, 1}:
        raise SystemExit(
            f"[fatal] '{TARGET}' is numeric but not 0/1: "
            f"{sorted(y.dropna().unique())[:6]}"
        )
    return y.astype(int).to_numpy(), "1 = BBB+"


def read_test_ids(path):
    if not os.path.isfile(path):
        raise SystemExit(f"[fatal] test split not found: {path}")
    t = pd.read_excel(path)
    LOG(f"  test_mol_df.xlsx: {t.shape[0]} rows")

    cands = ["NO.", "NO", "No.", "No", "no.", "no", "index", "Index", "mol_id", "id"]
    col = next((c for c in cands if c in t.columns), None)
    if col is None:
        first = t.columns[0]
        if str(first).startswith("Unnamed") and pd.api.types.is_numeric_dtype(t[first]):
            col = first
        else:
            raise SystemExit(
                f"[fatal] no molecule-number column in test_mol_df.xlsx. "
                f"Columns: {list(t.columns)}"
            )
    ids = pd.Index(pd.to_numeric(t[col], errors="coerce").dropna().astype(int)).unique()
    LOG(f"  molecule-number column '{col}', {len(ids)} unique values")
    return set(int(i) for i in ids)


def score(yt, p, yp):
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
        matthews_corrcoef,
        roc_auc_score,
        average_precision_score,
        confusion_matrix,
        precision_score,
        recall_score,
    )

    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(yt, yp),
        "BalAccuracy": balanced_accuracy_score(yt, yp),
        "ROC AUC": roc_auc_score(yt, p),
        "AUC-PR": average_precision_score(yt, p),
        "MCC": matthews_corrcoef(yt, yp),
        "F1": f1_score(yt, yp, zero_division=0),
        "Precision": precision_score(yt, yp, zero_division=0),
        "Recall": recall_score(yt, yp, zero_division=0),
        "TP": int(tp),
        "FN": int(fn),
        "FP": int(fp),
        "TN": int(tn),
    }


def ranking_scores(est, X):
    if hasattr(est, "predict_proba"):
        try:
            return est.predict_proba(X)[:, 1], "proba"
        except (AttributeError, NotImplementedError):
            pass
    if hasattr(est, "decision_function"):
        return np.asarray(est.decision_function(X), dtype=float), "decision"
    return est.predict(X).astype(float), "hard"


def bootstrap_auc_diff(y, pa, pb, n_boot=N_BOOT, seed=0):
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    obs = roc_auc_score(y, pa) - roc_auc_score(y, pb)
    idx, diffs = np.arange(len(y)), []
    for _ in range(n_boot):
        s = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[s])) < 2:
            continue
        diffs.append(roc_auc_score(y[s], pa[s]) - roc_auc_score(y[s], pb[s]))
    diffs = np.asarray(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return obs, lo, hi, min(p, 1.0)


def paired_across_seeds(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    out = {
        "mean difference": d.mean(),
        "SD of difference": d.std(ddof=1),
        "seeds favouring first": int((d > 0).sum()),
        "n seeds": len(d),
    }
    if len(d) >= 3 and np.any(d != 0):
        out["t p"] = stats.ttest_rel(a, b).pvalue
        try:
            out["Wilcoxon p"] = stats.wilcoxon(a, b).pvalue
        except ValueError:
            out["Wilcoxon p"] = np.nan
    else:
        out["t p"] = out["Wilcoxon p"] = np.nan
    return out


def load(csv, test_xlsx, max_nan, n_seeds, val_frac):
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(csv, low_memory=False)
    if TARGET not in df.columns:
        raise SystemExit(f"[fatal] no '{TARGET}' column.")
    if KEYCOL not in df.columns:
        raise SystemExit(f"[fatal] no '{KEYCOL}' column, which is the split key.")

    y, lab_note = make_labels(df[TARGET])
    key = pd.to_numeric(df[KEYCOL], errors="coerce").to_numpy()

    X = df.drop(columns=[c for c in ID_COLS if c in df.columns])
    for c in X.columns[X.dtypes == bool]:
        X[c] = X[c].astype(int)
    X = X.apply(pd.to_numeric, errors="coerce")

    n0 = X.shape[1]
    X = X.loc[:, X.isna().mean() <= max_nan]
    X = X.drop(columns=X.columns[X.nunique(dropna=True) <= 1])
    X = X.replace([np.inf, -np.inf], np.nan)

    psa = [c for c in X.columns if is_qmpsa(c)]
    qm = [c for c in X.columns if is_qm(c)]
    mo = [c for c in X.columns if not is_qm(c) and not is_qmpsa(c)]

    LOG(f"  loaded      : {df.shape[0]} molecules, {df.shape[1]} columns")
    LOG(f"  label       : {lab_note}")
    LOG(
        f"  curation    : {n0} -> {X.shape[1]} features "
        f"(dropped >{max_nan:.0%} missing and constant)"
    )
    LOG(f"  QM block    : {len(qm)} features")
    LOG(f"  Mordred     : {len(mo)} features")
    LOG(f"  QM-PSA      : {len(psa)} features (expected {QMPSA_EXPECTED})")
    LOG(f"  class split : BBB+ {int(y.sum())} | BBB- {int((1 - y).sum())}")
    LOG(f"  missing cells remaining: {int(X.isna().sum().sum())}")

    if len(psa) != QMPSA_EXPECTED:
        LOG(
            f"  [warn] QM-PSA has {len(psa)} not {QMPSA_EXPECTED}. Absent or "
            f"filtered: {sorted(QMPSA_COLS - set(psa))}"
        )
    if not qm:
        LOG("  [warn] no QM columns matched. Check is_qm() against your names.")

    LOG("")
    test_ids = read_test_ids(test_xlsx)
    in_test = np.isin(key, list(test_ids))
    keep = ~np.isnan(key)
    if EXCLUDE_NO:
        keep &= ~np.isin(key, EXCLUDE_NO)

    idx_test = np.where(in_test & keep)[0]
    idx_pool = np.where(~in_test & keep)[0]

    LOG(
        f"\n  split       : test {len(idx_test)} (expected {TEST_EXPECTED}) | "
        f"pool {len(idx_pool)} (expected {POOL_EXPECTED})"
    )
    LOG(
        f"    test  BBB+ {int(y[idx_test].sum())} | "
        f"BBB- {int((1 - y[idx_test]).sum())}"
    )
    LOG(
        f"    pool  BBB+ {int(y[idx_pool].sum())} | "
        f"BBB- {int((1 - y[idx_pool]).sum())}"
    )

    if len(idx_test) != TEST_EXPECTED:
        LOG(
            f"  [warn] test set is {len(idx_test)}, not {TEST_EXPECTED}. The "
            f"comparison with the graph-network rows is no longer like-for-like."
        )
    if len(idx_pool) != POOL_EXPECTED:
        LOG(
            f"  [warn] pool is {len(idx_pool)}, not {POOL_EXPECTED} "
            f"({len(idx_pool) - POOL_EXPECTED:+d}). The graph-network pool "
            f"excluded 7 unfeaturisable single-atom entries. Put their NO. "
            f"values in EXCLUDE_NO to match it exactly."
        )

    blocks = {
        "QM only": qm,
        "QM-PSA only": psa,
        "Mordred only": mo,
        "QM + Mordred": qm + mo,
        "Mordred + QM-PSA": mo + psa,
        "QM + Mordred + QM-PSA": qm + mo + psa,
    }
    splits = {
        s: train_test_split(
            idx_pool, test_size=val_frac, stratify=y[idx_pool], random_state=s
        )
        for s in range(n_seeds)
    }
    return X, y, key, idx_pool, idx_test, blocks, splits


def stage_check(args):
    LOG.rule("STAGE check -- verifying inputs")
    ok = True
    for name, p in [("csv", PATHS["csv"]), ("test_xlsx", PATHS["test_xlsx"])]:
        exists = os.path.isfile(p)
        LOG(f"  {'OK  ' if exists else 'MISS'}  {name:10s}  {p}")
        ok &= exists
    if not ok:
        LOG(
            "\n[fatal] required inputs are missing. Set BBB_BASE or pass the "
            "paths on the command line."
        )
        return False

    LOG("\n  reading tables ...")
    X, y, key, idx_pool, idx_test, blocks, splits = load(
        PATHS["csv"], PATHS["test_xlsx"], args.max_nan, args.seeds, args.val_frac
    )
    tr, va = splits[0]
    LOG(f"\n  seed 0: train {len(tr)}  val {len(va)}  test {len(idx_test)}")
    LOG("  paper : train 4823  val 1206  test 1771")

    LOG("\n  blocks")
    for name in BLOCK_ORDER:
        LOG(f"    {name:24s} {len(blocks[name])} features")

    LOG("\n  environment")
    LOG(f"    python {sys.version.split()[0]}  numpy {np.__version__}")
    LOG(f"    pandas {pd.__version__}")
    for mod in ["scipy", "sklearn", "lightgbm"]:
        try:
            m = __import__(mod)
            LOG(f"    {mod:10s} {getattr(m, '__version__', 'present')}")
        except Exception as e:
            LOG(f"    {mod:10s} MISSING ({type(e).__name__})")

    LOG("\n  check passed")
    return True


def run_one_model(key_name, cfg, X, y, key, idx_test, blocks, splits, args):
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from lightgbm import early_stopping

    tag = cfg["tag"]
    outdir = PATHS["outdir"]
    f_summary = os.path.join(outdir, "summary", f"{tag}.csv")
    if os.path.isfile(f_summary) and not args.force:
        LOG(f"  skip (exists): {tag}")
        return

    for sub in ["per_seed", "summary", "comparisons", "predictions"]:
        os.makedirs(os.path.join(outdir, sub), exist_ok=True)

    seeds = list(range(args.seeds))
    yte = y[idx_test]
    prep = []
    if cfg["impute"]:
        prep.append("SimpleImputer(median)")
    if cfg["scale"]:
        prep.append("StandardScaler")
    prep_note = " + ".join(prep) if prep else "none (LightGBM handles missing values)"

    LOG(f"\n{'#' * 66}\n# {tag}\n{'#' * 66}")
    LOG(f"  settings      : {cfg['notes']}")
    LOG(f"  preprocessing : {prep_note}, fitted on training rows only")
    LOG(f"  seeds         : {seeds}")

    per_seed, auc_by_block, smean, skind, trees = [], {}, {}, {}, {}
    t_all = time()

    for name in BLOCK_ORDER:
        cols = blocks[name]
        if not cols:
            LOG(f"\n  {name}: no features, skipped")
            continue
        t0 = time()
        LOG(f"\n  {'=' * 62}\n  {name}  ({len(cols)} features)\n  {'=' * 62}")
        Xb = X[cols]
        Xte = Xb.iloc[idx_test]
        aucs, Ps, iters = [], [], []

        for s in seeds:
            tr, va = splits[s]
            if cfg["early_stop"]:
                model = cfg["make"](s)
                model.fit(
                    Xb.iloc[tr],
                    y[tr],
                    eval_set=[(Xb.iloc[va], y[va])],
                    eval_metric="auc",
                    callbacks=[early_stopping(args.patience, verbose=False)],
                )
                est = model
                n_tree = getattr(model, "best_iteration_", None) or args.max_trees
                iters.append(int(n_tree))
            else:
                steps = []
                if cfg["impute"]:
                    steps.append(("impute", SimpleImputer(strategy="median")))
                if cfg["scale"]:
                    steps.append(("scale", StandardScaler()))
                steps.append(("model", cfg["make"](s)))
                est = Pipeline(steps)
                est.fit(Xb.iloc[tr], y[tr])
                n_tree = None

            p, kind = ranking_scores(est, Xte)
            yp = est.predict(Xte)
            m = score(yte, p, yp)

            skind[name] = kind
            aucs.append(m["ROC AUC"])
            Ps.append(p)
            row = {
                "Model": tag,
                "Block": name,
                "Seed": s,
                "N features": len(cols),
                "N train": len(tr),
                "Score type": kind,
                **m,
            }
            if n_tree is not None:
                row["Trees"] = int(n_tree)
            per_seed.append(row)
            LOG(
                f"    seed {s:2d}  acc {m['Accuracy']:.4f}  "
                f"balacc {m['BalAccuracy']:.4f}  AUC {m['ROC AUC']:.4f}  "
                f"MCC {m['MCC']:.4f}"
                + (f"  trees {int(n_tree)}" if n_tree is not None else "")
            )

        auc_by_block[name] = aucs
        smean[name] = np.vstack(Ps).mean(axis=0)
        if iters:
            trees[name] = iters

        sub = pd.DataFrame([r for r in per_seed if r["Block"] == name])
        LOG(f"    {'-' * 58}")
        for k in METRICS:
            sd = sub[k].std(ddof=1) if len(sub) > 1 else 0.0
            LOG(f"    {k:12s} {sub[k].mean():.4f} +/- {sd:.4f}")
        LOG(f"    [{(time() - t0) / 60:.1f} min]")

    ps = pd.DataFrame(per_seed)
    ps.to_csv(os.path.join(outdir, "per_seed", f"{tag}.csv"), index=False)

    rows = []
    for name in BLOCK_ORDER:
        if name not in auc_by_block:
            continue
        sub = ps[ps["Block"] == name]
        r = {
            "Model": tag,
            "Block": name,
            "N features": int(sub["N features"].iloc[0]),
            "Seeds": len(sub),
        }
        for k in METRICS:
            sd = sub[k].std(ddof=1) if len(sub) > 1 else 0.0
            r[k] = f"{sub[k].mean():.4f} +/- {sd:.4f}"
        rows.append(r)
    summary = pd.DataFrame(rows)
    summary.to_csv(f_summary, index=False)

    LOG(
        f"\n  {tag} summary (mean +/- SD over {len(seeds)} seeds, fixed "
        f"{len(idx_test)}-molecule test set)"
    )
    LOG(summary.to_string(index=False))

    comp = []
    names = [n for n in BLOCK_ORDER if n in auc_by_block]
    if len(names) > 1:
        LOG(f"\n  paired comparisons")

        def one(a, b, star=""):
            sd = paired_across_seeds(auc_by_block[a], auc_by_block[b])
            dd, lo, hi, pv = bootstrap_auc_diff(yte, smean[a], smean[b])
            verdict = "SIGNIFICANT" if (lo > 0 or hi < 0) else "not significant"
            LOG(f"   {star}{a} - {b}")
            LOG(
                f"       seeds : dAUC {sd['mean difference']:+.4f} +/- "
                f"{sd['SD of difference']:.4f}   "
                f"{sd['seeds favouring first']}/{sd['n seeds']} favour first   "
                f"t p={sd['t p']:.3f}  Wilcoxon p={sd['Wilcoxon p']:.3f}"
            )
            LOG(
                f"       rows  : dAUC {dd:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
                f"p={pv:.3f}  -> {verdict}"
            )
            comp.append(
                {
                    "Model": tag,
                    "A": a,
                    "B": b,
                    "Comparison": f"{a} - {b}",
                    "Key": bool(star),
                    "Mean AUC A": float(np.mean(auc_by_block[a])),
                    "Mean AUC B": float(np.mean(auc_by_block[b])),
                    "Seed dAUC mean": round(sd["mean difference"], 4),
                    "Seed dAUC SD": round(sd["SD of difference"], 4),
                    "Seeds favouring first": sd["seeds favouring first"],
                    "Paired t p": (
                        round(sd["t p"], 4) if sd["t p"] == sd["t p"] else None
                    ),
                    "Wilcoxon p": (
                        round(sd["Wilcoxon p"], 4)
                        if sd["Wilcoxon p"] == sd["Wilcoxon p"]
                        else None
                    ),
                    "Bootstrap dAUC": round(dd, 4),
                    "CI low": round(lo, 4),
                    "CI high": round(hi, 4),
                    "Bootstrap p": round(pv, 4),
                    "Verdict": verdict,
                }
            )

        done = set()
        here = [
            (a, b)
            for a, b in KEY_COMPARISONS
            if a in auc_by_block and b in auc_by_block
        ]
        for a, b in here:
            one(a, b, star="* ")
            done.add(frozenset((a, b)))
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                if frozenset((a, b)) not in done:
                    one(a, b)
        pd.DataFrame(comp).to_csv(
            os.path.join(outdir, "comparisons", f"{tag}.csv"), index=False
        )

    pred = pd.DataFrame({KEYCOL: key[idx_test].astype(int), "True": yte})
    for n in BLOCK_ORDER:
        if n in smean:
            pred[f"score {n}"] = np.round(smean[n], 5)
    pred.to_csv(os.path.join(outdir, "predictions", f"{tag}_seedmean.csv"), index=False)

    with open(os.path.join(outdir, "summary", f"{tag}_config.json"), "w") as fh:
        json.dump(
            {
                "model": tag,
                "settings": cfg["notes"],
                "preprocessing": prep_note,
                "score_type_per_block": skind,
                "trees_per_block": trees,
                "seeds": seeds,
                "val_frac": args.val_frac,
                "validation_used": bool(cfg["early_stop"]),
                "n_test": int(len(idx_test)),
                "excluded_NO": EXCLUDE_NO,
            },
            fh,
            indent=2,
        )

    if any(k != "proba" for k in skind.values()):
        LOG(
            "\n  note: this model has no predict_proba, so AUC and AUC-PR came "
            "from its decision function. Both metrics need only a ranking, but "
            "the saved scores are not probabilities."
        )
    LOG(f"\n  {tag} done in {(time() - t_all) / 60:.1f} min")


def stage_run(args):
    LOG.rule("STAGE run -- the six classical algorithms")
    X, y, key, idx_pool, idx_test, blocks, splits = load(
        PATHS["csv"], PATHS["test_xlsx"], args.max_nan, args.seeds, args.val_frac
    )
    zoo = model_zoo(args.max_trees, args.patience, args.n_jobs)

    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in wanted if m not in zoo]
    if unknown:
        raise SystemExit(f"[fatal] unknown model(s) {unknown}. Choose from {list(zoo)}")

    for name in wanted:
        try:
            run_one_model(name, zoo[name], X, y, key, idx_test, blocks, splits, args)
        except Exception as e:
            LOG(f"\n  [{name}] FAILED: {type(e).__name__}: {e}")
    LOG("\n  run stage complete")
    return True


def stage_tables(args):
    LOG.rule("STAGE tables -- tab_classical, paired_lgbm")
    outdir = PATHS["outdir"]
    tabdir = os.path.join(outdir, "tables")
    os.makedirs(tabdir, exist_ok=True)
    zoo = model_zoo(args.max_trees, args.patience, args.n_jobs)

    frames = []
    for mk in MODEL_ORDER:
        tag = zoo[mk]["tag"]
        f = os.path.join(outdir, "summary", f"{tag}.csv")
        if os.path.isfile(f):
            frames.append(pd.read_csv(f))
        else:
            LOG(f"  [note] {tag} summary not found, skipped")
    if not frames:
        LOG("  [fatal] no summaries found. Run --stage run first.")
        return False

    allsum = pd.concat(frames, ignore_index=True)
    allsum.to_csv(os.path.join(tabdir, "all_models_summary.csv"), index=False)

    rows, last = [], None
    for _, r in allsum.iterrows():
        row = {
            "Model": "" if r["Model"] == last else r["Model"],
            "Descriptors": f"{r['Block']} ({int(r['N features'])})",
        }
        last = r["Model"]
        for k in TABLE4_METRICS:
            row[TABLE4_HEADERS[k]] = str(r[k]).replace("+/-", "$\\pm$")
        rows.append(row)
    t4 = pd.DataFrame(rows)
    t4.to_csv(os.path.join(tabdir, "tab_classical.csv"), index=False)
    write_latex(
        t4,
        os.path.join(tabdir, "tab_classical.tex"),
        "Six algorithms across six descriptor blocks on the fixed "
        "test set ($n=1771$). All rows use library default hyperparameters with "
        "no tuning, the same per-seed 4823-molecule training partition as the "
        "neural models, and ten seeds. Feature counts after curation are given "
        "in parentheses.",
        "tab:classical",
    )
    LOG(f"  tab_classical: {len(t4)} rows")

    frames = []
    for mk in MODEL_ORDER:
        tag = zoo[mk]["tag"]
        f = os.path.join(outdir, "comparisons", f"{tag}.csv")
        if os.path.isfile(f):
            frames.append(pd.read_csv(f))
    if not frames:
        LOG("  [note] no comparison files found")
        return True

    allcomp = pd.concat(frames, ignore_index=True)
    allcomp.to_csv(os.path.join(tabdir, "all_models_comparisons.csv"), index=False)

    lg = allcomp[allcomp["Model"] == "LightGBM"]
    rows = []
    for a, b, base_label, added in TABLE5_ROWS:
        hit = lg[(lg["A"] == a) & (lg["B"] == b)]
        if hit.empty:
            LOG(f"  [note] LightGBM comparison '{a} - {b}' not found")
            continue
        h = hit.iloc[0]
        rows.append(
            {
                "Base model": base_label,
                "Added": added,
                "Metric": "AUC",
                "Without": f"{h['Mean AUC B']:.4f}",
                "With": f"{h['Mean AUC A']:.4f}",
                "Difference": f"{h['Bootstrap dAUC']:+.4f}",
                "95\\% CI": f"$[{h['CI low']:+.4f},\\,{h['CI high']:+.4f}]$",
                "$p$": f"{h['Bootstrap p']:.3f}",
            }
        )
    if rows:
        t5 = pd.DataFrame(rows)
        t5.to_csv(os.path.join(tabdir, "paired_lgbm.csv"), index=False)
        write_latex(
            t5,
            os.path.join(tabdir, "paired_lgbm.tex"),
            "The effect of adding quantum-mechanical descriptors to gradient "
            "boosting. These rows are paired bootstraps on the seed-averaged "
            "test predictions (2000 resamples), so the difference is not "
            "exactly the difference of the two preceding columns, which are "
            "means of the per-seed values. The paired graph-network "
            "comparisons come from allgcnrun.py.",
            "tab:qmeffect-lgbm",
        )
        LOG(f"  paired_lgbm: {len(t5)} rows")

    LOG(f"\n  written to {tabdir}")
    return True


def write_latex(df, path, caption, label):
    cols = "l" * 2 + "c" * (len(df.columns) - 2)
    with open(path, "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write(f"\\caption{{{caption}}}\n\\label{{{label}}}\n")
        f.write("\\scriptsize\n\\setlength{\\tabcolsep}{4pt}\n")
        f.write("\\resizebox{\\textwidth}{!}{%\n")
        f.write(f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n")
        f.write(" & ".join(f"\\textbf{{{c}}}" for c in df.columns) + " \\\\\n")
        f.write("\\midrule\n")
        for _, r in df.iterrows():
            f.write(" & ".join(str(v) for v in r.values) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


STAGES = {"check": stage_check, "run": stage_run, "tables": stage_tables}
ORDER = ["check", "run", "tables"]


def main():
    global LOG
    ap = argparse.ArgumentParser(
        allow_abbrev=False,
        description=__doc__.split("USAGE")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--stage", default="check", choices=list(STAGES) + ["all"])
    ap.add_argument("--csv", default=None)
    ap.add_argument("--test-xlsx", default=None)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--models", default=",".join(RUN_ORDER))
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--val-frac", type=float, default=VAL_FRAC)
    ap.add_argument("--max-nan", type=float, default=MAX_NAN)
    ap.add_argument("--max-trees", type=int, default=2000)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--force", action="store_true")
    args, _ = ap.parse_known_args([] if "ipykernel" in sys.modules else None)

    for k, a in [
        ("csv", args.csv),
        ("test_xlsx", args.test_xlsx),
        ("outdir", args.outdir),
    ]:
        if a:
            PATHS[k] = a

    os.makedirs(PATHS["outdir"], exist_ok=True)
    LOG = Log(os.path.join(PATHS["outdir"], "run.log"))

    LOG.rule(
        f"all_ml_run.py  |  stage: {args.stage}  |  "
        f"{datetime.now():%Y-%m-%d %H:%M:%S}"
    )
    LOG(f"  outdir : {PATHS['outdir']}")
    LOG(f"  seeds  : {args.seeds}")
    LOG(f"  models : {args.models}")

    todo = ORDER if args.stage == "all" else [args.stage]
    for st in todo:
        ok = STAGES[st](args)
        if st == "check" and not ok and args.stage == "all":
            LOG("\n[abort] check failed. Fix the inputs before running the rest.")
            return 1
    LOG.rule("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
