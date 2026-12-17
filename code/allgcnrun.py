#!/usr/bin/env python3
"""
allgcnrun.py -- graph-network half of the reproduction for

  "Quantum-Mechanical Descriptors for Blood-Brain Barrier Classification:
   Graph Neural Networks and Machine Learning Models at Comparable Accuracy"

PRODUCES
    Table S2   tab_neural    reference model and the three training configurations
    Table S3   tab_configs   the QM effect across configurations, with CI
    Figure S4  paired_gnn    paired GCN effect sizes (MCC and accuracy)
    graphB3_reproduced.csv   reproduced reference metrics

The classical models of Table 2, the paired LightGBM comparisons, and the
gradient-boosting rows underlying Figure S4 are produced by all_ml_run.py and
are not computed here. Both scripts use the same molecule split, so their rows
are directly comparable.

SPLIT
    graphB3's own molecule lists, matched on the B3DB record number "NO.".
    Per seed the 6029-molecule pool is split 80:20 into 4823 train and 1206
    validation; the 1771-molecule test set is fixed. The split is identical
    across configurations (a), (b) and (c), so the only differences between
    them are the convolution operator, the batch size and the scheduler factor.

USAGE
    python3 allgcnrun.py --stage check      verify inputs, run nothing
    python3 allgcnrun.py --stage gnn        the six GCN arms
    python3 allgcnrun.py --stage graphb3    the released reference checkpoint
    python3 allgcnrun.py --stage compare    paired statistics
    python3 allgcnrun.py --stage tables     assemble CSV and LaTeX output
    python3 allgcnrun.py --stage all        everything, in order

    Background run:
    nohup python3 allgcnrun.py --stage all > allgcnrun.out 2>&1 &

Always start with --stage check. Each stage writes to disk, so later stages
never recompute earlier ones and any stage can be re-run alone.

INPUTS
    csv_qm      the 27 QM descriptors with SMILES, label and "NO."
    split_dir   graphB3's data/ folder (train_mol_set.xlsx, test_mol_df.xlsx)
    gb3_preds   predictions from graphB3's own inference script, which this
                script does not generate; without it the graphb3 stage skips
                and tab_neural loses the reproduced row

    Paths default to the directory holding this file. Override with the
    BBB_BASE environment variable or the command-line flags below.

RUNTIME
    gnn stage, one GPU, 10 seeds, 6 arms: 7-9 hours. Other stages: seconds.

REQUIREMENTS
    numpy pandas scipy scikit-learn torch torch-geometric deepchem rdkit openpyxl

Author: Abhishek Tripathi (IIIT-Delhi)
License: MIT
"""

import os
import sys
import copy
import time
import argparse
import warnings
import platform
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
np.bool = np.bool_

BASE = os.environ.get(
    "BBB_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

PATHS = {
    "csv_qm": os.path.join(
        BASE, "data", "Merged_Classification_QM_noOPT_features_withlabel.csv"
    ),
    "split_dir": os.path.join(BASE, "data", "splits"),
    "gb3_preds": os.path.join(BASE, "data", "graphb3_preds.csv"),
    "outdir": os.path.join(BASE, "reproduction"),
}

SMILES_COL = "SMILES"
ID_COL = "NO."
TARGET_CANDIDATES = ["BBB+/BBB-", "BBB_class", "BBB+/BBB\u2212"]
EXCLUDE = [
    "NO.",
    "No.",
    "Molecule",
    "compound_name",
    "SMILES",
    "SMILES_B3DB",
    "logBB",
    "group",
    "File Name",
    "mol_wt",
    "MW",
    "OK",
    "OK_Water",
    "OK_Oct",
]

N_SEEDS = 10
VAL_FRAC = 0.2
MAX_NAN = 0.05

METRICS = [
    "Accuracy",
    "Balanced accuracy",
    "AUC-ROC",
    "AUC-PR",
    "MCC",
    "F1",
    "Precision",
    "Recall",
]

TABLE5_METRICS = ["MCC", "Accuracy"]
COMPARE_METRICS = ["AUC-ROC", "MCC", "Accuracy"]

GRAPHB3_PUBLISHED = {
    "Accuracy": (0.885, 0.002),
    "Balanced accuracy": (0.873, 0.003),
    "AUC-ROC": (0.943, 0.004),
    "AUC-PR": (0.964, 0.002),
    "MCC": (0.748, 0.004),
    "F1": (0.912, 0.003),
    "Precision": (0.9111, 0.006),
    "Recall": (0.9123, 0.009),
}

GNN_CONFIGS = {
    "a": dict(
        name="larger batch",
        conv="gcn",
        batch=1024,
        sched_factor=0.5,
        label="GCNConv$\\times$3",
    ),
    "b": dict(
        name="batch corrected",
        conv="gcn",
        batch=32,
        sched_factor=0.5,
        label="GCNConv$\\times$3",
    ),
    "c": dict(
        name="reference operator",
        conv="graphconv",
        batch=32,
        sched_factor=0.95,
        label="GraphConv$\\times$4",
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


def compute_metrics(y, p, thr=0.5):
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
        matthews_corrcoef,
        roc_auc_score,
        average_precision_score,
        precision_score,
        recall_score,
    )

    yp = (np.asarray(p) >= thr).astype(int)
    return {
        "Accuracy": accuracy_score(y, yp),
        "Balanced accuracy": balanced_accuracy_score(y, yp),
        "AUC-ROC": roc_auc_score(y, p),
        "AUC-PR": average_precision_score(y, p),
        "MCC": matthews_corrcoef(y, yp),
        "F1": f1_score(y, yp),
        "Precision": precision_score(y, yp, zero_division=0),
        "Recall": recall_score(y, yp),
    }


def paired_bootstrap(y, pa, pb, n_boot=2000, seed=0):
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    obs = roc_auc_score(y, pa) - roc_auc_score(y, pb)
    idx, diffs = np.arange(len(y)), []
    for _ in range(n_boot):
        s = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[s])) > 1:
            diffs.append(roc_auc_score(y[s], pa[s]) - roc_auc_score(y[s], pb[s]))
    d = np.asarray(diffs)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0)
    return dict(
        difference=obs, ci_low=lo, ci_high=hi, p=p, significant=bool(lo > 0 or hi < 0)
    )


def paired_seeds(a, b):
    from scipy import stats

    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    out = dict(
        mean_a=a.mean(),
        mean_b=b.mean(),
        difference=d.mean(),
        n_favourable=int((d > 0).sum()),
        n=len(d),
    )
    out["p_ttest"] = float(stats.ttest_rel(b, a).pvalue)
    try:
        out["p_wilcoxon"] = float(stats.wilcoxon(b, a).pvalue)
    except ValueError:
        out["p_wilcoxon"] = float("nan")
    lo, hi = stats.t.interval(0.95, len(d) - 1, d.mean(), stats.sem(d))
    out["ci_low"], out["ci_high"] = float(lo), float(hi)
    return out


def fmt(mean, sd=None, dp=3):
    if sd is None or (isinstance(sd, float) and np.isnan(sd)):
        return f"{mean:.{dp}f}"
    return f"{mean:.{dp}f} $\\pm$ {sd:.{dp}f}"


def find_target(df):
    for c in TARGET_CANDIDATES:
        if c in df.columns:
            return c
    raise SystemExit(f"[fatal] no target column found. Have: {list(df.columns)[:20]}")


def is_qm_column(c):
    return (
        c.endswith("_Water")
        or c.endswith("_Oct")
        or c.endswith("_Wat")
        or c.startswith("Delta")
        or c.startswith("SCF")
    )


def load_table(path):
    df = pd.read_csv(path, low_memory=False)
    target = find_target(df)
    if df[target].dtype == object:
        df[target] = df[target].map({"BBB+": 1, "BBB-": 0, "BBB\u2212": 0, 1: 1, 0: 0})
    df = df.dropna(subset=[SMILES_COL, target]).reset_index(drop=True)

    feat_cols = [
        c for c in df.columns if c not in EXCLUDE + [target] and is_qm_column(c)
    ]
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.isna().mean() <= MAX_NAN]
    ids = pd.to_numeric(df[ID_COL], errors="coerce").to_numpy()
    return ids, df[SMILES_COL].to_numpy(), df[target].to_numpy().astype(int), X


def official_split(split_dir, ids):
    tr = pd.read_excel(os.path.join(split_dir, "train_mol_set.xlsx"))
    te = pd.read_excel(os.path.join(split_dir, "test_mol_df.xlsx"))
    tr_no, te_no = set(tr["NO."].astype(int)), set(te["NO."].astype(int))
    pool = np.array([int(n) in tr_no if np.isfinite(n) else False for n in ids])
    test = np.array([int(n) in te_no if np.isfinite(n) else False for n in ids])
    lo, hi = float(tr["mol_wt"].min()), float(tr["mol_wt"].max())
    n_ood = int(((te.mol_wt < lo) | (te.mol_wt > hi)).sum())
    return (
        pool,
        test,
        dict(
            pool_theirs=len(tr_no),
            test_theirs=len(te_no),
            mw_low=lo,
            mw_high=hi,
            n_ood=n_ood,
        ),
    )


def seed_split(y, pool_mask, test_mask, seed):
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y))
    pool, test = idx[pool_mask], idx[test_mask]
    tr, val = train_test_split(
        pool, test_size=VAL_FRAC, stratify=y[pool], random_state=seed
    )
    return tr, val, test


def stage_check(args):
    LOG.rule("STAGE check -- verifying inputs")
    ok = True

    for key in ["csv_qm", "gb3_preds"]:
        p = PATHS[key]
        exists = os.path.isfile(p)
        LOG(f"  {'OK  ' if exists else 'MISS'}  {key:10s}  {p}")
        ok &= exists or key == "gb3_preds"

    for f in ["train_mol_set.xlsx", "test_mol_df.xlsx"]:
        p = os.path.join(PATHS["split_dir"], f)
        exists = os.path.isfile(p)
        LOG(f"  {'OK  ' if exists else 'MISS'}  split      {p}")
        ok &= exists

    if not ok:
        LOG(
            "\n[fatal] required inputs are missing. Set BBB_BASE or pass the "
            "paths on the command line."
        )
        return False

    LOG("\n  reading tables ...")
    ids, smi, y, Xqm = load_table(PATHS["csv_qm"])
    LOG(f"  QM table    : {len(y)} molecules, {Xqm.shape[1]} QM features")
    LOG(f"  class balance: BBB+ {int(y.sum())}  BBB- {int((1 - y).sum())}")

    pool, test, info = official_split(PATHS["split_dir"], ids)
    LOG("\n  official split on the QM table")
    LOG(
        f"    pool {pool.sum()} (theirs {info['pool_theirs']})   "
        f"test {test.sum()} (theirs {info['test_theirs']})"
    )
    LOG(
        f"    their MW bounds {info['mw_low']:.2f}-{info['mw_high']:.2f} Da  "
        f"-> {info['n_ood']} outliers in test"
    )
    tr, val, te = seed_split(y, pool, test, 0)
    LOG(f"    seed 0: train {len(tr)}  val {len(val)}  test {len(te)}")
    LOG("    paper  : train 4823  val 1206  test 1771")
    if (len(tr), len(val), len(te)) != (4823, 1206, 1771):
        LOG("    [warn] counts differ from the paper. Check the ID column.")

    missed = len(ids) - pool.sum() - test.sum()
    if missed:
        LOG(
            f"    [note] {missed} molecules in neither list (expected: the "
            f"single-atom entries)"
        )

    LOG("\n  environment")
    LOG(
        f"    python {platform.python_version()}  numpy {np.__version__}  "
        f"pandas {pd.__version__}"
    )
    for mod in ["sklearn", "torch", "torch_geometric", "deepchem", "rdkit"]:
        try:
            m = __import__(mod)
            LOG(f"    {mod:16s} {getattr(m, '__version__', 'present')}")
        except Exception as e:
            LOG(f"    {mod:16s} MISSING ({type(e).__name__})")

    LOG("\n  check passed")
    return True


def build_gnn(n_node, n_global, conv, emb=128, dropout=0.5, seed=0):
    import torch
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv, GraphConv, global_add_pool

    class GNN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(seed)
            self.dropout = dropout
            self.use_global = n_global > 0
            if conv == "graphconv":
                self.convs = torch.nn.ModuleList(
                    [GraphConv(n_node, emb)] + [GraphConv(emb, emb) for _ in range(3)]
                )
            else:
                self.convs = torch.nn.ModuleList(
                    [GCNConv(n_node, emb)] + [GCNConv(emb, emb) for _ in range(2)]
                )
            head = emb
            if self.use_global:
                self.global_mlp = torch.nn.Linear(n_global, emb)
                head += emb
            self.out = torch.nn.Linear(head, 1)

        def forward(self, x, edge_index, edge_attr, batch, x_global):
            h = x
            for c in self.convs:
                h = F.dropout(F.gelu(c(h, edge_index)), self.dropout, self.training)
            hg = global_add_pool(h, batch)
            if self.use_global:
                hg = torch.cat([hg, F.gelu(self.global_mlp(x_global))], dim=1)
            return self.out(hg)

    return GNN()


def featurise_graphs(smiles):
    import deepchem as dc
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")

    def usable(s):
        m = Chem.MolFromSmiles(str(s))
        if m is None or m.GetNumAtoms() < 2 or m.GetNumBonds() < 1:
            return False
        try:
            Chem.SanitizeMol(m)
            return True
        except Exception:
            return False

    keep = np.array([usable(s) for s in smiles])
    feat = dc.feat.MolGraphConvFeaturizer(use_edges=True, use_chirality=True)
    graphs = list(feat.featurize([str(s) for s in np.asarray(smiles)[keep]]))
    good = np.array(
        [
            g is not None
            and not isinstance(g, np.ndarray)
            and hasattr(g, "node_features")
            and getattr(g, "edge_index", np.zeros((2, 0))).shape[1] > 0
            for g in graphs
        ]
    )
    idx = np.where(keep)[0][good]
    return [g for g, k in zip(graphs, good) if k], idx


def to_pyg(graphs, gl, y, idx):
    import torch
    from torch_geometric.data import Data

    out = []
    for i in idx:
        g = graphs[i]
        out.append(
            Data(
                x=torch.tensor(g.node_features, dtype=torch.float),
                edge_index=torch.tensor(g.edge_index, dtype=torch.long),
                edge_attr=torch.tensor(g.edge_features, dtype=torch.float),
                x_global=torch.tensor(gl[i], dtype=torch.float).unsqueeze(0),
                y=torch.tensor([[float(y[i])]]),
            )
        )
    return out


def run_gnn_arm(
    cfg_key, use_qm, no_pos_weight, graphs, GLraw, y, ids, smi, pool, test, args
):
    import torch
    from torch_geometric.loader import DataLoader
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score

    cfg = GNN_CONFIGS[cfg_key]
    tag = (
        f"GNN_cfg{cfg_key}_"
        + ("qm" if use_qm else "graph")
        + ("_noposw" if no_pos_weight else "")
    )
    metdir = os.path.join(PATHS["outdir"], "metrics")
    preddir = os.path.join(PATHS["outdir"], "predictions")
    out_csv = os.path.join(metdir, f"{tag}.csv")
    if os.path.isfile(out_csv) and not args.force:
        LOG(f"  skip (exists): {tag}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_node = graphs[0].node_features.shape[1]

    nparam = sum(p.numel() for p in build_gnn(n_node, 0, cfg["conv"]).parameters())
    LOG(f"\n  {tag}")
    LOG(
        f"    {cfg['conv']} | batch {cfg['batch']} | scheduler "
        f"{cfg['sched_factor']} | {nparam:,} params (graph only)"
        + ("  | graphB3: 107,393" if cfg["conv"] == "graphconv" else "")
    )

    rows, preds = [], {}
    for seed in range(N_SEEDS):
        t0 = time.time()
        tr, val, te = seed_split(y, pool, test, seed)

        GL = GLraw.copy()
        if use_qm and GL.shape[1]:
            GL = StandardScaler().fit(GL[tr]).transform(GL).astype(np.float32)
        else:
            GL = np.zeros((len(y), 0), np.float32)

        mk = lambda ix, sh: DataLoader(
            to_pyg(graphs, GL, y, ix), batch_size=cfg["batch"], shuffle=sh
        )
        tr_ld, val_ld, te_ld = mk(tr, True), mk(val, False), mk(te, False)

        model = build_gnn(n_node, GL.shape[1], cfg["conv"], seed=seed).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=9e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, "max", cfg["sched_factor"], 10
        )
        pw = (
            None
            if no_pos_weight
            else torch.tensor(
                [(len(tr) - y[tr].sum()) / y[tr].sum()],
                dtype=torch.float,
                device=device,
            )
        )
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)

        @torch.no_grad()
        def predict(loader):
            model.eval()
            P, Y = [], []
            for b in loader:
                b = b.to(device)
                P.append(
                    torch.sigmoid(
                        model(b.x, b.edge_index, b.edge_attr, b.batch, b.x_global)
                    )
                    .cpu()
                    .numpy()
                )
                Y.append(b.y.cpu().numpy())
            return np.vstack(P).ravel(), np.vstack(Y).ravel()

        best, best_state, bad, best_ep = -1.0, None, 0, 0
        for ep in range(1, args.epochs + 1):
            model.train()
            for b in tr_ld:
                b = b.to(device)
                opt.zero_grad()
                lossf(
                    model(b.x, b.edge_index, b.edge_attr, b.batch, b.x_global), b.y
                ).backward()
                opt.step()
            pv, yv = predict(val_ld)
            auc = roc_auc_score(yv, pv)
            sched.step(auc)
            if auc > best + 1e-5:
                best, best_ep, bad = auc, ep, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= args.patience:
                    break

        model.load_state_dict(best_state)
        pt, yt = predict(te_ld)
        m = compute_metrics(yt, pt)
        m["Seed"], m["BestEpoch"], m["ValAUC"] = seed, best_ep, best
        rows.append(m)
        preds[f"seed{seed}"] = np.round(pt, 6)
        LOG(
            f"    seed {seed}: ep {best_ep:4d}  val {best:.4f}  "
            f"test AUC {m['AUC-ROC']:.4f}  MCC {m['MCC']:.4f}  "
            f"({time.time() - t0:.0f}s)"
        )

    df = pd.DataFrame(rows)
    df.insert(0, "Arm", tag)
    df.to_csv(out_csv, index=False)

    _, _, te0 = seed_split(y, pool, test, 0)
    pd.DataFrame(
        {"NO.": ids[te0], "SMILES": smi[te0], "y_true": y[te0], **preds}
    ).to_csv(os.path.join(preddir, f"{tag}.csv"), index=False)
    LOG(
        f"    mean AUC {df['AUC-ROC'].mean():.4f} +/- {df['AUC-ROC'].std():.4f}"
        f"   MCC {df['MCC'].mean():.4f} +/- {df['MCC'].std():.4f}"
    )


def stage_gnn(args):
    LOG.rule("STAGE gnn -- the six GCN arms")
    ids, smi, y, Xqm = load_table(PATHS["csv_qm"])
    LOG(f"  {len(y)} molecules, {Xqm.shape[1]} QM features")

    LOG("  featurising molecular graphs ...")
    graphs, keep = featurise_graphs(smi)
    ids, smi, y = ids[keep], smi[keep], y[keep]
    GLraw = Xqm.to_numpy(np.float32)[keep]
    GLraw = np.nan_to_num(GLraw, nan=np.nanmedian(GLraw))
    LOG(f"  {len(graphs)} usable graphs, {len(keep)} retained")

    pool, test, info = official_split(PATHS["split_dir"], ids)
    LOG(
        f"  split: pool {pool.sum()} | test {test.sum()} | "
        f"{info['n_ood']} MW outliers in test"
    )

    os.makedirs(os.path.join(PATHS["outdir"], "metrics"), exist_ok=True)
    os.makedirs(os.path.join(PATHS["outdir"], "predictions"), exist_ok=True)

    for cfg_key in args.configs.split(","):
        for use_qm in (False, True):
            run_gnn_arm(
                cfg_key, use_qm, False, graphs, GLraw, y, ids, smi, pool, test, args
            )

    if args.ablation:
        run_gnn_arm("c", False, True, graphs, GLraw, y, ids, smi, pool, test, args)
    LOG("\n  gnn stage complete")
    return True


def stage_graphb3(args):
    LOG.rule("STAGE graphb3 -- the released reference checkpoint")
    if not os.path.isfile(PATHS["gb3_preds"]):
        LOG(f"  [skip] {PATHS['gb3_preds']} not found.")
        LOG("  Produce it first by running graphB3's own inference script on")
        LOG("  the SMILES of test_mol_df.xlsx, then re-run this stage.")
        return False

    g = pd.read_csv(PATHS["gb3_preds"])
    te = pd.read_excel(os.path.join(PATHS["split_dir"], "test_mol_df.xlsx"))
    if len(g) != len(te):
        LOG(
            f"  [fatal] {len(g)} predictions vs {len(te)} test molecules. "
            f"Row order cannot be trusted."
        )
        return False

    pcol = next((c for c in ["y_prob", "prob", "y_pred_prob"] if c in g.columns), None)
    if pcol is None:
        LOG(f"  [fatal] no probability column in {list(g.columns)}")
        return False

    lab = te["BBB_labels"]
    y = (
        lab.map({"BBB+": 1, "BBB-": 0}).fillna(lab).astype(int).to_numpy()
        if lab.dtype == object
        else lab.astype(int).to_numpy()
    )
    p = g[pcol].to_numpy()

    m = compute_metrics(y, p)
    LOG("\n  reference released weights, on their own test set")
    for k in METRICS:
        pub, sd = GRAPHB3_PUBLISHED[k]
        LOG(f"    {k:18s} {m[k]:.4f}   published {pub:.4f} +/- {sd:.3f}")

    bins = [(0, 0.1), (0.1, 0.3), (0.3, 0.7), (0.7, 0.9), (0.9, 1.01)]
    LOG("\n  probability profile")
    prof = []
    for lo, hi in bins:
        msk = (p >= lo) & (p < hi)
        if msk.sum():
            acc = ((p[msk] >= 0.5).astype(int) == y[msk]).mean()
            prof.append(dict(bin=f"[{lo},{hi})", n=int(msk.sum()), accuracy=acc))
            LOG(f"    {lo:.1f}-{hi:.2f}  n={msk.sum():5d}  accuracy {acc:.3f}")

    outdir = os.path.join(PATHS["outdir"], "metrics")
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(os.path.join(PATHS["outdir"], "predictions"), exist_ok=True)
    pd.DataFrame([{**{"Model": "graphB3 (reproduced)"}, **m}]).to_csv(
        os.path.join(outdir, "graphB3_reproduced.csv"), index=False
    )
    pd.DataFrame(prof).to_csv(
        os.path.join(outdir, "graphB3_probability_profile.csv"), index=False
    )

    pd.DataFrame(
        {"NO.": te["NO."].astype(int), "y_true": y, "p_graphb3": np.round(p, 6)}
    ).to_csv(os.path.join(PATHS["outdir"], "predictions", "graphB3.csv"), index=False)
    LOG("\n  graphb3 stage complete")
    return True


def stage_compare(args):
    LOG.rule("STAGE compare -- paired statistics for the graph-network arms")
    metdir = os.path.join(PATHS["outdir"], "metrics")
    preddir = os.path.join(PATHS["outdir"], "predictions")
    results = []

    for key in GNN_CONFIGS:
        fa = os.path.join(metdir, f"GNN_cfg{key}_graph.csv")
        fb = os.path.join(metdir, f"GNN_cfg{key}_qm.csv")
        if not (os.path.isfile(fa) and os.path.isfile(fb)):
            continue
        A, B = pd.read_csv(fa).sort_values("Seed"), pd.read_csv(fb).sort_values("Seed")
        for metric in COMPARE_METRICS:
            st = paired_seeds(A[metric], B[metric])
            results.append(
                dict(comparison=f"GNN config ({key}) + QM", metric=metric, **st)
            )
            LOG(
                f"  cfg({key}) {metric:9s} {st['mean_a']:.4f} -> "
                f"{st['mean_b']:.4f}  d={st['difference']:+.4f}  "
                f"CI [{st['ci_low']:+.4f},{st['ci_high']:+.4f}]  "
                f"p={st['p_ttest']:.3f}  {st['n_favourable']}/{st['n']}"
            )

    fo = os.path.join(preddir, "GNN_cfgc_graph.csv")
    fg = os.path.join(preddir, "graphB3.csv")
    if os.path.isfile(fo) and os.path.isfile(fg):
        O, G = pd.read_csv(fo), pd.read_csv(fg)
        m = O.merge(G[["NO.", "p_graphb3"]], on="NO.", how="inner")
        LOG(f"\n  matched on NO.: {len(m)} of {len(O)} molecules")
        y = m["y_true"].to_numpy()
        po = m[[c for c in m.columns if c.startswith("seed")]].mean(axis=1).to_numpy()
        bs = paired_bootstrap(y, po, m["p_graphb3"].to_numpy(), seed=0)
        results.append(dict(comparison="ours vs reference", metric="AUC-ROC", **bs))
        LOG(
            f"  ours - reference  d={bs['difference']:+.4f}  "
            f"CI [{bs['ci_low']:+.4f},{bs['ci_high']:+.4f}]  p={bs['p']:.3f}  "
            f"-> {'SIGNIFICANT' if bs['significant'] else 'not significant'}"
        )
        LOG(
            "  note: the left-hand vector is the mean of ten seeds, so this is "
            "an ensemble against a single checkpoint and bounds the gap rather "
            "than measuring a per-seed difference."
        )

    if results:
        pd.DataFrame(results).to_csv(
            os.path.join(metdir, "paired_statistics.csv"), index=False
        )
    LOG("\n  compare stage complete")
    return True


def stage_tables(args):
    LOG.rule("STAGE tables -- tab_neural, paired_gnn, tab_configs")
    metdir = os.path.join(PATHS["outdir"], "metrics")
    tabdir = os.path.join(PATHS["outdir"], "tables")
    os.makedirs(tabdir, exist_ok=True)

    def summarise(path, model, block):
        df = pd.read_csv(path)
        row = {"Model": model, "Descriptors": block}
        for k in METRICS:
            row[k] = fmt(df[k].mean(), df[k].std())
        return row

    rows = [
        {
            "Model": "graphB3 (published)",
            "Descriptors": "graph",
            **{k: fmt(*GRAPHB3_PUBLISHED[k]) for k in METRICS},
        }
    ]
    f = os.path.join(metdir, "graphB3_reproduced.csv")
    if os.path.isfile(f):
        d = pd.read_csv(f).iloc[0]
        rows.append(
            {
                "Model": "graphB3 (reproduced)",
                "Descriptors": "graph",
                **{k: f"{d[k]:.4f}" for k in METRICS},
            }
        )
    for key in GNN_CONFIGS:
        for use_qm, lbl in [(False, "graph"), (True, "graph + 27 QM")]:
            p = os.path.join(metdir, f"GNN_cfg{key}_{'qm' if use_qm else 'graph'}.csv")
            if os.path.isfile(p):
                rows.append(
                    summarise(p, f"GCN {GNN_CONFIGS[key]['label']} ({key})", lbl)
                )

    tn = pd.DataFrame(rows)
    tn.to_csv(os.path.join(tabdir, "tab_neural.csv"), index=False)
    write_latex(
        tn,
        os.path.join(tabdir, "tab_neural.tex"),
        "The reference model and the three training configurations, on the "
        "fixed test set ($n=1771$). GCN rows are means $\\pm$ SD "
        "over ten seeds sharing identical train/validation divisions; the "
        "reproduced reference row is a single released checkpoint and "
        "therefore has no spread.",
        "tab:neural",
    )
    LOG(f"  tab_neural: {len(tn)} rows")

    f = os.path.join(metdir, "paired_statistics.csv")
    if os.path.isfile(f):
        s = pd.read_csv(f)
        keep = s[s.comparison.str.contains("QM") & s.metric.isin(TABLE5_METRICS)].copy()
        tq = pd.DataFrame(
            {
                "Base model": keep.comparison,
                "Metric": keep.metric,
                "Without QM": keep["mean_a"].map(lambda v: f"{v:.4f}"),
                "With QM": keep["mean_b"].map(lambda v: f"{v:.4f}"),
                "Difference": keep.difference.map(lambda v: f"{v:+.4f}"),
                "95\\% CI": [
                    f"$[{lo:+.4f},\\,{hi:+.4f}]$"
                    for lo, hi in zip(keep.ci_low, keep.ci_high)
                ],
                "$p$": keep["p_ttest"].map(lambda v: f"{v:.3f}"),
            }
        )
        tq.to_csv(os.path.join(tabdir, "paired_gnn.csv"), index=False)
        write_latex(
            tq,
            os.path.join(tabdir, "paired_gnn.tex"),
            "The effect of adding the 27 QM descriptors to the graph network, "
            "measured in matched pairs across ten seeds. The paired "
            "gradient-boosting comparisons come from all\\_ml\\_run.py.",
            "tab:qmeffect-gnn",
        )
        LOG(f"  paired_gnn: {len(tq)} rows")

    rows = []
    for key, cfg in GNN_CONFIGS.items():
        fa = os.path.join(metdir, f"GNN_cfg{key}_graph.csv")
        fb = os.path.join(metdir, f"GNN_cfg{key}_qm.csv")
        if not (os.path.isfile(fa) and os.path.isfile(fb)):
            continue
        A = pd.read_csv(fa).sort_values("Seed")
        B = pd.read_csv(fb).sort_values("Seed")
        st = paired_seeds(A["AUC-ROC"], B["AUC-ROC"])
        rows.append(
            {
                "": f"({key})",
                "Configuration": cfg["name"],
                "Operator": cfg["label"],
                "Batch": cfg["batch"],
                "Sched.": cfg["sched_factor"],
                "Graph only": fmt(A["AUC-ROC"].mean(), A["AUC-ROC"].std()),
                "Graph + QM": fmt(B["AUC-ROC"].mean(), B["AUC-ROC"].std()),
                "$\\Delta$AUC": f"{st['difference']:+.4f}",
                "95\\% CI": f"$[{st['ci_low']:+.3f},\\,{st['ci_high']:+.3f}]$",
            }
        )
    if rows:
        tc = pd.DataFrame(rows)
        tc.to_csv(os.path.join(tabdir, "tab_configs.csv"), index=False)
        write_latex(
            tc,
            os.path.join(tabdir, "tab_configs.tex"),
            "The QM effect across three configurations of the same experiment, "
            "with the molecule split held constant. Differences are paired "
            "across ten seeds; the confidence interval is on the mean seed-wise "
            "difference.",
            "tab:configs",
        )
        LOG(f"  tab_configs: {len(tc)} rows")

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


STAGES = {
    "check": stage_check,
    "gnn": stage_gnn,
    "graphb3": stage_graphb3,
    "compare": stage_compare,
    "tables": stage_tables,
}
ORDER = ["check", "gnn", "graphb3", "compare", "tables"]


def main():
    global N_SEEDS, LOG
    ap = argparse.ArgumentParser(
        allow_abbrev=False,
        description=__doc__.split("USAGE")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--stage", default="check", choices=list(STAGES) + ["all"])
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--csv-qm", default=None)
    ap.add_argument("--split-dir", default=None)
    ap.add_argument("--gb3-preds", default=None)
    ap.add_argument("--configs", default="a,b,c", help="which configurations to run")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument(
        "--ablation",
        action="store_true",
        help="also run config (c) without positive-class weighting",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="recompute arms whose results already exist",
    )
    args, _ = ap.parse_known_args([] if "ipykernel" in sys.modules else None)

    for k, a in [
        ("csv_qm", args.csv_qm),
        ("split_dir", args.split_dir),
        ("gb3_preds", args.gb3_preds),
        ("outdir", args.outdir),
    ]:
        if a:
            PATHS[k] = a

    N_SEEDS = args.seeds
    os.makedirs(PATHS["outdir"], exist_ok=True)
    LOG = Log(os.path.join(PATHS["outdir"], "run.log"))

    LOG.rule(
        f"allgcnrun.py  |  stage: {args.stage}  |  "
        f"{datetime.now():%Y-%m-%d %H:%M:%S}"
    )
    LOG(f"  outdir : {PATHS['outdir']}")
    LOG(f"  seeds  : {N_SEEDS}")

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
