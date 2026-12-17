#!/usr/bin/env python3
"""
merge_descriptors.py -- build the merged descriptor table for

  "Quantum-Mechanical Descriptors for Blood-Brain Barrier Classification:
   Graph Neural Networks and Machine Learning Models at Comparable Accuracy"

Joins the three descriptor blocks and the B3DB labels into the single wide CSV
that all_ml_run.py reads. Run make_mordred.py first, since its output is one of
the inputs here.

STAGES
    1  qm        ORCA electronic descriptors + Mordred, on the molecule number
    2  labels    + B3DB compound names, SMILES, BBB class and logBB
    3  qmpsa     + the 14 Multiwfn surface descriptors from each solvent

    Each stage writes its own CSV, so a later stage never recomputes an earlier
    one and any stage can be re-run alone.

INPUTS, all in data/
    Merged_Classification_Water_Octanol_noOPT_Quantum_des.csv   27 ORCA columns
    mordred_1D2D3D_features.csv                       from make_mordred.py
    B3DB_classification.xlsx                          the published label table
    qm_surface_Oct.csv                                Multiwfn, octanol
    qm_surface_Water.csv                              Multiwfn, water

OUTPUTS, all in data/
    Merged_Classification_QM_Mordred_noOPT_features.csv
    Merged_Classification_QM_Mordred_noOPT_features_withlabel.csv
    Merged_Classification_QM_Mordred_QMPSA_noOPT_features_withlabel.csv

JOIN KEY
    The integer molecule number, which appears under different names in each
    file. The ORCA table carries it as "File Name" in the form 1.out, the
    Mordred table as "Molecule" taken from the .mol2 stem, the B3DB table as
    "NO." and the surface tables as "File Name" as a bare integer. SMILES are
    never used as a key, because the canonicalisations do not agree between
    the mol2 geometries and B3DB.

SURFACE DESCRIPTORS
    Fourteen are kept from each solvent, giving 28 columns. Twelve are the
    ESP-derived set. Volume_Bohr3 and Density are the two size terms carried
    over from the logP work; both are redundant, since Density is MolWeight
    divided by Volume exactly and Volume clusters above r = 0.90 with
    MolWeight, NAtoms, SA_total and SA_positive, all of which are already in
    the Mordred block. They are kept for continuity with that work, not because
    they add information, and a tree model is unharmed by them.

    Dropped by design, each being an exact algebraic function of the others or
    already present in Mordred: Volume_Ang3, sigma2_tot, sigma2_nu, SA_total,
    SA_positive, SA_negative, SA_polar_pct, MolWeight, NAtoms, ESP_avg_pos, Pi,
    and the grid-spacing dependent skew_pos, skew_neg, n_surface_minima and
    n_surface_maxima.

USAGE
    python3 merge_descriptors.py
    python3 merge_descriptors.py --stage qmpsa
    python3 merge_descriptors.py --no-structure-check

    Background run:
    nohup python3 merge_descriptors.py > merge_descriptors.out 2>&1 &

    Paths default to data/ in the repository root. Override with the BBB_BASE
    environment variable.

REQUIREMENTS
    pip install pandas rdkit openpyxl

    RDKit is needed only for the structure check in stage 2, which compares the
    heavy atoms of each mol2 geometry against the B3DB SMILES. Pass
    --no-structure-check to skip it.

Author: Abhishek Tripathi (IIIT-Delhi)
License: MIT
"""

import os
import sys
import argparse
import warnings

import pandas as pd

warnings.filterwarnings("ignore")


BASE = os.environ.get(
    "BBB_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
DATA = os.path.join(BASE, "data")

F_QM = os.path.join(DATA, "Merged_Classification_Water_Octanol_noOPT_Quantum_des.csv")
F_MORDRED = os.path.join(DATA, "mordred_1D2D3D_features.csv")
F_LABELS = os.path.join(DATA, "B3DB_classification.xlsx")
F_OCT = os.path.join(DATA, "qm_surface_Oct.csv")
F_WATER = os.path.join(DATA, "qm_surface_Water.csv")

F_STEP1 = os.path.join(DATA, "Merged_Classification_QM_Mordred_noOPT_features.csv")
F_STEP2 = os.path.join(
    DATA, "Merged_Classification_QM_Mordred_noOPT_features_withlabel.csv"
)
F_STEP3 = os.path.join(
    DATA, "Merged_Classification_QM_Mordred_QMPSA_noOPT_features_withlabel.csv"
)

KEEP = [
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
SOLVENTS = [("Oct", F_OCT), ("Water", F_WATER)]
KEY = "_mol_id"


def need(path, produced_by=None):
    if os.path.isfile(path):
        return
    extra = f"\n        Produced by: {produced_by}" if produced_by else ""
    raise SystemExit(f"[fatal] input not found:\n        {path}{extra}")


def molecule_key(df, name):
    """The integer molecule number, whatever the column is called in this file."""
    if "Molecule" in df.columns:
        src = df["Molecule"]
    elif "File Name" in df.columns:
        src = df["File Name"].astype(str).str.replace(".out", "", regex=False)
    elif "NO." in df.columns:
        src = df["NO."]
    else:
        raise SystemExit(
            f"[fatal] no molecule-number column in {name}. "
            f"Expected Molecule, 'File Name' or 'NO.'. "
            f"Found: {list(df.columns[:12])}"
        )
    return pd.to_numeric(src, errors="coerce").astype("Int64")


def stage_qm(args):
    print("\n" + "=" * 70)
    print("STAGE qm -- ORCA electronic descriptors + Mordred")
    print("=" * 70)
    need(F_QM)
    need(F_MORDRED, produced_by="make_mordred.py")

    qm = pd.read_csv(F_QM, low_memory=False)
    mor = pd.read_csv(F_MORDRED, low_memory=False)

    if "Molecule" not in qm.columns:
        qm.insert(0, "Molecule", molecule_key(qm, os.path.basename(F_QM)))
    else:
        qm["Molecule"] = molecule_key(qm, os.path.basename(F_QM))
    mor["Molecule"] = molecule_key(mor, os.path.basename(F_MORDRED))

    merged = pd.merge(qm, mor, on="Molecule", how="inner")

    print(f"  QM        : {qm.shape[0]} rows x {qm.shape[1]} cols")
    print(f"  Mordred   : {mor.shape[0]} rows x {mor.shape[1]} cols")
    print(f"  merged    : {merged.shape[0]} rows x {merged.shape[1]} cols")
    print(f"  in QM but not Mordred : {len(set(qm.Molecule) - set(mor.Molecule))}")
    print(f"  in Mordred but not QM : {len(set(mor.Molecule) - set(qm.Molecule))}")

    merged.to_csv(F_STEP1, index=False)
    print(f"  written -> {os.path.basename(F_STEP1)}")
    return True


def stage_labels(args):
    print("\n" + "=" * 70)
    print("STAGE labels -- B3DB compound names, SMILES, BBB class, logBB")
    print("=" * 70)
    need(F_STEP1, produced_by="merge_descriptors.py --stage qm")
    need(F_LABELS)

    feat = pd.read_csv(F_STEP1, low_memory=False)
    lab = pd.read_excel(F_LABELS)

    wanted = ["NO.", "compound_name", "SMILES", "BBB+/BBB-", "logBB", "group"]
    missing = [c for c in wanted if c not in lab.columns]
    if missing:
        raise SystemExit(
            f"[fatal] {os.path.basename(F_LABELS)} is missing {missing}. "
            f"Found: {list(lab.columns[:12])}"
        )

    lab = lab[wanted].rename(
        columns={"SMILES": "SMILES_B3DB", "BBB+/BBB-": "BBB_class"}
    )
    lab["Molecule"] = pd.to_numeric(lab["NO."], errors="coerce").astype("Int64")
    lab["Label"] = (lab["BBB_class"] == "BBB+").astype(int)

    feat["Molecule"] = molecule_key(feat, os.path.basename(F_STEP1))
    out = pd.merge(feat, lab, on="Molecule", how="inner")

    print(f"  features  : {feat.shape[0]} rows")
    print(f"  labels    : {lab.shape[0]} rows")
    print(f"  merged    : {out.shape[0]} rows x {out.shape[1]} cols")

    if args.structure_check:
        try:
            from rdkit import Chem, RDLogger

            RDLogger.DisableLog("rdApp.*")

            def heavy_atoms(smi):
                m = Chem.MolFromSmiles(str(smi))
                return sorted(a.GetSymbol() for a in m.GetAtoms()) if m else None

            same = [
                heavy_atoms(a) == heavy_atoms(b)
                for a, b in zip(out["SMILES"], out["SMILES_B3DB"])
            ]
            n_ok = sum(1 for s in same if s)
            print(
                f"  structure : {n_ok}/{len(out)} molecules have the same heavy "
                f"atoms in the geometry and in B3DB"
            )
            if n_ok < len(out):
                bad = out.loc[[not s for s in same], "Molecule"].tolist()
                print(f"  [warn] mismatched molecule numbers: {bad[:20]}")
        except ImportError:
            print("  [note] RDKit not installed, structure check skipped")

    for col in ["BBB_class"]:
        print(f"  {col} counts:")
        for k, v in out[col].value_counts().items():
            print(f"      {k}: {v}")

    out.to_csv(F_STEP2, index=False)
    print(f"  written -> {os.path.basename(F_STEP2)}")
    return True


def load_surface(path, suffix):
    df = pd.read_csv(path)
    df[KEY] = pd.to_numeric(df["File Name"], errors="coerce").astype("Int64")

    wanted = [f"{c}_{suffix}" for c in KEEP]
    have = [c for c in wanted if c in df.columns]
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        print(f"  [warn] missing in {os.path.basename(path)}: {missing}")

    out = df[[KEY] + have].dropna(subset=[KEY]).drop_duplicates(subset=[KEY])
    print(
        f"  {os.path.basename(path):24s} {df.shape[0]:5d} rows -> "
        f"{out.shape[0]:5d} unique ids, {len(have)} descriptors"
    )
    return out


def stage_qmpsa(args):
    print("\n" + "=" * 70)
    print("STAGE qmpsa -- the 28 Multiwfn surface descriptors")
    print("=" * 70)
    need(F_STEP2, produced_by="merge_descriptors.py --stage labels")
    for _, p in SOLVENTS:
        need(p)

    print(f"  keeping {len(KEEP)} descriptors per solvent -> {len(KEEP) * 2} columns")
    frames = [load_surface(p, s) for s, p in SOLVENTS]

    m = pd.read_csv(F_STEP2, low_memory=False)
    print(f"  main table: {m.shape[0]} rows x {m.shape[1]} cols")

    mkey = molecule_key(m, os.path.basename(F_STEP2))
    out = m.merge(frames[0], left_on=mkey, right_on=KEY, how="left")
    for f in frames[1:]:
        out = out.merge(f, on=KEY, how="left")
    out = out.drop(columns=[c for c in (KEY, "key_0") if c in out.columns])

    new_cols = [c for c in out.columns if c not in m.columns]
    complete = int(out[new_cols].notna().all(axis=1).sum())

    print(f"\n  before    : {m.shape[0]} rows x {m.shape[1]} cols")
    print(f"  after     : {out.shape[0]} rows x {out.shape[1]} cols")
    print(f"  added     : {len(new_cols)} columns (expected {len(KEEP) * 2})")
    print(f"  complete  : {complete} / {out.shape[0]} rows have every new value")

    if complete < out.shape[0]:
        print(f"  rows with any surface value missing: {out.shape[0] - complete}")
        for c in new_cols:
            n = int(out[c].isna().sum())
            if n:
                print(f"      {c:24s} {n} missing")

    out.to_csv(F_STEP3, index=False)
    print(f"\n  written -> {os.path.basename(F_STEP3)}")
    print(f"  final shape: {out.shape[0]} rows x {out.shape[1]} cols")
    print("\n  This is the table all_ml_run.py reads.")
    return True


STAGES = {"qm": stage_qm, "labels": stage_labels, "qmpsa": stage_qmpsa}
ORDER = ["qm", "labels", "qmpsa"]


def main():
    ap = argparse.ArgumentParser(
        allow_abbrev=False,
        description=__doc__.split("USAGE")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--stage", default="all", choices=ORDER + ["all"])
    ap.add_argument(
        "--no-structure-check",
        dest="structure_check",
        action="store_false",
        help="skip the RDKit heavy-atom comparison in the labels stage",
    )
    args, _ = ap.parse_known_args([] if "ipykernel" in sys.modules else None)

    print(f"data directory: {DATA}")
    if not os.path.isdir(DATA):
        raise SystemExit(
            f"[fatal] data directory not found: {DATA}\n"
            f"        Set BBB_BASE to the repository root."
        )

    todo = ORDER if args.stage == "all" else [args.stage]
    for st in todo:
        STAGES[st](args)
    print("\n" + "=" * 70)
    print("done")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
