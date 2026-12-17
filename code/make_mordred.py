#!/usr/bin/env python3
"""
make_mordred.py -- Mordred descriptor block for

  "Quantum-Mechanical Descriptors for Blood-Brain Barrier Classification:
   Graph Neural Networks and Machine Learning Models at Comparable Accuracy"

Computes Mordred 1D, 2D and 3D descriptors for every .mol2 geometry and writes
one wide CSV. This is the Mordred half of the merged descriptor table that
all_ml_run.py reads.

INPUT
    data/mol2_files.zip, the archived geometries, read directly without being
    unpacked by hand. A plain folder of .mol2 files is accepted just as well,
    so --in takes either.

GEOMETRY
    The 3D descriptors are taken from the coordinates already inside each .mol2,
    which are the unoptimised (noOPT) geometries used throughout the manuscript.
    No conformer is generated and no geometry is changed, so the output depends
    on the geometries and cannot be reproduced from SMILES alone. Hydrogens are
    kept, since the 3D descriptors need them.

READING .mol2
    Three readers are tried in order. Open Babel first, when installed, because
    it handles mol2 atom typing and aromaticity far better than RDKit on
    tetrazoles, imidazoles, nitro groups, N-oxides and xanthines; its output is
    converted to a mol block, which keeps hydrogens and coordinates, and is then
    sanitised by RDKit. A molecule that comes back with radical electrons is
    rejected, because that means the file is missing a hydrogen and the RDKit
    path below can add it. RDKit's own reader is second. A partial
    sanitisation, skipping the property and kekulisation steps that usually fail
    on mol2 atom typing, is the last resort.

    Mordred kekulises every molecule internally, so a molecule that cannot be
    kekulised would kill the whole run. Each one is therefore checked first. The
    usual cause is a pyrrole, imidazole or indole ring nitrogen that lost its
    hydrogen in the mol2 file; the script tries adding one hydrogen, with
    coordinates, to each candidate ring nitrogen until the molecule sanitises.

OUTPUT
    <out>                      Molecule, SMILES, then one column per descriptor
    <out>_problem_files.csv    every file skipped or repaired, with the reason

    Descriptors that fail for a molecule are written as empty cells. The MOMI
    family returns complex numbers, of which the real part is kept.

USAGE
    python3 make_mordred.py
    python3 make_mordred.py --nproc 16
    python3 make_mordred.py --in /path/to/mol2_files.zip
    python3 make_mordred.py --in /path/to/mol2_folder --out /path/to/features.csv

    Background run:
    nohup python3 make_mordred.py --nproc 16 > make_mordred.out 2>&1 &

    Paths default to data/ in the repository root. Override with the BBB_BASE
    environment variable or the flags above.

NEXT STEP
    Merge this output with the ORCA electronic descriptors and the Multiwfn
    surface descriptors to produce the table all_ml_run.py expects.

REQUIREMENTS
    pip install rdkit mordredcommunity pandas

    mordredcommunity is the maintained fork; the original mordred package
    breaks with current numpy. Both import as 'mordred'.

    Open Babel is optional but strongly recommended:
    conda install -c conda-forge openbabel

Author: Abhishek Tripathi (IIIT-Delhi)
License: MIT
"""

import os
import re
import sys
import zipfile
import tempfile
import argparse
import warnings
import contextlib

import pandas as pd
from rdkit import Chem, RDLogger
from mordred import Calculator, descriptors

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")


BASE = os.environ.get(
    "BBB_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

IN_PATH = os.path.join(BASE, "data", "mol2_files.zip")
IN_FALLBACK = os.path.join(BASE, "data", "mol2_files")
OUT_CSV = os.path.join(BASE, "data", "mordred_1D2D3D_features.csv")


try:
    from openbabel import pybel

    pybel.ob.obErrorLog.SetOutputLevel(0)
    HAVE_OB = True
except ImportError:
    HAVE_OB = False


@contextlib.contextmanager
def mol2_folder(path):
    """Yield a folder of .mol2 files, unpacking a zip to scratch space if needed."""
    if os.path.isdir(path):
        yield path
        return

    if not zipfile.is_zipfile(path):
        raise SystemExit(
            f"[fatal] not a folder and not a zip archive: {path}\n"
            f"        Expected data/mol2_files.zip or a folder of .mol2 files.\n"
            f"        Point --in at the geometries, or set BBB_BASE."
        )

    with tempfile.TemporaryDirectory(prefix="mol2_") as scratch:
        with zipfile.ZipFile(path) as z:
            members = [
                m
                for m in z.namelist()
                if m.lower().endswith(".mol2")
                and not m.endswith("/")
                and not os.path.basename(m).startswith("._")
                and "__MACOSX" not in m
            ]
            if not members:
                raise SystemExit(f"[fatal] no .mol2 members inside {path}")

            seen, clashes = set(), []
            for m in members:
                name = os.path.basename(m)
                if name in seen:
                    clashes.append(name)
                    continue
                seen.add(name)
                with open(os.path.join(scratch, name), "wb") as fh:
                    fh.write(z.read(m))

        print(f"Unpacked {len(seen)} .mol2 members from {os.path.basename(path)}")
        if clashes:
            print(
                f"[warn] {len(clashes)} duplicate file names inside the archive "
                f"were skipped: {clashes[:5]}"
            )
        yield scratch


def sort_key(fn):
    stem = os.path.splitext(fn)[0]
    m = re.match(r"^(\d+)", stem)
    return (0, int(m.group(1)), stem) if m else (1, 0, stem)


def can_kekulize(mol):
    try:
        m = Chem.RemoveHs(mol, updateExplicitCount=True)
        Chem.Kekulize(m)
        return True
    except Exception:
        return False


def load_with_openbabel(path):
    try:
        ob = next(pybel.readfile("mol2", path))
        n_atoms = len(ob.atoms)
        mol = Chem.MolFromMolBlock(ob.write("mol"), removeHs=False, sanitize=True)
        if mol is None or mol.GetNumAtoms() != n_atoms or not can_kekulize(mol):
            return None
        if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
            return None
        return mol
    except Exception:
        return None


def load_mol2(path):
    if HAVE_OB:
        mol = load_with_openbabel(path)
        if mol is not None:
            return mol, ""
    mol = Chem.MolFromMol2File(path, removeHs=False, sanitize=True)
    if mol is not None:
        return mol, ""
    mol = Chem.MolFromMol2File(path, removeHs=False, sanitize=False)
    if mol is None:
        return None, "RDKit could not read file"
    try:
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(
            mol,
            Chem.SanitizeFlags.SANITIZE_ALL
            ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
            ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
        )
        return mol, "partial sanitization"
    except Exception as e:
        return None, f"sanitization failed: {e}"


def fix_aromatic_nh(mol):
    cands = [
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetSymbol() == "N"
        and a.GetIsAromatic()
        and a.IsInRing()
        and a.GetTotalNumHs(includeNeighbors=True) == 0
        and a.GetDegree() == 2
        and a.GetFormalCharge() == 0
    ]
    for idx in cands:
        try:
            m = Chem.RWMol(mol)
            m.GetAtomWithIdx(idx).SetNumExplicitHs(1)
            m.GetAtomWithIdx(idx).SetNoImplicit(True)
            m = m.GetMol()
            Chem.SanitizeMol(m)
            m = Chem.AddHs(m, addCoords=True)
            if can_kekulize(m):
                return m
        except Exception:
            continue
    return None


def read_all(folder):
    files = sorted(
        [f for f in os.listdir(folder) if f.lower().endswith(".mol2")], key=sort_key
    )
    print(f"Found {len(files)} .mol2 files")
    if not HAVE_OB:
        print(
            "[warn] Open Babel not installed, so RDKit's mol2 reader is used "
            "alone and many files may fail.\n"
            "       Install: conda install -c conda-forge openbabel"
        )

    names, mols, failed, warned = [], [], [], []
    for fn in files:
        mol, note = load_mol2(os.path.join(folder, fn))
        if mol is None:
            failed.append((fn, note))
            continue
        if mol.GetNumConformers() == 0:
            failed.append((fn, "no 3D coordinates"))
            continue
        if not can_kekulize(mol):
            fixed = fix_aromatic_nh(mol)
            if fixed is None:
                failed.append(
                    (fn, "aromatic ring cannot be kekulized (check structure)")
                )
                continue
            mol, note = fixed, "added missing H on aromatic ring N"
        if note:
            warned.append((fn, note))
        names.append(os.path.splitext(fn)[0])
        mols.append(mol)
    return names, mols, failed, warned


def main():
    ap = argparse.ArgumentParser(
        allow_abbrev=False,
        description=__doc__.split("USAGE")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--in",
        dest="in_path",
        default=None,
        help="zip archive or folder of .mol2 files",
    )
    ap.add_argument("--out", default=OUT_CSV)
    ap.add_argument(
        "--nproc",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="CPU cores to use (default: all but one)",
    )
    args, _ = ap.parse_known_args([] if "ipykernel" in sys.modules else None)

    in_path = args.in_path
    if in_path is None:
        in_path = IN_PATH if os.path.exists(IN_PATH) else IN_FALLBACK
    if not os.path.exists(in_path):
        raise SystemExit(
            f"[fatal] geometries not found: {in_path}\n"
            f"        Expected data/mol2_files.zip in the repository root.\n"
            f"        Point --in at them, or set BBB_BASE."
        )

    print(f"Input  : {in_path}")
    print(f"Output : {args.out}")

    with mol2_folder(in_path) as folder:
        names, mols, failed, warned = read_all(folder)

    print(
        f"Loaded    : {len(mols)}  |  failed to read: {len(failed)}  |  "
        f"partial sanitization: {len(warned)}"
    )
    if not mols:
        raise SystemExit("[fatal] no molecules could be read")

    calc = Calculator(descriptors, ignore_3D=False)
    print(f"Computing {len(calc.descriptors)} descriptors on {args.nproc} cores ...")

    df = calc.pandas(mols, nproc=args.nproc, quiet=False)
    df = df.fill_missing()
    to_real = lambda v: v.real if isinstance(v, complex) else v
    df = df.map(to_real) if hasattr(df, "map") else df.applymap(to_real)
    df = df.apply(pd.to_numeric, errors="coerce")
    df.insert(0, "Molecule", names)
    df.insert(
        1,
        "SMILES",
        [Chem.MolToSmiles(Chem.RemoveHs(m, sanitize=False)) for m in mols],
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)

    log_csv = os.path.splitext(args.out)[0] + "_problem_files.csv"
    pd.DataFrame(
        [(f, "SKIPPED", w) for f, w in failed]
        + [(f, "repaired/partial", w) for f, w in warned],
        columns=["File", "Status", "Reason"],
    ).to_csv(log_csv, index=False)

    feat = df.columns[2:]
    all_nan = int(df[feat].isna().all().sum())
    print(f"\nSaved -> {args.out}")
    print(f"Shape     : {df.shape[0]} molecules x {len(feat)} descriptors")
    print(f"Columns empty for every molecule: {all_nan}")
    print(f"Problem-file list -> {log_csv}")
    if failed:
        print(f"\nCould not read ({len(failed)}):")
        for fn, why in failed[:40]:
            print(f"   ! {fn}: {why}")
    if warned:
        print(f"\nRead with partial sanitization ({len(warned)}), check these:")
        for fn, why in warned[:20]:
            print(f"   ~ {fn}: {why}")


if __name__ == "__main__":
    main()
