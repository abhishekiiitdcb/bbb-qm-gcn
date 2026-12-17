# bbb-qm-gcn

Code, descriptors and per-seed predictions for

**"Quantum-Mechanical Descriptors for Blood-Brain Barrier Classification:
Graph Neural Networks and Machine Learning Models at Comparable Accuracy"**

Abhishek Tripathi, IIIT-Delhi.

Release v1.1.0.

Twenty-seven solvent-resolved quantum-chemical descriptors and twenty-eight
Multiwfn molecular-surface descriptors are benchmarked with six classical
machine-learning algorithms and graph convolutional networks for blood-brain
barrier permeability classification on B3DB under a fixed evaluation protocol.

The central result is constructive. The 27 QM descriptors alone exceed 0.80
accuracy under every classical algorithm tested, reaching up to 0.850 accuracy
and AUC 0.908. Combined with Mordred descriptors or with a graph network, they
reach AUC 0.939 to 0.946 and accuracy 0.875 to 0.880, comparable to a published
graph model on the same fixed benchmark.

## Which script produces which table or figure

| Manuscript | Script | Stage / output |
|---|---|---|
| Table 2 | `code/all_ml_run.py` | `tables` → `tab_classical` |
| Table 3 | not script-generated | literature comparison, values from cited sources |
| Table S1 | not script-generated | descriptor definitions; source columns in `data/` |
| Table S2 | `code/allgcnrun.py` | `tables` → `tab_neural` |
| Table S3 | `code/allgcnrun.py` | `tables` → `tab_configs` |
| Figure S4, paired effects | `code/allgcnrun.py`, `code/all_ml_run.py` | `tables` → `paired_gnn`, `paired_lgbm` |
| Figure S3 | `code/plot_top_ml_features.py` | runs after `all_ml_run.py` |

Paired effect sizes are shown in Figure S4 and quoted in the text rather than in
a numbered table. Running only one of the two scripts that produce paired
statistics gives a partial set of comparisons, which is expected rather than a
failure.

## Reproducing the tables without retraining

Everything reported in Tables 2, S2 and S3 can be recomputed from the files in
`predictions/`, with no GPU and no training. The paired effect sizes of Figure S4
and the text can be recomputed from the same files. Each file holds the fixed
1771-molecule test set with the true label and one probability column per seed:

```
NO., SMILES, y_true, seed0 ... seed9
```

`graphB3.csv` holds the reference model's single checkpoint instead
(`NO., y_true, p_graphb3`). Its raw source, the output of the reference model's
own inference script, is `data/graphb3_preds.csv`, so the reference model's
repository is not needed to recompute anything here.

File naming: `cfg{a,b,c}` is the training configuration from Table S3, and the
suffix is the descriptor arm.

| File | Configuration | Arm |
|---|---|---|
| `GNN_cfga_graph.csv` | (a) larger batch, GCNConv×3, batch 1024, scheduler 0.5 | graph only |
| `GNN_cfga_qm.csv` | (a) | graph + 27 QM |
| `GNN_cfgb_graph.csv` | (b) batch corrected, GCNConv×3, batch 32, scheduler 0.5 | graph only |
| `GNN_cfgb_qm.csv` | (b) | graph + 27 QM |
| `GNN_cfgc_graph.csv` | (c) reference operator, GraphConv×4, batch 32, scheduler 0.95 | graph only |
| `GNN_cfgc_qm.csv` | (c) | graph + 27 QM |
| `GNN_cfgc_graph_noposw.csv` | (c) | graph only, no positive-class weighting |
| `graphB3.csv` | reference model, released weights | graph only |

## Full pipeline

```bash
pip install -r requirements.txt
```

Paths default to this repository. Set `BBB_BASE` to override.

**1. Mordred descriptors from the archived geometries.** Reads
`data/mol2_files.zip` directly; no unpacking needed.

```bash
nohup python3 code/make_mordred.py --nproc 16 > make_mordred.out 2>&1 &
```

**2. Merge the three descriptor blocks and the labels.**

```bash
python3 code/merge_descriptors.py
```

This writes `data/Merged_Classification_QM_Mordred_QMPSA_noOPT_features_withlabel.csv`,
the table the classical models read. It is roughly 130 MB and is therefore not
tracked in git; it is archived alongside this repository on Zenodo, and the two
commands above rebuild it from scratch.

**3. Graph networks.** About 7 to 9 hours on one GPU for all six arms, ten seeds.

```bash
python3 code/allgcnrun.py --stage check
nohup python3 code/allgcnrun.py --stage all > allgcnrun.out 2>&1 &
```

Add `--ablation` for the configuration (c) run without positive-class
weighting, which the Discussion reports and which is off by default.

**4. Classical models.** Six algorithms across six descriptor blocks.
Approximate per-model runtimes: ExtraTrees 20-60 min, LightGBM 30-90 min,
RandomForest 30-90 min, kNN 30-90 min, MLP 1-3 h, SVM 2-6 h.

```bash
python3 code/all_ml_run.py --stage check
nohup python3 code/all_ml_run.py --stage all > all_ml_run.out 2>&1 &
```

Models run cheapest first and are skipped if their results already exist, so an
interrupted job resumes where it stopped. A model that fails does not abort the
others. Pass `--force` to recompute.

**5. Figure S3, feature importance.** Reads
`results_classical_ml/feature_importance/importance_*.csv`, which step 4
writes, so `all_ml_run.py` has to have run first. The script stops with a
message naming the directory if those files are not there.

```bash
python3 code/plot_top_ml_features.py
```

## Evaluation protocol

The test set is the fixed 1771 molecules of the reference model's
`test_mol_df.xlsx`, matched on the B3DB record number `NO.` rather than on
SMILES, because the canonicalisations do not agree between the mol2 geometries
and B3DB. The remaining molecules form the pool, split 80:20 per seed into
training and validation. Ten seeds throughout.

The split depends only on the seed, so at a given seed every model and every
descriptor block sees exactly the same molecules. All comparisons are therefore
exactly paired.

**Validation is never trained on.** It selects the GCN checkpoint and drives the
learning-rate scheduler, and it sets the number of LightGBM trees by early
stopping. RandomForest, ExtraTrees, kNN, MLP and SVM have no external
early-stopping hook and do not use it at all.

### Two pool sizes, by design

Seven B3DB entries are single atoms or otherwise yield no bond and cannot be
converted to a molecular graph. They are excluded from the graph networks,
giving a pool of 6029 and a per-seed training partition of 4823.

They have perfectly good descriptors, so the classical models retain them,
giving a pool of 6036 and a training partition of 4828. `all_ml_run.py` prints a
warning about this; the warning is expected. To make the two pools identical,
put those seven `NO.` values in `EXCLUDE_NO` near the top of `all_ml_run.py`.

## Repository layout

```
code/
  make_mordred.py          Mordred 1D/2D/3D descriptors from the mol2 geometries
  merge_descriptors.py     joins the three descriptor blocks and the B3DB labels
  allgcnrun.py             graph networks, Tables S2 and S3, paired GCN statistics
  all_ml_run.py            classical models, Table 2, paired LightGBM statistics
  plot_top_ml_features.py  Figure S3, top-20 feature importance, three tree ensembles
data/
  mol2_files.zip           the unoptimised geometries, one .mol2 per compound
  splits/                  the reference model's train and test molecule lists
  Merged_Classification_QM_noOPT_features_withlabel.csv
                           the 27 QM descriptors joined to the B3DB labels
  Merged_Classification_Water_Octanol_noOPT_Quantum_des.csv
                           the raw ORCA descriptor table, both solvents
  qm_surface_Oct.csv       Multiwfn surface descriptors, octanol
  qm_surface_Water.csv     Multiwfn surface descriptors, water
  B3DB_classification.xlsx the published label table
  graphb3_preds.csv        the reference model's predictions on the test set
predictions/               per-seed test predictions for every arm
```

The large merged table that step 2 writes,
`data/Merged_Classification_QM_Mordred_QMPSA_noOPT_features_withlabel.csv`, is
not tracked in git. Rebuild it with steps 1 and 2, or take it from Zenodo.

### Geometries

The 3D Mordred descriptors are computed from the coordinates inside each
`.mol2`, which are the unoptimised (noOPT) geometries used throughout the
manuscript. They cannot be reproduced from SMILES, which is why the archive is
included rather than a generation script alone.

### Descriptor blocks

| Block | Count | Source |
|---|---|---|
| QM | 27 | ORCA, solvent-resolved electronic descriptors |
| QM-PSA | 28 | Multiwfn, 14 surface descriptors per solvent |
| Mordred | 1535 | `make_mordred.py`, after curation |

Curation drops any column more than 5% missing and any constant column.

**Column naming.** `Free_Energy_Water` and `Free_Energy_Oct` hold the SMD
cavity, dispersion and solvent-structure correction (G_cds, kcal/mol), not a
solvation free energy, and `PE/KE_*` holds the virial ratio. The CSV columns
keep these names so the scripts and the archived data stay consistent; the
manuscript calls them G_cds and the virial ratio in Table S1 and Figure S3.

## Data source

B3DB is from Meng et al. (2021). The train and test molecule lists in
`data/splits/` are redistributed from the reference model's own repository.
`data/graphb3_preds.csv` was produced by running that model's released weights,
through its own inference script, over the SMILES of `test_mol_df.xlsx`.

## Citation

```
https://doi.org/10.5281/zenodo.25002127
```

Cite the concept DOI, which always resolves to the latest version.

## Licence

MIT, see `LICENSE`. The redistributed B3DB and reference-model files keep their
original terms.