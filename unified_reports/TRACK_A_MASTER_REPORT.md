# CodeCure — Track A Master Report

Generated: 2026-03-29

## 1) What this repo delivers (Track A)

This workspace implements a reproducible toxicity-prediction pipeline on **Tox21 (12 endpoints)** with:

- **Features**: ECFP4 (2048), MACCS (167), RDKit 2D descriptors (29), plus logP/QED/SAS scalars.
- **Models (primary, CPU-friendly)**: LightGBM + XGBoost (endpoint-wise), plus a simple weighted ensemble.
- **Optional deep baselines (fair, same split/endpoints)**: multitask MPNN and multitask ChemBERTa.
- **XAI outputs**: generated under `data/processed/xai_outputs/` by the Phase 4 scripts.

## 2) Where the authoritative results live

All “final numbers” referenced below are already materialized as files in the repo:

- Tree-model endpoint metrics: `data/processed/metrics_phase3.csv`
- Overall macro comparison across models: `overall_model_comparison.csv`
- Deep baseline metrics:
  - `data/processed/metrics_mpnn_multitask*.csv`
  - `data/processed/metrics_chemberta_multitask.csv`

## 3) Overall model comparison (macro averages)

Source: `overall_model_comparison.csv`

| Model | Macro AUROC | Macro PR-AUC | Macro Accuracy | Macro F1 | Macro MCC |
|---|---:|---:|---:|---:|---:|
| LightGBM | 0.8466 | 0.5538 | 0.9401 | 0.4902 | 0.4937 |
| XGBoost | 0.8371 | 0.5511 | 0.8206 | 0.3840 | 0.3605 |
| MPNN_Multitask (optional) | 0.8279 | 0.4337 | 0.8991 | 0.4085 | 0.3719 |
| ChemBERTa_Multitask (optional) | 0.7397 | 0.2817 | 0.8450 | 0.2888 | 0.2225 |

Notes:

- AUROC/PR-AUC are threshold-independent; accuracy/F1/MCC depend on thresholds and class imbalance.
- The tree models are the primary “always works on CPU” baseline in this repo.

## 4) Example prediction report (single molecule)

The repo generates a per-molecule “unified” report including:

- SMILES + computed physchem properties
- ZINC250K-like properties (logP/QED/SAS)
- 12-endpoint Tox21 probabilities and LOW/MODERATE/HIGH risk labels
- An overall risk summary + recommendation

Example generated report (already in your workspace):

- `unified_reports/report_-6875800609895696092.txt`

To generate a fresh one from the terminal:

```bash
python single_smiles_report.py "CC(=O)Oc1ccccc1C(=O)O"
```

## 5) How to reproduce the pipeline quickly

### End-to-end (phases 1–4)

```bash
python run_pipeline.py
```

Expected outputs (high level):

- Split CSVs: `data/processed/{train,val,test}.csv`
- Features: `data/processed/*_train.npy`, etc.
- Metrics: `data/processed/metrics_phase3.csv`
- XAI artifacts: `data/processed/xai_outputs/`

### Optional: fair multitask deep baselines

```bash
python train_eval_mpnn_multitask.py --epochs 30
python train_eval_chemberta_multitask.py --epochs 3
```

## 6) Track A readiness assessment (current state)

**Status**: Ready for Track A submission using the tree-model pipeline + published metrics + CLI inference.

**Pros**

- Uses a single, consistent Tox21 split and evaluates the same 12 endpoints.
- Clear, file-backed metrics artifacts for auditability.
- Inference works locally (CPU) and produces an interpretable per-molecule report.

**Cons / Risks**

- If you recently changed descriptor code, the strictest approach is to retrain Phase 3 models to ensure the stored model artifacts were trained on the latest feature implementation.
- Thresholded metrics (accuracy/F1/MCC) are sensitive to class imbalance; AUROC/PR-AUC are the most stable headline metrics.

## 7) What to submit / share

If you need “one link” to share internally, point to this master report plus the two key artifacts:

- `unified_reports/TRACK_A_MASTER_REPORT.md`
- `overall_model_comparison.csv`
- `data/processed/metrics_phase3.csv`
