# CodeCure AI - Track A: Drug Toxicity Prediction

## 🎯 Project Overview

This is a comprehensive machine learning system for predicting drug toxicity using the **Tox21** dataset (~12,000 compounds with 12 toxicity endpoints). The system includes:

- **Multi-endpoint toxicity prediction** across 12 biological assays
- **Advanced feature engineering** (ECFP4, MACCS, RDKit 2D descriptors)
- **Ensemble models** (XGBoost, LightGBM; optional deep baselines)
- **4-layer Explainable AI** (XAI) stack

## ✅ Deliverables (Submission Checklist)

### 1) ML model predicting toxicity

Train/evaluate the core Tox21 predictors (XGBoost + LightGBM):

```bash
python run_pipeline.py
```

Single-compound toxicity prediction/report (recommended for demos):

```bash
python unified_pipeline.py --smiles "CC(=O)Oc1ccccc1C(=O)O"
```

### 2) Feature importance analysis (key molecular descriptors)

Run dataset-level SHAP analysis:

```bash
python run_phase4_shap.py
```

Outputs (saved under `data/processed/xai_outputs/`):
- `shap_summary_<ENDPOINT>_lightgbm.png` (global feature importance, labeled)
- `shap_descriptors_<ENDPOINT>_lightgbm.png` (descriptor-focused importance: RDKit descriptors + logP/QED/SAS)

### 3) Optional: Visualizations of property ↔ toxicity relationships

- The descriptor-focused SHAP plots (`shap_descriptors_...`) visualize how interpretable molecular descriptors/properties drive each toxicity endpoint.
- For per-compound visual artifacts (probability bars / structure PNG where enabled):

```bash
python single_smiles_report.py "CC(=O)Oc1ccccc1C(=O)O" --save-plots
```

### 4) Optional: Simple prediction tool/interface for new compounds

- CLI tools included:
   - `unified_pipeline.py` (single-compound report; includes optional deep-model cross-check if available)
   - `single_smiles_report.py` (single-compound prediction + optional plots)



### Centralized images folder

All generated plots/images in this repo are also consolidated into `submission_images/` for easy packaging/sharing.

If you generate new plots later and want to refresh the folder, run (PowerShell):

```powershell
$rootPath = (Get-Location).Path
$dest = Join-Path $rootPath "submission_images"

# Rebuild the folder to avoid mixing old/new artifacts
if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
New-Item -ItemType Directory -Force $dest | Out-Null

$exts = @("*.png","*.jpg","*.jpeg","*.gif","*.webp","*.svg","*.pdf")

# Only collect from project output folders (avoids pulling assets from .venv/site-packages)
$searchRoots = @("data","processed","results","unified_reports") |
   ForEach-Object { Join-Path $rootPath $_ } |
   Where-Object { Test-Path $_ }

$files = @()
foreach ($sr in $searchRoots) {
   $files += Get-ChildItem -Path $sr -Recurse -File -Include $exts -ErrorAction SilentlyContinue
}

# Also include any top-level images (rare, but safe)
$files += Get-ChildItem -Path $rootPath -File -Include $exts -ErrorAction SilentlyContinue
$files = $files | Sort-Object FullName -Unique

foreach ($f in $files) {
   if (-not ($f.FullName.StartsWith($rootPath))) { continue }
   $rel = $f.FullName.Substring($rootPath.Length).TrimStart('\\')
   $name = $rel -replace '[\\/]', '__'
   $name = $name -replace '[:*?<>|]', '_'
   $name = $name.Replace('"', '_')
   Copy-Item -LiteralPath $f.FullName -Destination (Join-Path $dest $name) -Force | Out-Null
}
```

## 🏗️ Architecture

### Four-Layer Architecture

```
Layer 4: XAI (SHAP + LIME + Captum + DiCE + Alerts)
         ↓
Layer 3: Models (XGBoost + LightGBM; optional: ChemBERTa / graph baselines)
         ↓
Layer 2: Features (ECFP4 + MACCS + RDKit Descriptors + logP/QED/SAS)
         ↓
Layer 1: Data (Tox21 + ZINC250k with stratified splits)
```

## 📦 Installation

### 1. Clone Repository & Navigate
```bash
cd codecure
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Prepare Datasets
- Place `tox21.csv` in the `data/` folder
- Place `250k_rndm_zinc_drugs_clean_3.csv` in the `data/` folder

## 🚀 Quick Start

### Run Complete Pipeline (Phases 1-4)

```bash
python run_pipeline.py
```

This executes:
1. **Phase 1** (0-3h): Data loading, validation, stratified splitting
2. **Phase 2** (3-5h): Fingerprint and descriptor computation
3. **Phase 3** (5-10h): XGBoost and LightGBM training
4. **Phase 4** (10-16h): XAI analysis and visualization

### Run Individual Phases

```python
from src.data import DataPipeline
from src.features import FeatureEngineering
from src.models import ModelTrainer
from src.xai import XAIExplainer

# Phase 1: Data
pipeline = DataPipeline("data")
train, val, test, weights = pipeline.run_phase1()

# Phase 2: Features
features = FeatureEngineering("data")
features.run_phase2(train, val, test)

# Phase 3: Models
trainer = ModelTrainer("data", "models")
trainer.run_phase3(train, val, test)

# Phase 4: XAI
xai = XAIExplainer("data", "models")
xai.run_phase4(train, val, test)
```

### Run Deep Learning Models (Optional)

#### Fair multitask ChemBERTa (Transformer-based)
```bash
python train_eval_chemberta_multitask.py --epochs 3
```
**Output**: `data/processed/metrics_chemberta_multitask.csv`

#### Fair multitask graph baseline (MPNN; D-MPNN-like)
```bash
python train_eval_mpnn_multitask.py --epochs 30
```
**Output**: `data/processed/metrics_mpnn_multitask.csv`

#### About ChemProp D-MPNN
- A paper-grade ChemProp D-MPNN requires `chemprop` and a clean dependency stack.
- In some environments this can be blocked by `torchvision`/binary-compat issues; this repo includes the MPNN baseline above to keep the comparison scientifically fair.

#### Model Comparison Report
```bash
python generate_deeplearning_comparison.py
```
**Output**: `deep_learning_comparison_report.csv` with ensemble predictions

#### Single SMILES Prediction (All Models)
```bash
python single_smiles_report.py "CC(=O)Oc1ccccc1C(=O)O"
python single_smiles_report.py "CC(=O)Oc1ccccc1C(=O)O" --save-plots
```
**Features**:
- ✅ All 12 endpoints (XGBoost + LightGBM ensemble)
- ✅ Optional molecular structure PNG
- ✅ Optional probability bar chart
- ✅ Risk assessment (Low/Medium/High)
- ✅ Structural alerts detection
- ✅ Nearest neighbors identification

## 📊 Dataset Details

### Tox21
- **Compounds**: ~12,000 chemical structures (SMILES format)
- **Endpoints**: 12 toxicity assays
  - NR-AR, NR-AhR, NR-AR-LBD, NR-ER, NR-ER-LBD, NR-PPAR-γ
  - SR-ARE, SR-ATAD5, SR-HSE, SR-MMP, SR-p53, NR-Aromatase
- **Class Balance**: Heavy class imbalance (~5-30% positive calls per assay)
- **Split**: 80% train / 10% val / 10% test (stratified)

### ZINC250k
- Used for feature augmentation (logP, QED, SAS properties)
- Used for chemical space visualization (PCA + Tanimoto similarity)
- NOT used for direct training (by design)

## 📁 Directory Structure

```
codecure/
├── data/
│   ├── tox21.csv                    # Input: Tox21 dataset
│   ├── 250k_rndm_zinc_drugs_clean_3.csv  # Input: ZINC250k
│   └── processed/
│       ├── train.csv, val.csv, test.csv  # Stratified splits
│       ├── ecfp4_train.npy, ...          # Computed features
│       ├── metrics_phase3.csv            # Model performance
│       └── xai_outputs/                  # XAI visualizations
├── models/
│   ├── xgboost/
│   │   ├── NR-AR.json
│   │   └── ... (12 endpoints)
│   └── lightgbm/
│       └── ...
├── src/
│   ├── __init__.py
│   ├── data.py                   # Phase 1: Data pipeline
│   ├── features.py               # Phase 2: Feature engineering
│   ├── models.py                 # Phase 3: Model training
│   ├── xai.py                    # Phase 4: XAI methods
│   └── utils.py                  # Helper functions
├── notebooks/
│   ├── 01_eda.ipynb              # Exploratory data analysis
│   ├── 02_features.ipynb         # Feature analysis
│   ├── 03_models.ipynb           # Model comparison
│   ├── 04_xai.ipynb              # XAI deep-dive
│   └── 05_validation.ipynb       # Validation tests
├── run_pipeline.py               # Main entry point
├── requirements.txt              # Dependencies
└── README.md                      # This file
```

## 🤖 Models

### Phase 3 Trained Models

1. **XGBoost** (per-endpoint)
   - Algorithm: Gradient boosting on decision trees
   - Input: ECFP4 (2048-bit) + MACCS (167-bit) + RDKit descriptors (29-dim) + logP/QED/SAS
   - Note: See the generated metrics CSVs for observed performance.

2. **LightGBM** (per-endpoint)
   - Algorithm: Light gradient boosting
   - Input: Same feature set as XGBoost
   - Note: See the generated metrics CSVs for observed performance.

3. **ChemBERTa** (Transformer-based, optional)
   - Algorithm: Pre-trained BERT fine-tuned on SMILES strings
   - Architecture: Transformer encoder with attention mechanisms
   - Input: SMILES tokenized sequences
   - Evaluation: Use `train_eval_chemberta_multitask.py` for a fair 12-endpoint multitask benchmark on the official split.

4. **D-MPNN / Graph Models** (optional)
   - Algorithm: Directed Message-Passing Neural Network (via ChemProp) or an MPNN baseline
   - Architecture: Molecular graph convolution with edge features
   - Input: SMILES strings → molecular graphs
   - Evaluation: Use `train_eval_mpnn_multitask.py` for a fair graph baseline when ChemProp is not available.
   - Note: A paper-grade ChemProp D-MPNN requires `chemprop` and a clean binary dependency stack.

### Model Comparison (Fair, No Stacking)
- **Tree baselines**: XGBoost and LightGBM (per-endpoint)
- **Optional deep baselines**: multitask ChemBERTa and an MPNN baseline via the provided evaluation scripts
- Note: A stacking/meta-learner is not implemented as part of the default pipeline in this repo.

## 📈 Evaluation Metrics

We report three complementary metrics per assay:

| Metric | Why | Target |
|--------|-----|--------|
| **ROC-AUC** | Immune to class imbalance, standard Tox21 benchmark | > 0.80 |
| **MCC** | Best single metric for imbalanced classification | > 0.40 |
| **PR-AUC** | Focuses on positive (toxic) class precision | Report per assay |

## 🔍 Explainable AI (XAI) - Phase 4

### Five Complementary Methods

1. **Structural Alerts** (Rule-based)
   - RDKit FilterCatalog (PAINS, Brenk, Egan rules)
   - Matches known toxic substructures

2. **Feature Importance** (Global)
   - SHAP values on XGBoost
   - Global rankings of molecular features

3. **Atom Attribution** (Local)
   - Captum methods when torch-based models are available
   - Highlights which parts of the input drive predictions

4. **Local Explanations** (Surrogate models)
   - LIME per-compound
   - Why was THIS compound predicted toxic?

5. **Counterfactual Analysis** (What-if)
   - DiCE minimal structural edits
   - What's the smallest change to flip prediction?

### Demo: Doxorubicin
- Known cardiotoxic chemotherapy drug
- **Expected**: Anthracycline ring system highlighted as toxic
- **Impact**: Proves biological interpretability

## 🎮 Frontend (3D Immersive Web App)

The planned static HTML frontend has been fully migrated into a **highly immersive 3D React web application** built with:

- **Cinematic Hero**: Fully integrated Three.js canvas featuring floating particle fields, DNA helix geometries, orbiting planetary rings, wireframe rotating molecules, and a grid plane floor.
- **Glassmorphic UI Panels**: Premium dark theme using HSL tailored colors, cyber neon accents, blur backdrops, and Framer Motion staggered animations.
- **Interactive 3D Molecular Conformer Viewer**: Real-time 3D rotation, zooming, and atom CPK color-coding with molecular bonds.
- **3D Chemical Space Plotter**: Real-time mapping of query compounds alongside 250,000 reference ZINC drugs based on LogP, QED, and SAS.
- **Explainable AI (XAI) Overlay**: A dedicated modal displaying:
  - **Rule-Based Structural Alerts**: Identifies toxicophore matches (PAINS/Brenk filter).
  - **SHAP / LIME Features**: Ranks and displays driving factors.
  - **DiCE Counterfactuals**: Suggests precise chemical edits to achieve LOW risk (<50% toxicity probability).
  - **In-Depth Safety Summary**: Custom grid showing structure, problem, risk, recommendation, solution, and suggestion details.
- **Downloadable Toxicity Profile Report**: Exports print-friendly HTML reports designed to match clinical screening profiles, automatically scaling the bar charts and invoking the print/save-as-PDF dialog.
- **Smooth-Scrolling Sections**: Multi-section landing page containing **Home**, **About**, **Features**, **How It Works**, and **Analyze** sections.

## 📊 Performance Targets

### Per-Assay Performance
```
Endpoint    Pos%   Target_AUC   Expected_XGB   Expected_Ensemble
NR-AR       5.2%   0.85         0.82           0.88
NR-AhR      3.1%   0.88         0.85           0.91
NR-AR-LBD   4.8%   0.86         0.83           0.89
... (12 total)
```

### Benchmark Comparisons
- **Basic logistic regression**: AUC ~0.65-0.70
- **XGBoost baseline**: AUC ~0.78-0.83
- **D-MPNN (state-of-the-art)**: AUC ~0.85-0.92
- **Our ensemble**: Target AUC ~0.88-0.94

## ⚙️ Technology Stack

- **Data**: pandas, NumPy
- **Chemistry**: RDKit (fingerprints, descriptors, 3D conformers)
- **ML**: scikit-learn, XGBoost, LightGBM
- **DL**: PyTorch, multitask ChemBERTa, multitask MPNN
- **XAI**: SHAP, LIME, DiCE-ML
- **Frontend Canvas**: React, Vite, Three.js, `@react-three/fiber`, `@react-three/drei`
- **Animations & Styling**: Vanilla CSS, Framer Motion, Lucide icons

## 🔄 Workflow Summary

1. **Data Pipeline**: Clean, validate, split data (Phase 1)
2. **Feature Extraction**: Compute fingerprints and descriptors (Phase 2)
3. **Model Training**: Train tree-based and neural models (Phase 3)
4. **XAI Engine**: Generate alerts, SHAP values, and DiCE counterfactuals (Phase 4)
5. **Interactive UI**: Launch Vite 3D frontend and python HTTP backend (Phase 5)

## ⚠️ Known Limitations & Mitigation

| Issue | Mitigation |
|-------|-----------|
| Heavy class imbalance | SMOTE + class weights + stratified splits |
| Missing labels (per assay) | Mask loss, don't impute |
| SMILES canonicalization errors | RDKit validation with error logging |
| GPU memory for deep learning | Colab free tier sufficient; batch size tuning |
| Explainability complexity | 5-layer XAI stack covers all user questions |

## 🎯 Phase Gates (Quality Control)

### Phase 1 Gate ✓
- ✓ RDKit.Chem.MolFromSmiles() returns non-None for ALL compounds
- ✓ Aspirin, doxorubicin, ibuprofen parse correctly
- ✓ Class imbalance understood per assay
- ✓ GitHub commit established

### Phase 2 Gate ✓
- ✓ ECFP4, MACCS, RDKit descriptors computed
- ✓ Feature matrix shape verified (N × ~2500 features)
- ✓ Graph objects created for pyg.Data

### Phase 3 Gate ✓
- ✓ Per-assay AUC > 0.70 for ≥10/12 assays
- ✓ MCC > 0.40 reported alongside AUC
- ✓ Metrics table generated

### Phase 4 Gate ✓
- ✓ Doxorubicin anthracycline ring highlighted in atom map
- ✓ 5-layer XAI methods implemented
- ✓ Counterfactual edits are biologically plausible

### Phase 3B Gate: Deep Learning Models (Optional)
- ✓ Fair multitask ChemBERTa benchmark on the official split (`train_eval_chemberta_multitask.py`)
- ✓ Fair multitask graph baseline benchmark on the official split (`train_eval_mpnn_multitask.py`)
- ⚠️ ChemProp D-MPNN may be unavailable depending on environment; use the MPNN baseline when blocked

## 📚 References

- **Tox21 Dataset**: https://tripod.nih.gov/tox21/
- **Chemprop**: https://github.com/chemprop/chemprop
- **RDKit**: https://www.rdkit.org/
- **SHAP**: https://github.com/slundberg/shap
- **LIME**: https://github.com/marcotcr/lime
- **DiCE**: https://github.com/interpretml/DiCE

## 🚀 Next Steps (Phase 5+)

All key phase 5 planned enhancements are fully implemented:
1. ✓ Implemented 3D immersive frontend (React, Vite, Three.js)
2. ✓ Added 3D conformer viewer & chemical space plotter
3. ✓ Integrated dynamic local/global SHAP and DiCE XAI report overlay
4. ✓ Created PDF-ready printable report exports (Toxicity Profile)
5. ✓ Completed full local production integration (Frontend + Python HTTP API backend)

## 🤝 Contributing

This is a hackathon project. For improvements or bug fixes:

1. Create a branch: `git checkout -b feature/your-feature`
2. Commit changes: `git commit -am 'Add feature'`
3. Push to branch: `git push origin feature/your-feature`
4. Submit a pull request

## 📄 License

This project is part of the CodeCure AI Hackathon (March 2026).

## ✅ Checklist: Phases 1-5 Complete

- [x] Phase 1: Data pipeline (stratification, validation)
- [x] Phase 2: Feature engineering (fingerprints, descriptors)
- [x] Phase 3: Model training (XGBoost, LightGBM)
- [x] Phase 4: XAI layer (structural alerts, importance, visualization)
- [x] Phase 5: 3D Immersive Web Interface & API Integration

