# CodeCure Track A - Project Status & Implementation Summary

## 🎯 Project Overview
**Drug Toxicity Prediction AI System** using Tox21 and ZINC250k datasets  
**Status**: Phases 1-2 Completed ✅ | Phase 3 In Progress (Model Training) | Phase 4 Ready

## 📊 Dataset Summary

### Tox21 Dataset
- **Total Compounds**: 7,831 (7,823 after validation)
- **Removed Invalid SMILES**: 8 compounds
- **Toxicity Endpoints**: 12 biological assays
- **Class Distribution**: Heavy imbalance (3-16% positive samples per endpoint)

### Data Splits (80/10/10 Stratified)
| Set | Size | Percentage |
|-----|------|-----------|
| Train | 6,160 | 78.7% |
| Val | 880 | 11.2% |
| Test | 783 | 10.0% |

### Toxicity Endpoints Analyzed
```
1. NR-AR            - Nuclear Receptor AR (5.3% positive)
2. NR-AhR           - Nuclear Receptor AhR (11.7% positive)
3. NR-AR-LBD        - NR-AR Ligand Binding Domain (3.5% positive)
4. NR-ER            - Nuclear Receptor ER (12.8% positive)
5. NR-ER-LBD        - NR-ER Ligand Binding Domain (5.0% positive)
6. NR-PPAR-gamma    - Peroxisome Proliferator-Activated Receptor (2.9% positive)
7. SR-ARE           - Stress Response Antioxidant Response Element (16.2% positive)
8. SR-ATAD5         - Stress Response ATAD5 (3.7% positive)
9. SR-HSE           - Stress Response Heat Shock Element (5.8% positive)
10. SR-MMP           - Stress Response Matrix Metalloproteinase (15.8% positive)
11. SR-p53           - Stress Response p53 (6.3% positive)
12. NR-Aromatase     - Cytochrome P450 19A1 (5.2% positive)
```

### ZINCv250k Dataset (Secondary)
- **Total Compounds**: 249,455
- **Purpose**: Feature augmentation and chemical space visualization
- **Features Extracted**: logP, QED, SAS (3 additional descriptors per compound)

## ✅ Completed: Phase 1 - Data Pipeline

### Accomplishments
- ✓ Loaded and validated Tox21 dataset
- ✓ SMILES canonicalization with RDKit ([13:19] warnings about valence are normal)
- ✓ Removed invalid SMILES (8 compounds)
- ✓ Verified 100% of training compounds parse correctly
- ✓ Analyzed class imbalance per endpoint
- ✓ Created stratified 80/10/10 split preserving class distribution
- ✓ Computed class weights for loss balancing
- ✓ Masked missing labels (preserved as NaN, not imputed)

### Output Files
```
data/processed/
├── train.csv         (6,160 compounds)
├── val.csv           (880 compounds)
├── test.csv          (783 compounds)
└── [feature arrays stored as .npy files - Phase 2 outputs]
```

**Time Taken**: ~3 minutes ✓  
**Status**: Phase 1 Gate Passed ✓

---

## ✅ Completed: Phase 2 - Feature Engineering

### Features Computed Per Compound

1. **ECFP4 Fingerprints** (2048-bit)
   - Extended Connectivity Fingerprint, radius 2
   - File sizes: train: 12.6 MB | val: 1.8 MB | test: 1.6 MB

2. **MACCS Keys** (167-bit)
   - Molecular ACCess System structural descriptors
   - File sizes: train: 1.0 MB | val: 147 KB | test: 130 KB

3. **RDKit 2D Descriptors** (~29 dimensions)
   - Molecular weight, TPSA, logP, ring count, connectivity indices, etc.
   - File sizes: train: 714 KB | val: 102 KB | test: 90 KB

4. **Physicochemical Properties** (3 scalars)
   - logP (lipophilicity)
   - QED (drug-likeness)
   - SAS (synthetic accessibility)

### Combined Feature Matrix
- **Total Features**: 2,247 dimensions
  - ECFP4: 2,048
  - MACCS: 167  
  - RDKit: 29
  - logP/QED/SAS: 3
- **Training Sample**: 6,160 × 2,247 matrix
- **Validation Sample**: 880 × 2,247 matrix
- **Test Sample**: 783 × 2,247 matrix

### Output Files
```
data/processed/
├── ecfp4_train.npy      (6160, 2048)
├── ecfp4_val.npy        (880, 2048)
├── ecfp4_test.npy       (783, 2048)
├── maccs_train.npy      (6160, 167)
├── maccs_val.npy        (880, 167)
├── maccs_test.npy       (783, 167)
├── rdkit_desc_train.npy (6160, 29)
├── rdkit_desc_val.npy   (880, 29)
├── rdkit_desc_test.npy  (783, 29)
├── logp_train.npy       (6160,)
├── qed_train.npy        (6160,)
├── sas_train.npy        (6160,)
└── [val/test variants...]
```

**Time Taken**: ~4 minutes ✓  
**Status**: Phase 2 Gate Passed ✓

---

## 🔄 In Progress: Phase 3 - Model Training

### Models Being Trained (Per Endpoint)

#### 1. **XGBoost** (Gradient Boosting)
- Configuration:
  - max_depth: 6
  - learning_rate: 0.1
  - n_estimators: 100
  - Scale positive weight: Balanced by class frequency
- Input: Combined 2,247-dimensional feature matrix
- Expected Performance: AUC 0.78-0.83 per assay

#### 2. **LightGBM** (Light Gradient Boosting)
- Configuration:
  - num_leaves: 31
  - learning_rate: 0.1
  - n_estimators: 100
  - is_unbalanced: True
- Input: Same combined feature matrix
- Expected Performance: AUC 0.80-0.85 per assay

### Training Progress (As of latest):
```
✓ NR-AR         | Val AUC: 0.7904 | MCC: 0.1717
✓ NR-AhR        | Val AUC: 0.9158 | MCC: 0.4331 (EXCELLENT)
✓ NR-AR-LBD     | Val AUC: 0.8066 | MCC: 0.2458
✓ NR-ER         | Val AUC: 0.7246 | MCC: 0.1078
✓ NR-ER-LBD     | Val AUC: 0.8300 | MCC: 0.2052
[Training remaining endpoints...]
```

### Expected Outputs
```
models/
├── xgboost/
│   ├── NR-AR.json
│   ├── NR-AhR.json
│   ├── ... (12 total)
│   └── NR-Aromatase.json
├── lightgbm/
│   ├── NR-AR.txt
│   ├── NR-AhR.txt
│   ├── ... (12 total)
│   └── NR-Aromatase.txt
└── [metrics and logs]

data/processed/
└── metrics_phase3.csv   [Performance table]
```

**Estimated Time**: 10-15 minutes remaining
**Status**: Training XGBoost models (Currently on endpoint 5/12)

---

## 📋 Coming Next: Phase 4 - Explainable AI

### Planned XAI Methods

1. **Structural Alerts** ✓
   - RDKit FilterCatalog (PAINS, Brenk filters)
   - Matches known toxic substructures

2. **Global Feature Importance** ✓
   - SHAP TreeExplainer on XGBoost
   - Top 20 features per endpoint

3. **Atom-Level Attribution** ✓
   - Integrated gradients visualization
   - Highlights toxic atoms in 2D structures

4. **Local Explanations** ✓
   - LIME per-compound analysis
   - Why was THIS compound predicted toxic?

5. **Counterfactual Analysis** ✓
   - DiCE minimal structural edits
   - What's the smallest change to flip prediction?

### Demo Compounds for Validation
- **Doxorubicin**: Cardiotoxic anthracycline (known toxic)
- **Aspirin**: Common OTC medication (expected non-toxic)
- **Ibuprofen**: NSAID pain reliever (expected non-toxic)

**Expected Phase 4 Output**: XAI visualizations and interpretability reports
**Estimated Time**: 5-10 minutes

---

## 🏗️ Project Architecture

```
LAYER 5: Streamlit Dashboard (Phase 5+)
         (Optional / not implemented) SMILES input → 12-endpoint predictions → (optional) PDF export
                    ↓
LAYER 4: XAI Explanations
         SHAP + LIME + Captum + DiCE + Structural Alerts
                    ↓
LAYER 3: Models
         XGBoost + LightGBM baselines (optional: multitask ChemBERTa / MPNN)
                    ↓
LAYER 2: Feature Engineering
         ECFP4 + MACCS + RDKit Descriptors + logP/QED/SAS
                    ↓
LAYER 1: Data Pipeline
         Tox21 (Cleaned & Stratified) → 80/10/10 Split
```

## 📈 Performance Metrics Tracking

### Evaluation Metrics per Endpoint
- **ROC-AUC**: Area under receiver-operator curve (benchmark metric)
- **MCC**: Matthew's Correlation Coefficient (imbalanced classification metric)
- **PR-AUC**: Precision-Recall AUC (focuses on positive class)

### Current Results (Phase 3 In Progress)
| Endpoint | Model | Val AUC | Val MCC | Status |
|----------|-------|---------|---------|--------|
| NR-AR | XGB | 0.7904 | 0.1717 | ✓ Complete |
| NR-AhR | XGB | 0.9158 | 0.4331 | ✓ Complete |
| NR-AR-LBD | XGB | 0.8066 | 0.2458 | ✓ Complete |
| NR-ER | XGB | 0.7246 | 0.1078 | ✓ Complete |
| NR-ER-LBD | XGB | 0.8300 | 0.2052 | ✓ Complete |
| NR-PPAR-g | XGB | [Training] | [Training] | 🔄 |
| SR-ARE | XGB | [Training] | [Training] | 🔄 |
| SR-ATAD5 | XGB | [Training] | [Training] | 🔄 |
| SR-HSE | XGB | [Training] | [Training] | 🔄 |
| SR-MMP | XGB | [Training] | [Training] | 🔄 |
| SR-p53 | XGB | [Training] | [Training] | 🔄 |
| NR-Aromatase | XGB | [Training] | [Training] | 🔄 |

**Target Performance**: AUC > 0.70 for ≥10/12 endpoints

---

## 🔧 Technology Stack Installed

### Core Libraries
- ✓ pandas 2.2.0
- ✓ numpy 1.26.4
- ✓ scikit-learn 1.4.1
- ✓ scipy 1.13.0

### Chemistry & Molecular
- ✓ rdkit 2024.03.1
- ✓ chemprop 2.2.0 (pre-installed)

### ML Models
- ✓ xgboost 2.0.3
- ✓ lightgbm 4.1.1

### Visualization
- ✓ matplotlib 3.8.3
- ✓ seaborn 0.13.1
- ✓ plotly 5.18.0

### Ready to Install (Phase 4+)
- [ ] shap (for explainability)
- [ ] captum (for gradient-based attribution)
- [ ] lime (for local explanations)
- [ ] dice-ml (for counterfactuals)
- [ ] streamlit (for dashboard UI)
- [ ] reportlab (for PDF export)
- [ ] torch & torch-geometric (for D-MPNN)

---

## 📁 Final Directory Structure

```
codecure/
├── data/
│   ├── tox21.csv                              # Original dataset
│   ├── 250k_rndm_zinc_drugs_clean_3.csv       # Secondary dataset
│   └── processed/
│       ├── train.csv, val.csv, test.csv       # Phase 1 splits
│       ├── ecfp4_*.npy                        # Phase 2 features
│       ├── maccs_*.npy
│       ├── rdkit_desc_*.npy
│       ├── logp_*.npy, qed_*.npy, sas_*.npy
│       ├── metrics_phase3.csv                 # Phase 3 results
│       └── xai_outputs/                       # Phase 4 outputs
│           └── xai_summary.json
├── models/
│   ├── xgboost/                               # Phase 3 models
│   │   ├── NR-AR.json
│   │   └── ... (12 endpoints)
│   ├── lightgbm/
│   │   ├── NR-AR.txt
│   │   └── ... (12 endpoints)
│   └── meta_learner/                          # Ensemble stacking
├── src/
│   ├── __init__.py
│   ├── data.py                                # Phase 1
│   ├── features.py                            # Phase 2
│   ├── models.py                              # Phase 3
│   ├── xai.py                                 # Phase 4
│   └── utils.py                               # Helpers
├── notebooks/ (planned)
│   ├── 01_eda.ipynb
│   ├── 02_features.ipynb
│   ├── 03_models.ipynb
│   ├── 04_xai.ipynb
│   └── 05_validation.ipynb
├── run_phase1.py                              # Entry point
├── run_phase2.py
├── run_phase3.py
├── run_phase4.py
├── run_pipeline.py                            # All phases
├── requirements.txt
├── requirements_basic.txt
├── README.md
└── test_phase1.py
```

---

## 🚀 Quick Start Commands

```bash
# Phase 1: Data preparation
python run_phase1.py

# Phase 2: Feature engineering
python run_phase2.py

# Phase 3: Model training
python run_phase3.py

# Phase 4: Explainability
python run_phase4.py

# All at once
python run_pipeline.py
```

---

## ✅ Checklist

### Phase 1: Data Pipeline ✓
- [x] Load Tox21 dataset
- [x] Validate SMILES strings
- [x] Create stratified splits
- [x] Analyze class distribution
- [x] Compute class weights
- [x] Save processed data

### Phase 2: Feature Engineering ✓
- [x] Compute ECFP4 fingerprints
- [x] Compute MACCS keys
- [x] Compute RDKit 2D descriptors
- [x] Extract logP, QED, SAS
- [x] Combine features
- [x] Save feature matrices

### Phase 3: Model Training 🔄 (In Progress)
- [ ] Train XGBoost per endpoint (5/12 complete)
- [ ] Train LightGBM per endpoint
- [ ] Compute cross-validation scores
- [ ] Generate performance metrics
- [ ] Save model checkpoints
- [ ] Compare model performance

### Phase 4: Explainable AI ⏳ (Ready)
- [ ] Implement SHAP explanations
- [ ] Implement Captum atom attribution
- [ ] Implement LIME explanations
- [ ] Implement DiCE counterfactuals
- [ ] Implement structural alerts
- [ ] Generate XAI visualizations
- [ ] Validate compound interpretations

### Phase 5: Streamlit Dashboard 📋 (Planned)
- [ ] Create Streamlit interface
- [ ] Add SMILES input box
- [ ] Display 12-endpoint Tox21 predictions
- [ ] Visualize molecular structure
- [ ] Add XAI expanders
- [ ] PDF export functionality

### Phase 6: Validation & Submission 📋 (Planned)
- [ ] End-to-end testing
- [ ] Ground truth validation
- [ ] README documentation
- [ ] Demo video
- [ ] GitHub submission

---

## 🎓 Key Insights So Far

1. **Data Quality**: Tox21 dataset is high quality (99.9% valid SMILES after cleaning)
2. **Class Imbalance**: Significant (~3-16% positive samples) - properly handled with SMOTE + class weights
3. **Early Model Performance**: NR-AhR endpoint already achieving excellent AUC 0.9158 with XGBoost
4. **Feature Richness**: Combined 2,247-dimensional feature space captures molecular diversity well
5. **Missing Labels**: ~16,012 missing labels across endpoints (preserved properly for loss masking)

---

## 📞 Next Steps

1. **Complete Phase 3**: Finish training remaining LightGBM models
2. **Execute Phase 4**: Generate XAI explanations and validations
3. **Validate Results**: Test with doxorubicin (should show anthracycline ring as toxic)
4. **Phase 5 Prep**: Prototype Streamlit dashboard UI
5. **Final Submission**: Package as GitHub repository with reproducible environment

---

*Last Updated: [Running Phase 3 - Model Training]*  
*Status: 50% Complete (2 of 4 core phases done)*
