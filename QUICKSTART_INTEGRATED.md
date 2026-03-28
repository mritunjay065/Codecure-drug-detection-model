# 🚀 CodeCure - Quick Start Guide

## Single Command to Run Everything

The complete project is now integrated into a single, easy-to-use command:

### Option 1: Simple Start Script (Recommended)
```bash
python start.py
```

### Option 2: Direct Pipeline
```bash
python run_integrated_complete_pipeline.py
```

---

## What This Runs

### Pipeline Phases (Automatic)

| Phase | Task | Models | Output |
|-------|------|--------|--------|
| **1** | Data Loading & Validation | - | 6,160 train / 880 val / 783 test |
| **2** | Feature Engineering | - | 2,247-dimensional feature vectors |
| **3** | Model Training | XGBoost, LightGBM (optional: ChemBERTa, D-MPNN) | 24 trained models (tree baselines); deep models optional |
| **4** | Explainable AI | SHAP, LIME, Captum, DiCE | Feature importance & visualizations |

Notes:
- XGBoost + LightGBM are the core, always-on baselines.
- Deep learning models (ChemBERTa, D-MPNN/ChemProp) are optional and may be skipped depending on environment.
- Fair multitask deep baselines can be run via `train_eval_chemberta_multitask.py` and `train_eval_mpnn_multitask.py`.

### 12 Toxicity Endpoints Predicted
- NR-AR, NR-AhR, NR-AR-LBD, NR-ER, NR-ER-LBD
- NR-PPAR-gamma, SR-ARE, SR-ATAD5, SR-HSE, SR-MMP
- SR-p53, NR-Aromatase

---

## Output Files & Results

After completion, check these directories:

### 📊 Data & Features
```
data/processed/
  ├── train.csv, val.csv, test.csv
  ├── metrics_phase3.csv              ← Model performance metrics
  └── xai_outputs/                    ← SHAP, LIME visualizations
```

### 🤖 Trained Models
```
models/
  ├── xgboost/                        ← 12 XGBoost models
  ├── lightgbm/                       ← 12 LightGBM models
  ├── chemberta/                      ← 12 ChemBERTa models (if available)
  └── dmpnn/                          ← 12 D-MPNN models (if available)
```

### 📄 Results Summary
```
integration_results.json              ← Complete pipeline results
```

---

## Expected Timeline

- **Phase 1** (Data): ~1-2 minutes
- **Phase 2** (Features): ~3-5 minutes
- **Phase 3** (Models): ~8-15 minutes
  - XGBoost: ~3-5 min
  - LightGBM: ~3-5 min
  - ChemBERTa: ~2-5 min (if available)
  - D-MPNN: ~2-5 min (if available)
- **Phase 4** (XAI): ~2-3 minutes

**Total: 15-30 minutes**

---

## Next Steps After Completion

### 1. View Model Performance
```bash
cat data/processed/metrics_phase3.csv
```

### 2. Compare All Models
```bash
python run_5model_comparison.py
```

### 3. View Individual Phase Results
```bash
python run_phase1.py    # Data pipeline only
python run_phase2.py    # Features only
python run_phase3.py    # Models only
python run_phase4.py    # XAI only
```

### 4. Make Predictions
```python
from src.models import ModelTrainer
trainer = ModelTrainer()
predictions = trainer.make_predictions(smiles_list)
```

### 5. Deploy Streamlit Dashboard (if app.py exists)
```bash
streamlit run app.py
```

---

## Troubleshooting

### If pipeline fails partway through:
- Check error message in terminal
- Phase failures are non-blocking (other phases continue)
- Fix dependency issues and re-run

### If specific model fails:
- XGBoost/LightGBM: Core models, usually always work
- ChemBERTa: Requires torch, transformers (optional)
- D-MPNN: Requires chemprop (optional)

### Clear cached data and restart:
```bash
rm -r data/processed models/*
python start.py
```

---

## Project Structure

```
codecure/
├── start.py                              ← 🚀 Run this!
├── run_integrated_complete_pipeline.py   ← Integrated pipeline
├── run_pipeline.py                       ← Original pipeline
├── src/
│   ├── data.py                          ← Phase 1: Data
│   ├── features.py                      ← Phase 2: Features
│   ├── models.py                        ← Phase 3: XGBoost/LightGBM
│   ├── models_chemberta.py              ← Phase 3: ChemBERTa
│   ├── models_dmpnn.py                  ← Phase 3: D-MPNN
│   └── xai.py                           ← Phase 4: XAI
├── data/
│   ├── tox21.csv                        ← Input dataset
│   ├── 250k_rndm_zinc_drugs_clean_3.csv
│   └── processed/                       ← Results
├── models/                              ← Trained models
└── README.md
```

---

## Key Features

✅ **Integrated**: All phases run automatically in sequence  
✅ **Parallel Models**: Multiple architectures (tree-based + transformers + GNNs)  
✅ **Explainable**: 5-layer XAI stack for interpretability  
✅ **Robust**: Error handling allows partial completion  
✅ **Fast**: Optimized feature engineering & model training  
✅ **Comprehensive**: 12 toxicity endpoints × 4 model types  

---

## Contact & Support

For issues or questions, check the logs in the terminal output or review:
- `integration_results.json` - Full execution summary
- `data/processed/metrics_phase3.csv` - Detailed metrics per endpoint
- `data/processed/xai_outputs/` - Visualizations and explanations

Happy coding! 🚀
