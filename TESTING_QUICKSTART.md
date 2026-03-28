# 🧪 MODEL TESTING QUICK START GUIDE

## Quick Overview

Your CodeCure models predict drug toxicity across **12 endpoints** using **4 model types**.

---

## 📊 What Can You Test?

### Available Endpoints
12 Toxicity Endpoints:
- Nuclear Receptors: NR-AR, NR-AhR, NR-AR-LBD, NR-ER, NR-ER-LBD, NR-PPAR-gamma, NR-Aromatase
- Stress Response: SR-ARE, SR-ATAD5, SR-HSE, SR-MMP, SR-p53

### Available Models
1. **XGBoost** - Fast, gradient boosting
2. **LightGBM** - Fast, memory efficient
3. **D-MPNN** - Graph neural networks
4. **ChemBERTa** - Transformer-based

---

## 🚀 Quick Test 1: Single Compound Prediction

### Code
```python
import pickle
import numpy as np
from features import FeatureEngineering

# 1. Create feature engineer
feature_eng = FeatureEngineering()

# 2. Define your compound (SMILES format)
smiles = 'CC(=O)Oc1ccccc1C(=O)O'  # Aspirin

# 3. Compute features
print(f"Processing: {smiles}")
ecfp4 = feature_eng.compute_ecfp4(smiles)
maccs = feature_eng.compute_maccs(smiles)
rdkit = feature_eng.compute_rdkit_descriptors(smiles)
logp, qed, sas = feature_eng.compute_logp_qed_sas(smiles)

# 4. Combine features into single vector (2247D)
features = np.hstack([ecfp4, maccs, rdkit, logp, qed, sas])
print(f"Feature shape: {features.shape}")

# 5. Load trained model and predict
with open('data/models/xgboost_NR-AR.pkl', 'rb') as f:
    model = pickle.load(f)

# 6. Make prediction
probability = model.predict_proba(features.reshape(1, -1))[0, 1]
print(f"\n✅ RESULTS:")
print(f"   NR-AR Toxicity Probability: {probability:.4f}")

# 7. Interpret results
if probability > 0.75:
    print(f"   🔴 HIGHLY TOXIC - AVOID")
elif probability > 0.50:
    print(f"   🟠 TOXIC - HIGH CAUTION")
elif probability > 0.25:
    print(f"   🟡 MODERATE - MEDIUM CAUTION")
else:
    print(f"   🟢 LOW - SAFE")
```

### Run It
```bash
python -c "
import pickle
import numpy as np
from src.features import FeatureEngineering

fe = FeatureEngineering()
smiles = 'CC(=O)Oc1ccccc1C(=O)O'  # Aspirin
ecfp4 = fe.compute_ecfp4(smiles)
maccs = fe.compute_maccs(smiles)
rdkit = fe.compute_rdkit_descriptors(smiles)
logp, qed, sas = fe.compute_logp_qed_sas(smiles)
features = np.hstack([ecfp4, maccs, rdkit, logp, qed, sas])

with open('data/models/xgboost_NR-AR.pkl', 'rb') as f:
    model = pickle.load(f)
    
prob = model.predict_proba(features.reshape(1, -1))[0, 1]
print(f'Probability: {prob:.4f}')
"
```

---

## 🚀 Quick Test 2: Batch Predictions (Multiple Compounds)

### Code
```python
import pickle
import pandas as pd
import numpy as np
from features import FeatureEngineering

# 1. Load compounds
compounds_data = {
    'name': ['Aspirin', 'Ibuprofen', 'Acetaminophen'],
    'smiles': [
        'CC(=O)Oc1ccccc1C(=O)O',
        'CC(C)Cc1ccc(cc1)C(C)C(=O)O',
        'CC(=O)Nc1ccc(O)cc1'
    ]
}

# 2. Feature engineering
feature_eng = FeatureEngineering()
features_list = []

for smiles in compounds_data['smiles']:
    ecfp4 = feature_eng.compute_ecfp4(smiles)
    maccs = feature_eng.compute_maccs(smiles)
    rdkit = feature_eng.compute_rdkit_descriptors(smiles)
    logp, qed, sas = feature_eng.compute_logp_qed_sas(smiles)
    features = np.hstack([ecfp4, maccs, rdkit, logp, qed, sas])
    features_list.append(features)

X = np.array(features_list, dtype=np.float32)

# 3. Load model and predict
with open('data/models/xgboost_SR-MMP.pkl', 'rb') as f:
    model = pickle.load(f)

probabilities = model.predict_proba(X)[:, 1]

# 4. Create results
results = pd.DataFrame({
    'compound': compounds_data['name'],
    'probability': probabilities,
    'risk_level': ['🔴 HIGHLY_TOXIC' if p > 0.75 else 
                   '🟠 TOXIC' if p > 0.50 else
                   '🟡 MODERATE' if p > 0.25 else
                   '🟢 LOW' for p in probabilities]
})

print(results)
# Save results
results.to_csv('predictions.csv', index=False)
```

---

## 🚀 Quick Test 3: All Endpoints for One Compound

### Code
```python
import pickle
import numpy as np
import pandas as pd
from features import FeatureEngineering

# Setup
feature_eng = FeatureEngineering()
smiles = 'CC(=O)Oc1ccccc1C(=O)O'  # Aspirin
endpoints = ['NR-AR', 'NR-AhR', 'SR-ARE', 'SR-MMP', 'SR-p53']
model_type = 'xgboost'

# Feature engineering (compute once)
ecfp4 = feature_eng.compute_ecfp4(smiles)
maccs = feature_eng.compute_maccs(smiles)
rdkit = feature_eng.compute_rdkit_descriptors(smiles)
logp, qed, sas = feature_eng.compute_logp_qed_sas(smiles)
features = np.hstack([ecfp4, maccs, rdkit, logp, qed, sas]).reshape(1, -1)

# Predict across all endpoints
results = []
for endpoint in endpoints:
    model_path = f'data/models/{model_type}_{endpoint}.pkl'
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    prob = model.predict_proba(features)[0, 1]
    results.append({
        'endpoint': endpoint,
        'probability': prob,
        'risk': '🔴 HIGH' if prob > 0.75 else '🟠 MED' if prob > 0.5 else '🟢 LOW'
    })

df = pd.DataFrame(results)
print(f"\nResults for: {smiles}")
print(df)
```

---

## 🚀 Quick Test 4: All Models for One Endpoint

### Code
```python
import pickle
import numpy as np
import pandas as pd
from features import FeatureEngineering

# Setup
feature_eng = FeatureEngineering()
smiles = 'CC(=O)Oc1ccccc1C(=O)O'  # Aspirin
endpoint = 'SR-MMP'
models = ['xgboost', 'lightgbm', 'dmpnn', 'chemberta']

# Feature engineering
ecfp4 = feature_eng.compute_ecfp4(smiles)
maccs = feature_eng.compute_maccs(smiles)
rdkit = feature_eng.compute_rdkit_descriptors(smiles)
logp, qed, sas = feature_eng.compute_logp_qed_sas(smiles)
features = np.hstack([ecfp4, maccs, rdkit, logp, qed, sas]).reshape(1, -1)

# Test all models
results = []
for model_type in models:
    try:
        model_path = f'data/models/{model_type}_{endpoint}.pkl'
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        prob = model.predict_proba(features)[0, 1]
        results.append({
            'model': model_type.upper(),
            'probability': prob,
            'risk': '🔴 HIGH' if prob > 0.75 else '🟠 MED' if prob > 0.5 else '🟢 LOW'
        })
    except Exception as e:
        print(f"Could not load {model_type}: {e}")

df = pd.DataFrame(results)
print(f"\nResults for {endpoint}:")
print(df.sort_values('probability', ascending=False))
```

---

## 🚀 Quick Test 5: Load from CSV and Predict Everything

### Code
```python
import pickle
import pandas as pd
import numpy as np
from features import FeatureEngineering

# 1. Load your compounds
df = pd.read_csv('my_compounds.csv')  # Must have 'smiles' column
print(f"Loaded {len(df)} compounds")

# 2. Feature engineering
feature_eng = FeatureEngineering()
features_list = []

for i, row in df.iterrows():
    smiles = row['smiles']
    ecfp4 = feature_eng.compute_ecfp4(smiles)
    maccs = feature_eng.compute_maccs(smiles)
    rdkit = feature_eng.compute_rdkit_descriptors(smiles)
    logp, qed, sas = feature_eng.compute_logp_qed_sas(smiles)
    features = np.hstack([ecfp4, maccs, rdkit, logp, qed, sas])
    features_list.append(features)

X = np.array(features_list, dtype=np.float32)
print(f"Feature matrix shape: {X.shape}")

# 3. Predict all endpoints with XGBoost
endpoints = ['NR-AR', 'NR-AhR', 'SR-ARE', 'SR-MMP', 'SR-p53']
for endpoint in endpoints:
    with open(f'data/models/xgboost_{endpoint}.pkl', 'rb') as f:
        model = pickle.load(f)
    
    probs = model.predict_proba(X)[:, 1]
    df[f'{endpoint}_prob'] = probs
    print(f"✅ Predicted {endpoint}")

# 4. Save results
df.to_csv('results_with_predictions.csv', index=False)
print(f"\n✅ Saved results to: results_with_predictions.csv")
print("\nFirst 5 rows:")
print(df.head())
```

---

## 📁 File Structure

```
codecure/
├── test_model_simple.py          ← Run this for comprehensive guide
├── data/
│   ├── models/
│   │   ├── xgboost_NR-AR.pkl
│   │   ├── xgboost_SR-MMP.pkl
│   │   ├── lightgbm_NR-AR.pkl
│   │   ├── dmpnn_NR-AR.pkl
│   │   ├── chemberta_NR-AR.pkl
│   │   └── ... (48 models total: 12 endpoints × 4 models)
│   └── processed/
│       ├── metrics_phase3_tox21_30epochs.csv    ← Model metrics
│       └── metrics_phase3_250k_30epochs.csv
└── src/
    └── features.py              ← Feature engineering functions
```

---

## 🔍 Understanding Features (2247D)

| Component | Dimensions | Description |
|-----------|-----------|-------------|
| ECFP4 | 2048 | Extended Connectivity Fingerprints (circular bits) |
| MACCS | 167 | MACCS keys (structural keys) |
| RDKit | 29 | Molecular descriptors |
| LogP | 1 | Lipophilicity |
| QED | 1 | Drug-likeness score |
| SAS | 1 | Synthetic accessibility score |
| **TOTAL** | **2247** | Combined feature vector |

---

## 📊 Interpreting Results

| Probability | Level | Risk | Action |
|------------|-------|------|--------|
| > 0.75 | 🔴 HIGHLY TOXIC | EXTREME | ❌ REJECT |
| 0.50 - 0.75 | 🟠 TOXIC | HIGH | ⚠️ REVIEW |
| 0.25 - 0.50 | 🟡 MODERATE | MEDIUM | 🔍 ANALYZE |
| < 0.25 | 🟢 LOW | LOW | ✅ SAFE |

---

## ✅ Model Metrics Available

Each model provides 8 metrics:
1. **AUC** - Discrimination ability (0-1, higher better)
2. **Accuracy** - Correct predictions (%)
3. **F1-Score** - Precision-Recall balance
4. **Recall/Sensitivity** - True Positive Rate
5. **Precision** - Positive Predictive Value
6. **Specificity** - True Negative Rate
7. **MCC** - Matthews Correlation Coefficient
8. **Confusion Matrix** - TP, FP, TN, FN counts

View metrics:
```python
import pandas as pd
metrics = pd.read_csv('data/processed/metrics_phase3_tox21_30epochs.csv')
print(metrics)
```

---

## 🎯 Common Testing Scenarios

### Scenario 1: "Is this compound safe?"
→ Use **Quick Test 3**: Predict across all endpoints, average probabilities
→ If all < 0.25 → **SAFE**

### Scenario 2: "Which model is best for endpoint X?"
→ Use **Quick Test 4**: Compare all models for that endpoint
→ Check metrics: `data/processed/metrics_*.csv`

### Scenario 3: "Predict on my compound list"
→ Use **Quick Test 5**: Load CSV, batch predict, export results

### Scenario 4: "Quick test of one compound"
→ Use **Quick Test 1**: Simple, single prediction

### Scenario 5: "Compare methods for my compounds"
→ Run each model type separately, compare probabilities

---

## 🐛 Troubleshooting

**Issue**: `FileNotFoundError: data/models/...`
- Solution: Make sure models exist in `data/models/`
- Check: `ls data/models/`

**Issue**: `ImportError: cannot import name FeatureEngineering`
- Solution: Add path: `sys.path.insert(0, 'src')`
- Check: `python -c "from src.features import FeatureEngineering; print('OK')"`

**Issue**: Feature shape mismatch
- Solution: Ensure all features are concatenated correctly
- Check: `features.shape` should be `(1, 2247)`

**Issue**: Probability outside [0, 1]
- Solution: Use `.predict_proba()` not `.predict()`
- Correct: `model.predict_proba(X)[:, 1]`

---

## 📞 Running Tests

```bash
# Run comprehensive guide
python test_model_simple.py

# Quick test of feature engineering
python -c "from src.features import FeatureEngineering; print('OK')"

# View model metrics
cat data/processed/metrics_phase3_tox21_30epochs.csv

# Generate comparison report
python generate_comparison_report.py
```

---

## 📌 Key Takeaways

✅ **Input**: SMILES string (chemical structure notation)  
✅ **Processing**: Feature engineering → 2247D vector  
✅ **Models**: 12 endpoints × 4 models = 48 predictions available  
✅ **Output**: Probability [0, 1] + 4-level toxicity classification  
✅ **Metrics**: 8 evaluation metrics per model for validation  

---

## 🚀 Next Steps

1. **Test Quick Examples** - Run Quick Test 1-5 above
2. **Prepare Your Data** - Create CSV with SMILES
3. **Batch Predict** - Use Quick Test 5 workflow
4. **Evaluate Results** - Compare models, analyze compounds
5. **Deploy** - Integrate into pipeline or API

---

**Generated**: March 27, 2026  
**Model Training**: 30 epochs on TOX21 + 250K ZINC compounds  
**Last Updated**: After comprehensive retraining session
