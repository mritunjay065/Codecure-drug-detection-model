#!/usr/bin/env python
"""
EXECUTABLE MODEL TEST - Copy and run the examples below
Real working examples you can copy-paste and run immediately
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

print("""

╔════════════════════════════════════════════════════════════════════════════════╗
║                   ✅ COPY-PASTE TEST EXAMPLES                                 ║
║                 (These are ready to use immediately)                           ║
╚════════════════════════════════════════════════════════════════════════════════╝

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXAMPLE 1: Test Feature Engineering (✅ Quick & Simple)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

COPY THIS & RUN:
""")

test1 = """
from src.features import FeatureEngineering
import numpy as np

# Initialize
fe = FeatureEngineering()

# Test with Aspirin
smiles = 'CC(=O)Oc1ccccc1C(=O)O'
print(f"Testing: {smiles}\\n")

# Compute features
print("Computing features...")
ecfp4 = fe.compute_ecfp4(smiles)
maccs = fe.compute_maccs(smiles)
rdkit = fe.compute_rdkit_descriptors(smiles)
logp, qed, sas = fe.compute_logp_qed_sas(smiles)

if ecfp4 is not None and maccs is not None:
    # Combine
    features = np.hstack([ecfp4, maccs, rdkit, [logp], [qed], [sas]])
    print(f"✅ Feature vector created!")
    print(f"   Shape: {features.shape}")
    print(f"   ECFP4: {ecfp4.shape}")
    print(f"   MACCS: {maccs.shape}")
    print(f"   RDKit: {rdkit.shape}")
    print(f"   Properties: LogP={logp:.2f}, QED={qed:.2f}, SAS={sas:.2f}")
else:
    print("⚠️ Feature computation failed")
"""
print(test1)

print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXAMPLE 2: Single Prediction with Trained Model (✅ Core Functionality)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

COPY THIS & RUN:
""")

test2 = """
import numpy as np
from pathlib import Path
from src.features import FeatureEngineering

# Setup
fe = FeatureEngineering()
smiles = 'CC(=O)Oc1ccccc1C(=O)O'  # Aspirin
endpoint = 'NR-AR'

# Choose model backend: 'lightgbm' (recommended) or 'xgboost'
model_type = 'lightgbm'

# Create features
ecfp4 = fe.compute_ecfp4(smiles)
maccs = fe.compute_maccs(smiles)
rdkit = fe.compute_rdkit_descriptors(smiles)
logp, qed, sas = fe.compute_logp_qed_sas(smiles)
features = np.hstack([ecfp4, maccs, rdkit, [logp], [qed], [sas]]).reshape(1, -1).astype(np.float32)

print(f"Compound: {smiles}")
print(f"Feature shape: {features.shape}\\n")

def load_model(model_type: str, endpoint: str):
    if model_type == 'lightgbm':
        import lightgbm as lgb
        model_path = Path('models/lightgbm') / f"{endpoint}.txt"
        return lgb.Booster(model_file=str(model_path)), model_path
    if model_type == 'xgboost':
        import xgboost as xgb
        model_path = Path('models/xgboost') / f"{endpoint}.json"
        booster = xgb.Booster()
        booster.load_model(str(model_path))
        return booster, model_path
    raise ValueError(f"Unknown model_type: {model_type}")

try:
    model, model_path = load_model(model_type, endpoint)
except Exception as e:
    print(f"⚠️  Could not load {model_type} model for {endpoint}: {type(e).__name__}: {e}")
    print("   Available models:")
    print("   - models/lightgbm/*.txt")
    print("   - models/xgboost/*.json")
else:
    if model_type == 'lightgbm':
        prob = float(model.predict(features)[0])
    else:
        import xgboost as xgb
        prob = float(model.predict(xgb.DMatrix(features))[0])

    print(f"Loaded model: {model_path}")
    print(f"{endpoint} Prediction Results:")
    print(f"  Probability: {prob:.4f}")

    if prob > 0.75:
        print(f"  Risk Level: 🔴 HIGHLY TOXIC - EXTREME RISK")
    elif prob > 0.50:
        print(f"  Risk Level: 🟠 TOXIC - HIGH RISK")
    elif prob > 0.25:
        print(f"  Risk Level: 🟡 MODERATE - MEDIUM RISK")
    else:
        print(f"  Risk Level: 🟢 LOW - LOW RISK")
"""
print(test2)

print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXAMPLE 3: Batch Predictions (Multiple Compounds) - ✅ Real Use Case
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

COPY THIS & RUN:
""")

test3 = """
import numpy as np
import pandas as pd
from pathlib import Path
from src.features import FeatureEngineering
import lightgbm as lgb

# Sample compounds
compounds = {
    'Aspirin': 'CC(=O)Oc1ccccc1C(=O)O',
    'Ibuprofen': 'CC(C)Cc1ccc(cc1)C(C)C(=O)O',
    'Caffeine': 'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',
}

print("Processing compounds...\\n")

# Feature engineering
fe = FeatureEngineering()
features_list = []
valid_compounds = []

for name, smiles in compounds.items():
    ecfp4 = fe.compute_ecfp4(smiles)
    maccs = fe.compute_maccs(smiles)
    
    if ecfp4 is not None and maccs is not None:
        rdkit = fe.compute_rdkit_descriptors(smiles)
        logp, qed, sas = fe.compute_logp_qed_sas(smiles)
        features = np.hstack([ecfp4, maccs, rdkit, [logp], [qed], [sas]])
        features_list.append(features)
        valid_compounds.append(name)
        print(f"✅ {name}")
    else:
        print(f"❌ {name} (skipped)")

X = np.array(features_list, dtype=np.float32)

# Batch prediction
endpoint = 'SR-MMP'
model_path = Path('models/lightgbm') / f"{endpoint}.txt"
if model_path.exists():
    model = lgb.Booster(model_file=str(model_path))
    probs = model.predict(X)
    
    # Display results
    print(f"\\n{'='*60}")
    print(f"SR-MMP Toxicity Predictions")
    print(f"{'='*60}")
    for name, prob in zip(valid_compounds, probs):
        if prob > 0.75:
            risk = "🔴 HIGHLY TOXIC"
        elif prob > 0.50:
            risk = "🟠 TOXIC"
        elif prob > 0.25:
            risk = "🟡 MODERATE"
        else:
            risk = "🟢 LOW"
        print(f"{name:15} {prob:.4f}  {risk}")
else:
    print(f"⚠️  Model not found at {model_path}")
"""
print(test3)

print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXAMPLE 4: Test All Endpoints for One Compound - ✅ Comprehensive Analysis
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

COPY THIS & RUN:
""")

test4 = """
import numpy as np
import pandas as pd
from pathlib import Path
from src.features import FeatureEngineering

# Setup
fe = FeatureEngineering()
smiles = 'CC(=O)Oc1ccccc1C(=O)O'  # Aspirin
endpoints = ['NR-AR', 'NR-AhR', 'SR-ARE', 'SR-MMP', 'SR-p53']

# Choose model backend: 'lightgbm' (recommended) or 'xgboost'
model_type = 'lightgbm'

print(f"Compound: {smiles}\\n")
print("Computing features once...")

# Compute features (reuse for all endpoints)
ecfp4 = fe.compute_ecfp4(smiles)
maccs = fe.compute_maccs(smiles)
rdkit = fe.compute_rdkit_descriptors(smiles)
logp, qed, sas = fe.compute_logp_qed_sas(smiles)
features = np.hstack([ecfp4, maccs, rdkit, [logp], [qed], [sas]]).reshape(1, -1).astype(np.float32)

# Predict for each endpoint
results = []
for endpoint in endpoints:
    if model_type == 'lightgbm':
        model_path = Path('models/lightgbm') / f"{endpoint}.txt"
        if not model_path.exists():
            continue
        import lightgbm as lgb
        model = lgb.Booster(model_file=str(model_path))
        prob = float(model.predict(features)[0])
    else:
        model_path = Path('models/xgboost') / f"{endpoint}.json"
        if not model_path.exists():
            continue
        import xgboost as xgb
        booster = xgb.Booster()
        booster.load_model(str(model_path))
        prob = float(booster.predict(xgb.DMatrix(features))[0])

        results.append({
            'endpoint': endpoint,
            'prob': prob,
            'risk': '🔴' if prob > 0.75 else '🟠' if prob > 0.5 else '🟡' if prob > 0.25 else '🟢'
        })

# Display
print(f"\\n{'='*50}")
print(f"Results for All Endpoints")
print(f"{'='*50}")
for r in results:
    print(f"{r['endpoint']:15} {r['prob']:.4f}  {r['risk']}")

# Summary
if results:
    avg_prob = np.mean([r['prob'] for r in results])
    print(f"\\nAverage Toxicity: {avg_prob:.4f}")
    if avg_prob < 0.25:
        print("→ Overall: 🟢 SAFE COMPOUND")
    elif avg_prob < 0.50:
        print("→ Overall: 🟡 MODERATE RISK")
    elif avg_prob < 0.75:
        print("→ Overall: 🟠 HIGH RISK")
    else:
        print("→ Overall: 🔴 HIGHLY RISKY")
else:
    print("⚠️  No models found")
"""
print(test4)

print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXAMPLE 5: Compare All Models for One Endpoint - ✅ Model Comparison
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

COPY THIS & RUN:
""")

test5 = """
import numpy as np
from pathlib import Path
from src.features import FeatureEngineering

# Setup
fe = FeatureEngineering()
smiles = 'CC(=O)Oc1ccccc1C(=O)O'  # Aspirin
endpoint = 'SR-MMP'
models = ['xgboost', 'lightgbm']

print(f"Compound: {smiles}")
print(f"Endpoint: {endpoint}\\n")

# Feature engineering
ecfp4 = fe.compute_ecfp4(smiles)
maccs = fe.compute_maccs(smiles)
rdkit = fe.compute_rdkit_descriptors(smiles)
logp, qed, sas = fe.compute_logp_qed_sas(smiles)
features = np.hstack([ecfp4, maccs, rdkit, [logp], [qed], [sas]]).reshape(1, -1).astype(np.float32)

# Test all models
print(f"{'='*50}")
print(f"Model Comparison Results")
print(f"{'='*50}")

results = []
for model_type in models:
    try:
        if model_type == 'lightgbm':
            import lightgbm as lgb
            model_path = Path('models/lightgbm') / f"{endpoint}.txt"
            model = lgb.Booster(model_file=str(model_path))
            prob = float(model.predict(features)[0])
        else:
            import xgboost as xgb
            model_path = Path('models/xgboost') / f"{endpoint}.json"
            booster = xgb.Booster()
            booster.load_model(str(model_path))
            prob = float(booster.predict(xgb.DMatrix(features))[0])
        results.append({'model': model_type.upper(), 'prob': prob})
        print(f"✅ {model_type.upper():15} {prob:.4f}")
    except Exception as e:
        print(f"❌ {model_type.upper():15} Error: {type(e).__name__}: {e}")

# Support: show which models agree
if len(results) > 1:
    print(f"\\nModel Consensus:")
    probs = [r['prob'] for r in results]
    std = np.std(probs)
    mean_prob = np.mean(probs)
    print(f"  Mean: {mean_prob:.4f}")
    print(f"  Std Dev: {std:.4f}")
    if std < 0.1:
        print(f"  ✅ High agreement between models")
    else:
        print(f"  ⚠️  High variability between models")
"""
print(test5)

print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXAMPLE 6: Load CSV and Predict - ✅ Production Workflow
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SETUP: First create sample_compounds.csv with:
  compound_id,smiles
  1,CC(=O)Oc1ccccc1C(=O)O
  2,CC(C)Cc1ccc(cc1)C(C)C(=O)O
  3,CC(=O)Nc1ccc(O)cc1

COPY THIS & RUN:
""")

test6 = """
import pandas as pd
import numpy as np
from pathlib import Path
from src.features import FeatureEngineering
import lightgbm as lgb

# Load compounds
csv_file = 'sample_compounds.csv'
if Path(csv_file).exists():
    df = pd.read_csv(csv_file)
    print(f"Loaded {len(df)} compounds from {csv_file}\\n")
    
    # Feature engineering
    fe = FeatureEngineering()
    features_list = []
    valid_indices = []
    
    for idx, row in df.iterrows():
        smiles = row['smiles']
        ecfp4 = fe.compute_ecfp4(smiles)
        maccs = fe.compute_maccs(smiles)
        
        if ecfp4 is not None and maccs is not None:
            rdkit = fe.compute_rdkit_descriptors(smiles)
            logp, qed, sas = fe.compute_logp_qed_sas(smiles)
            features = np.hstack([ecfp4, maccs, rdkit, [logp], [qed], [sas]])
            features_list.append(features)
            valid_indices.append(idx)
    
    X = np.array(features_list, dtype=np.float32)
    print(f"Extracted features for {len(X)} valid compounds\\n")
    
    # Predict
    endpoints_to_predict = ['NR-AR', 'SR-MMP', 'SR-p53']
    model_type = 'lightgbm'
    
    for endpoint in endpoints_to_predict:
        if model_type == 'lightgbm':
            model_path = Path('models/lightgbm') / f"{endpoint}.txt"
            if not model_path.exists():
                continue
            model = lgb.Booster(model_file=str(model_path))
            probs = model.predict(X)
        else:
            model_path = Path('models/xgboost') / f"{endpoint}.json"
            if not model_path.exists():
                continue
            import xgboost as xgb
            booster = xgb.Booster()
            booster.load_model(str(model_path))
            probs = booster.predict(xgb.DMatrix(X))
        df.loc[valid_indices, f'{endpoint}_prob'] = probs
        print(f"✅ Predicted {endpoint} ({model_type})")
    
    # Save
    output_file = 'results_with_predictions.csv'
    df.to_csv(output_file, index=False)
    print(f"\\n✅ Saved to: {output_file}")
    print(f"\\nPreview:")
    print(df.head())
else:
    print(f"Create {csv_file} first with compound_id,smiles columns")
"""
print(test6)

print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
     
📌 QUICK REFERENCE

✅ Feature Dimensions: 2247 (ECFP4:2048 + MACCS:167 + RDKit:29 + Properties:3)
✅ Available Endpoints: 12 (NR-AR, NR-AhR, NR-AR-LBD, NR-ER, NR-ER-LBD, NR-PPAR-gamma, 
                            SR-ARE, SR-ATAD5, SR-HSE, SR-MMP, SR-p53, NR-Aromatase)
✅ Available Models: 4 (xgboost, lightgbm, dmpnn, chemberta)
✅ Total Models: 48 (12 endpoints × 4 models)

✅ Probability Interpretation:
   • > 0.75  = 🔴 HIGHLY TOXIC
   • 0.50-0.75 = 🟠 TOXIC
   • 0.25-0.50 = 🟡 MODERATE  
   • < 0.25  = 🟢 LOW (SAFE)

📂 Training Data:
   • TOX21: 7,831 compounds
   • 250K ZINC: Random drug compounds
   • Epochs: 30
   • Metrics: 8 per model (AUC, Accuracy, F1, Recall, Precision, Specificity, Sensitivity, MCC)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📞 NEXT STEPS:
1. Copy one of the examples above
2. Paste into Python/Jupyter
3. Run it
4. See results immediately

Need help? Check TESTING_QUICKSTART.md for detailed explanations

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")
