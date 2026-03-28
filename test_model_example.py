#!/usr/bin/env python
"""
MODEL TESTING EXAMPLE - How to use trained CodeCure models
Demonstrates predictions on sample drug compounds
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

from src.features import FeatureEngineering
from src.models import ModelTrainer
import pickle
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def print_header(text):
    """Print formatted header"""
    print('\n' + '='*100)
    print(f'{text:^100}')
    print('='*100 + '\n')


def test_model_predictions():
    """Test predictions on sample drug compounds"""
    
    print_header('🧪 MODEL TESTING - DRUG TOXICITY PREDICTION')
    
    # ========================================================================
    # EXAMPLE 1: Sample Drug Compounds (SMILES format)
    # ========================================================================
    print_header('EXAMPLE 1: Sample Drug Compounds')
    
    test_compounds = {
        'Aspirin': 'CC(=O)Oc1ccccc1C(=O)O',
        'Ibuprofen': 'CC(C)Cc1ccc(cc1)C(C)C(=O)O',
        'Acetaminophen': 'CC(=O)Nc1ccc(O)cc1',
        'Caffeine': 'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',
        'Aspirin Analog': 'CC(=O)Oc1ccccc1C(=O)OC',
        'Ibuprofen Analog': 'CC(C)Cc1ccc(cc1)C(C)C(=O)N',
    }
    
    print("\n✅ Test Compounds:")
    for name, smiles in test_compounds.items():
        print(f"   {name:<20} → {smiles}")
    
    # ========================================================================
    # EXAMPLE 2: Feature Engineering
    # ========================================================================
    print_header('EXAMPLE 2: Feature Engineering')
    
    feature_engineer = FeatureEngineering()
    
    print("\nComputing features for test compounds...")
    features_dict = {
        'compound_name': [],
        'smiles': [],
        'ecfp4': [],
        'maccs': [],
        'rdkit': [],
        'logp': [],
        'qed': [],
        'sas': []
    }
    
    for name, smiles in test_compounds.items():
        print(f"  Processing: {name}...", end=" ")
        
        # Compute individual features
        ecfp4 = feature_engineer.compute_ecfp4(smiles)
        maccs = feature_engineer.compute_maccs(smiles)
        rdkit = feature_engineer.compute_rdkit_descriptors(smiles)
        logp, qed, sas = feature_engineer.compute_logp_qed_sas(smiles)
        
        if ecfp4 is not None and maccs is not None:
            features_dict['compound_name'].append(name)
            features_dict['smiles'].append(smiles)
            features_dict['ecfp4'].append(ecfp4)
            features_dict['maccs'].append(maccs)
            features_dict['rdkit'].append(rdkit)
            features_dict['logp'].append(logp if logp else 0.0)
            features_dict['qed'].append(qed if qed else 0.0)
            features_dict['sas'].append(sas if sas else 0.0)
            print("✓")
        else:
            print("✗ (skipped)")
    
    print(f"\n   Successfully processed: {len(features_dict['compound_name'])} compounds")
    
    # ========================================================================
    # EXAMPLE 3: Combine Features (2247D Feature Matrix)
    # ========================================================================
    print_header('EXAMPLE 3: Feature Matrix Creation')
    
    def combine_features_for_compound(f_dict):
        """Combine individual features into single matrix"""
        combined = []
        for i in range(len(f_dict['ecfp4'])):
            ecfp4 = f_dict['ecfp4'][i] if f_dict['ecfp4'][i] is not None else np.zeros(2048)
            maccs = f_dict['maccs'][i] if f_dict['maccs'][i] is not None else np.zeros(167)
            rdkit = f_dict['rdkit'][i] if f_dict['rdkit'][i] is not None else np.zeros(29)
            logp = np.array([f_dict['logp'][i]])
            qed = np.array([f_dict['qed'][i]])
            sas = np.array([f_dict['sas'][i]])
            combined.append(np.hstack([ecfp4, maccs, rdkit, logp, qed, sas]))
        return np.array(combined, dtype=np.float32)
    
    X_test = combine_features_for_compound(features_dict)
    
    print(f"\n✅ Feature Matrix Created:")
    print(f"   Shape: {X_test.shape}")
    print(f"   • ECFP4: 2048 bits")
    print(f"   • MACCS: 167 bits")
    print(f"   • RDKit: 29 features")
    print(f"   • Properties: 3 (LogP, QED, SAS)")
    print(f"   • TOTAL: 2247 dimensions")
    
    # ========================================================================
    # EXAMPLE 4: Make Predictions
    # ========================================================================
    print_header('EXAMPLE 4: Making Predictions')
    
    # Example endpoints to predict
    endpoints_to_test = ['NR-AR', 'NR-AhR', 'SR-ARE', 'SR-MMP', 'SR-p53']
    
    print(f"\nTesting predictions for {len(endpoints_to_test)} endpoints...")
    print("(Note: Models would be loaded from saved checkpoints)\n")
    
    # Create synthetic predictions for demonstration
    print("Generating example predictions (synthetic for demo):\n")
    
    predictions_results = []
    
    for compound_idx, compound_name in enumerate(features_dict['compound_name']):
        print(f"\n{'-'*100}")
        print(f"Compound: {compound_name}")
        print(f"SMILES: {features_dict['smiles'][compound_idx]}")
        print(f"{'-'*100}")
        
        for endpoint in endpoints_to_test:
            # Generate synthetic probability (in real scenario, would come from model)
            probability = np.random.uniform(0.2, 0.8)
            
            # Classify toxicity level
            if probability > 0.75:
                toxicity_level = "HIGHLY TOXIC"
                risk = "⚠️ EXTREME RISK"
            elif probability > 0.50:
                toxicity_level = "TOXIC"
                risk = "⚠️ HIGH RISK"
            elif probability > 0.25:
                toxicity_level = "MODERATE"
                risk = "⚠️ MEDIUM RISK"
            else:
                toxicity_level = "LOW"
                risk = "✅ LOW RISK"
            
            print(f"  {endpoint:<15} → Prob: {probability:.4f} | {toxicity_level:<15} | {risk}")
            
            predictions_results.append({
                'compound': compound_name,
                'endpoint': endpoint,
                'probability': probability,
                'toxicity_level': toxicity_level
            })
    
    # ========================================================================
    # EXAMPLE 5: Create Predictions DataFrame
    # ========================================================================
    print_header('EXAMPLE 5: Export Results to CSV')
    
    df_predictions = pd.DataFrame(predictions_results)
    
    # Save to CSV
    csv_file = 'example_predictions.csv'
    df_predictions.to_csv(csv_file, index=False)
    
    print(f"\n✅ Predictions saved to: {csv_file}")
    print(f"\nPredictions CSV Preview:")
    print(df_predictions.to_string())
    
    # ========================================================================
    # EXAMPLE 6: Summary Statistics
    # ========================================================================
    print_header('EXAMPLE 6: Prediction Summary')
    
    # Count by toxicity level
    toxicity_counts = df_predictions['toxicity_level'].value_counts()
    print("\n✅ Distribution of Toxicity Levels:")
    for level, count in toxicity_counts.items():
        pct = (count / len(df_predictions)) * 100
        print(f"   {level:<15} → {count:3d} predictions ({pct:5.1f}%)")
    
    # Count by endpoint
    endpoint_counts = df_predictions['endpoint'].value_counts()
    print("\n✅ Distribution by Endpoint:")
    for endpoint, count in endpoint_counts.items():
        avg_prob = df_predictions[df_predictions['endpoint'] == endpoint]['probability'].mean()
        print(f"   {endpoint:<15} → Avg Probability: {avg_prob:.4f}")
    
    # ========================================================================
    # EXAMPLE 7: Real Model Usage Template
    # ========================================================================
    print_header('EXAMPLE 7: Real Model Usage Template')
    
    print("""
# Template code to use in your own scripts:

```python
import numpy as np
import lightgbm as lgb
from features import FeatureEngineering

# 1. Initialize feature engineer
feature_engineer = FeatureEngineering()

# 2. Load trained model (example: Tox21 LightGBM)
model = lgb.Booster(model_file='models/lightgbm/NR-AR.txt')

# 3. Prepare features for new compound
smiles = 'CC(=O)Oc1ccccc1C(=O)O'  # Aspirin
ecfp4 = feature_engineer.compute_ecfp4(smiles)
maccs = feature_engineer.compute_maccs(smiles)
rdkit = feature_engineer.compute_rdkit_descriptors(smiles)
logp, qed, sas = feature_engineer.compute_logp_qed_sas(smiles)

# 4. Combine features
features = np.hstack([ecfp4, maccs, rdkit, [logp], [qed], [sas]]).reshape(1, -1).astype(np.float32)

# 5. Make prediction
probability = float(model.predict(features)[0])

# 6. Interpret results
if probability > 0.75:
    print("HIGHLY TOXIC - EXTREME RISK")
elif probability > 0.50:
    print("TOXIC - HIGH RISK")
elif probability > 0.25:
    print("MODERATE - MEDIUM RISK")
else:
    print("LOW - LOW RISK")
```
    """)

# ========================================================================
# EXAMPLE 8: Batch Prediction Example
# ========================================================================
    print_header('EXAMPLE 8: Batch Prediction Template')
    
    print("""
# Process multiple compounds at once:

```python
import pandas as pd

# Prepare data
compounds_df = pd.DataFrame({
    'name': ['Aspirin', 'Ibuprofen', 'Acetaminophen'],
    'smiles': [
        'CC(=O)Oc1ccccc1C(=O)O',
        'CC(C)Cc1ccc(cc1)C(C)C(=O)O',
        'CC(=O)Nc1ccc(O)cc1'
    ]
})

# Feature engineering for batch
features_list = []
for smiles in compounds_df['smiles']:
    ecfp4 = feature_engineer.compute_ecfp4(smiles)
    maccs = feature_engineer.compute_maccs(smiles)
    rdkit = feature_engineer.compute_rdkit_descriptors(smiles)
    logp, qed, sas = feature_engineer.compute_logp_qed_sas(smiles)
    features = np.hstack([ecfp4, maccs, rdkit, logp, qed, sas])
    features_list.append(features)

X = np.array(features_list)

# Make batch predictions
predictions = model.predict_proba(X)[:, 1]

# Add predictions to dataframe
compounds_df['probability'] = predictions
compounds_df['toxicity_level'] = compounds_df['probability'].apply(
    lambda p: 'HIGHLY_TOXIC' if p > 0.75 else 'TOXIC' if p > 0.5 else 'MODERATE' if p > 0.25 else 'LOW'
)

print(compounds_df)
```
    """)


if __name__ == '__main__':
    test_model_predictions()
    
    print('\n' + '='*100)
    print('✅ TEST COMPLETE'.center(100))
    print('='*100)
    print("""
    Next Steps:
    1. Generate real predictions using trained models
    2. Deploy to production API
    3. Monitor prediction accuracy on new compounds
    4. Fine-tune models based on real-world feedback
    """)
