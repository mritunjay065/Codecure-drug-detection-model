"""
Test script - Run Phase 1 with actual Tox21 data
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 70)
print("PHASE 1 TEST: Data Loading and Validation")
print("=" * 70)

# Check if datasets exist
data_dir = Path("data")
tox21_path = data_dir / "tox21.csv"
zinc_path = data_dir / "250k_rndm_zinc_drugs_clean_3.csv"

print("\n[1/5] Checking datasets...")
if tox21_path.exists():
    print(f"✓ Tox21 found: {tox21_path}")
else:
    print(f"✗ Tox21 NOT found: {tox21_path}")

if zinc_path.exists():
    print(f"✓ ZINC250k found: {zinc_path}")
else:
    print(f"✗ ZINC250k NOT found: {zinc_path}")

# Load Tox21 dataset
print("\n[2/5] Loading Tox21...")
try:
    tox21_df = pd.read_csv(tox21_path)
    print(f"✓ Loaded Tox21: {tox21_df.shape}")
    print(f"  Columns: {list(tox21_df.columns[:5])}...")
    print(f"  First SMILES: {tox21_df.iloc[0, 0][:50]}..." if len(str(tox21_df.iloc[0, 0])) > 50 else f"  First SMILES: {tox21_df.iloc[0, 0]}")
except Exception as e:
    print(f"✗ Error loading Tox21: {e}")
    sys.exit(1)

# Load ZINC250k dataset
print("\n[3/5] Loading ZINC250k...")
try:
    zinc_df = pd.read_csv(zinc_path)
    print(f"✓ Loaded ZINC250k: {zinc_df.shape}")
    print(f"  Columns: {list(zinc_df.columns[:5])}...")
except Exception as e:
    print(f"✗ Error loading ZINC250k: {e}")

# Test SMILES canonicalization
print("\n[4/5] Testing SMILES canonicalization...")
try:
    from rdkit import Chem
    
    test_smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O",  # Ibuprofen
    ]
    
    print("  Test SMILES:")
    for smi in test_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            canonical = Chem.MolToSmiles(mol)
            print(f"    ✓ {smi[:30]}... -> {canonical[:30]}...")
        else:
            print(f"    ✗ Failed: {smi[:30]}...")
    
    # Test with actual data
    valid_count = 0
    invalid_count = 0
    
    print("\n  Testing first 100 compounds from Tox21...")
    smiles_col = [col for col in tox21_df.columns if col.lower() in ['smiles', 'smi']][0]
    
    for idx, smi in enumerate(tox21_df[smiles_col].head(100)):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            valid_count += 1
        else:
            invalid_count += 1
    
    print(f"  ✓ Valid: {valid_count}/100")
    print(f"  ✗ Invalid: {invalid_count}/100")
    
except ImportError:
    print("✗ RDKit not available")
except Exception as e:
    print(f"✗ Error: {e}")

# Analyze class distribution
print("\n[5/5] Analyzing class distribution (first 3 endpoints)...")
try:
    endpoint_cols = [col for col in tox21_df.columns 
                    if col not in ['smiles', 'SMILES', 'Smiles', 'id', 'ID']]
    
    print(f"  Found {len(endpoint_cols)} toxicity endpoints")
    
    for endpoint in endpoint_cols[:3]:
        valid = tox21_df[endpoint].notna().sum()
        toxic = (tox21_df[endpoint] == 1).sum()
        ratio = toxic / valid if valid > 0 else 0
        print(f"    {endpoint:20s} | Valid: {valid:5d} | Toxic: {toxic:4d} | Ratio: {ratio:.3f}")
        
except Exception as e:
    print(f"✗ Error: {e}")

print("\n" + "=" * 70)
print("✅ PHASE 1 TEST COMPLETE")
print("=" * 70)
print("\nNext steps:")
print("1. Run full Phase 1: python run_pipeline.py")
print("2. Outputs will be saved to: data/processed/")
print("")
