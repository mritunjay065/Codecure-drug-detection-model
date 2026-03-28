"""
Run Phase 2: Feature Engineering
"""
import sys
import os
import warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

warnings.filterwarnings("ignore", category=DeprecationWarning)

import pandas as pd
from features import FeatureEngineering

if __name__ == "__main__":
    # Load data from Phase 1
    train = pd.read_csv("data/processed/train.csv")
    val = pd.read_csv("data/processed/val.csv")
    test = pd.read_csv("data/processed/test.csv")
    
    print("=" * 70)
    print("Starting Phase 2: Feature Engineering")
    print("=" * 70)
    
    # Run Phase 2
    feature_eng = FeatureEngineering("data")
    feature_eng.run_phase2(train, val, test)
    
    print("\n" + "=" * 70)
    print("✅ PHASE 2 COMPLETE - Features ready for model training")
    print("=" * 70)
    print("Output features:")
    print("  • ECFP4 (2048-bit) fingerprints")
    print("  • MACCS (167-bit) keys")
    print("  • RDKit 2D descriptors (~29-dim)")
    print("  • logP, QED, SAS properties")
    print("  • Graph data for GNN models")
