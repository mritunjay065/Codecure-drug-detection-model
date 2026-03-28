"""
Run Phase 3: Model Training
"""
import sys
import os
import warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

warnings.filterwarnings("ignore", category=DeprecationWarning)

import pandas as pd
from models import ModelTrainer

if __name__ == "__main__":
    # Load data from Phase 1
    train = pd.read_csv("data/processed/train.csv")
    val = pd.read_csv("data/processed/val.csv")
    test = pd.read_csv("data/processed/test.csv")
    
    print("=" * 70)
    print("Starting Phase 3: Model Training")
    print("=" * 70)
    
    # Run Phase 3
    model_trainer = ModelTrainer("data", "models")
    model_trainer.run_phase3(train, val, test)
    
    print("\n" + "=" * 70)
    print("✅ PHASE 3 COMPLETE - Models trained and ready")
    print("=" * 70)
    print("Models saved:")
    print("  • XGBoost models (per endpoint): models/xgboost/")
    print("  • LightGBM models (per endpoint): models/lightgbm/")
    print("  • Performance metrics: data/processed/metrics_phase3.csv")
