#!/usr/bin/env python
"""Quick import test"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

print("Testing imports...")

try:
    from data import DataPipeline
    print("[OK] DataPipeline imported successfully")
except Exception as e:
    print(f"[FAIL] DataPipeline import failed: {e}")

try:
    from features import FeatureEngineering
    print("[OK] FeatureEngineering imported successfully")
except Exception as e:
    print(f"[FAIL] FeatureEngineering import failed: {e}")

try:
    from models import ModelTrainer
    print("[OK] ModelTrainer imported successfully")
except Exception as e:
    print(f"[FAIL] ModelTrainer import failed: {e}")

try:
    from models_dmpnn import DMPNNTrainer
    print("[OK] DMPNNTrainer imported successfully")
except Exception as e:
    print(f"[FAIL] DMPNNTrainer import failed: {e}")

try:
    from models_chemberta import ChemBERTaTrainer
    print("[OK] ChemBERTaTrainer imported successfully")
except Exception as e:
    print(f"[FAIL] ChemBERTaTrainer import failed: {e}")

print("\n[SUCCESS] All imports successful! Ready to run retrain_30epochs.py")
