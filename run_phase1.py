"""
Run Phase 1: Data Pipeline
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data import DataPipeline

if __name__ == "__main__":
    pipeline = DataPipeline("data")
    train, val, test, class_weights = pipeline.run_phase1()
    
    print("\n" + "=" * 70)
    print("✅ PHASE 1 COMPLETE - Data ready for feature engineering")
    print("=" * 70)
    print(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    print(f"Output directory: data/processed/")
