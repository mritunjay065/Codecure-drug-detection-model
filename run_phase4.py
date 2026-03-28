"""
Run Phase 4: Explainable AI
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import pandas as pd
from xai import XAIExplainer

if __name__ == "__main__":
    # Load data from Phase 1
    train = pd.read_csv("data/processed/train.csv")
    val = pd.read_csv("data/processed/val.csv")
    test = pd.read_csv("data/processed/test.csv")
    
    print("=" * 70)
    print("Starting Phase 4: Explainable AI")
    print("=" * 70)
    
    # Run Phase 4
    xai_explainer = XAIExplainer("data", "models")
    xai_explainer.run_phase4(train, val, test)
    
    print("\n" + "=" * 70)
    print("✅ PHASE 4 COMPLETE - XAI analysis complete")
    print("=" * 70)
    print("XAI outputs:")
    print("  • Structural alerts (PAINS, Brenk filters)")
    print("  • Feature importance plots")
    print("  • Molecule visualizations")
    print("  • Similarity analysis")
    print("  • XAI summary: data/processed/xai_outputs/xai_summary.json")
