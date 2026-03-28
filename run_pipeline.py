"""
Main Pipeline Runner
Executes all 4 phases: Data → Features → Models → XAI
"""

import sys
import logging
from pathlib import Path
import warnings

# Fix Windows console encoding for Unicode 
if sys.stdout.encoding != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

from src.data import DataPipeline
from src.features import FeatureEngineering
from src.models import ModelTrainer
from src.xai import XAIExplainer

def main():
    """Execute complete pipeline through Phase 4"""
    
    print("\n" + "=" * 80)
    print("CODECURE AI HACKATHON - TRACK A: DRUG TOXICITY PREDICTION")
    print("=" * 80)
    print("\nProject: Toxicity prediction using Tox21 and ZINC250k datasets")
    print("Architecture: Data → Features → Models (XGBoost+D-MPNN) → XAI (5-layer)")
    print("=" * 80 + "\n")
    
    try:
        # =====================================================================
        # PHASE 1: Data Pipeline
        # =====================================================================
        print("\n🔵 STARTING PHASE 1: Setup and Data Pipeline\n")
        
        data_pipeline = DataPipeline(data_dir="data")
        train_df, val_df, test_df, class_weights = data_pipeline.run_phase1()
        
        print(f"\n✓ Phase 1 Complete")
        print(f"  Train size: {len(train_df)}")
        print(f"  Val size: {len(val_df)}")
        print(f"  Test size: {len(test_df)}")
        
        # =====================================================================
        # PHASE 2: Feature Engineering
        # =====================================================================
        print("\n🔵 STARTING PHASE 2: Feature Engineering\n")
        
        feature_eng = FeatureEngineering(data_dir="data")
        feature_eng.run_phase2(train_df, val_df, test_df)
        
        print(f"\n✓ Phase 2 Complete")
        print(f"  Features computed and saved")
        
        # =====================================================================
        # PHASE 3: Model Training
        # =====================================================================
        print("\n🔵 STARTING PHASE 3: Model Training\n")
        
        model_trainer = ModelTrainer(data_dir="data", models_dir="models")
        model_trainer.run_phase3(train_df, val_df, test_df)
        
        print(f"\n✓ Phase 3 Complete")
        print(f"  Models trained and saved")
        
        # =====================================================================
        # PHASE 4: Explainable AI
        # =====================================================================
        print("\n🔵 STARTING PHASE 4: Explainable AI\n")
        
        xai_explainer = XAIExplainer(data_dir="data", models_dir="models")
        xai_explainer.run_phase4(train_df, val_df, test_df)
        
        print(f"\n✓ Phase 4 Complete")
        print(f"  XAI analyses completed")
        
        # =====================================================================
        # COMPLETION
        # =====================================================================
        print("\n" + "=" * 80)
        print("✅ ALL PHASES COMPLETE!")
        print("=" * 80)
        
        print("\n📊 Project Deliverables:")
        print("  ✓ Data pipeline (stratified splits, validation)")
        print("  ✓ Feature engineering (ECFP4, MACCS, RDKit descriptors)")
        print("  ✓ Models trained (XGBoost, LightGBM per endpoint)")
        print("  ✓ XAI layer (Importance, Alerts, Similarity)")
        
        print("\n📁 Output Directories:")
        print("  • data/processed/  → Processed datasets and features")
        print("  • models/          → Trained model checkpoints")
        print("  • models/xgboost/  → XGBoost models")
        print("  • models/lightgbm/ → LightGBM models")
        print("  • data/processed/xai_outputs/ → XAI visualizations")
        
        print("\n" + "=" * 80 + "\n")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ Pipeline failed with error:")
        print(f"  {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
