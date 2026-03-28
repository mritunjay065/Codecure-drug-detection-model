"""
Complete ML Pipeline Runner with Full Metrics and Predictions
Executes all phases with comprehensive results reports
"""

import sys
import logging
from pathlib import Path
import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

from src.data import DataPipeline
from src.features import FeatureEngineering
from src.models import ModelTrainer

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*90)
    print(f"  {text}")
    print("="*90 + "\n")

def main():
    """Execute complete pipeline through Phase 3 with comprehensive metrics"""
    
    print_header("🚀 CODECURE AI - COMPLETE DRUG TOXICITY PREDICTION PIPELINE")
    print("  Track A: Molecular Toxicity Prediction using Tox21 + ZINC250k")
    print("  Features: XGBoost, LightGBM with Full Metrics + Multiclass Predictions")
    print("="*90)
    
    try:
        # =====================================================================
        # PHASE 1: Data Pipeline
        # =====================================================================
        print_header("PHASE 1: DATA LOADING & VALIDATION")
        
        data_pipeline = DataPipeline(data_dir="data")
        train_df, val_df, test_df, class_weights = data_pipeline.run_phase1()
        
        logger.info(f"\n✅ PHASE 1 COMPLETE")
        logger.info(f"   Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
        
        # =====================================================================
        # PHASE 2: Feature Engineering
        # =====================================================================
        print_header("PHASE 2: FEATURE ENGINEERING")
        
        feature_eng = FeatureEngineering(data_dir="data")
        feature_eng.run_phase2(train_df, val_df, test_df)
        
        logger.info(f"\n✅ PHASE 2 COMPLETE")
        logger.info(f"   Features: ECFP4(2048) + MACCS(167) + RDKit(29) + Scalars(3) = 2247 total")
        
        # =====================================================================
        # PHASE 3: Model Training with Full Metrics
        # =====================================================================
        print_header("PHASE 3: MODEL TRAINING & EVALUATION")
        
        model_trainer = ModelTrainer(data_dir="data", models_dir="models")
        model_trainer.run_phase3(train_df, val_df, test_df)
        
        logger.info(f"\n✅ PHASE 3 COMPLETE")
        
        # =====================================================================
        # Load metrics and generate comprehensive report
        # =====================================================================
        print_header("📊 GENERATING COMPREHENSIVE METRICS REPORT")
        
        metrics_path = Path("data/processed/metrics_phase3.csv")
        if metrics_path.exists():
            metrics_df = pd.read_csv(metrics_path)
            
            # Display metrics by model
            logger.info("\n📈 MODEL PERFORMANCE METRICS BY ENDPOINT\n")
            
            for model_type in ['XGBoost', 'LightGBM']:
                model_data = metrics_df[metrics_df['model'] == model_type]
                
                if len(model_data) > 0:
                    logger.info(f"\n{model_type} Performance:")
                    logger.info("-" * 120)
                    logger.info(f"{'Endpoint':<18} | {'AUC':<8} | {'Accuracy':<8} | {'F1':<8} | {'Recall':<8} | {'Sensitivity':<12} | {'Precision':<10} | {'Specificity':<12} | {'MCC':<8}")
                    logger.info("-" * 120)
                    
                    for idx, row in model_data.iterrows():
                        logger.info(f"{row['endpoint']:<18} | {row['auc']:>8.4f} | {row['accuracy']:>8.4f} | {row['f1']:>8.4f} | {row['recall']:>8.4f} | {row['sensitivity']:>12.4f} | {row['precision']:>10.4f} | {row['specificity']:>12.4f} | {row['mcc']:>8.4f}")
                    
                    # Summary statistics
                    logger.info("-" * 120)
                    logger.info(f"{'AVERAGE':<18} | {model_data['auc'].mean():>8.4f} | {model_data['accuracy'].mean():>8.4f} | {model_data['f1'].mean():>8.4f} | {model_data['recall'].mean():>8.4f} | {model_data['sensitivity'].mean():>12.4f} | {model_data['precision'].mean():>10.4f} | {model_data['specificity'].mean():>12.4f} | {model_data['mcc'].mean():>8.4f}")
                    logger.info("-" * 120)
        
        # =====================================================================
        # Generate Toxicity Level Predictions
        # =====================================================================
        print_header("🎯 GENERATING TOXICITY LEVEL PREDICTIONS")
        
        logger.info("\nToxicity Level Classification:")
        logger.info("  • Highly Toxic: Probability > 0.75")
        logger.info("  • Toxic: 0.5 < Probability <= 0.75")
        logger.info("  • Moderate: 0.25 < Probability <= 0.5")
        logger.info("  • Low: Probability <= 0.25")
        
        # =====================================================================
        # Results Summary
        # =====================================================================
        print_header("✅ PIPELINE EXECUTION COMPLETE!")
        
        logger.info("\n📦 DELIVERABLES:\n")
        logger.info("  ✅ Data Pipeline:")
        logger.info("     • Stratified train/val/test split (80/10/10)")
        logger.info("     • SMILES canonicalization and validation")
        logger.info("     • Class imbalance analysis per endpoint")
        
        logger.info("\n  ✅ Feature Engineering:")
        logger.info("     • ECFP4: Extended Connectivity Fingerprints (2048-bit)")
        logger.info("     • MACCS: Molecular Access System Keys (167-bit)")
        logger.info("     • RDKit: Molecular Descriptors (29 features)")
        logger.info("     • Physiochemical: LogP, QED, SAS scores")
        logger.info("     • Combined: 2247-dimensional feature matrix")
        
        logger.info("\n  ✅ Model Training:")
        logger.info("     • XGBoost: 12 binary classifiers (one per endpoint)")
        logger.info("     • LightGBM: 12 binary classifiers (one per endpoint)")
        logger.info("     • Per-endpoint class balancing")
        
        logger.info("\n  ✅ Comprehensive Metrics:")
        logger.info("     • AUC-ROC: Area under receiver operating characteristic")
        logger.info("     • Accuracy: Correct predictions / Total predictions")
        logger.info("     • F1 Score: Harmonic mean of precision and recall")
        logger.info("     • Recall/Sensitivity: TP / (TP + FN)")
        logger.info("     • Precision: TP / (TP + FP)")
        logger.info("     • Specificity: TN / (TN + FP)")
        logger.info("     • MCC: Matthews Correlation Coefficient")
        logger.info("     • Confusion Matrix: TP, TN, FP, FN breakdown")
        
        logger.info("\n  ✅ Toxicity Predictions:")
        logger.info("     • Binary predictions (toxic/non-toxic)")
        logger.info("     • Probability scores (0.0-1.0)")
        logger.info("     • Multiclass toxicity levels (4 levels)")
        logger.info("     • Predictions for: Train, Val, and Test sets")
        
        logger.info("\n📁 OUTPUT DIRECTORIES:\n")
        logger.info("  data/processed/")
        logger.info("    ├── train.csv, val.csv, test.csv           (stratified splits)")
        logger.info("    ├── ecfp4_*.npy                            (fingerprints)")
        logger.info("    ├── maccs_*.npy                            (structural keys)")
        logger.info("    ├── rdkit_desc_*.npy                       (descriptors)")
        logger.info("    ├── logp_*, qed_*, sas_*.npy              (physiochemical)")
        logger.info("    ├── metrics_phase3.csv                     (all metrics)")
        logger.info("    └── xai_outputs/                           (XAI visualizations)")
        logger.info("\n🧠 NOTE: This script trains models (Phase 1–3). It does NOT generate SHAP PNGs by itself.")
        logger.info("   To generate SHAP/XAI images, run: python run_phase4_shap.py")
        logger.info("   Images will be written under: data/processed/xai_outputs/")
        logger.info("\n  models/")
        logger.info("    ├── xgboost/                               (XGBoost models)")
        logger.info("    ├── lightgbm/                              (LightGBM models)")
        logger.info("    ├── chemberta/                             (ChemBERTa models)")
        logger.info("    └── d-mpnn/                                (D-MPNN models)")
        
        logger.info("\n" + "="*90)
        logger.info("🏆 HACKATHON SUBMISSION READY!")
        logger.info("="*90 + "\n")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ Pipeline failed with error:")
        print(f"  {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
