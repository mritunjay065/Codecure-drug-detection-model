#!/usr/bin/env python
"""
QUICK RETRAIN SCRIPT - 30 Epochs on Both Datasets
Simplified execution for retraining with feature engineering and fine-tuning
"""

import sys
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def print_banner(text):
    """Print styled banner"""
    banner = f"\n{'='*100}\n{'':^100}\n{text:^100}\n{'':^100}\n{'='*100}\n"
    print(banner)


def main():
    """Execute complete retraining pipeline"""
    
    print_banner('🚀 COMPLETE RETRAINING PIPELINE - 30 EPOCHS')
    
    print("""
    This script will:
    ✅ Load TOX21 and 250K datasets
    ✅ Perform comprehensive feature engineering (ECFP4, MACCS, RDKit, Scalars)
    ✅ Train 4 model types with 30 epochs:
       • XGBoost (Classical Tree-based)
       • LightGBM (Gradient Boosting)
       • D-MPNN (Graph Neural Networks)
       • ChemBERTa (Transformer-based Fine-tuning)
    ✅ Calculate 8 metrics per model: AUC, Accuracy, F1, Recall, Sensitivity, Precision, Specificity, MCC
    ✅ Support 12 toxicity prediction endpoints
    ✅ Generate multiclass toxicity levels (4 classes)
    ✅ Save detailed metrics for both datasets
    
    Estimated Time: 
    ⏱️  TOX21: 15-20 minutes
    ⏱️  250K: 30-45 minutes
    ⏱️  Total: 45-65 minutes
    
    """)
    
    print_banner('STARTING RETRAINING')
    
    # Execute with explicit epoch setting
    import subprocess
    result = subprocess.run(
        ['python', 'retrain_30epochs.py'],
        capture_output=False,
        cwd=Path(__file__).parent
    )
    
    if result.returncode == 0:
        print_banner('✅ RETRAINING COMPLETED SUCCESSFULLY')
        print("""
        📊 RESULTS SAVED:
        ────────────────────────────────────────────────────────────
        • data/processed/metrics_phase3_tox21_30epochs.csv
        • data/processed/metrics_phase3_250k_30epochs.csv
        
        📈 TO VIEW RESULTS:
        ────────────────────────────────────────────────────────────
        python generate_comparison_report.py
        
        🔥 NEXT STEPS:
        ────────────────────────────────────────────────────────────
        1. Compare metrics between TOX21 and 250K datasets
        2. Generate SHAP explainability for best models
        3. Deploy to production
        """)
    else:
        print_banner('❌ RETRAINING FAILED')
        logger.error("Retraining script exited with error code: " + str(result.returncode))
        sys.exit(1)


if __name__ == '__main__':
    main()
