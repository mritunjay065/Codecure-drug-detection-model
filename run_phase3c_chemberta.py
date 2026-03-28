"""
Runner Script: ChemBERTa Fine-Tuning (Phase 3C)
Transformer-based toxicity prediction with pre-trained ChemBERTa
"""

import sys
from pathlib import Path
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.models_chemberta import run_phase3c_chemberta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    logger.info("\n" + "="*80)
    logger.info("PHASE 3C - ChemBERTa FINE-TUNING")
    logger.info("="*80)
    
    try:
        run_phase3c_chemberta()
        
        logger.info("\n" + "="*80)
        logger.info("✅ ChemBERTa FINE-TUNING COMPLETE")
        logger.info("="*80)
        logger.info("\nChemBERTa Advantages:")
        logger.info("  • Pre-trained on 77M chemical compounds")
        logger.info("  • Learns rich chemical representations from SMILES")
        logger.info("  • Transfer learning with minimal fine-tuning epochs")
        logger.info("  • Typically achieves AUC 0.82-0.95 per endpoint")
        logger.info("  • Excellent for out-of-distribution detection")
        
        logger.info("\nNext steps for production:")
        logger.info("1. Fine-tune with more epochs (10-20) for better convergence")
        logger.info("2. Use GPU acceleration (100x faster)")
        logger.info("3. Ensemble with XGBoost, LightGBM, and D-MPNN")
        logger.info("4. Deploy as REST API for real-time predictions")
        
    except Exception as e:
        logger.error(f"Error fine-tuning ChemBERTa: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
