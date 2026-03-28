"""
Runner Script: D-MPNN Training (Phase 3B)
Graph Neural Network toxicity prediction using ChemProp
"""

import sys
from pathlib import Path
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.models_dmpnn import run_phase3b_dmpnn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    logger.info("\n" + "="*80)
    logger.info("PHASE 3B - D-MPNN (DIRECTED MESSAGE PASSING NEURAL NETWORK)")
    logger.info("="*80)
    
    try:
        run_phase3b_dmpnn()
        
        logger.info("\n" + "="*80)
        logger.info("✅ D-MPNN TRAINING COMPLETE")
        logger.info("="*80)
        logger.info("\nD-MPNN Advantages:")
        logger.info("  • Graph neural networks understand molecular topology")
        logger.info("  • Message passing captures bond and atom relationships")
        logger.info("  • Typically achieves AUC 0.85-0.93+ per endpoint")
        logger.info("  • Better for detecting complex toxicophores")
        
        logger.info("\nNext steps for production:")
        logger.info("1. Install full ChemProp: pip install git+https://github.com/chemprop/chemprop.git")
        logger.info("2. Use CLI for full training: chemprop_train --data_path train.csv")
        logger.info("3. Deploy on GPU for faster inference")
        
    except Exception as e:
        logger.error(f"Error training D-MPNN: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
