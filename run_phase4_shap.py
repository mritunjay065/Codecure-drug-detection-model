"""
Runner Script: SHAP Analysis (Phase 4 - Advanced XAI)
Generates SHAP explanations for trained models
"""

import sys
from pathlib import Path
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.xai_advanced import AdvancedXAI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    logger.info("\n" + "="*80)
    logger.info("PHASE 4 - ADVANCED XAI: SHAP ANALYSIS")
    logger.info("="*80)
    
    try:
        xai = AdvancedXAI()
        
        # Run SHAP analysis for all endpoints (LightGBM best performer)
        logger.info("\nRunning SHAP analysis for all endpoints...")
        xai.run_all_shap_analysis("lightgbm")
        
        logger.info("\n" + "="*80)
        logger.info("✅ SHAP ANALYSIS COMPLETE")
        logger.info("="*80)
        logger.info("\nGenerated SHAP plots location: data/processed/xai_outputs/")
        logger.info("  • shap_summary_<ENDPOINT>_lightgbm.png (global feature importance)")
        logger.info("  • shap_descriptors_<ENDPOINT>_lightgbm.png (RDKit descriptors + logP/QED/SAS)")
        logger.info("\nWhat SHAP explains:")
        logger.info("  • Feature importance: Which molecular features drive predictions")
        logger.info("  • Force plots: How features push probability toward toxic/safe")
        logger.info("  • Summary plots: Global feature importance across all predictions")
        
    except Exception as e:
        logger.error(f"Error running SHAP analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
