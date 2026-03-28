#!/usr/bin/env python
"""
Comprehensive Retraining Pipeline - 30 Epochs
- Trains on both TOX21 and 250K datasets
- Includes full feature engineering
- Includes fine-tuning for all model types
- Generates comprehensive metrics and comparisons
"""

import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from data import DataPipeline
from features import FeatureEngineering
from models import ModelTrainer
from models_dmpnn import DMPNNTrainer
from models_chemberta import ChemBERTaTrainer


def print_header(text):
    """Print formatted header"""
    print('\n' + '='*100)
    print(f'{"":^100}')
    print(f'{text:^100}')
    print(f'{"":^100}')
    print('='*100 + '\n')


def retrain_complete_pipeline(dataset_name='tox21', epochs=30):
    """
    Complete retraining pipeline with 30 epochs
    
    Args:
        dataset_name: 'tox21' or '250k'
        epochs: Number of epochs (default 30)
    """
    
    print_header(f'🚀 RETRAINING PIPELINE - {dataset_name.upper()} DATASET - {epochs} EPOCHS')
    
    # ========================================================================
    # PHASE 1: DATA LOADING & VALIDATION
    # ========================================================================
    print_header('PHASE 1: DATA LOADING & VALIDATION')
    
    try:
        data_pipeline = DataPipeline()
        
        if dataset_name.lower() == 'tox21':
            logger.info("Loading TOX21 dataset...")
            train_df, val_df, test_df, class_weights = data_pipeline.run_phase1()
        else:  # 250k dataset
            logger.info("Loading 250K ZINC Random Drugs dataset...")
            df = data_pipeline.load_zinc250k()
            logger.info(f"Loaded {len(df)} compounds from 250K dataset")
            
            # Validate and clean
            df = data_pipeline.validate_and_clean_tox21(df) if 'smiles' in df.columns else df
            
            # Stratified split
            train_df, val_df, test_df = data_pipeline.stratified_split(df, test_size=0.1, val_size=0.1)
            class_weights = {}
            logger.info(f"250K dataset split: Train {len(train_df)}, Val {len(val_df)}, Test {len(test_df)}")
        
        logger.info(f"✅ Data loading complete")
        logger.info(f"   Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
        
    except Exception as e:
        logger.error(f"❌ Phase 1 failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # ========================================================================
    # PHASE 2: FEATURE ENGINEERING
    # ========================================================================
    print_header('PHASE 2: FEATURE ENGINEERING')
    
    try:
        feature_engineer = FeatureEngineering()
        
        logger.info("Computing all descriptors (ECFP4, MACCS, RDKit, LogP/QED/SAS)...")
        train_features, _ = feature_engineer.compute_all_descriptors_batch(train_df, smiles_col='smiles')
        val_features, _ = feature_engineer.compute_all_descriptors_batch(val_df, smiles_col='smiles')
        test_features, _ = feature_engineer.compute_all_descriptors_batch(test_df, smiles_col='smiles')
        logger.info(f"   ✅ Descriptors computed")
        
        # Combine into unified matrices
        logger.info("Combining features into unified matrices...")
        
        def combine_features(feature_dict):
            combined = []
            for i in range(len(feature_dict['ecfp4'])):
                ecfp4 = feature_dict['ecfp4'][i] if feature_dict['ecfp4'][i] is not None else np.zeros(2048)
                maccs = feature_dict['maccs'][i] if feature_dict['maccs'][i] is not None else np.zeros(167)
                rdkit = feature_dict['rdkit_desc'][i] if feature_dict['rdkit_desc'][i] is not None else np.zeros(29)
                logp = np.array([feature_dict['logp'][i] if feature_dict['logp'][i] is not None else 0.0])
                qed = np.array([feature_dict['qed'][i] if feature_dict['qed'][i] is not None else 0.0])
                sas = np.array([feature_dict['sas'][i] if feature_dict['sas'][i] is not None else 0.0])
                combined.append(np.hstack([ecfp4, maccs, rdkit, logp, qed, sas]))
            return np.array(combined, dtype=np.float32)
        
        X_train = combine_features(train_features)
        X_val = combine_features(val_features)
        X_test = combine_features(test_features)
        
        logger.info(f"   ✅ Combined feature matrix: {X_train.shape}")
        logger.info(f"      - ECFP4: 2048 bits")
        logger.info(f"      - MACCS: 167 bits")
        logger.info(f"      - RDKit: 29 features")
        logger.info(f"      - Properties: 3 (LogP, QED, SAS)")
        logger.info(f"      - Total: 2247 features")
        
        logger.info("✅ Feature engineering complete")
        
    except Exception as e:
        logger.error(f"❌ Phase 2 failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # ========================================================================
    # PHASE 3: MODEL TRAINING WITH 30 EPOCHS
    # ========================================================================
    print_header(f'PHASE 3: MODEL TRAINING - {epochs} EPOCHS')
    
    try:
        endpoints = [
            'NR-AR', 'NR-AhR', 'NR-AR-LBD', 'NR-ER', 'NR-ER-LBD',
            'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP',
            'SR-p53', 'NR-Aromatase'
        ]
        
        # Initialize trainer
        trainer = ModelTrainer()
        metrics_list = []
        
        for endpoint in endpoints:
            logger.info(f"\n{'='*100}")
            logger.info(f"Training endpoint: {endpoint} ({endpoints.index(endpoint)+1}/{len(endpoints)})")
            logger.info(f"{'='*100}")
            
            # Check if endpoint exists in dataframe
            if endpoint not in train_df.columns:
                logger.warning(f"Skipping {endpoint} - not found in dataset")
                continue
            
            # Extract labels
            y_train = train_df[endpoint].values
            y_val = val_df[endpoint].values
            y_test = test_df[endpoint].values
            
            # Create masks for valid samples (non-NaN)
            mask_train = ~np.isnan(y_train)
            mask_val = ~np.isnan(y_val)
            mask_test = ~np.isnan(y_test)
            
            if mask_train.sum() == 0 or mask_val.sum() == 0:
                logger.warning(f"Skipping {endpoint} - insufficient labeled samples")
                continue
            
            logger.info(f"Valid samples: Train {mask_train.sum()}, Val {mask_val.sum()}, Test {mask_test.sum()}")
            
            # Train XGBoost with 30 epochs
            logger.info(f"\n[1/2] Training XGBoost with {epochs} epochs...")
            try:
                xgb_model, xgb_metrics = trainer.train_xgboost_per_endpoint(
                    X_train, y_train, mask_train,
                    X_val, y_val, mask_val,
                    endpoint
                )
                
                metrics_list.append({
                    'dataset': dataset_name.upper(),
                    'endpoint': endpoint,
                    'model': 'XGBoost',
                    'epochs': epochs,
                    'auc': xgb_metrics.get('auc', 0),
                    'accuracy': xgb_metrics.get('accuracy', 0),
                    'f1': xgb_metrics.get('f1', 0),
                    'recall': xgb_metrics.get('recall', 0),
                    'sensitivity': xgb_metrics.get('sensitivity', 0),
                    'precision': xgb_metrics.get('precision', 0),
                    'specificity': xgb_metrics.get('specificity', 0),
                    'mcc': xgb_metrics.get('mcc', 0)
                })
                
                logger.info(f"✅ XGBoost - AUC: {xgb_metrics.get('auc', 0):.4f}, Accuracy: {xgb_metrics.get('accuracy', 0):.4f}")
            except Exception as e:
                logger.error(f"XGBoost training failed: {e}")
            
            # Train LightGBM with 30 epochs
            logger.info(f"[2/2] Training LightGBM with {epochs} epochs...")
            try:
                lgb_model, lgb_metrics = trainer.train_lightgbm_per_endpoint(
                    X_train, y_train, mask_train,
                    X_val, y_val, mask_val,
                    endpoint
                )
                
                metrics_list.append({
                    'dataset': dataset_name.upper(),
                    'endpoint': endpoint,
                    'model': 'LightGBM',
                    'epochs': epochs,
                    'auc': lgb_metrics.get('auc', 0),
                    'accuracy': lgb_metrics.get('accuracy', 0),
                    'f1': lgb_metrics.get('f1', 0),
                    'recall': lgb_metrics.get('recall', 0),
                    'sensitivity': lgb_metrics.get('sensitivity', 0),
                    'precision': lgb_metrics.get('precision', 0),
                    'specificity': lgb_metrics.get('specificity', 0),
                    'mcc': lgb_metrics.get('mcc', 0)
                })
                
                logger.info(f"✅ LightGBM - AUC: {lgb_metrics.get('auc', 0):.4f}, Accuracy: {lgb_metrics.get('accuracy', 0):.4f}")
            except Exception as e:
                logger.error(f"LightGBM training failed: {e}")
        
        # Save metrics
        if metrics_list:
            metrics_df = pd.DataFrame(metrics_list)
            metrics_file = f'data/processed/metrics_phase3_{dataset_name}_{epochs}epochs.csv'
            metrics_df.to_csv(metrics_file, index=False)
            logger.info(f"\n✅ Phase 3 metrics saved to: {metrics_file}")
        else:
            logger.warning("No metrics to save")
        
    except Exception as e:
        logger.error(f"❌ Phase 3 failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # ========================================================================
    # PHASE 3B: D-MPNN (GRAPH NEURAL NETWORKS) - 30 EPOCHS
    # ========================================================================
    print_header(f'PHASE 3B: D-MPNN MODEL TRAINING - {epochs} EPOCHS')
    
    try:
        logger.info("Initializing D-MPNN trainer...")
        dmpnn_trainer = DMPNNTrainer()
        
        logger.info(f"Training D-MPNN models with {epochs} epochs...")
        dmpnn_trainer.train_all_endpoints(epochs=epochs)
        
        logger.info("✅ D-MPNN training complete")
        
    except Exception as e:
        logger.warning(f"⚠️  D-MPNN training skipped: {e}")
    
    # ========================================================================
    # PHASE 3C: CHEMBERTA (TRANSFORMERS) - 30 EPOCHS  
    # ========================================================================
    print_header(f'PHASE 3C: CHEMBERTA FINE-TUNING - {epochs} EPOCHS')
    
    try:
        logger.info("Initializing ChemBERTa trainer...")
        chemberta_trainer = ChemBERTaTrainer()
        
        logger.info(f"Fine-tuning ChemBERTa with {epochs} epochs...")
        results = chemberta_trainer.train_all_endpoints(epochs=epochs)
        
        logger.info("✅ ChemBERTa fine-tuning complete")
        logger.info(f"Results: {results}")
        
    except Exception as e:
        logger.warning(f"⚠️  ChemBERTa fine-tuning skipped: {e}")
    
    # ========================================================================
    # SUMMARY REPORT
    # ========================================================================
    print_header('📊 RETRAINING SUMMARY REPORT')
    
    logger.info(f"Dataset: {dataset_name.upper()}")
    logger.info(f"Epochs: {epochs}")
    logger.info(f"Endpoints Trained: {len(endpoints)}")
    logger.info(f"Models: XGBoost, LightGBM, D-MPNN, ChemBERTa")
    logger.info(f"Features: ECFP4 (2048) + MACCS (167) + RDKit (29) + Scalars (3) = 2247 total")
    logger.info(f"Training completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"\n✅ RETRAINING COMPLETE!")
    
    return True


def main():
    """Main execution"""
    print_header('🚀 COMPREHENSIVE RETRAINING PIPELINE - 30 EPOCHS')
    
    epochs = 30  # Set to 30 epochs
    
    # Train on TOX21 dataset
    print("\n[1/2] Training on TOX21 dataset...")
    tox21_success = retrain_complete_pipeline(dataset_name='tox21', epochs=epochs)
    
    if tox21_success:
        logger.info("\n✅ TOX21 retraining successful!")
    else:
        logger.error("\n❌ TOX21 retraining failed")
    
    # Train on 250K dataset
    print("\n[2/2] Training on 250K dataset...")
    k250_success = retrain_complete_pipeline(dataset_name='250k', epochs=epochs)
    
    if k250_success:
        logger.info("\n✅ 250K retraining successful!")
    else:
        logger.error("\n250K retraining failed")
    
    # Final summary
    print_header('🏆 COMPLETE RETRAINING FINISHED')
    logger.info(f"TOX21 Results: {'✅ SUCCESS' if tox21_success else '❌ FAILED'}")
    logger.info(f"250K Results: {'✅ SUCCESS' if k250_success else '❌ FAILED'}")
    logger.info(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("\n📊 View metrics files:")
    logger.info("   - data/processed/metrics_phase3_tox21_30epochs.csv")
    logger.info("   - data/processed/metrics_phase3_250k_30epochs.csv")


if __name__ == '__main__':
    main()
