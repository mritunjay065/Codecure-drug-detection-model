"""
Step 4: ZINC250K XGBoost Training
Train separate XGBoost models for each property (logP, qed, SAS)
Completely independent from Tox21 pipeline
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
import pickle

warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data"
ZINC_DIR = DATA_DIR / "zinc250k"
PROCESSED_DIR = ZINC_DIR / "processed"
MODELS_DIR = REPO_DIR / "models" / "zinc250k_xgboost"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def load_features(split_name, feature_type='ecfp4'):
    """Load pre-computed features"""
    if feature_type == 'ecfp4':
        fp_path = PROCESSED_DIR / f"ecfp4_{split_name}.npy"
        return np.load(fp_path, allow_pickle=True)
    elif feature_type == 'maccs':
        fp_path = PROCESSED_DIR / f"maccs_{split_name}.npy"
        return np.load(fp_path, allow_pickle=True)
    elif feature_type == 'rdkit':
        desc_path = PROCESSED_DIR / f"rdkit_desc_{split_name}.csv"
        df = pd.read_csv(desc_path)
        return df.values.astype(np.float32)

def combine_features(split_name):
    """Combine ECFP4 + MACCS + RDKit features"""
    logger.info(f"Loading features for {split_name}...")
    
    ecfp4 = load_features(split_name, 'ecfp4').astype(np.float32)
    maccs = load_features(split_name, 'maccs').astype(np.float32)
    rdkit = load_features(split_name, 'rdkit')
    
    X = np.hstack([ecfp4, maccs, rdkit])
    logger.info(f"Combined feature matrix shape: {X.shape}")
    
    return X

def load_targets(split_name):
    """Load target values"""
    csv_path = PROCESSED_DIR / f"{split_name}.csv"
    df = pd.read_csv(csv_path)
    return {
        'logP': df['logP'].values,
        'qed': df['qed'].values,
        'SAS': df['SAS'].values
    }

def train_xgboost_model(X_train, y_train, X_val, y_val, property_name):
    """Train XGBoost model for a specific property"""
    logger.info(f"\nTraining XGBoost for {property_name}...")
    
    # Faster XGBoost parameters with histogram-based training
    params = {
        'objective': 'reg:squarederror',
        'tree_method': 'hist',  # Histogram-based faster training
        'max_depth': 5,  # Shallower trees, faster training
        'learning_rate': 0.05,  # Smaller learning rate
        'subsample': 0.7,
        'colsample_bytree': 0.5,  # Reduce features per tree
        'reg_alpha': 0.5,
        'reg_lambda': 0.5,
        'n_jobs': -1,
        'gpu_id': 0,  # Use GPU if available
    }
    
    # Convert to DMatrix with GPU memory optimization
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    
    # Train with early stopping
    evals = [(dtrain, 'train'), (dval, 'eval')]
    evals_result = {}
    
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=300,  # Reduced from 500
        evals=evals,
        evals_result=evals_result,
        early_stopping_rounds=30,  # Reduced from 50
        verbose_eval=30
    )
    
    return model, evals_result

def evaluate_model(model, X_test, y_test, property_name):
    """Evaluate model on test set"""
    dtest = xgb.DMatrix(X_test)
    y_pred = model.predict(dtest)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    logger.info(f"\n{property_name} - Test Performance:")
    logger.info(f"  RMSE: {rmse:.4f}")
    logger.info(f"  MAE:  {mae:.4f}")
    logger.info(f"  R²:   {r2:.4f}")
    
    return {
        'property': property_name,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'predictions': y_pred
    }

def main():
    """Train XGBoost models for ZINC250K"""
    logger.info("\n" + "="*80)
    logger.info("ZINC250K XGBOOST TRAINING")
    logger.info("="*80)
    
    # Load features
    logger.info("\nLoading combined features (ECFP4 + MACCS + RDKit)...")
    X_train = combine_features('train')
    X_val = combine_features('val')
    X_test = combine_features('test')
    
    # Load targets
    logger.info("Loading target values...")
    y_train = load_targets('train')
    y_val = load_targets('val')
    y_test = load_targets('test')
    
    # Train models for each property
    results = {}
    models = {}
    
    for prop in ['logP', 'qed', 'SAS']:
        logger.info(f"\n{'='*80}")
        logger.info(f"Training XGBoost for {prop}")
        logger.info(f"{'='*80}")
        
        # Train
        model, evals_result = train_xgboost_model(
            X_train, y_train[prop],
            X_val, y_val[prop],
            prop
        )
        
        # Evaluate
        eval_result = evaluate_model(model, X_test, y_test[prop], prop)
        results[prop] = eval_result
        models[prop] = model
        
        # Save model
        model_path = MODELS_DIR / f"{prop}_xgboost.json"
        model.save_model(str(model_path))
        logger.info(f"✓ Model saved: {model_path}")
    
    # Summary
    logger.info("\n" + "="*80)
    logger.info("XGBOOST TRAINING SUMMARY")
    logger.info("="*80 + "\n")
    
    summary_df = pd.DataFrame([
        {
            'Property': results[prop]['property'],
            'RMSE': results[prop]['rmse'],
            'MAE': results[prop]['mae'],
            'R²': results[prop]['r2']
        }
        for prop in ['logP', 'qed', 'SAS']
    ])
    
    logger.info(summary_df.to_string(index=False))
    
    # Save summary
    summary_path = MODELS_DIR / "xgboost_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info(f"\n✓ Summary saved: {summary_path}")
    
    logger.info("\n" + "="*80)
    logger.info("✓ ZINC250K XGBOOST TRAINING COMPLETE")
    logger.info("="*80)

if __name__ == "__main__":
    main()
