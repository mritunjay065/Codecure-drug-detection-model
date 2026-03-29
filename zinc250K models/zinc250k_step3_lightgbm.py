"""
Step 3: ZINC250K LightGBM Training
Train LightGBM models for logP, qed, and SAS prediction (separate from Tox21)
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pickle

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data"
ZINC_DIR = DATA_DIR / "zinc250k"
PROCESSED_DIR = ZINC_DIR / "processed"
MODEL_DIR = REPO_DIR / "models" / "zinc250k_lightgbm"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# LightGBM hyperparameters for regression
LGBM_PARAMS = {
    'objective': 'regression',
    'metric': 'rmse',
    'learning_rate': 0.05,
    'num_leaves': 100,
    'max_depth': 8,
    'min_data_in_leaf': 20,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'num_threads': -1,
    'verbose': -1
}

def load_features(split_name):
    """Load all features for a split"""
    logger.info(f"Loading features for {split_name} split...")
    
    # Load fingerprints and descriptors
    ecfp4 = np.load(PROCESSED_DIR / f"ecfp4_{split_name}.npy")
    maccs = np.load(PROCESSED_DIR / f"maccs_{split_name}.npy")
    rdkit_desc = pd.read_csv(PROCESSED_DIR / f"rdkit_desc_{split_name}.csv")
    
    # Combine all features
    X = np.hstack([ecfp4, maccs, rdkit_desc.values])
    
    # Load targets from original CSV
    df = pd.read_csv(PROCESSED_DIR / f"{split_name}.csv")
    
    logger.info(f"Features shape: {X.shape}")
    logger.info(f"Samples: {len(df)}")
    
    return X, df[['logP', 'qed', 'SAS']].values, df

def train_lgbm_model(target_name, X_train, y_train, X_val, y_val):
    """Train a single LightGBM model"""
    logger.info(f"\nTraining LightGBM for {target_name}...")
    
    # Create LightGBM datasets
    train_data = lgb.Dataset(X_train, label=y_train, feature_name=[f'f{i}' for i in range(X_train.shape[1])])
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    # Train model with early stopping
    model = lgb.train(
        LGBM_PARAMS,
        train_data,
        num_boost_round=500,
        valid_sets=[val_data],
        valid_names=['val'],
        callbacks=[
            lgb.log_evaluation(50),
            lgb.early_stopping(50)
        ]
    )
    
    return model

def evaluate_model(model, X_test, y_test, target_name):
    """Evaluate model performance"""
    y_pred = model.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    logger.info(f"\n{target_name} Model Performance:")
    logger.info(f"  RMSE: {rmse:.4f}")
    logger.info(f"  MAE:  {mae:.4f}")
    logger.info(f"  R²:   {r2:.4f}")
    
    return {
        'target': target_name,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mse': mse
    }

def main():
    """Main LightGBM training pipeline"""
    logger.info("\n" + "="*80)
    logger.info("ZINC250K LIGHTGBM TRAINING")
    logger.info("="*80)
    
    # Load data
    logger.info("\nLoading all splits...")
    X_train, y_train_targets, _ = load_features('train')
    X_val, y_val_targets, _ = load_features('val')
    X_test, y_test_targets, _ = load_features('test')
    
    target_names = ['logP', 'qed', 'SAS']
    results = []
    
    # Train model for each target
    for target_idx, target_name in enumerate(target_names):
        logger.info(f"\n{'='*80}")
        logger.info(f"TARGET: {target_name}")
        logger.info(f"{'='*80}")
        
        # Extract target variable
        y_train = y_train_targets[:, target_idx]
        y_val = y_val_targets[:, target_idx]
        y_test = y_test_targets[:, target_idx]
        
        logger.info(f"Train distribution: mean={y_train.mean():.4f}, std={y_train.std():.4f}")
        logger.info(f"Val distribution:   mean={y_val.mean():.4f}, std={y_val.std():.4f}")
        logger.info(f"Test distribution:  mean={y_test.mean():.4f}, std={y_test.std():.4f}")
        
        # Train model
        model = train_lgbm_model(target_name, X_train, y_train, X_val, y_val)
        
        # Evaluate
        test_results = evaluate_model(model, X_test, y_test, target_name)
        results.append(test_results)
        
        # Save model
        model_path = MODEL_DIR / f"{target_name}_model.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        logger.info(f"✓ Model saved: {model_path.name}")
        
        # Save feature importance
        importance_df = pd.DataFrame({
            'feature_index': range(len(model.feature_importance())),
            'importance': model.feature_importance()
        }).sort_values('importance', ascending=False).head(20)
        
        importance_path = MODEL_DIR / f"{target_name}_importance.csv"
        importance_df.to_csv(importance_path, index=False)
        logger.info(f"✓ Feature importance saved: {importance_path.name}")
    
    # Summary
    logger.info("\n" + "="*80)
    logger.info("TRAINING SUMMARY")
    logger.info("="*80 + "\n")
    
    results_df = pd.DataFrame(results)
    logger.info(results_df.to_string(index=False))
    
    # Save summary
    summary_path = MODEL_DIR / "training_summary.csv"
    results_df.to_csv(summary_path, index=False)
    logger.info(f"\n✓ Summary saved: {summary_path.name}")
    
    logger.info("\n" + "="*80)
    logger.info("✓ ZINC250K LIGHTGBM TRAINING COMPLETE")
    logger.info("="*80)

if __name__ == "__main__":
    main()
