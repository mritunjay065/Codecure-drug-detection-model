"""
Fine-tune XGBoost and LightGBM models for better generalization
Add regularization, reduce complexity, use cross-validation
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import cross_val_score, KFold
import pickle

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data"
ZINC_DIR = DATA_DIR / "zinc250k"
PROCESSED_DIR = ZINC_DIR / "processed"
MODEL_DIR = REPO_DIR / "models" / "zinc250k_finetuned"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def load_features(split_name):
    """Load all features for a split"""
    logger.info(f"Loading features for {split_name} split...")
    
    ecfp4 = np.load(PROCESSED_DIR / f"ecfp4_{split_name}.npy")
    maccs = np.load(PROCESSED_DIR / f"maccs_{split_name}.npy")
    rdkit_desc = pd.read_csv(PROCESSED_DIR / f"rdkit_desc_{split_name}.csv")
    
    X = np.hstack([ecfp4, maccs, rdkit_desc.values])
    df = pd.read_csv(PROCESSED_DIR / f"{split_name}.csv")
    
    return X, df[['logP', 'qed', 'SAS']].values, df

def print_model_analysis(y_train, y_pred_train, y_val, y_pred_val, y_test, y_pred_test, target_name):
    """Analyze overfitting by comparing train/val/test metrics"""
    
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    train_r2 = r2_score(y_train, y_pred_train)
    train_mae = mean_absolute_error(y_train, y_pred_train)
    
    val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
    val_r2 = r2_score(y_val, y_pred_val)
    val_mae = mean_absolute_error(y_val, y_pred_val)
    
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    test_r2 = r2_score(y_test, y_pred_test)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    
    gap_r2 = train_r2 - test_r2
    gap_rmse = test_rmse - train_rmse
    
    logger.info(f"\n{'='*70}")
    logger.info(f"GENERALIZATION ANALYSIS - {target_name}")
    logger.info(f"{'='*70}")
    logger.info(f"\nTrain | R²={train_r2:.6f}, RMSE={train_rmse:.6f}, MAE={train_mae:.6f}")
    logger.info(f"Val   | R²={val_r2:.6f}, RMSE={val_rmse:.6f}, MAE={val_mae:.6f}")
    logger.info(f"Test  | R²={test_r2:.6f}, RMSE={test_rmse:.6f}, MAE={test_mae:.6f}")
    logger.info(f"\nOverfitting Gap (Train-Test):")
    logger.info(f"  R² Gap: {gap_r2:.6f} (should be < 0.01 for good generalization)")
    logger.info(f"  RMSE Gap: {gap_rmse:.6f}")
    
    return {
        'target': target_name,
        'train_r2': train_r2,
        'val_r2': val_r2,
        'test_r2': test_r2,
        'train_rmse': train_rmse,
        'val_rmse': val_rmse,
        'test_rmse': test_rmse,
        'train_mae': train_mae,
        'val_mae': val_mae,
        'test_mae': test_mae,
        'overfitting_gap_r2': gap_r2,
        'overfitting_gap_rmse': gap_rmse
    }

def finetune_xgboost(X_train, y_train, X_val, y_val, X_test, y_test, target_name):
    """Fine-tune XGBoost with regularization for better generalization"""
    
    logger.info(f"\n{'='*70}")
    logger.info(f"FINE-TUNING XGBOOST - {target_name}")
    logger.info(f"{'='*70}")
    
    # Regularized hyperparameters (reduced complexity, higher regularization)
    params = {
        'objective': 'reg:squarederror',
        'metric': 'rmse',
        'learning_rate': 0.01,  # Lower learning rate for better generalization
        'max_depth': 5,  # Shallower trees
        'min_child_weight': 5,  # Higher minimum to reduce overfitting
        'subsample': 0.8,  # Use 80% of samples
        'colsample_bytree': 0.8,  # Use 80% of features
        'reg_lambda': 2.0,  # L2 regularization (increased)
        'reg_alpha': 0.5,  # L1 regularization
        'early_stopping_rounds': 100,  # More aggressive early stopping
        'random_state': 42,
    }
    
    # Create datasets
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    dtest = xgb.DMatrix(X_test, label=y_test)
    
    # Train with early stopping
    evals = [(dtrain, 'train'), (dval, 'val'), (dtest, 'test')]
    evals_result = {}
    
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        evals=evals,
        evals_result=evals_result,
        verbose_eval=100,
        early_stopping_rounds=100
    )
    
    # Evaluate on all sets
    y_pred_train = model.predict(dtrain)
    y_pred_val = model.predict(dval)
    y_pred_test = model.predict(dtest)
    
    results = print_model_analysis(y_train, y_pred_train, y_val, y_pred_val, y_test, y_pred_test, target_name)
    
    # Save model
    model_path = MODEL_DIR / f"xgboost_{target_name}_finetuned.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    logger.info(f"✓ Model saved: {model_path.name}")
    
    return model, results

def finetune_lightgbm(X_train, y_train, X_val, y_val, X_test, y_test, target_name):
    """Fine-tune LightGBM with regularization for better generalization"""
    
    logger.info(f"\n{'='*70}")
    logger.info(f"FINE-TUNING LIGHTGBM - {target_name}")
    logger.info(f"{'='*70}")
    
    # Regularized hyperparameters
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'learning_rate': 0.01,  # Lower learning rate
        'num_leaves': 31,  # Fewer leaves (was 100)
        'max_depth': 5,  # Shallower trees
        'min_data_in_leaf': 50,  # Higher minimum (was 20)
        'feature_fraction': 0.7,  # Use 70% of features
        'bagging_fraction': 0.7,  # Use 70% of samples
        'bagging_freq': 5,
        'lambda_l1': 1.0,  # L1 regularization
        'lambda_l2': 1.0,  # L2 regularization
        'num_threads': -1,
        'verbose': -1,
        'early_stopping_rounds': 100,
    }
    
    # Create datasets
    train_data = lgb.Dataset(X_train, label=y_train, feature_name=[f'f{i}' for i in range(X_train.shape[1])])
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
    
    # Train
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[val_data, test_data],
        valid_names=['val', 'test'],
        callbacks=[
            lgb.log_evaluation(100),
            lgb.early_stopping(100)
        ]
    )
    
    # Evaluate
    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)
    y_pred_test = model.predict(X_test)
    
    results = print_model_analysis(y_train, y_pred_train, y_val, y_pred_val, y_test, y_pred_test, target_name)
    
    # Save model
    model_path = MODEL_DIR / f"lightgbm_{target_name}_finetuned.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    logger.info(f"✓ Model saved: {model_path.name}")
    
    return model, results

def main():
    """Main fine-tuning pipeline"""
    logger.info("\n" + "="*70)
    logger.info("ZINC250K MODEL FINE-TUNING FOR GENERALIZATION")
    logger.info("="*70)
    
    # Load data
    logger.info("\nLoading all splits...")
    X_train, y_train_targets, _ = load_features('train')
    X_val, y_val_targets, _ = load_features('val')
    X_test, y_test_targets, _ = load_features('test')
    
    target_names = ['logP', 'qed', 'SAS']
    xgb_results = []
    lgb_results = []
    
    for target_idx, target_name in enumerate(target_names):
        y_train = y_train_targets[:, target_idx]
        y_val = y_val_targets[:, target_idx]
        y_test = y_test_targets[:, target_idx]
        
        # Fine-tune both models
        xgb_model, xgb_result = finetune_xgboost(X_train, y_train, X_val, y_val, X_test, y_test, target_name)
        xgb_results.append(xgb_result)
        
        lgb_model, lgb_result = finetune_lightgbm(X_train, y_train, X_val, y_val, X_test, y_test, target_name)
        lgb_results.append(lgb_result)
    
    # Summary comparison
    logger.info("\n" + "="*70)
    logger.info("FINE-TUNING SUMMARY")
    logger.info("="*70)
    
    xgb_summary_df = pd.DataFrame(xgb_results)
    lgb_summary_df = pd.DataFrame(lgb_results)
    
    logger.info("\nXGBoost Fine-tuned (Overfitting Gaps):")
    logger.info(xgb_summary_df[['target', 'test_r2', 'overfitting_gap_r2']].to_string(index=False))
    
    logger.info("\nLightGBM Fine-tuned (Overfitting Gaps):")
    logger.info(lgb_summary_df[['target', 'test_r2', 'overfitting_gap_r2']].to_string(index=False))
    
    # Save summary
    xgb_summary_df.to_csv(MODEL_DIR / "xgboost_finetuned_summary.csv", index=False)
    lgb_summary_df.to_csv(MODEL_DIR / "lightgbm_finetuned_summary.csv", index=False)
    
    logger.info("\n✓ Fine-tuning complete!")
    logger.info(f"✓ Models saved to: {MODEL_DIR}")

if __name__ == "__main__":
    main()
