"""
Run ZINC250K Models - Generate Predictions
Load trained LightGBM and XGBoost models, generate predictions on test set
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data"
ZINC_DIR = DATA_DIR / "zinc250k"
PROCESSED_DIR = ZINC_DIR / "processed"
MODELS_DIR = REPO_DIR / "models"
OUTPUT_DIR = ZINC_DIR / "predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid')

def load_features(split_name, feature_type='ecfp4'):
    """Load pre-computed features"""
    if feature_type == 'ecfp4':
        fp_path = PROCESSED_DIR / f"ecfp4_{split_name}.npy"
        return np.load(fp_path, allow_pickle=True).astype(np.float32)
    elif feature_type == 'maccs':
        fp_path = PROCESSED_DIR / f"maccs_{split_name}.npy"
        return np.load(fp_path, allow_pickle=True).astype(np.float32)
    elif feature_type == 'rdkit':
        desc_path = PROCESSED_DIR / f"rdkit_desc_{split_name}.csv"
        df = pd.read_csv(desc_path)
        return df.values.astype(np.float32)

def combine_features(split_name):
    """Combine ECFP4 + MACCS + RDKit features"""
    logger.info(f"Loading features for {split_name}...")
    ecfp4 = load_features(split_name, 'ecfp4')
    maccs = load_features(split_name, 'maccs')
    rdkit = load_features(split_name, 'rdkit')
    X = np.hstack([ecfp4, maccs, rdkit])
    return X.astype(np.float32)

def predict_lightgbm(X_test, property_name):
    """Make predictions with LightGBM"""
    logger.info(f"\nLightGBM - Predicting {property_name}...")
    
    model_path = MODELS_DIR / "zinc250k_lightgbm" / f"{property_name}_lgb.txt"
    
    if not model_path.exists():
        logger.warning(f"Model not found: {model_path}")
        return None
    
    try:
        model = lgb.Booster(model_file=str(model_path))
        predictions = model.predict(X_test)
        logger.info(f"✓ LightGBM predictions generated: {len(predictions)} samples")
        return predictions
    except Exception as e:
        logger.error(f"Error loading LightGBM model: {e}")
        return None

def predict_xgboost(X_test, property_name):
    """Make predictions with XGBoost"""
    logger.info(f"\nXGBoost - Predicting {property_name}...")
    
    model_path = MODELS_DIR / "zinc250k_xgboost" / f"{property_name}_xgboost.json"
    
    if not model_path.exists():
        logger.warning(f"Model not found: {model_path}")
        return None
    
    try:
        model = xgb.Booster()
        model.load_model(str(model_path))
        dtest = xgb.DMatrix(X_test)
        predictions = model.predict(dtest)
        logger.info(f"✓ XGBoost predictions generated: {len(predictions)} samples")
        return predictions
    except Exception as e:
        logger.error(f"Error loading XGBoost model: {e}")
        return None

def evaluate_predictions(y_true, y_pred_lgb, y_pred_xgb, property_name):
    """Evaluate model predictions"""
    logger.info(f"\n{'='*80}")
    logger.info(f"EVALUATION - {property_name}")
    logger.info(f"{'='*80}")
    
    results = {'property': property_name}
    
    if y_pred_lgb is not None:
        rmse_lgb = np.sqrt(mean_squared_error(y_true, y_pred_lgb))
        mae_lgb = mean_absolute_error(y_true, y_pred_lgb)
        r2_lgb = r2_score(y_true, y_pred_lgb)
        
        logger.info(f"\nLightGBM Performance:")
        logger.info(f"  RMSE: {rmse_lgb:.4f}")
        logger.info(f"  MAE:  {mae_lgb:.4f}")
        logger.info(f"  R²:   {r2_lgb:.4f}")
        
        results['lgb_rmse'] = rmse_lgb
        results['lgb_mae'] = mae_lgb
        results['lgb_r2'] = r2_lgb
    
    if y_pred_xgb is not None:
        rmse_xgb = np.sqrt(mean_squared_error(y_true, y_pred_xgb))
        mae_xgb = mean_absolute_error(y_true, y_pred_xgb)
        r2_xgb = r2_score(y_true, y_pred_xgb)
        
        logger.info(f"\nXGBoost Performance:")
        logger.info(f"  RMSE: {rmse_xgb:.4f}")
        logger.info(f"  MAE:  {mae_xgb:.4f}")
        logger.info(f"  R²:   {r2_xgb:.4f}")
        
        results['xgb_rmse'] = rmse_xgb
        results['xgb_mae'] = mae_xgb
        results['xgb_r2'] = r2_xgb
    
    return results

def create_prediction_plots(y_true, y_pred_lgb, y_pred_xgb, property_name):
    """Create prediction comparison plots"""
    logger.info(f"\nCreating prediction plots for {property_name}...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'ZINC250K Model Predictions - {property_name}', fontsize=14, fontweight='bold')
    
    # LightGBM Actual vs Predicted
    if y_pred_lgb is not None:
        ax = axes[0, 0]
        ax.scatter(y_true, y_pred_lgb, alpha=0.5, s=20, color='#FF6B6B', edgecolors='black', linewidth=0.5)
        ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'k--', lw=2, label='Perfect')
        ax.set_xlabel('Actual', fontsize=11)
        ax.set_ylabel('Predicted', fontsize=11)
        ax.set_title(f'LightGBM: {property_name}', fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
    
    # XGBoost Actual vs Predicted
    if y_pred_xgb is not None:
        ax = axes[0, 1]
        ax.scatter(y_true, y_pred_xgb, alpha=0.5, s=20, color='#4ECDC4', edgecolors='black', linewidth=0.5)
        ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'k--', lw=2, label='Perfect')
        ax.set_xlabel('Actual', fontsize=11)
        ax.set_ylabel('Predicted', fontsize=11)
        ax.set_title(f'XGBoost: {property_name}', fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
    
    # Residuals - LightGBM
    if y_pred_lgb is not None:
        ax = axes[1, 0]
        residuals_lgb = y_true - y_pred_lgb
        ax.scatter(y_pred_lgb, residuals_lgb, alpha=0.5, s=20, color='#FF6B6B', edgecolors='black', linewidth=0.5)
        ax.axhline(y=0, color='k', linestyle='--', lw=2)
        ax.set_xlabel('Predicted', fontsize=11)
        ax.set_ylabel('Residuals', fontsize=11)
        ax.set_title(f'LightGBM Residuals', fontweight='bold')
        ax.grid(alpha=0.3)
    
    # Residuals - XGBoost
    if y_pred_xgb is not None:
        ax = axes[1, 1]
        residuals_xgb = y_true - y_pred_xgb
        ax.scatter(y_pred_xgb, residuals_xgb, alpha=0.5, s=20, color='#4ECDC4', edgecolors='black', linewidth=0.5)
        ax.axhline(y=0, color='k', linestyle='--', lw=2)
        ax.set_xlabel('Predicted', fontsize=11)
        ax.set_ylabel('Residuals', fontsize=11)
        ax.set_title(f'XGBoost Residuals', fontweight='bold')
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plot_path = OUTPUT_DIR / f"predictions_{property_name}.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"✓ Plot saved: {plot_path}")

def main():
    """Main inference pipeline"""
    logger.info("\n" + "="*80)
    logger.info("ZINC250K MODEL INFERENCE - GENERATE PREDICTIONS")
    logger.info("="*80)
    
    # Load features
    logger.info("\nLoading test features...")
    X_test = combine_features('test')
    logger.info(f"Test set shape: {X_test.shape}")
    
    # Load test targets
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    
    # Store all predictions
    all_predictions = []
    all_results = []
    
    for property_name in ['logP', 'qed', 'SAS']:
        logger.info(f"\n{'='*80}")
        logger.info(f"Processing {property_name}")
        logger.info(f"{'='*80}")
        
        y_true = test_df[property_name].values
        
        # Make predictions
        y_pred_lgb = predict_lightgbm(X_test, property_name)
        y_pred_xgb = predict_xgboost(X_test, property_name)
        
        # Evaluate
        results = evaluate_predictions(y_true, y_pred_lgb, y_pred_xgb, property_name)
        all_results.append(results)
        
        # Create plots
        if y_pred_lgb is not None or y_pred_xgb is not None:
            create_prediction_plots(y_true, y_pred_lgb, y_pred_xgb, property_name)
        
        # Store predictions
        pred_df = test_df[['smiles']].copy()
        pred_df[f'{property_name}_actual'] = y_true
        if y_pred_lgb is not None:
            pred_df[f'{property_name}_lgb'] = y_pred_lgb
        if y_pred_xgb is not None:
            pred_df[f'{property_name}_xgb'] = y_pred_xgb
        
        all_predictions.append(pred_df)
    
    # Save prediction results
    logger.info(f"\n{'='*80}")
    logger.info("SAVING RESULTS")
    logger.info(f"{'='*80}\n")
    
    # Combined predictions (all properties)
    combined_preds = test_df[['smiles']].copy()
    for pred_df in all_predictions:
        for col in pred_df.columns:
            if col != 'smiles':
                combined_preds[col] = pred_df[col]
    
    pred_path = OUTPUT_DIR / "all_predictions.csv"
    combined_preds.to_csv(pred_path, index=False)
    logger.info(f"✓ Predictions saved: {pred_path}")
    logger.info(f"  Shape: {combined_preds.shape}")
    logger.info(f"  Columns: {list(combined_preds.columns)}")
    
    # Summary report
    results_df = pd.DataFrame(all_results)
    summary_path = OUTPUT_DIR / "prediction_summary.csv"
    results_df.to_csv(summary_path, index=False)
    logger.info(f"\n✓ Summary saved: {summary_path}")
    
    logger.info("\n" + "="*80)
    logger.info("SUMMARY")
    logger.info("="*80)
    logger.info(results_df.to_string(index=False))
    
    # Show sample predictions
    logger.info(f"\n{'='*80}")
    logger.info("SAMPLE PREDICTIONS (First 5 compounds)")
    logger.info(f"{'='*80}\n")
    logger.info(combined_preds.head().to_string(index=False))
    
    logger.info("\n" + "="*80)
    logger.info("✓ INFERENCE COMPLETE")
    logger.info("="*80)
    logger.info(f"\nOutput directory: {OUTPUT_DIR}")
    logger.info(f"Files generated:")
    logger.info(f"  - all_predictions.csv (full predictions)")
    logger.info(f"  - prediction_summary.csv (metrics)")
    logger.info(f"  - predictions_*.png (visualization plots)")

if __name__ == "__main__":
    main()
