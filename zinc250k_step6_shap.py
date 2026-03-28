"""
Step 6: ZINC250K SHAP Explanations
Generate SHAP explanations for LightGBM and XGBoost models
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import shap
import lightgbm as lgb
import xgboost as xgb
import json
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data"
ZINC_DIR = DATA_DIR / "zinc250k"
PROCESSED_DIR = ZINC_DIR / "processed"
MODELS_DIR = REPO_DIR / "models"
XAI_DIR = ZINC_DIR / "xai_outputs"
XAI_DIR.mkdir(parents=True, exist_ok=True)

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
    """Combine all features"""
    ecfp4 = load_features(split_name, 'ecfp4')
    maccs = load_features(split_name, 'maccs')
    rdkit = load_features(split_name, 'rdkit')
    X = np.hstack([ecfp4, maccs, rdkit])
    return X.astype(np.float32)

def generate_lgb_shap(X_test, property_name, n_samples=100):
    """Generate SHAP explanations for LightGBM"""
    logger.info(f"\nGenerating SHAP for LightGBM ({property_name})...")
    
    # Load model
    model_path = MODELS_DIR / "zinc250k_lightgbm" / f"{property_name}_lgb.txt"
    model = lgb.Booster(model_file=str(model_path))
    
    # Sample data for SHAP (faster computation)
    X_sample = X_test[:n_samples]
    logger.info(f"Computing SHAP values for {n_samples} samples...")
    
    # Create SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # Handle multi-output case
    if isinstance(shap_values, list):
        shap_values = shap_values[0]  # Take first output
    
    # Save SHAP values
    shap_path = XAI_DIR / f"lgb_{property_name}_shap.npy"
    np.save(shap_path, shap_values)
    
    # Compute feature importance
    feature_importance = np.abs(shap_values).mean(axis=0)
    
    logger.info(f"✓ SHAP values saved: {shap_path}")
    logger.info(f"  Shape: {shap_values.shape}")
    logger.info(f"  Mean |SHAP|: {np.abs(shap_values).mean():.4f}")
    
    return shap_values, feature_importance

def generate_xgb_shap(X_test, property_name, n_samples=100):
    """Generate SHAP explanations for XGBoost"""
    logger.info(f"\nGenerating SHAP for XGBoost ({property_name})...")
    
    # Load model
    model_path = MODELS_DIR / "zinc250k_xgboost" / f"{property_name}_xgboost.json"
    model = xgb.Booster()
    model.load_model(str(model_path))
    
    # Convert to DMatrix
    X_sample = X_test[:n_samples]
    dtest = xgb.DMatrix(X_sample)
    
    logger.info(f"Computing SHAP values for {n_samples} samples...")
    
    # Create SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(dtest)
    
    # Handle multi-output case
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    
    # Save SHAP values
    shap_path = XAI_DIR / f"xgb_{property_name}_shap.npy"
    np.save(shap_path, shap_values)
    
    # Compute feature importance
    feature_importance = np.abs(shap_values).mean(axis=0)
    
    logger.info(f"✓ SHAP values saved: {shap_path}")
    logger.info(f"  Shape: {shap_values.shape}")
    logger.info(f"  Mean |SHAP|: {np.abs(shap_values).mean():.4f}")
    
    return shap_values, feature_importance

def save_importance_summary(all_importances):
    """Save feature importance summary"""
    logger.info(f"\nSaving feature importance summaries...")
    
    # Create feature names (ECFP4 + MACCS + RDKit)
    feature_names = (
        [f"ECFP4_{i}" for i in range(1024)] +
        [f"MACCS_{i}" for i in range(167)] +
        ["MW", "LogP", "HBA", "HBD", "RotBonds", "NumRings", "TPSA", "NumAtoms"]
    )
    
    for (model_type, property_name), importance in all_importances.items():
        # Get top 20 features
        top_indices = np.argsort(importance)[-20:][::-1]
        top_features = [
            (feature_names[i], float(importance[i]))
            for i in top_indices
        ]
        
        # Save as JSON
        output_path = XAI_DIR / f"{model_type}_{property_name}_importance.json"
        with open(output_path, 'w') as f:
            json.dump({
                'model': model_type,
                'property': property_name,
                'top_features': top_features
            }, f, indent=2)
        
        logger.info(f"✓ Saved: {output_path}")
        logger.info(f"  Top 5 features for {model_type} {property_name}:")
        for feat, imp in top_features[:5]:
            logger.info(f"    {feat}: {imp:.4f}")

def main():
    """Main SHAP explanation pipeline"""
    logger.info("\n" + "="*80)
    logger.info("ZINC250K SHAP EXPLANATIONS")
    logger.info("="*80)
    
    # Load test data
    logger.info("\nLoading test features...")
    X_test = combine_features('test')
    logger.info(f"Test set shape: {X_test.shape}")
    
    # Generate SHAP for all models and properties
    all_importances = {}
    
    for property_name in ['logP', 'qed', 'SAS']:
        # LightGBM SHAP
        try:
            lgb_shap, lgb_importance = generate_lgb_shap(X_test, property_name, n_samples=100)
            all_importances[('lgb', property_name)] = lgb_importance
        except Exception as e:
            logger.warning(f"Error generating LightGBM SHAP for {property_name}: {e}")
        
        # XGBoost SHAP
        try:
            xgb_shap, xgb_importance = generate_xgb_shap(X_test, property_name, n_samples=100)
            all_importances[('xgb', property_name)] = xgb_importance
        except Exception as e:
            logger.warning(f"Error generating XGBoost SHAP for {property_name}: {e}")
    
    # Save summaries
    save_importance_summary(all_importances)
    
    logger.info("\n" + "="*80)
    logger.info("✓ ZINC250K SHAP EXPLANATIONS COMPLETE")
    logger.info("="*80)

if __name__ == "__main__":
    main()
