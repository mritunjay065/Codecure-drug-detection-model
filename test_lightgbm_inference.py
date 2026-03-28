"""
LightGBM Model Testing & Inference on ZINC250K Test Set
Generates predictions for 37,419 test compounds
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import lightgbm as lgb
import pickle
from pathlib import Path
import logging
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data" / "zinc250k"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = REPO_DIR / "models" / "zinc250k_lightgbm"
PRED_DIR = DATA_DIR / "predictions"
PRED_DIR.mkdir(parents=True, exist_ok=True)

print("\n" + "="*80)
print("LIGHTGBM MODEL TESTING & INFERENCE".center(80))
print("="*80 + "\n")

# Load test features
print("Loading test features...")
test_features = {}
test_features['ecfp4'] = np.load(PROCESSED_DIR / "ecfp4_test.npy")
test_features['maccs'] = np.load(PROCESSED_DIR / "maccs_test.npy")
rdkit_desc = pd.read_csv(PROCESSED_DIR / "rdkit_desc_test.csv")
test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

# Combine features (same as training)
X_test = np.hstack([test_features['ecfp4'], test_features['maccs'], rdkit_desc.values])
print(f"✓ Test set shape: {X_test.shape}\n")

# Initialize predictions storage
all_predictions = []
summary_metrics = []

properties = ['logP', 'qed', 'SAS']

for prop_idx, prop in enumerate(properties):
    print("="*80)
    print(f"Testing {prop}".center(80))
    print("="*80 + "\n")
    
    # Load model
    model_path = MODELS_DIR / f"{prop}_model.pkl"
    if not model_path.exists():
        print(f"✗ Model not found: {model_path}")
        continue
    
    try:
        print(f"Loading LightGBM model: {prop}_model.pkl")
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        print("✓ Model loaded\n")
        
        # Generate predictions
        print(f"Generating predictions for {len(X_test):,} test samples...")
        y_pred = model.predict(X_test)
        print(f"✓ Predictions generated: {len(y_pred):,} samples\n")
        
        # Get actual values
        y_actual = test_df[prop].values
        
        # Calculate metrics
        print(f"Calculating evaluation metrics...")
        rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
        mae = mean_absolute_error(y_actual, y_pred)
        r2 = r2_score(y_actual, y_pred)
        
        print(f"\n{'='*50}")
        print(f"EVALUATION - {prop}".center(50))
        print(f"{'='*50}")
        print(f"\nLightGBM Performance:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE:  {mae:.4f}")
        print(f"  R²:   {r2:.4f}\n")
        
        # Store for CSV
        all_predictions.append({
            'property': prop,
            'lgb_rmse': rmse,
            'lgb_mae': mae,
            'lgb_r2': r2
        })
        
        # Create visualization
        print(f"Creating prediction plots for {prop}...")
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'ZINC250K Model Predictions - {prop}\nLightGBM', fontsize=16, fontweight='bold')
        
        # Actual vs Predicted
        axes[0, 0].scatter(y_actual, y_pred, alpha=0.3, s=10, color='teal')
        lims = [min(y_actual.min(), y_pred.min()), max(y_actual.max(), y_pred.max())]
        axes[0, 0].plot(lims, lims, 'k--', lw=2, label='Perfect')
        axes[0, 0].set_xlabel('Actual')
        axes[0, 0].set_ylabel('Predicted')
        axes[0, 0].set_title(f'Actual vs Predicted (R²={r2:.4f})')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Residuals
        residuals = y_actual - y_pred
        axes[0, 1].scatter(y_pred, residuals, alpha=0.3, s=10, color='teal')
        axes[0, 1].axhline(y=0, color='k', linestyle='--', lw=2)
        axes[0, 1].set_xlabel('Predicted')
        axes[0, 1].set_ylabel('Residuals')
        axes[0, 1].set_title('Residual Plot')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Distribution of Actuals
        axes[1, 0].hist(y_actual, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
        axes[1, 0].set_xlabel('Value')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title(f'Distribution of Actual {prop}')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Distribution of Predictions
        axes[1, 1].hist(y_pred, bins=50, alpha=0.7, color='coral', edgecolor='black')
        axes[1, 1].set_xlabel('Value')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title(f'Distribution of Predicted {prop}')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = PRED_DIR / f"lightgbm_predictions_{prop}.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"✓ Plot saved: {plot_path}\n")
        plt.close()
        
    except Exception as e:
        logger.error(f"Error testing {prop}: {e}")
        continue

# Save summary metrics
print("="*80)
print("SAVING RESULTS".center(80))
print("="*80 + "\n")

if all_predictions:
    metrics_df = pd.DataFrame(all_predictions)
    metrics_path = PRED_DIR / "lightgbm_summary.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"✓ Summary saved: {metrics_path}")
    print(f"\n{metrics_df.to_string(index=False)}\n")

print("\n" + "="*80)
print("LIGHTGBM TESTING COMPLETE ✓".center(80))
print("="*80 + "\n")
