"""
CodeCure - Complete Model Training and Comparison
Trains XGBoost and LightGBM for all 12 Tox21 endpoints and generates
a comprehensive comparison table with AUC-ROC, PR-AUC, MCC, Accuracy,
Sensitivity, and Specificity on the test set.
"""

import sys
import pandas as pd
import numpy as np
import warnings
import logging
import pickle
import xgboost as xgb
import lightgbm as lgb

from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, matthews_corrcoef, accuracy_score,
    average_precision_score, recall_score, precision_score,
    confusion_matrix, precision_recall_curve, auc
)
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.WARNING)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
ENDPOINTS = [
    'NR-AR', 'NR-AhR', 'NR-AR-LBD', 'NR-ER', 'NR-ER-LBD',
    'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP',
    'SR-p53', 'NR-Aromatase'
]

BASE_DIR    = Path(__file__).parent
DATA_DIR    = BASE_DIR / "data"
PROC_DIR    = DATA_DIR / "processed"
MODELS_DIR  = BASE_DIR / "models"

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def load_features(dataset: str) -> np.ndarray:
    arrays = []
    for feat in ['ecfp4', 'maccs', 'rdkit_desc']:
        p = PROC_DIR / f"{feat}_{dataset}.npy"
        if p.exists():
            arrays.append(np.load(p).astype(np.float32))
    for feat in ['logp', 'qed', 'sas']:
        p = PROC_DIR / f"{feat}_{dataset}.npy"
        if p.exists():
            arr = np.load(p).astype(np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            arrays.append(arr)
    return np.hstack(arrays) if arrays else None


def extract_labels(df: pd.DataFrame, endpoint: str):
    labels = df[endpoint].fillna(-1).values
    mask   = labels != -1
    labels = (labels == 1).astype(int)
    return labels, mask


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)

    if len(np.unique(y_true)) < 2:
        return dict(auc=np.nan, pr_auc=np.nan, mcc=np.nan,
                    acc=np.nan, sens=np.nan, spec=np.nan)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        'auc':    roc_auc_score(y_true, y_prob),
        'pr_auc': average_precision_score(y_true, y_prob),
        'mcc':    matthews_corrcoef(y_true, y_pred),
        'acc':    accuracy_score(y_true, y_pred),
        'sens':   sens,
        'spec':   spec,
    }


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────────────────────
def train_xgboost(X_tr, y_tr, mask_tr, X_val, y_val, mask_val, endpoint):
    Xtr = X_tr[mask_tr]; ytr = y_tr[mask_tr]
    n_pos = (ytr == 1).sum(); n_neg = (ytr == 0).sum()
    if n_pos == 0 or n_neg == 0:
        return None
    spw = n_neg / n_pos
    model = xgb.XGBClassifier(
        max_depth=6, learning_rate=0.1, n_estimators=200,
        scale_pos_weight=spw, tree_method='hist',
        eval_metric='logloss', random_state=42,
        use_label_encoder=False, verbosity=0
    )
    Xval = X_val[mask_val]; yval = y_val[mask_val]
    model.fit(Xtr, ytr,
              eval_set=[(Xval, yval)],
              verbose=False)
    # Save model
    xgb_dir = MODELS_DIR / "xgboost"
    xgb_dir.mkdir(exist_ok=True)
    model.save_model(str(xgb_dir / f"{endpoint}.json"))
    return model


def train_lightgbm(X_tr, y_tr, mask_tr, X_val, y_val, mask_val, endpoint):
    Xtr = X_tr[mask_tr]; ytr = y_tr[mask_tr]
    if (ytr == 1).sum() == 0 or (ytr == 0).sum() == 0:
        return None
    Xval = X_val[mask_val]; yval = y_val[mask_val]
    model = lgb.LGBMClassifier(
        num_leaves=63, learning_rate=0.05, n_estimators=300,
        min_child_samples=10, random_state=42,
        is_unbalanced=True, verbose=-1
    )
    model.fit(Xtr, ytr,
              eval_set=[(Xval, yval)],
              callbacks=[lgb.early_stopping(30, verbose=False),
                         lgb.log_evaluation(period=-1)])
    # Save model
    lgb_dir = MODELS_DIR / "lightgbm"
    lgb_dir.mkdir(exist_ok=True)
    model.booster_.save_model(str(lgb_dir / f"{endpoint}.txt"))
    return model


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "=" * 80)
    print("  CODECURE — COMPLETE MODEL TRAINING & COMPARISON")
    print("=" * 80)

    # ── Load data ────────────────────────────────────────────────────────────
    print("\n📂 Loading preprocessed data...")
    train_df = pd.read_csv(PROC_DIR / "train.csv")
    val_df   = pd.read_csv(PROC_DIR / "val.csv")
    test_df  = pd.read_csv(PROC_DIR / "test.csv")
    print(f"   Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # ── Load features ────────────────────────────────────────────────────────
    print("\n📐 Loading molecular features...")
    X_train = load_features('train')
    X_val   = load_features('val')
    X_test  = load_features('test')
    print(f"   Feature matrix: {X_train.shape[1]} dimensions")

    # ── Train / evaluate both models per endpoint ─────────────────────────────
    print("\n🤖 Training models for all 12 endpoints...")
    rows = []

    for ep_idx, endpoint in enumerate(ENDPOINTS, 1):
        print(f"   [{ep_idx:2d}/12] {endpoint:<18}", end="", flush=True)

        y_tr, m_tr   = extract_labels(train_df, endpoint)
        y_val, m_val = extract_labels(val_df,   endpoint)
        y_te, m_te   = extract_labels(test_df,  endpoint)

        # ── XGBoost ──────────────────────────────────────────────────────────
        xgb_model = train_xgboost(X_train, y_tr, m_tr, X_val, y_val, m_val, endpoint)
        if xgb_model is not None and m_te.sum() > 0:
            y_pred_xgb = xgb_model.predict_proba(X_test[m_te])[:, 1]
            xgb_met = compute_metrics(y_te[m_te], y_pred_xgb)
        else:
            xgb_met = compute_metrics([], [], 0.5)  # all NaN placeholder

        # ── LightGBM ─────────────────────────────────────────────────────────
        lgb_model = train_lightgbm(X_train, y_tr, m_tr, X_val, y_val, m_val, endpoint)
        if lgb_model is not None and m_te.sum() > 0:
            y_pred_lgb = lgb_model.predict_proba(X_test[m_te])[:, 1]
            lgb_met = compute_metrics(y_te[m_te], y_pred_lgb)
        else:
            lgb_met = compute_metrics([], [], 0.5)

        rows.append({
            'Endpoint':        endpoint,
            'XGB_AUC':         xgb_met['auc'],
            'XGB_PR_AUC':      xgb_met['pr_auc'],
            'XGB_MCC':         xgb_met['mcc'],
            'XGB_Acc':         xgb_met['acc'],
            'XGB_Sensitivity': xgb_met['sens'],
            'XGB_Specificity': xgb_met['spec'],
            'LGB_AUC':         lgb_met['auc'],
            'LGB_PR_AUC':      lgb_met['pr_auc'],
            'LGB_MCC':         lgb_met['mcc'],
            'LGB_Acc':         lgb_met['acc'],
            'LGB_Sensitivity': lgb_met['sens'],
            'LGB_Specificity': lgb_met['spec'],
        })

        # Quick inline status
        if not np.isnan(xgb_met['auc']):
            print(f"  XGB AUC={xgb_met['auc']:.3f}  LGB AUC={lgb_met['auc']:.3f}")
        else:
            print("  (skipped — no samples)")

    # ─────────────────────────────────────────────────────────────────────────
    # BUILD COMPARISON TABLE
    # ─────────────────────────────────────────────────────────────────────────
    df = pd.DataFrame(rows)

    # Add averages row
    num_cols = [c for c in df.columns if c != 'Endpoint']
    avg_row  = {c: df[c].mean() for c in num_cols}
    avg_row['Endpoint'] = 'AVERAGE'
    df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)

    # Save to CSV
    out_csv = BASE_DIR / "model_comparison.csv"
    df.to_csv(out_csv, index=False, float_format="%.4f")
    df.to_csv(PROC_DIR / "metrics_phase3.csv", index=False, float_format="%.4f")

    # ─────────────────────────────────────────────────────────────────────────
    # PRINT COMPARISON TABLE
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 120)
    print("  MODEL COMPARISON TABLE — Test Set Performance (12 Tox21 Endpoints)")
    print("=" * 120)
    header = (f"{'Endpoint':<18} "
              f"{'XGB AUC':>8} {'XGB PR':>8} {'XGB MCC':>8} {'XGB Acc':>8} {'XGB Sens':>9} {'XGB Spec':>9} "
              f"{'LGB AUC':>8} {'LGB PR':>8} {'LGB MCC':>8} {'LGB Acc':>8} {'LGB Sens':>9} {'LGB Spec':>9}")
    print(header)
    print("-" * 120)

    for _, row in df.iterrows():
        xgb_auc  = f"{row['XGB_AUC']:.4f}"  if not np.isnan(row['XGB_AUC'])  else "  N/A  "
        xgb_pr   = f"{row['XGB_PR_AUC']:.4f}"if not np.isnan(row['XGB_PR_AUC'])else "  N/A  "
        xgb_mcc  = f"{row['XGB_MCC']:.4f}"  if not np.isnan(row['XGB_MCC'])  else "  N/A  "
        xgb_acc  = f"{row['XGB_Acc']:.4f}"  if not np.isnan(row['XGB_Acc'])  else "  N/A  "
        xgb_sens = f"{row['XGB_Sensitivity']:.4f}" if not np.isnan(row['XGB_Sensitivity']) else "  N/A  "
        xgb_spec = f"{row['XGB_Specificity']:.4f}" if not np.isnan(row['XGB_Specificity']) else "  N/A  "

        lgb_auc  = f"{row['LGB_AUC']:.4f}"  if not np.isnan(row['LGB_AUC'])  else "  N/A  "
        lgb_pr   = f"{row['LGB_PR_AUC']:.4f}"if not np.isnan(row['LGB_PR_AUC'])else "  N/A  "
        lgb_mcc  = f"{row['LGB_MCC']:.4f}"  if not np.isnan(row['LGB_MCC'])  else "  N/A  "
        lgb_acc  = f"{row['LGB_Acc']:.4f}"  if not np.isnan(row['LGB_Acc'])  else "  N/A  "
        lgb_sens = f"{row['LGB_Sensitivity']:.4f}" if not np.isnan(row['LGB_Sensitivity']) else "  N/A  "
        lgb_spec = f"{row['LGB_Specificity']:.4f}" if not np.isnan(row['LGB_Specificity']) else "  N/A  "

        ep = row['Endpoint']
        sep = "─" * 120 if ep == 'AVERAGE' else ""
        if sep:
            print(sep)
        print(f"{ep:<18} "
              f"{xgb_auc:>8} {xgb_pr:>8} {xgb_mcc:>8} {xgb_acc:>8} {xgb_sens:>9} {xgb_spec:>9} "
              f"{lgb_auc:>8} {lgb_pr:>8} {lgb_mcc:>8} {lgb_acc:>8} {lgb_sens:>9} {lgb_spec:>9}")

    print("=" * 120)

    # ─────────────────────────────────────────────────────────────────────────
    # WINNER SUMMARY
    # ─────────────────────────────────────────────────────────────────────────
    avg = df[df['Endpoint'] == 'AVERAGE'].iloc[0]
    print("\n📊 OVERALL SUMMARY:")
    print(f"   XGBoost  — Avg AUC: {avg['XGB_AUC']:.4f} | Avg PR-AUC: {avg['XGB_PR_AUC']:.4f} | Avg MCC: {avg['XGB_MCC']:.4f} | Avg Acc: {avg['XGB_Acc']:.4f}")
    print(f"   LightGBM — Avg AUC: {avg['LGB_AUC']:.4f} | Avg PR-AUC: {avg['LGB_PR_AUC']:.4f} | Avg MCC: {avg['LGB_MCC']:.4f} | Avg Acc: {avg['LGB_Acc']:.4f}")

    # Per-metric winner
    for metric_short, xgb_col, lgb_col in [
        ('AUC',    'XGB_AUC',    'LGB_AUC'),
        ('PR-AUC', 'XGB_PR_AUC', 'LGB_PR_AUC'),
        ('MCC',    'XGB_MCC',    'LGB_MCC'),
        ('Acc',    'XGB_Acc',    'LGB_Acc'),
    ]:
        xval = avg[xgb_col]; lval = avg[lgb_col]
        winner = "XGBoost ✅" if xval >= lval else "LightGBM ✅"
        diff   = abs(xval - lval)
        print(f"   {metric_short:<8}: {winner}  (Δ = {diff:.4f})")

    print(f"\n💾 Full comparison saved to: {out_csv}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    sys.exit(main())
