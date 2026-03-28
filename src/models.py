"""
Phase 3: Model Training Module
Trains D-MPNN (Chemprop), XGBoost, and ensemble models
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
import warnings
import pickle

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, matthews_corrcoef, precision_recall_curve, auc,
                             accuracy_score, f1_score, recall_score, precision_score,
                             confusion_matrix, classification_report, roc_curve)
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    """Train and evaluate toxicity prediction models"""
    
    def __init__(self, data_dir: str = "data", models_dir: str = "models"):
        self.data_dir = Path(data_dir)
        self.processed_dir = self.data_dir / "processed"
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        
        # Identify endpoint columns
        self.endpoint_columns = [
            'NR-AR', 'NR-AhR', 'NR-AR-LBD', 'NR-ER', 'NR-ER-LBD',
            'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP',
            'SR-p53', 'NR-Aromatase'
        ]

        # Training knobs (can be overridden by callers)
        self.xgb_n_estimators = 300
        self.lgb_n_estimators = 300
    
    def load_processed_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load preprocessed train/val/test data"""
        train = pd.read_csv(self.processed_dir / "train.csv")
        val = pd.read_csv(self.processed_dir / "val.csv")
        test = pd.read_csv(self.processed_dir / "test.csv")
        
        logger.info(f"Loaded train: {len(train)}, val: {len(val)}, test: {len(test)}")
        return train, val, test
    
    def load_features(self, dataset_name: str = 'train', feature_type: str = 'ecfp4') -> np.ndarray:
        """Load precomputed features"""
        path = self.processed_dir / f"{feature_type}_{dataset_name}.npy"
        if not path.exists():
            logger.warning(f"Feature file not found: {path}")
            return None
        
        features = np.load(path)
        logger.info(f"Loaded {feature_type} features for {dataset_name}: {features.shape}")
        return features
    
    def combine_features(self, dataset_name: str = 'train') -> np.ndarray:
        """
        Combine ECFP4, MACCS, RDKit descriptors, and logP/QED/SAS
        """
        logger.info(f"Combining features for {dataset_name} set...")
        
        feature_arrays = []
        
        # Load fingerprints
        ecfp4 = self.load_features(dataset_name, 'ecfp4')
        if ecfp4 is not None:
            feature_arrays.append(ecfp4.astype(np.float32))
        
        maccs = self.load_features(dataset_name, 'maccs')
        if maccs is not None:
            feature_arrays.append(maccs.astype(np.float32))
        
        # Load descriptors
        rdkit_desc = self.load_features(dataset_name, 'rdkit_desc')
        if rdkit_desc is not None:
            feature_arrays.append(rdkit_desc)
        
        # Load scalar features
        logp = self.load_features(dataset_name, 'logp')
        qed = self.load_features(dataset_name, 'qed')
        sas = self.load_features(dataset_name, 'sas')
        
        if logp is not None and qed is not None and sas is not None:
            scalar_features = np.column_stack([logp, qed, sas])
            feature_arrays.append(scalar_features)
        
        # Concatenate all features
        if feature_arrays:
            X = np.hstack(feature_arrays)
        else:
            logger.error("No features loaded!")
            return None
        
        logger.info(f"Combined feature matrix shape: {X.shape}")
        return X
    
    def extract_labels(self, df: pd.DataFrame, endpoint: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract labels for specific endpoint
        Returns labels and mask (True for valid, False for missing)
        """
        labels = df[endpoint].fillna(-1).values
        mask = labels != -1
        labels = (labels == 1).astype(int)
        return labels, mask
    
    def predict_toxicity_level(self, probability: float) -> str:
        """
        Map probability to toxicity level
        - High toxic: probability > 0.75
        - Moderate: 0.5 < probability <= 0.75
        - Low: 0.25 < probability <= 0.5
        - Minimal: probability <= 0.25
        """
        if probability > 0.75:
            return "highly_toxic"
        elif probability > 0.5:
            return "toxic"
        elif probability > 0.25:
            return "moderate"
        else:
            return "low"
    
    def make_predictions_with_toxicity(self, models: Dict, X_data: np.ndarray, 
                                       endpoint: str, model_type: str = 'xgboost') -> pd.DataFrame:
        """
        Make predictions with toxicity levels for all compounds
        
        Args:
            models: Dictionary of trained models
            X_data: Feature matrix
            endpoint: Endpoint name
            model_type: 'xgboost' or 'lightgbm'
        
        Returns:
            DataFrame with predictions and toxicity levels
        """
        model = models.get(endpoint)
        if model is None:
            logger.warning(f"Model not found for {endpoint}")
            return None
        
        # Get probabilities
        y_pred_proba = model.predict_proba(X_data)[:, 1]
        y_pred_binary = (y_pred_proba > 0.5).astype(int)
        
        # Map to toxicity levels
        toxicity_levels = [self.predict_toxicity_level(p) for p in y_pred_proba]
        
        return pd.DataFrame({
            'endpoint': endpoint,
            'probability': y_pred_proba,
            'binary_prediction': y_pred_binary,
            'toxicity_level': toxicity_levels
        })
    
    def train_xgboost_per_endpoint(self, X_train: np.ndarray, y_train: np.ndarray, 
                                   mask_train: np.ndarray,
                                   X_val: np.ndarray, y_val: np.ndarray, 
                                   mask_val: np.ndarray,
                                   endpoint: str,
                                   n_estimators: Optional[int] = None) -> Tuple[xgb.XGBClassifier, Dict]:
        """
        Train XGBoost model for single endpoint
        """
        logger.info(f"  Training XGBoost for {endpoint}...")
        
        # Filter to valid samples
        X_train_filtered = X_train[mask_train]
        y_train_filtered = y_train[mask_train]
        
        # Compute sample weights (inverse class frequency)
        n_pos = (y_train_filtered == 1).sum()
        n_neg = (y_train_filtered == 0).sum()
        
        if n_pos == 0 or n_neg == 0:
            logger.warning(f"Skipping {endpoint} - insufficient positive/negative samples")
            return None, None
        
        sample_weight = np.where(y_train_filtered == 1, n_neg / (n_pos + n_neg), n_pos / (n_pos + n_neg))
        
        # Train XGBoost
        model = xgb.XGBClassifier(
            max_depth=6,
            learning_rate=0.1,
            n_estimators=int(n_estimators or self.xgb_n_estimators),
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss',
            scale_pos_weight=n_neg / n_pos if n_pos > 0 else 1,
            tree_method='hist'
        )
        
        model.fit(X_train_filtered, y_train_filtered, 
                 sample_weight=sample_weight,
                 eval_set=[(X_train_filtered, y_train_filtered)],
                 verbose=False)
        
        # Evaluate on validation set
        X_val_filtered = X_val[mask_val]
        y_val_filtered = y_val[mask_val]
        
        metrics = {}
        if len(y_val_filtered) > 0:
            y_pred_proba = model.predict_proba(X_val_filtered)[:, 1]
            y_pred_binary = (y_pred_proba > 0.5).astype(int)
            
            # Calculate all metrics
            metrics['auc'] = roc_auc_score(y_val_filtered, y_pred_proba)
            metrics['accuracy'] = accuracy_score(y_val_filtered, y_pred_binary)
            metrics['f1'] = f1_score(y_val_filtered, y_pred_binary, zero_division=0)
            metrics['recall'] = recall_score(y_val_filtered, y_pred_binary, zero_division=0)
            metrics['sensitivity'] = recall_score(y_val_filtered, y_pred_binary, zero_division=0)
            metrics['precision'] = precision_score(y_val_filtered, y_pred_binary, zero_division=0)
            
            # Specificity = TN / (TN + FP)
            tn, fp, fn, tp = confusion_matrix(y_val_filtered, y_pred_binary).ravel()
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
            metrics['mcc'] = matthews_corrcoef(y_val_filtered, y_pred_binary)
            metrics['confusion_matrix'] = confusion_matrix(y_val_filtered, y_pred_binary)
        else:
            metrics = {k: 0 for k in ['auc', 'accuracy', 'f1', 'recall', 'sensitivity', 'precision', 'specificity', 'mcc']}
            metrics['confusion_matrix'] = np.zeros((2, 2))
        
        logger.info(f"    Validation Metrics: AUC: {metrics['auc']:.4f}, Acc: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}, Recall: {metrics['recall']:.4f}")
        
        return model, metrics
    
    def train_lightgbm_per_endpoint(self, X_train: np.ndarray, y_train: np.ndarray,
                                    mask_train: np.ndarray,
                                    X_val: np.ndarray, y_val: np.ndarray,
                                    mask_val: np.ndarray,
                                    endpoint: str,
                                    n_estimators: Optional[int] = None) -> Tuple[lgb.LGBMClassifier, Dict]:
        """Train LightGBM model for single endpoint"""
        logger.info(f"  Training LightGBM for {endpoint}...")
        
        X_train_filtered = X_train[mask_train]
        y_train_filtered = y_train[mask_train]
        
        if (y_train_filtered == 1).sum() == 0 or (y_train_filtered == 0).sum() == 0:
            logger.warning(f"Skipping {endpoint} - insufficient positive/negative samples")
            return None, None
        
        model = lgb.LGBMClassifier(
            num_leaves=31,
            learning_rate=0.1,
            n_estimators=int(n_estimators or self.lgb_n_estimators),
            random_state=42,
            is_unbalanced=True,
            verbose=-1
        )
        
        model.fit(X_train_filtered, y_train_filtered,
                 eval_set=[(X_val[mask_val], y_val[mask_val])])
        
        X_val_filtered = X_val[mask_val]
        y_val_filtered = y_val[mask_val]
        
        metrics = {}
        if len(y_val_filtered) > 0:
            y_pred_proba = model.predict_proba(X_val_filtered)[:, 1]
            y_pred_binary = (y_pred_proba > 0.5).astype(int)
            
            # Calculate all metrics
            metrics['auc'] = roc_auc_score(y_val_filtered, y_pred_proba)
            metrics['accuracy'] = accuracy_score(y_val_filtered, y_pred_binary)
            metrics['f1'] = f1_score(y_val_filtered, y_pred_binary, zero_division=0)
            metrics['recall'] = recall_score(y_val_filtered, y_pred_binary, zero_division=0)
            metrics['sensitivity'] = recall_score(y_val_filtered, y_pred_binary, zero_division=0)
            metrics['precision'] = precision_score(y_val_filtered, y_pred_binary, zero_division=0)
            
            # Specificity = TN / (TN + FP)
            tn, fp, fn, tp = confusion_matrix(y_val_filtered, y_pred_binary).ravel()
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
            metrics['mcc'] = matthews_corrcoef(y_val_filtered, y_pred_binary)
            metrics['confusion_matrix'] = confusion_matrix(y_val_filtered, y_pred_binary)
        else:
            metrics = {k: 0 for k in ['auc', 'accuracy', 'f1', 'recall', 'sensitivity', 'precision', 'specificity', 'mcc']}
            metrics['confusion_matrix'] = np.zeros((2, 2))
        
        logger.info(f"    Validation Metrics: AUC: {metrics['auc']:.4f}, Acc: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}, Recall: {metrics['recall']:.4f}")
        
        return model, metrics

    def _compute_binary_metrics(self, y_true: np.ndarray, y_pred_proba: np.ndarray, threshold: float = 0.5) -> Dict:
        """Compute binary classification metrics for a probability vector."""
        y_pred_binary = (y_pred_proba > threshold).astype(int)

        metrics: Dict = {}
        if len(y_true) > 0 and len(np.unique(y_true)) > 1:
            metrics['auc'] = roc_auc_score(y_true, y_pred_proba)
        else:
            metrics['auc'] = 0.0

        # PR-AUC
        if len(y_true) > 0 and len(np.unique(y_true)) > 1:
            try:
                precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
                metrics['pr_auc'] = auc(recall, precision)
            except Exception:
                metrics['pr_auc'] = 0.0
        else:
            metrics['pr_auc'] = 0.0

        metrics['accuracy'] = accuracy_score(y_true, y_pred_binary) if len(y_true) > 0 else 0.0
        metrics['f1'] = f1_score(y_true, y_pred_binary, zero_division=0) if len(y_true) > 0 else 0.0
        metrics['recall'] = recall_score(y_true, y_pred_binary, zero_division=0) if len(y_true) > 0 else 0.0
        metrics['sensitivity'] = metrics['recall']
        metrics['precision'] = precision_score(y_true, y_pred_binary, zero_division=0) if len(y_true) > 0 else 0.0

        if len(y_true) > 0 and len(np.unique(y_true)) > 1:
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary).ravel()
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            metrics['mcc'] = matthews_corrcoef(y_true, y_pred_binary)
            metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred_binary)
        else:
            metrics['specificity'] = 0.0
            metrics['mcc'] = 0.0
            metrics['confusion_matrix'] = np.zeros((2, 2))

        return metrics

    def _get_split_metrics(self, model, X: np.ndarray, y: np.ndarray, mask: np.ndarray) -> Dict:
        """Compute metrics on a masked split."""
        X_f = X[mask]
        y_f = y[mask]
        if len(y_f) == 0:
            return self._compute_binary_metrics(y_f, np.array([], dtype=float))
        p = model.predict_proba(X_f)[:, 1]
        return self._compute_binary_metrics(y_f, p)

    def _save_prediction_csv(self,
                             out_path: Path,
                             df: pd.DataFrame,
                             endpoint_probs: Dict[str, np.ndarray],
                             endpoint_bins: Optional[Dict[str, np.ndarray]] = None):
        """Save a wide prediction CSV with one column per endpoint."""
        out_df = pd.DataFrame({
            'mol_id': df['mol_id'].values if 'mol_id' in df.columns else np.arange(len(df)),
            'smiles': df['smiles'].astype(str).values
        })

        for endpoint, probs in endpoint_probs.items():
            out_df[f"{endpoint}_proba"] = probs
            if endpoint_bins is not None and endpoint in endpoint_bins:
                out_df[f"{endpoint}_toxicity"] = endpoint_bins[endpoint]

        out_df.to_csv(out_path, index=False)
        logger.info(f"Saved predictions to {out_path}")

    def _tune_weighted_average(self, y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, grid_step: float = 0.05) -> Tuple[float, Dict]:
        """Tune blending weight w in p = w*p_a + (1-w)*p_b to maximize AUC on y_true."""
        if len(y_true) == 0:
            return 0.5, self._compute_binary_metrics(y_true, np.zeros_like(y_true, dtype=float))

        # If AUC isn't defined (single class), fall back to 0.5.
        if len(np.unique(y_true)) < 2:
            blended = 0.5 * p_a + 0.5 * p_b
            return 0.5, self._compute_binary_metrics(y_true, blended)

        best_w = 0.5
        best_auc = -1.0
        best_metrics: Dict = {}

        ws = np.arange(0.0, 1.0 + 1e-9, grid_step)
        for w in ws:
            blended = w * p_a + (1.0 - w) * p_b
            try:
                auc_val = roc_auc_score(y_true, blended)
            except Exception:
                auc_val = 0.0
            if auc_val > best_auc:
                best_auc = auc_val
                best_w = float(w)
                best_metrics = self._compute_binary_metrics(y_true, blended)

        return best_w, best_metrics
    
    def run_phase3(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
        """Execute complete Phase 3 pipeline"""
        logger.info("=" * 70)
        logger.info("PHASE 3: Model Training (5-10 hours)")
        logger.info("=" * 70)
        
        # Combine features
        logger.info("\n[1/6] Loading and combining features...")
        X_train = self.combine_features('train')
        X_val = self.combine_features('val')
        X_test = self.combine_features('test')
        
        if X_train is None or X_val is None or X_test is None:
            logger.error("Feature loading failed!")
            return
        
        # Train models per endpoint
        all_xgb_models = {}
        all_lgb_models = {}
        metrics_list = []
        ensemble_metrics_list = []
        
        logger.info(f"\n[2/6] Training XGBoost models per endpoint ({len(self.endpoint_columns)} endpoints)...")
        
        for endpoint in self.endpoint_columns:
            # Extract labels
            y_train, mask_train = self.extract_labels(train_df, endpoint)
            y_val, mask_val = self.extract_labels(val_df, endpoint)
            y_test, mask_test = self.extract_labels(test_df, endpoint)
            
            # Train XGBoost
            xgb_model, xgb_metrics = self.train_xgboost_per_endpoint(
                X_train, y_train, mask_train,
                X_val, y_val, mask_val,
                endpoint,
                n_estimators=self.xgb_n_estimators
            )
            
            if xgb_model is not None:
                all_xgb_models[endpoint] = xgb_model
                metrics_list.append({
                    'endpoint': endpoint,
                    'model': 'XGBoost',
                    'split': 'val',
                    'auc': xgb_metrics['auc'],
                    'pr_auc': xgb_metrics.get('pr_auc', 0.0),
                    'accuracy': xgb_metrics['accuracy'],
                    'f1': xgb_metrics['f1'],
                    'recall': xgb_metrics['recall'],
                    'sensitivity': xgb_metrics['sensitivity'],
                    'precision': xgb_metrics['precision'],
                    'specificity': xgb_metrics['specificity'],
                    'mcc': xgb_metrics['mcc']
                })

                # Add train + test metrics
                train_metrics = self._get_split_metrics(xgb_model, X_train, y_train, mask_train)
                test_metrics = self._get_split_metrics(xgb_model, X_test, y_test, mask_test)
                for split_name, split_metrics in [('train', train_metrics), ('test', test_metrics)]:
                    metrics_list.append({
                        'endpoint': endpoint,
                        'model': 'XGBoost',
                        'split': split_name,
                        'auc': split_metrics['auc'],
                        'pr_auc': split_metrics.get('pr_auc', 0.0),
                        'accuracy': split_metrics['accuracy'],
                        'f1': split_metrics['f1'],
                        'recall': split_metrics['recall'],
                        'sensitivity': split_metrics['sensitivity'],
                        'precision': split_metrics['precision'],
                        'specificity': split_metrics['specificity'],
                        'mcc': split_metrics['mcc']
                    })
        
        # Save models
        logger.info(f"\n[3/6] Saving XGBoost models...")
        xgb_dir = self.models_dir / "xgboost"
        xgb_dir.mkdir(exist_ok=True)
        for endpoint, model in all_xgb_models.items():
            model.save_model(str(xgb_dir / f"{endpoint}.json"))
        
        logger.info(f"\n[4/6] Training LightGBM models per endpoint...")
        
        for endpoint in self.endpoint_columns:
            y_train, mask_train = self.extract_labels(train_df, endpoint)
            y_val, mask_val = self.extract_labels(val_df, endpoint)
            y_test, mask_test = self.extract_labels(test_df, endpoint)
            
            lgb_model, lgb_metrics = self.train_lightgbm_per_endpoint(
                X_train, y_train, mask_train,
                X_val, y_val, mask_val,
                endpoint,
                n_estimators=self.lgb_n_estimators
            )
            
            if lgb_model is not None:
                all_lgb_models[endpoint] = lgb_model
                metrics_list.append({
                    'endpoint': endpoint,
                    'model': 'LightGBM',
                    'split': 'val',
                    'auc': lgb_metrics['auc'],
                    'pr_auc': lgb_metrics.get('pr_auc', 0.0),
                    'accuracy': lgb_metrics['accuracy'],
                    'f1': lgb_metrics['f1'],
                    'recall': lgb_metrics['recall'],
                    'sensitivity': lgb_metrics['sensitivity'],
                    'precision': lgb_metrics['precision'],
                    'specificity': lgb_metrics['specificity'],
                    'mcc': lgb_metrics['mcc']
                })

                # Add train + test metrics
                train_metrics = self._get_split_metrics(lgb_model, X_train, y_train, mask_train)
                test_metrics = self._get_split_metrics(lgb_model, X_test, y_test, mask_test)
                for split_name, split_metrics in [('train', train_metrics), ('test', test_metrics)]:
                    metrics_list.append({
                        'endpoint': endpoint,
                        'model': 'LightGBM',
                        'split': split_name,
                        'auc': split_metrics['auc'],
                        'pr_auc': split_metrics.get('pr_auc', 0.0),
                        'accuracy': split_metrics['accuracy'],
                        'f1': split_metrics['f1'],
                        'recall': split_metrics['recall'],
                        'sensitivity': split_metrics['sensitivity'],
                        'precision': split_metrics['precision'],
                        'specificity': split_metrics['specificity'],
                        'mcc': split_metrics['mcc']
                    })

            # If both models exist for this endpoint, compute a weighted-average ensemble on VAL.
            if (endpoint in all_xgb_models) and (endpoint in all_lgb_models):
                # Recompute labels/mask for safety
                y_val_ep, mask_val_ep = self.extract_labels(val_df, endpoint)
                X_val_ep = X_val[mask_val_ep]
                y_val_ep = y_val_ep[mask_val_ep]

                if len(y_val_ep) > 0:
                    p_xgb = all_xgb_models[endpoint].predict_proba(X_val_ep)[:, 1]
                    p_lgb = all_lgb_models[endpoint].predict_proba(X_val_ep)[:, 1]

                    # Tune weight on validation to maximize AUC.
                    w_lgb, ens_metrics = self._tune_weighted_average(y_val_ep, p_lgb, p_xgb, grid_step=0.05)
                    ensemble_metrics_list.append({
                        'endpoint': endpoint,
                        'model': 'Ensemble_WeightedAvg(LGB+XGB)',
                        'split': 'val',
                        'w_lightgbm': w_lgb,
                        'w_xgboost': 1.0 - w_lgb,
                        'auc': ens_metrics['auc'],
                        'pr_auc': ens_metrics.get('pr_auc', 0.0),
                        'accuracy': ens_metrics['accuracy'],
                        'f1': ens_metrics['f1'],
                        'recall': ens_metrics['recall'],
                        'sensitivity': ens_metrics['sensitivity'],
                        'precision': ens_metrics['precision'],
                        'specificity': ens_metrics['specificity'],
                        'mcc': ens_metrics['mcc']
                    })

                    # Also compute train/test ensemble metrics with the same tuned weight
                    def _blend_metrics(split_X: np.ndarray, split_y: np.ndarray, split_mask: np.ndarray, split_name: str):
                        Xf = split_X[split_mask]
                        yf = split_y[split_mask]
                        if len(yf) == 0:
                            return
                        px = all_xgb_models[endpoint].predict_proba(Xf)[:, 1]
                        pl = all_lgb_models[endpoint].predict_proba(Xf)[:, 1]
                        blended = w_lgb * pl + (1.0 - w_lgb) * px
                        m = self._compute_binary_metrics(yf, blended)
                        ensemble_metrics_list.append({
                            'endpoint': endpoint,
                            'model': 'Ensemble_WeightedAvg(LGB+XGB)',
                            'split': split_name,
                            'w_lightgbm': w_lgb,
                            'w_xgboost': 1.0 - w_lgb,
                            'auc': m['auc'],
                            'pr_auc': m.get('pr_auc', 0.0),
                            'accuracy': m['accuracy'],
                            'f1': m['f1'],
                            'recall': m['recall'],
                            'sensitivity': m['sensitivity'],
                            'precision': m['precision'],
                            'specificity': m['specificity'],
                            'mcc': m['mcc']
                        })

                    _blend_metrics(X_train, y_train, mask_train, 'train')
                    _blend_metrics(X_test, y_test, mask_test, 'test')
        
        # Save LightGBM models
        logger.info(f"\n[5/6] Saving LightGBM models...")
        lgb_dir = self.models_dir / "lightgbm"
        lgb_dir.mkdir(exist_ok=True)
        for endpoint, model in all_lgb_models.items():
            model.booster_.save_model(str(lgb_dir / f"{endpoint}.txt"))
        
        # Save metrics
        logger.info(f"\n[6/6] Saving metrics...")
        metrics_df = pd.DataFrame(metrics_list)
        metrics_df.to_csv(self.processed_dir / "metrics_phase3.csv", index=False)

        if ensemble_metrics_list:
            ensemble_df = pd.DataFrame(ensemble_metrics_list)
            ensemble_df.to_csv(self.processed_dir / "metrics_phase3_ensemble.csv", index=False)

            # Also write a combined metrics file for convenience.
            combined_df = pd.concat([metrics_df, ensemble_df.drop(columns=['w_lightgbm', 'w_xgboost'], errors='ignore')], ignore_index=True)
            combined_df.to_csv(self.processed_dir / "metrics_phase3_all.csv", index=False)
        else:
            ensemble_df = pd.DataFrame()

        # Generate predictions CSVs (test split) for XGB, LGB and Ensemble
        logger.info("\nGenerating prediction CSVs (test split)...")
        test_pred_dir = self.processed_dir

        # Base model predictions
        xgb_probs: Dict[str, np.ndarray] = {}
        lgb_probs: Dict[str, np.ndarray] = {}
        ens_probs: Dict[str, np.ndarray] = {}
        ens_bins: Dict[str, np.ndarray] = {}

        for endpoint in self.endpoint_columns:
            if endpoint in all_xgb_models:
                xgb_probs[endpoint] = all_xgb_models[endpoint].predict_proba(X_test)[:, 1]
            if endpoint in all_lgb_models:
                lgb_probs[endpoint] = all_lgb_models[endpoint].predict_proba(X_test)[:, 1]

        # Ensemble probs use tuned val weight if available, else default 0.7 LGB / 0.3 XGB
        weight_map = {}
        if not ensemble_df.empty:
            val_weights = ensemble_df[ensemble_df['split'] == 'val'][['endpoint', 'w_lightgbm', 'w_xgboost']]
            for _, row in val_weights.iterrows():
                weight_map[str(row['endpoint'])] = (float(row['w_lightgbm']), float(row['w_xgboost']))

        for endpoint in self.endpoint_columns:
            if endpoint in lgb_probs and endpoint in xgb_probs:
                w_lgb, w_xgb = weight_map.get(endpoint, (0.7, 0.3))
                blended = w_lgb * lgb_probs[endpoint] + w_xgb * xgb_probs[endpoint]
                ens_probs[endpoint] = blended
                ens_bins[endpoint] = np.array([self.predict_toxicity_level(p) for p in blended], dtype=object)

        if xgb_probs:
            self._save_prediction_csv(test_pred_dir / "predictions_xgboost_test.csv", test_df, xgb_probs)
        if lgb_probs:
            self._save_prediction_csv(test_pred_dir / "predictions_lightgbm_test.csv", test_df, lgb_probs)
        if ens_probs:
            self._save_prediction_csv(test_pred_dir / "predictions_ensemble_test.csv", test_df, ens_probs, endpoint_bins=ens_bins)
        
        logger.info("\nMetrics Summary (VAL):")
        logger.info("-" * 80)
        logger.info(f"{'Model':<12} | {'AUC':<8} | {'PR-AUC':<8} | {'Acc':<8} | {'F1':<8} | {'Recall':<8} | {'Prec':<8} | {'Spec':<8} | {'MCC':<8}")
        logger.info("-" * 80)
        for model_type in ['XGBoost', 'LightGBM']:
            model_metrics = metrics_df[(metrics_df['model'] == model_type) & (metrics_df['split'] == 'val')]
            if len(model_metrics) > 0:
                avg_auc = model_metrics['auc'].mean()
                avg_pr = model_metrics['pr_auc'].mean() if 'pr_auc' in model_metrics.columns else 0.0
                avg_acc = model_metrics['accuracy'].mean()
                avg_f1 = model_metrics['f1'].mean()
                avg_recall = model_metrics['recall'].mean()
                avg_prec = model_metrics['precision'].mean()
                avg_spec = model_metrics['specificity'].mean()
                avg_mcc = model_metrics['mcc'].mean()
                logger.info(f"{model_type:<12} | {avg_auc:>8.4f} | {avg_pr:>8.4f} | {avg_acc:>8.4f} | {avg_f1:>8.4f} | {avg_recall:>8.4f} | {avg_prec:>8.4f} | {avg_spec:>8.4f} | {avg_mcc:>8.4f}")

        if not ensemble_df.empty:
            logger.info("-" * 80)
            ens_val = ensemble_df[ensemble_df['split'] == 'val']
            avg_auc = ens_val['auc'].mean()
            avg_pr = ens_val['pr_auc'].mean() if 'pr_auc' in ens_val.columns else 0.0
            avg_acc = ens_val['accuracy'].mean()
            avg_f1 = ens_val['f1'].mean()
            avg_recall = ens_val['recall'].mean()
            avg_prec = ens_val['precision'].mean()
            avg_spec = ens_val['specificity'].mean()
            avg_mcc = ens_val['mcc'].mean()
            logger.info(f"{'Ensemble':<12} | {avg_auc:>8.4f} | {avg_pr:>8.4f} | {avg_acc:>8.4f} | {avg_f1:>8.4f} | {avg_recall:>8.4f} | {avg_prec:>8.4f} | {avg_spec:>8.4f} | {avg_mcc:>8.4f}")

        # Comparative analysis (VAL)
        logger.info("\nComparative Analysis (VAL):")
        contenders = []
        for model_type in ['XGBoost', 'LightGBM']:
            mm = metrics_df[(metrics_df['model'] == model_type) & (metrics_df['split'] == 'val')]
            if len(mm) > 0:
                contenders.append((model_type, float(mm['auc'].mean()), float(mm['mcc'].mean())))
        if not ensemble_df.empty:
            ev = ensemble_df[ensemble_df['split'] == 'val']
            contenders.append(('Ensemble', float(ev['auc'].mean()), float(ev['mcc'].mean())))

        if contenders:
            contenders_sorted = sorted(contenders, key=lambda x: (x[1], x[2]), reverse=True)
            best = contenders_sorted[0]
            logger.info(f"  Winner by avg AUC (tie-break MCC): {best[0]} (AUC={best[1]:.4f}, MCC={best[2]:.4f})")
            for name, a, m in contenders_sorted:
                logger.info(f"  - {name}: avg AUC={a:.4f}, avg MCC={m:.4f}")
        
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 3 COMPLETE ✓")
        logger.info(f"Models saved to: {self.models_dir}")
        logger.info("=" * 70)

if __name__ == "__main__":
    # This will be called after Phase 2
    pass
