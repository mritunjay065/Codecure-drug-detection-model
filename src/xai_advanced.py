"""
Advanced XAI Methods: SHAP, LIME, Captum
Integrates with trained XGBoost and LightGBM models
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import logging
import warnings
import pickle
import joblib
import importlib

import matplotlib.pyplot as plt
import seaborn as sns

# SHAP
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

# LIME
try:
    _lime_mod = importlib.import_module("lime.lime_tabular")
    LimeTabularExplainer = getattr(_lime_mod, "LimeTabularExplainer")
    HAS_LIME = True
except Exception:
    HAS_LIME = False
    LimeTabularExplainer = None

# Captum
try:
    import torch
    _captum_attr = importlib.import_module("captum.attr")
    IntegratedGradients = getattr(_captum_attr, "IntegratedGradients")
    HAS_CAPTUM = True
except Exception:
    HAS_CAPTUM = False
    IntegratedGradients = None

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _tox21_feature_names(n_features: int = 2247) -> List[str]:
    """Canonical feature naming for Tox21 models.

    Schema: ECFP4(2048) + MACCS(167) + RDKitDesc(29) + scalars(3) = 2247.
    """

    rdkit_desc_names = [
        # Must match the exact order produced by FeatureEngineering.compute_rdkit_descriptors
        # in src/features.py. If the underlying descriptor set changes, update both places.
        "MolWt",
        "NumAtoms",
        "NumHeavyAtoms",
        "NumRotatableBonds",
        "NumHBD",
        "NumHBA",
        "NumAromaticRings",
        "NumSaturatedRings",
        "MolLogP",
        "TPSA",
        "LabuteASA",
        "SpherocityOrFractionCSP3",
        "NumValenceElectrons",
        "NumRadicalElectrons",
        "Chi0",
        "Chi1",
        "Chi2n",
        "Chi3n",
        "Chi4n",
        "BertzCT",
        "Ipc",
        "RingCount",
        "NumBridgeheadAtoms",
        "NumSpiroAtoms",
        "NumAmideBonds",
        "NumSulfides",
        "NumSulfonamides",
        "NumEsters",
        # Defensive: src/features.py enforces a fixed length of 29.
        # If the descriptor list is shorter, it pads with 0.0.
        "Reserved",
    ]

    names: List[str] = []
    names.extend([f"ECFP4_{i:04d}" for i in range(2048)])
    names.extend([f"MACCS_{i:03d}" for i in range(167)])
    names.extend([f"RDKitDesc_{n}" for n in rdkit_desc_names])
    names.extend(["Scalar_logP", "Scalar_QED", "Scalar_SAS"])

    if len(names) > n_features:
        return names[:n_features]
    if len(names) < n_features:
        names.extend([f"Feature_{i:04d}" for i in range(len(names), n_features)])
    return names

class SHAPExplainer:
    """SHAP TreeExplainer for gradient boosting models"""
    
    def __init__(self, model_path: str, model_type: str = "xgboost"):
        """
        Initialize SHAP explainer
        
        Args:
            model_path: Path to trained model
            model_type: 'xgboost' or 'lightgbm'
        """
        if not HAS_SHAP:
            raise ImportError("SHAP not installed. Install with: pip install shap")
        
        self.model_path = Path(model_path)
        self.model_type = model_type
        self._load_model()
    
    def _load_model(self):
        """Load trained model"""
        if self.model_type == "xgboost":
            import xgboost as xgb
            self.model = xgb.Booster()
            self.model.load_model(str(self.model_path))
        elif self.model_type == "lightgbm":
            import lightgbm as lgb
            self.model = lgb.Booster(model_file=str(self.model_path))
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def explain_prediction(self, X_data: np.ndarray, instance_idx: int = 0) -> Dict:
        """
        Generate SHAP explanations for a single prediction
        
        Args:
            X_data: Feature matrix
            instance_idx: Index of instance to explain
        
        Returns:
            Dictionary with SHAP values and base value
        """
        try:
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X_data)
            
            # Handle different output formats
            if isinstance(shap_values, list):
                shap_vals = shap_values[1]  # For binary classification
            else:
                shap_vals = shap_values
            
            result = {
                "shap_values": shap_vals[instance_idx],
                "base_value": explainer.expected_value,
                "prediction": self.model.predict(X_data[instance_idx:instance_idx+1])[0]
            }
            
            return result
        except Exception as e:
            logger.error(f"Error generating SHAP values: {e}")
            return {}
    
    def create_force_plot(self, X_data: np.ndarray, instance_idx: int = 0, 
                          output_path: Optional[str] = None):
        """
        Create SHAP force plot showing feature contributions
        
        Args:
            X_data: Feature matrix
            instance_idx: Index of instance to explain
            output_path: Path to save plot
        """
        try:
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X_data)
            
            if isinstance(shap_values, list):
                shap_vals = shap_values[1]
            else:
                shap_vals = shap_values
            
            # Create force plot
            plt.figure(figsize=(12, 4))
            shap.force_plot(
                explainer.expected_value, 
                shap_vals[instance_idx], 
                X_data[instance_idx],
                matplotlib=True,
                show=False
            )
            
            if output_path:
                plt.tight_layout()
                plt.savefig(output_path, dpi=150, bbox_inches='tight')
                logger.info(f"SHAP force plot saved to {output_path}")
            
            plt.close()
        except Exception as e:
            logger.error(f"Error creating force plot: {e}")
    
    def create_summary_plot(self, X_data: np.ndarray, feature_names: Optional[List] = None,
                            output_path: Optional[str] = None, plot_type: str = "bar"):
        """
        Create SHAP summary plot (global feature importance)
        
        Args:
            X_data: Feature matrix
            feature_names: List of feature names
            output_path: Path to save plot
            plot_type: 'bar', 'beeswarm', or 'violin'
        """
        try:
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X_data)
            
            if isinstance(shap_values, list):
                shap_vals = shap_values[1]
            else:
                shap_vals = shap_values
            
            # Create summary plot
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_vals, X_data, feature_names=feature_names, 
                            plot_type=plot_type, show=False)
            
            if output_path:
                plt.tight_layout()
                plt.savefig(output_path, dpi=150, bbox_inches='tight')
                logger.info(f"SHAP summary plot saved to {output_path}")
            
            plt.close()
        except Exception as e:
            logger.error(f"Error creating summary plot: {e}")


class LIMEExplainer:
    """LIME for local interpretable model-agnostic explanations"""
    
    def __init__(self, X_train: np.ndarray, model_predict_func, 
                 feature_names: Optional[List] = None):
        """
        Initialize LIME explainer
        
        Args:
            X_train: Training data for reference
            model_predict_func: Model prediction function
            feature_names: List of feature names
        """
        if not HAS_LIME:
            raise ImportError("LIME not installed. Install with: pip install lime")
        
        self.explainer = LimeTabularExplainer(
            X_train,
            feature_names=feature_names,
            mode='classification',
            random_state=42
        )
        self.model_predict = model_predict_func
    
    def explain_prediction(self, X_instance: np.ndarray, 
                          num_features: int = 10) -> Dict:
        """
        Generate LIME explanation for a single prediction
        
        Args:
            X_instance: Single instance to explain
            num_features: Number of top features to show
        
        Returns:
            Dictionary with LIME explanation
        """
        try:
            exp = self.explainer.explain_instance(
                X_instance,
                self.model_predict,
                num_features=num_features
            )
            
            result = {
                "feature_weights": dict(exp.as_list()),
                "prediction": self.model_predict(X_instance.reshape(1, -1))[0],
                "intercept": exp.intercept
            }
            
            return result
        except Exception as e:
            logger.error(f"Error generating LIME explanation: {e}")
            return {}
    
    def create_explanation_plot(self, X_instance: np.ndarray, 
                               num_features: int = 10,
                               output_path: Optional[str] = None):
        """
        Create LIME explanation visualization
        
        Args:
            X_instance: Single instance to explain
            num_features: Number of features to show
            output_path: Path to save plot
        """
        try:
            exp = self.explainer.explain_instance(
                X_instance,
                self.model_predict,
                num_features=num_features
            )
            
            fig = exp.as_pyplot_figure()
            if output_path:
                fig.savefig(output_path, dpi=150, bbox_inches='tight')
                logger.info(f"LIME explanation plot saved to {output_path}")
            
            plt.close()
        except Exception as e:
            logger.error(f"Error creating LIME plot: {e}")


class AdvancedXAI:
    """Unified interface for advanced XAI methods"""
    
    def __init__(self, data_dir: str = "data", models_dir: str = "models"):
        """Initialize advanced XAI tools"""
        self.data_dir = Path(data_dir)
        self.processed_dir = self.data_dir / "processed"
        self.models_dir = Path(models_dir)
        self.xai_dir = self.processed_dir / "xai_outputs"
        
        self.endpoint_columns = [
            'NR-AR', 'NR-AhR', 'NR-AR-LBD', 'NR-ER', 'NR-ER-LBD',
            'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP',
            'SR-p53', 'NR-Aromatase'
        ]
    
    def run_shap_analysis(self, endpoint: str, model_type: str = "xgboost",
                         num_samples: int = 100):
        """
        Run comprehensive SHAP analysis on a model
        
        Args:
            endpoint: Endpoint name (e.g., 'NR-AR')
            model_type: 'xgboost' or 'lightgbm'
            num_samples: Number of samples for analysis
        """
        logger.info(f"Running SHAP analysis for {endpoint} ({model_type})")
        
        try:
            # Load model
            if model_type == "xgboost":
                model_file = self.models_dir / "xgboost" / f"{endpoint}.json"
            else:
                model_file = self.models_dir / "lightgbm" / f"{endpoint}.txt"
            
            if not model_file.exists():
                logger.error(f"Model file not found: {model_file}")
                return
            
            # Load combined feature matrix (all 2247 features)
            ecfp4_test = np.load(self.processed_dir / "ecfp4_test.npy")
            maccs_test = np.load(self.processed_dir / "maccs_test.npy")
            rdkit_desc_test = np.load(self.processed_dir / "rdkit_desc_test.npy")
            logp_test = np.load(self.processed_dir / "logp_test.npy").reshape(-1, 1)
            qed_test = np.load(self.processed_dir / "qed_test.npy").reshape(-1, 1)
            sas_test = np.load(self.processed_dir / "sas_test.npy").reshape(-1, 1)
            
            # Combine all features
            X_test = np.hstack([ecfp4_test, maccs_test, rdkit_desc_test, logp_test, qed_test, sas_test])
            
            logger.info(f"Feature matrix shape: {X_test.shape}")
            
            # Initialize SHAP explainer
            shap_explainer = SHAPExplainer(str(model_file), model_type)

            feature_names = _tox21_feature_names(n_features=int(X_test.shape[1]))
            
            # Create summary plot
            output_path = self.xai_dir / f"shap_summary_{endpoint}_{model_type}.png"
            shap_explainer.create_summary_plot(
                X_test[:num_samples],
                feature_names=feature_names,
                output_path=str(output_path),
                plot_type="bar"
            )

            # Descriptor-focused summary: highlight interpretable molecular descriptors
            # (RDKitDesc_* + Scalar_*). This directly supports the "key molecular descriptors"
            # deliverable requirement.
            try:
                explainer = shap.TreeExplainer(shap_explainer.model)
                shap_values = explainer.shap_values(X_test[:num_samples])
                if isinstance(shap_values, list):
                    shap_vals = shap_values[1]
                else:
                    shap_vals = shap_values

                # Indices: RDKitDesc starts after 2048+167; scalars are last 3.
                rd_start = 2048 + 167
                rd_end = rd_start + 29
                scalar_start = rd_end

                idx = list(range(rd_start, rd_end)) + list(range(scalar_start, scalar_start + 3))
                shap_sub = np.asarray(shap_vals)[:, idx]
                x_sub = np.asarray(X_test[:num_samples])[:, idx]
                name_sub = [feature_names[i] for i in idx]

                desc_out = self.xai_dir / f"shap_descriptors_{endpoint}_{model_type}.png"
                plt.figure(figsize=(8, 6))
                shap.summary_plot(shap_sub, x_sub, feature_names=name_sub, plot_type="bar", show=False)
                plt.tight_layout()
                plt.savefig(str(desc_out), dpi=150, bbox_inches="tight")
                plt.close()

                # Log top descriptor importances (mean |SHAP|)
                importances = np.mean(np.abs(shap_sub), axis=0)
                order = np.argsort(importances)[::-1][:10]
                top_desc = ", ".join([f"{name_sub[i]} ({float(importances[i]):.3g})" for i in order])
                logger.info(f"Top molecular descriptors for {endpoint} ({model_type}): {top_desc}")
            except Exception as e:
                logger.warning(f"Descriptor-focused SHAP summary failed for {endpoint}: {type(e).__name__}: {e}")
            
            logger.info(f"✅ SHAP analysis complete for {endpoint}")
            
        except Exception as e:
            logger.error(f"Error in SHAP analysis: {e}")
    
    def run_all_shap_analysis(self, model_type: str = "lightgbm"):
        """Run SHAP analysis for all endpoints"""
        logger.info(f"Running SHAP analysis for all endpoints ({model_type})")
        
        for endpoint in self.endpoint_columns:
            self.run_shap_analysis(endpoint, model_type)
        
        logger.info("✅ SHAP analysis complete for all endpoints")


def main():
    """Run advanced XAI analysis"""
    xai = AdvancedXAI()
    
    # Run SHAP analysis
    if HAS_SHAP:
        logger.info("Starting advanced XAI analysis with SHAP, LIME...")
        xai.run_all_shap_analysis("lightgbm")
        xai.run_all_shap_analysis("xgboost")
    else:
        logger.error("SHAP not installed. Install with: pip install shap")


if __name__ == "__main__":
    main()
