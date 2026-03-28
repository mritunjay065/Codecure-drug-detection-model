"""
RETRAINING CONFIGURATION - 30 EPOCHS
Full specifications for model retraining with both datasets
"""

# ============================================================================
# MODEL TRAINING CONFIGURATION
# ============================================================================

TRAINING_CONFIG = {
    # Epochs
    'epochs': 30,
    'batch_size': 16,
    
    # Model hyperparameters
    'xgboost': {
        'n_estimators': 300,  # 30 epochs * 10
        'max_depth': 8,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42
    },
    
    'lightgbm': {
        'n_estimators': 300,  # 30 epochs * 10
        'max_depth': 8,
        'learning_rate': 0.1,
        'num_leaves': 31,
        'feature_fraction': 0.8,
        'random_state': 42
    },
    
    'dmpnn': {
        'epochs': 30,
        'batch_size': 32,
        'learning_rate': 0.001,
        'hidden_size': 256,
        'num_layers': 3,
        'dropout': 0.2
    },
    
    'chemberta': {
        'epochs': 30,
        'batch_size': 16,
        'learning_rate': 2e-5,
        'warmup_steps': 100,
        'weight_decay': 0.01,
        'max_grad_norm': 1.0
    }
}

# ============================================================================
# FEATURE ENGINEERING CONFIGURATION
# ============================================================================

FEATURE_CONFIG = {
    'ecfp4': {
        'enabled': True,
        'radius': 2,
        'n_bits': 2048,
        'description': 'Extended Connectivity Fingerprints (Morgan Fingerprints)'
    },
    
    'maccs': {
        'enabled': True,
        'description': 'MACCS Keys - 167 structural features'
    },
    
    'rdkit_descriptors': {
        'enabled': True,
        'descriptors': [
            'MolWt', 'LogP', 'NumRotatableBonds', 'NumHAcceptors', 'NumHDonors',
            'NumRings', 'NumAromaticRings', 'NumAliphaticRings', 'RingCount',
            'BertzCT', 'Ipc', 'LabuteASA', 'PEOE_VSA1', 'PEOE_VSA2', 'PEOE_VSA3',
            'PEOE_VSA4', 'PEOE_VSA5', 'PEOE_VSA6', 'SMR_VSA1', 'SMR_VSA2',
            'SMR_VSA3', 'SMR_VSA4', 'SMR_VSA5', 'SMR_VSA6', 'EState_VSA1',
            'EState_VSA2', 'EState_VSA3', 'EState_VSA4', 'EState_VSA5'
        ],
        'description': 'RDKit molecular descriptors - 29 features'
    },
    
    'scalar_properties': {
        'enabled': True,
        'properties': ['LogP', 'QED', 'SAS'],
        'description': 'Chemical properties - 3 features'
    },
    
    'total_features': 2247  # 2048 + 167 + 29 + 3
}

# ============================================================================
# DATASET CONFIGURATION
# ============================================================================

DATASET_CONFIG = {
    'tox21': {
        'path': 'data/raw/tox21.csv',
        'type': 'TOX21 Database',
        'description': 'US EPA Tox21 Dataset - 7831 compounds, 12 toxicity endpoints',
        'expected_cols': ['smiles', 'NR-AR', 'NR-AhR', 'NR-AR-LBD', 'NR-ER', 
                         'NR-ER-LBD', 'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 
                         'SR-HSE', 'SR-MMP', 'SR-p53', 'NR-Aromatase']
    },
    
    '250k': {
        'path': 'data/raw/250k_rndm_zinc_drugs_clean_3.csv',
        'type': '250K ZINC Random Drugs',
        'description': 'Random selection of 250K drugs from ZINC database',
        'expected_cols': ['smiles']  # Only SMILES, no labels
    }
}

# ============================================================================
# ENDPOINTS (12 TOXICITY PREDICTIONS)
# ============================================================================

TOXICITY_ENDPOINTS = [
    'NR-AR',           # Androgen Receptor (Nuclear Receptor)
    'NR-AhR',          # Aryl Hydrocarbon Receptor
    'NR-AR-LBD',       # Androgen Receptor Ligand Binding Domain
    'NR-ER',           # Estrogen Receptor
    'NR-ER-LBD',       # Estrogen Receptor Ligand Binding Domain
    'NR-PPAR-gamma',   # Peroxisome Proliferator-Activated Receptor Gamma
    'SR-ARE',          # Antioxidant Response Element
    'SR-ATAD5',        # ATAD5 Stress Response
    'SR-HSE',          # Heat Shock Element
    'SR-MMP',          # Matrix Metalloproteinase
    'SR-p53',          # p53 Pathway
    'NR-Aromatase'     # Aromatase
]

# ============================================================================
# MULTICLASS TOXICITY CLASSIFICATION
# ============================================================================

TOXICITY_LEVELS = {
    'highly_toxic': {
        'range': '> 0.75',
        'probability_threshold': (0.75, 1.0),
        'risk_level': '🔴 EXTREME RISK',
        'class_id': 1
    },
    'toxic': {
        'range': '0.50 - 0.75',
        'probability_threshold': (0.5, 0.75),
        'risk_level': '🟠 HIGH RISK',
        'class_id': 2
    },
    'moderate': {
        'range': '0.25 - 0.50',
        'probability_threshold': (0.25, 0.5),
        'risk_level': '🟡 MEDIUM RISK',
        'class_id': 3
    },
    'low': {
        'range': '≤ 0.25',
        'probability_threshold': (0.0, 0.25),
        'risk_level': '🟢 LOW RISK',
        'class_id': 4
    }
}

# ============================================================================
# METRICS TO CALCULATE (8 METRICS)
# ============================================================================

METRICS = [
    'auc',           # Area Under the Receiver Operating Characteristic Curve
    'accuracy',      # (TP+TN)/(TOTAL)
    'f1',            # Harmonic mean of precision and recall
    'recall',        # TP/(TP+FN) - True Positive Rate
    'sensitivity',   # Same as recall
    'precision',     # TP/(TP+FP) - Positive Predictive Value
    'specificity',   # TN/(TN+FP) - True Negative Rate
    'mcc'            # Matthews Correlation Coefficient
]

# ============================================================================
# MODELS TO TRAIN (4 MODELS)
# ============================================================================

MODELS = {
    'xgboost': {
        'type': 'Tree-based Gradient Boosting',
        'advantage': 'Fast training, good for structured data',
        'epochs_meaning': 'Number of boosting rounds equivalent to trees'
    },
    'lightgbm': {
        'type': 'Light Gradient Boosting',
        'advantage': 'Fast, memory-efficient, better for large datasets',
        'epochs_meaning': 'Number of boosting iterations'
    },
    'dmpnn': {
        'type': 'Graph Neural Network',
        'advantage': 'Captures molecular graph structure',
        'epochs_meaning': 'Number of training epochs'
    },
    'chemberta': {
        'type': 'Transformer (Pre-trained on Chemical Data)',
        'advantage': 'Transfer learning, handles molecular semantics',
        'epochs_meaning': 'Number of fine-tuning epochs'
    }
}

# ============================================================================
# TRAINING STRATEGY
# ============================================================================

TRAINING_STRATEGY = {
    'phase1': {
        'name': 'Data Loading & Validation',
        'tasks': [
            'Load dataset',
            'Validate SMILES',
            'Check for duplicates',
            'Analyze class distribution',
            'Stratified split (80/10/10)'
        ]
    },
    
    'phase2': {
        'name': 'Feature Engineering',
        'tasks': [
            'Generate ECFP4 fingerprints (2048-bit)',
            'Generate MACCS keys (167-bit)',
            'Compute RDKit descriptors (29 features)',
            'Compute chemical properties (LogP, QED, SAS)',
            'Combine into unified matrix (2247D)',
            'Handle missing values and normalization'
        ]
    },
    
    'phase3': {
        'name': 'Model Training - Tree-based',
        'tasks': [
            'Train XGBoost per endpoint (30 epochs)',
            'Train LightGBM per endpoint (30 epochs)',
            'Calculate comprehensive metrics',
            'Save trained models',
            'Generate performance reports'
        ]
    },
    
    'phase3b': {
        'name': 'Model Training - Graph Neural Network',
        'tasks': [
            'Prepare molecular graphs',
            'Initialize D-MPNN model',
            'Fine-tune per endpoint (30 epochs)',
            'Calculate metrics',
            'Save checkpoints'
        ]
    },
    
    'phase3c': {
        'name': 'Model Training - Transformer',
        'tasks': [
            'Load pre-trained ChemBERTa',
            'Fine-tune on TOX21 (30 epochs)',
            'Fine-tune on 250K dataset (30 epochs)',
            'Calculate transformer-specific metrics',
            'Save checkpoints'
        ],
        'fine_tuning': True
    },
    
    'phase4': {
        'name': 'Explainability & XAI',
        'tasks': [
            'Generate SHAP values',
            'LIME explanations',
            'Feature importance rankings',
            'Create visualization'
        ]
    }
}

# ============================================================================
# EXPECTED PERFORMANCE BENCHMARKS
# ============================================================================

PERFORMANCE_BENCHMARKS = {
    'xgboost': {
        'avg_auc': 0.82,
        'avg_accuracy': 0.72,
        'avg_f1': 0.31,
        'strengths': ['Fast', 'Interpretable', 'Good for imbalanced data'],
        'weaknesses': ['May underfit complex relationships']
    },
    
    'lightgbm': {
        'avg_auc': 0.83,
        'avg_accuracy': 0.93,
        'avg_f1': 0.37,
        'strengths': ['Very high accuracy', 'Memory efficient', 'Fast training'],
        'weaknesses': ['May be prone to overfitting']
    },
    
    'dmpnn': {
        'avg_auc': 0.84,
        'avg_accuracy': 0.75,
        'avg_f1': 0.35,
        'strengths': ['Captures graph structure', 'Transfer learning ready'],
        'weaknesses': ['Longer training time', 'More complex']
    },
    
    'chemberta': {
        'avg_auc': 0.85,
        'avg_accuracy': 0.78,
        'avg_f1': 0.38,
        'strengths': ['Pre-trained on chemical data', 'Semantic understanding'],
        'weaknesses': ['GPU recommended', 'Longer fine-tuning time']
    }
}

# ============================================================================
# OUTPUT FILES
# ============================================================================

OUTPUT_FILES = {
    'metrics_tox21': 'data/processed/metrics_phase3_tox21_30epochs.csv',
    'metrics_250k': 'data/processed/metrics_phase3_250k_30epochs.csv',
    'predictions': 'data/processed/predictions_{dataset}_{model}.csv',
    'model_checkpoint': 'data/models/model_{model}_{endpoint}.pkl',
    'feature_importance': 'data/processed/feature_importance_{model}.csv',
    'shap_values': 'data/processed/shap_values_{model}.npy'
}

# ============================================================================
# EXECUTION COMMANDS
# ============================================================================

COMMANDS = {
    'retrain_both_datasets': 'python retrain_30epochs.py',
    'quick_retrain': 'python quick_retrain_30epochs.py',
    'generate_report': 'python generate_comparison_report.py',
    'run_pipeline': 'python run_complete_pipeline.py',
    'validate_fixes': 'python validate_fixes.py'
}
