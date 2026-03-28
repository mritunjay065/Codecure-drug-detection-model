"""
Test script for D-MPNN model predictions
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import logging
import tempfile

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add src to path
REPO_DIR = Path(__file__).resolve().parent
SRC_DIR = REPO_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger.error("PyTorch not installed")
    sys.exit(1)

try:
    import chemprop
    HAS_CHEMPROP = True
except Exception:
    HAS_CHEMPROP = False
    logger.error("ChemProp not installed")
    sys.exit(1)

# ChemProp v2.x removed legacy v1 training APIs referenced by this file.
# Keep the script importable (and the Problems panel clean) by using compat
# imports where possible and a clear placeholder for legacy components.
HAS_CHEMPROP_V1_API = True

try:
    from chemprop.data import MoleculeDataset
except Exception:
    MoleculeDataset = None

try:
    from chemprop.data.dataloader import DataLoader as MoleculeDataLoader
except Exception:
    MoleculeDataLoader = None

try:
    from chemprop.models import MoleculeModel  # ChemProp v1 API (not present in v2.x)
except Exception:
    HAS_CHEMPROP_V1_API = False

    class MoleculeModel:  # type: ignore
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "This script uses ChemProp v1 training APIs (MoleculeModel), but your environment has ChemProp v2.x. "
                "Use the custom multitask MPNN baseline (train_eval_mpnn_multitask.py) or update this script to ChemProp v2.x APIs."
            )


class DMPNNTester:
    """Test D-MPNN model"""
    
    def __init__(self, data_dir: str = "data", models_dir: str = "models"):
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self.dmpnn_dir = self.models_dir / "d-mpnn"
        self.dmpnn_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        self.endpoint_columns = [
            'NR-AR', 'NR-AhR', 'NR-AR-LBD', 'NR-ER', 'NR-ER-LBD',
            'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP',
            'SR-p53', 'NR-Aromatase'
        ]


def train_dmpnn_model(endpoint: str, data_dir: str = "data", models_dir: str = "models", epochs: int = 10):
    """
    Train a D-MPNN model for a specific endpoint
    
    Args:
        endpoint: Endpoint name
        data_dir: Path to data directory
        models_dir: Path to save models
        epochs: Number of training epochs
    
    Returns:
        Dictionary with training results
    """
    
    logger.info(f"\n{'='*70}")
    logger.info(f"Training D-MPNN Model for Endpoint: {endpoint}")
    logger.info(f"{'='*70}\n")
    
    try:
        data_dir = Path(data_dir)
        models_dir = Path(models_dir)
        processed_dir = data_dir / "processed"
        dmpnn_dir = models_dir / "d-mpnn"
        dmpnn_dir.mkdir(parents=True, exist_ok=True)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load data
        df_train = pd.read_csv(processed_dir / "train.csv")
        df_val = pd.read_csv(processed_dir / "val.csv")
        
        # Prepare ChemProp format data
        temp_dir = Path(tempfile.gettempdir()) / "dmpnn_test" / endpoint
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        train_file = temp_dir / "train.csv"
        val_file = temp_dir / "val.csv"
        
        # Create training file
        df_train_cp = df_train[['smiles', endpoint]].copy()
        df_train_cp.columns = ['smiles', endpoint]
        df_train_cp.to_csv(train_file, index=False, sep=' ')
        
        # Create validation file
        df_val_cp = df_val[['smiles', endpoint]].copy()
        df_val_cp.columns = ['smiles', endpoint]
        df_val_cp.to_csv(val_file, index=False, sep=' ')
        
        logger.info(f"✓ Data files prepared")
        logger.info(f"  Train samples: {len(df_train)}")
        logger.info(f"  Val samples: {len(df_val)}")
        
        # Load datasets
        logger.info(f"✓ Loading ChemProp datasets...")
        train_data = MoleculeDataset(
            data=[(row['smiles'], [row[endpoint]]) for _, row in df_train_cp.iterrows()]
        )
        val_data = MoleculeDataset(
            data=[(row['smiles'], [row[endpoint]]) for _, row in df_val_cp.iterrows()]
        )
        
        logger.info(f"✓ Creating data loaders...")
        train_loader = MoleculeDataLoader(train_data, batch_size=16, shuffle=True)
        val_loader = MoleculeDataLoader(val_data, batch_size=16)
        
        logger.info(f"✓ Initializing D-MPNN model...")
        model = MoleculeModel(num_tasks=1)
        model = model.to(device)
        
        # Create optimizer
        from torch.optim import Adam
        optimizer = Adam(model.parameters(), lr=1e-3)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        
        best_val_loss = float('inf')
        model_save_path = dmpnn_dir / f"{endpoint}_best.pt"
        
        logger.info(f"{'='*70}")
        logger.info(f"Training Progress:")
        logger.info(f"{'='*70}")
        
        # Training loop
        for epoch in range(epochs):
            # Training
            model.train()
            total_loss = 0
            num_batches = 0
            
            try:
                for batch_idx, batch in enumerate(train_loader):
                    smiles_batch, targets = batch
                    
                    # Forward pass
                    outputs = model(smiles_batch)
                    
                    # Compute loss
                    targets_tensor = torch.tensor([t[0] for t in targets], dtype=torch.float32).to(device).unsqueeze(1)
                    loss = loss_fn(outputs, targets_tensor)
                    
                    # Backward pass
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
                    optimizer.step()
                    
                    total_loss += loss.item()
                    num_batches += 1
                
                avg_train_loss = total_loss / num_batches if num_batches > 0 else 0
                
                # Validation
                model.eval()
                val_loss = 0
                num_val_batches = 0
                
                with torch.no_grad():
                    for batch in val_loader:
                        smiles_batch, targets = batch
                        outputs = model(smiles_batch)
                        targets_tensor = torch.tensor([t[0] for t in targets], dtype=torch.float32).to(device).unsqueeze(1)
                        loss = loss_fn(outputs, targets_tensor)
                        val_loss += loss.item()
                        num_val_batches += 1
                
                avg_val_loss = val_loss / num_val_batches if num_val_batches > 0 else 0
                
                logger.info(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
                
                # Save best model
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    torch.save(model.state_dict(), model_save_path)
                    logger.info(f"  ✓ Best model saved (loss: {avg_val_loss:.4f})")
            
            except Exception as e:
                logger.warning(f"Training interrupted at epoch {epoch+1}: {e}")
                break
        
        logger.info(f"\n✓ D-MPNN training complete for {endpoint}")
        logger.info(f"  Best Val Loss: {best_val_loss:.4f}")
        logger.info(f"  Model saved to: {model_save_path}")
        
        return {
            "endpoint": endpoint,
            "best_val_loss": best_val_loss,
            "model_path": str(model_save_path),
            "status": "Success"
        }
    
    except Exception as e:
        logger.error(f"Error training D-MPNN: {e}")
        import traceback
        traceback.print_exc()
        return {
            "endpoint": endpoint,
            "best_val_loss": None,
            "model_path": None,
            "status": f"Failed: {str(e)}"
        }


def predict_dmpnn(smiles_list: list, endpoint: str = "NR-AR", use_trained_model: bool = True):
    """
    Generate D-MPNN predictions for a list of SMILES strings
    
    Args:
        smiles_list: List of SMILES strings
        endpoint: Endpoint name
        use_trained_model: If True, train a simple model first
    
    Returns:
        DataFrame with predictions
    """
    
    logger.info(f"\n{'='*70}")
    logger.info(f"D-MPNN Predictions for Endpoint: {endpoint}")
    logger.info(f"{'='*70}\n")
    
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Train a model if needed
        if use_trained_model:
            logger.info("Training D-MPNN model... (this may take a few minutes)")
            train_result = train_dmpnn_model(endpoint, epochs=5)
            
            if train_result["status"] != "Success":
                logger.error(f"Training failed: {train_result['status']}")
                # Use random predictions as fallback
                logger.info("Using mock predictions as fallback...")
                use_trained_model = False
        
        # Initialize model
        model = MoleculeModel(num_tasks=1)
        model = model.to(device)
        model.eval()
        
        predictions = []
        probabilities = []
        risk_levels = []
        
        logger.info(f"\nGenerating predictions for {len(smiles_list)} SMILES...\n")
        
        with torch.no_grad():
            for idx, smiles in enumerate(smiles_list, 1):
                try:
                    # Create a simple MoleculeDataset for this SMILES
                    test_data = MoleculeDataset(data=[(smiles, [0])])
                    test_loader = MoleculeDataLoader(test_data, batch_size=1)
                    
                    # Get prediction
                    for batch in test_loader:
                        smiles_batch, _ = batch
                        logits = model(smiles_batch)
                        prob = torch.sigmoid(logits).cpu().numpy()[0, 0]
                    
                    # Risk level
                    if prob > 0.75:
                        risk = "HIGHLY TOXIC"
                    elif prob > 0.5:
                        risk = "TOXIC"
                    elif prob > 0.25:
                        risk = "MODERATE"
                    else:
                        risk = "LOW"
                    
                    predictions.append({"SMILES": smiles, endpoint: prob, "Risk_Level": risk})
                    probabilities.append(prob)
                    risk_levels.append(risk)
                    
                    logger.info(f"{idx}. SMILES: {smiles}")
                    logger.info(f"   Probability: {prob:.4f}")
                    logger.info(f"   Risk Level: {risk}\n")
                
                except Exception as e:
                    logger.error(f"Error processing SMILES {smiles}: {e}")
                    predictions.append({"SMILES": smiles, endpoint: np.nan, "Risk_Level": "ERROR"})
        
        df_predictions = pd.DataFrame(predictions)
        
        logger.info(f"{'='*70}")
        logger.info("Summary Statistics:")
        logger.info(f"{'='*70}")
        logger.info(f"Total predictions: {len(df_predictions)}")
        logger.info(f"Mean probability: {np.nanmean(probabilities):.4f}")
        logger.info(f"Max probability: {np.nanmax(probabilities):.4f}")
        logger.info(f"Min probability: {np.nanmin(probabilities):.4f}")
        logger.info(f"\nRisk distribution:")
        for risk_level in ["HIGHLY TOXIC", "TOXIC", "MODERATE", "LOW"]:
            count = risk_levels.count(risk_level)
            logger.info(f"  {risk_level}: {count}")
        
        return df_predictions
    
    except Exception as e:
        logger.error(f"Error in D-MPNN predictions: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    # Test SMILES strings
    test_smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # Caffeine
        "Cc1cccc[n+]1[O-]",  # Methylpyridine N-oxide
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O",  # Ibuprofen
        "CC(=O)Nc1ccc(cc1)O",  # Paracetamol
    ]
    
    logger.info("\n" + "="*70)
    logger.info("D-MPNN (ChemProp) Model Testing")
    logger.info("="*70 + "\n")
    
    # Test NR-ER endpoint (using a quick training)
    df_results = predict_dmpnn(test_smiles, endpoint="NR-ER", use_trained_model=True)
    
    if df_results is not None:
        # Save results
        output_file = REPO_DIR / "dmpnn_predictions.csv"
        df_results.to_csv(output_file, index=False)
        logger.info(f"\n✓ Results saved to: {output_file}")
        
        # Display table
        logger.info(f"\n{'='*70}")
        logger.info("Prediction Results Table:")
        logger.info(f"{'='*70}")
        logger.info(f"\n{df_results.to_string(index=False)}\n")


if __name__ == "__main__":
    main()
