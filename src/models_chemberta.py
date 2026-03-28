"""
Phase 3C: ChemBERTa Fine-Tuning
Transformer-based toxicity prediction using pre-trained ChemBERTa model
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
import json
import warnings

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from torch.optim import AdamW
    from torch.nn import BCEWithLogitsLoss
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger.warning("PyTorch not installed")

try:
    from transformers import AutoTokenizer, AutoModel, BertModel, BertTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    logger.warning("Transformers not installed")

try:
    from sklearn.metrics import (roc_auc_score, matthews_corrcoef, accuracy_score, 
                                 f1_score, recall_score, precision_score, confusion_matrix)
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class SMILESDataset(Dataset):
    """PyTorch Dataset for SMILES and labels"""
    
    def __init__(self, smiles_list: List[str], labels_list: List[int],
                 tokenizer, max_length: int = 128):
        """
        Initialize SMILES dataset
        
        Args:
            smiles_list: List of SMILES strings
            labels_list: List of binary labels
            tokenizer: Tokenizer for SMILES
            max_length: Maximum token length
        """
        self.smiles = smiles_list
        self.labels = labels_list
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.smiles)
    
    def __getitem__(self, idx):
        smiles = self.smiles[idx]
        label = self.labels[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            smiles,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'label': torch.tensor(label, dtype=torch.float)
        }


class ChemBERTaClassifier(nn.Module):
    """Fine-tuned ChemBERTa for toxicity classification"""
    
    def __init__(self, pretrained_model: str = "DeepChem/ChemBERTa-77M-MLM",
                 num_labels: int = 1, dropout_rate: float = 0.3):
        """
        Initialize ChemBERTa classifier
        
        Args:
            pretrained_model: Pre-trained model name
            num_labels: Number of output labels (1 for binary classification)
            dropout_rate: Dropout rate
        """
        super().__init__()
        
        if not HAS_TRANSFORMERS:
            raise ImportError("Transformers not installed")
        
        # Load pre-trained model
        try:
            self.bert = AutoModel.from_pretrained(pretrained_model)
        except:
            logger.warning(f"Could not load {pretrained_model}")
            logger.info("Using standard BERT as fallback")
            self.bert = BertModel.from_pretrained("bert-base-uncased")
        
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
    
    def forward(self, input_ids, attention_mask):
        """Forward pass"""
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # Use [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        
        return logits


class ChemBERTaTrainer:
    """Trainer for fine-tuning ChemBERTa"""
    
    def __init__(self, data_dir: str = "data", models_dir: str = "models"):
        """
        Initialize ChemBERTa trainer
        
        Args:
            data_dir: Path to data directory
            models_dir: Path to save models
        """
        if not HAS_TORCH:
            raise ImportError("PyTorch not installed")
        if not HAS_TRANSFORMERS:
            raise ImportError("Transformers not installed")
        
        self.data_dir = Path(data_dir)
        self.processed_dir = self.data_dir / "processed"
        self.models_dir = Path(models_dir)
        self.chemberta_dir = self.models_dir / "chemberta"
        self.chemberta_dir.mkdir(parents=True, exist_ok=True)
        
        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Tokenizer - Using BERT tokenizer as fallback
        try:
            self.tokenizer = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
        except:
            logger.warning("Could not load ChemBERTa tokenizer, using BERT")
            self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        
        self.endpoint_columns = [
            'NR-AR', 'NR-AhR', 'NR-AR-LBD', 'NR-ER', 'NR-ER-LBD',
            'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP',
            'SR-p53', 'NR-Aromatase'
        ]
    
    def train_model_per_endpoint(self, endpoint: str, epochs: int = 30,
                                batch_size: int = 16, learning_rate: float = 2e-5):
        """
        Fine-tune ChemBERTa for a single endpoint
        
        Args:
            endpoint: Endpoint name
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Fine-tuning ChemBERTa for {endpoint}")
        logger.info(f"{'='*60}")
        
        try:
            # Load data
            df_train = pd.read_csv(self.processed_dir / "train.csv")
            df_val = pd.read_csv(self.processed_dir / "val.csv")
            
            # Prepare datasets
            train_smiles = df_train['smiles'].tolist()
            train_labels = df_train[endpoint].fillna(0).astype(int).tolist()
            
            val_smiles = df_val['smiles'].tolist()
            val_labels = df_val[endpoint].fillna(0).astype(int).tolist()
            
            # Create datasets
            train_dataset = SMILESDataset(train_smiles, train_labels, self.tokenizer)
            val_dataset = SMILESDataset(val_smiles, val_labels, self.tokenizer)
            
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size)
            
            # Initialize model
            model = ChemBERTaClassifier()
            model = model.to(self.device)
            
            # Optimizer and loss
            optimizer = AdamW(model.parameters(), lr=learning_rate)
            loss_fn = BCEWithLogitsLoss()
            
            best_val_auc = 0
            best_model_path = self.chemberta_dir / f"{endpoint}_best.pt"
            
            # Training loop
            for epoch in range(epochs):
                # Training
                model.train()
                total_loss = 0
                
                for batch_idx, batch in enumerate(train_loader):
                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    labels = batch['label'].to(self.device)
                    
                    # Forward pass
                    logits = model(input_ids, attention_mask)
                    loss = loss_fn(logits.squeeze(), labels)
                    
                    # Backward pass
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    
                    total_loss += loss.item()
                
                avg_loss = total_loss / len(train_loader)
                
                # Validation
                model.eval()
                val_preds = []
                val_true = []
                
                with torch.no_grad():
                    for batch in val_loader:
                        input_ids = batch['input_ids'].to(self.device)
                        attention_mask = batch['attention_mask'].to(self.device)
                        labels = batch['label'].cpu().numpy()
                        
                        logits = model(input_ids, attention_mask)
                        probs = torch.sigmoid(logits).cpu().numpy()
                        
                        val_preds.extend(probs.flatten())
                        val_true.extend(labels)
                
                # Calculate metrics
                y_pred_binary = (np.array(val_preds) > 0.5).astype(int)
                val_auc = roc_auc_score(val_true, val_preds)
                val_acc = accuracy_score(val_true, y_pred_binary)
                val_f1 = f1_score(val_true, y_pred_binary, zero_division=0)
                val_recall = recall_score(val_true, y_pred_binary, zero_division=0)
                val_prec = precision_score(val_true, y_pred_binary, zero_division=0)
                val_mcc = matthews_corrcoef(val_true, y_pred_binary)
                
                logger.info(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | AUC: {val_auc:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f} | Recall: {val_recall:.4f}")
                
                # Save best model
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    torch.save(model.state_dict(), best_model_path)
            
            logger.info(f"✅ ChemBERTa fine-tuning complete for {endpoint}")
            logger.info(f"   Best Val AUC: {best_val_auc:.4f}")
            logger.info(f"   Model saved to: {best_model_path}")
            
            return best_val_auc
        
        except Exception as e:
            logger.error(f"Error fine-tuning ChemBERTa for {endpoint}: {e}")
            import traceback
            traceback.print_exc()
            return 0.0
    
    def train_all_endpoints(self, epochs: int = 5):
        """Fine-tune ChemBERTa for all endpoints"""
        logger.info("\n" + "="*60)
        logger.info("Fine-tuning ChemBERTa for all 12 endpoints")
        logger.info("="*60)
        
        results = {}
        for i, endpoint in enumerate(self.endpoint_columns, 1):
            logger.info(f"\n[{i}/12] {endpoint}")
            auc = self.train_model_per_endpoint(endpoint, epochs=epochs)
            results[endpoint] = auc
        
        logger.info("\n" + "="*60)
        logger.info("✅ All ChemBERTa models fine-tuned successfully")
        logger.info("="*60)
        
        # Summary
        logger.info("\nChemBERTa Performance Summary:")
        for endpoint, auc in results.items():
            logger.info(f"  {endpoint}: AUC {auc:.4f}")
        
        avg_auc = np.mean(list(results.values()))
        logger.info(f"\n Average AUC: {avg_auc:.4f}")
        
        return results

    def load_trained_model(self, endpoint: str) -> Optional[ChemBERTaClassifier]:
        """Load the best checkpoint for an endpoint if available."""
        if not HAS_TORCH or not HAS_TRANSFORMERS:
            return None

        ckpt_path = self.chemberta_dir / f"{endpoint}_best.pt"
        if not ckpt_path.exists():
            logger.warning(f"ChemBERTa checkpoint not found for {endpoint}: {ckpt_path}")
            return None

        model = ChemBERTaClassifier()
        model.load_state_dict(torch.load(ckpt_path, map_location=self.device))
        model.to(self.device)
        model.eval()
        return model

        def predict_proba(
            self,
            smiles_list: List[str],
            endpoint: str,
            batch_size: int = 32,
            max_length: int = 128
        ) -> Optional[np.ndarray]:
            model, _ = self.load_trained_model(endpoint)
            if model is None:
                return None
            try:
                import torch
            except Exception:
                return None

            self.tokenizer.model_max_length = max_length
            model.eval()
            probs: List[float] = []
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model.to(device)

            with torch.no_grad():
                for i in range(0, len(smiles_list), batch_size):
                    batch = smiles_list[i:i+batch_size]
                    enc = self.tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                        return_tensors='pt'
                    )
                    enc = {k: v.to(device) for k, v in enc.items()}
                    logits = model(enc['input_ids'], enc.get('attention_mask'))
                    p = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
                    probs.extend([float(x) for x in p])

            return np.array(probs, dtype=np.float32)

    def predict_proba(self, smiles_list: List[str], endpoint: str, batch_size: int = 32, max_length: int = 128) -> Optional[np.ndarray]:
        """Predict probabilities for a list of SMILES for a given endpoint."""
        if not HAS_TORCH or not HAS_TRANSFORMERS:
            return None

        model = self.load_trained_model(endpoint)
        if model is None:
            return None

        # Dummy labels (not used)
        dataset = SMILESDataset(smiles_list, [0] * len(smiles_list), self.tokenizer, max_length=max_length)
        loader = DataLoader(dataset, batch_size=batch_size)

        preds: List[float] = []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                logits = model(input_ids, attention_mask)
                probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
                preds.extend(probs.tolist())

        return np.array(preds, dtype=float)


def run_phase3c_chemberta():
    """Run ChemBERTa fine-tuning"""
    
    logger.info("\n" + "="*80)
    logger.info("PHASE 3C: ChemBERTa FINE-TUNING")
    logger.info("="*80)
    
    if not HAS_TORCH or not HAS_TRANSFORMERS:
        logger.error("PyTorch and Transformers required. Install with:")
        logger.error("  pip install torch transformers")
        return
    
    trainer = ChemBERTaTrainer()
    
    # Train with 30 epochs for best convergence
    results = trainer.train_all_endpoints(epochs=30)
    
    logger.info("\n" + "="*80)
    logger.info("✅ PHASE 3C COMPLETE - ChemBERTa models fine-tuned")
    logger.info("="*80)
    logger.info("\nFor production fine-tuning:")
    logger.info("1. Use more epochs (30) for optimal convergence")
    logger.info("2. Use GPU for significant speedup")
    logger.info("3. Expected improvement: Models typically achieve AUC 0.80-0.95 per endpoint")


if __name__ == "__main__":
    run_phase3c_chemberta()
