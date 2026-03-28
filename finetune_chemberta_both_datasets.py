#!/usr/bin/env python
"""
ChemBERTa Fine-Tuning Pipeline - Comprehensive Retraining
Trains ChemBERTa on both TOX21 and 250K ZINC drug datasets with proper fine-tuning
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import logging
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('chemberta_finetuning.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

def print_header(text):
    """Print formatted header"""
    logger.info('\n' + '='*100)
    logger.info(f'{text:^100}')
    logger.info('='*100)

def print_subheader(text):
    """Print formatted subheader"""
    logger.info('\n' + '-'*100)
    logger.info(f'{text}')
    logger.info('-'*100)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from torch.optim import AdamW
    from torch.nn import BCEWithLogitsLoss
    import torch.nn.functional as F
except ImportError:
    print("PyTorch not installed. Installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch"])
    import torch

try:
    from transformers import AutoTokenizer, AutoModel, BertModel, BertTokenizer, get_linear_schedule_with_warmup
except ImportError:
    print("Transformers not installed. Installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers"])
    from transformers import AutoTokenizer, AutoModel, BertModel, BertTokenizer, get_linear_schedule_with_warmup

try:
    from sklearn.metrics import (roc_auc_score, matthews_corrcoef, accuracy_score,
                                 f1_score, recall_score, precision_score, confusion_matrix)
except ImportError:
    print("scikit-learn not installed")

from src.data import DataPipeline
from rdkit import Chem


class StreamlinedSMILESDataset(Dataset):
    """PyTorch Dataset for SMILES and labels with proper tokenization"""
    
    def __init__(self, smiles_list, labels_list, tokenizer, max_length=128):
        self.smiles = smiles_list
        self.labels = np.array(labels_list, dtype=np.float32)
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.smiles)
    
    def __getitem__(self, idx):
        smiles = self.smiles[idx]
        label = self.labels[idx]
        
        # Tokenize SMILES
        encoding = self.tokenizer(
            smiles,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.float32)
        }


class ChemBERTaModel(nn.Module):
    """Fine-tuned ChemBERTa for toxicity classification"""
    
    def __init__(self, pretrained_model="DeepChem/ChemBERTa-77M-MLM", dropout=0.3):
        super().__init__()
        
        try:
            self.bert = AutoModel.from_pretrained(pretrained_model)
        except:
            logger.warning(f"Failed to load {pretrained_model}, using BERT fallback")
            self.bert = BertModel.from_pretrained("bert-base-uncased")
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, 1)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        return logits


class ChemBERTaFinetuner:
    """Comprehensive ChemBERTa fine-tuner"""
    
    def __init__(self):
        print_header('INITIALIZING ChemBERTa FINE-TUNER')
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Device: {self.device}")
        
        # Load tokenizer
        try:
            self.tokenizer = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
            logger.info("✅ ChemBERTa tokenizer loaded")
        except:
            logger.warning("Using BERT tokenizer as fallback")
            self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        
        self.endpoints = [
            'NR-AR', 'NR-AhR', 'NR-AR-LBD', 'NR-ER', 'NR-ER-LBD',
            'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP',
            'SR-p53', 'NR-Aromatase'
        ]
        
        # Create output dirs
        self.models_dir = Path('data/models/chemberta')
        self.results_dir = Path('data/results/chemberta')
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Models directory: {self.models_dir}")
        logger.info(f"Results directory: {self.results_dir}")
    
    def load_and_prepare_data(self, dataset_name):
        """Load and prepare data for fine-tuning"""
        print_subheader(f'Loading {dataset_name} Dataset')
        
        try:
            data_pipeline = DataPipeline()
            
            if dataset_name == "TOX21":
                logger.info("Loading TOX21 dataset...")
                train_df, val_df, test_df, class_weights = data_pipeline.run_phase1()
            elif dataset_name == "250K":
                logger.info("Loading 250K ZINC dataset...")
                zinc_df = data_pipeline.load_zinc250k()
                # Process ZINC dataset
                zinc_clean = data_pipeline.validate_and_clean_tox21(zinc_df)
                zinc_clean = data_pipeline.mask_missing_labels(zinc_clean)
                train_df, val_df, test_df = data_pipeline.stratified_split(zinc_clean)
                class_weights = data_pipeline.compute_class_weights(train_df)
            else:
                raise ValueError(f"Unknown dataset: {dataset_name}")
            
            logger.info(f"✅ {dataset_name} loaded successfully")
            logger.info(f"   Train: {len(train_df)} compounds")
            logger.info(f"   Val: {len(val_df)} compounds")
            logger.info(f"   Test: {len(test_df)} compounds")
            
            return train_df, val_df, test_df, class_weights
        
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            import traceback
            traceback.print_exc()
            return None, None, None, None
    
    def canonicalize_smiles(self, smiles):
        """Canonicalize SMILES string"""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                return Chem.MolToSmiles(mol)
        except:
            pass
        return smiles
    
    def prepare_endpoint_data(self, train_df, val_df, test_df, endpoint):
        """Prepare data for a specific endpoint"""
        
        # Select rows where endpoint has valid label
        train_mask = train_df[endpoint].notna()
        val_mask = val_df[endpoint].notna()
        test_mask = test_df[endpoint].notna()
        
        train_data = train_df[train_mask].copy()
        val_data = val_df[val_mask].copy()
        test_data = test_df[test_mask].copy()
        
        # Canonicalize SMILES
        logger.info(f"Canonicalizing SMILES for {endpoint}...")
        train_data['smiles'] = train_data['smiles'].apply(self.canonicalize_smiles)
        val_data['smiles'] = val_data['smiles'].apply(self.canonicalize_smiles)
        test_data['smiles'] = test_data['smiles'].apply(self.canonicalize_smiles)
        
        # Remove invalid SMILES
        train_data = train_data[train_data['smiles'].notna()]
        val_data = val_data[val_data['smiles'].notna()]
        test_data = test_data[test_data['smiles'].notna()]
        
        logger.info(f"[OK] Data prepared for {endpoint}")
        logger.info(f"   Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")
        return train_data, val_data, test_data
    
    def train_endpoint_model(self, train_data, val_data, test_data, endpoint,
                            epochs=30, batch_size=16, learning_rate=2e-5):
        """Fine-tune model for a single endpoint"""
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Fine-tuning ChemBERTa for: {endpoint}")
        logger.info(f"{'='*80}")
        logger.info(f"Epochs: {epochs} | Batch Size: {batch_size} | LR: {learning_rate}")
        
        # Prepare datasets
        train_smiles = train_data['smiles'].tolist()
        train_labels = train_data[endpoint].fillna(0).astype(int).tolist()
        
        val_smiles = val_data['smiles'].tolist()
        val_labels = val_data[endpoint].fillna(0).astype(int).tolist()
        
        test_smiles = test_data['smiles'].tolist()
        test_labels = test_data[endpoint].fillna(0).astype(int).tolist()
        
        # Create datasets
        train_dataset = StreamlinedSMILESDataset(train_smiles, train_labels, self.tokenizer)
        val_dataset = StreamlinedSMILESDataset(val_smiles, val_labels, self.tokenizer)
        test_dataset = StreamlinedSMILESDataset(test_smiles, test_labels, self.tokenizer)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=0)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=0)
        
        # Initialize model
        model = ChemBERTaModel()
        model = model.to(self.device)
        
        # Optimizer and scheduler
        optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=0, num_training_steps=total_steps
        )
        loss_fn = BCEWithLogitsLoss()
        
        # Training loop
        best_val_auc = 0
        best_model_path = self.models_dir / f"chemberta_{endpoint}_best.pt"
        
        history = {
            'epoch': [],
            'train_loss': [],
            'val_auc': [],
            'val_accuracy': [],
            'val_f1': [],
            'val_recall': []
        }
        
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
                scheduler.step()
                
                total_loss += loss.item()
            
            avg_train_loss = total_loss / len(train_loader)
            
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
            val_preds = np.array(val_preds)
            val_true = np.array(val_true)
            val_pred_binary = (val_preds > 0.5).astype(int)
            
            val_auc = roc_auc_score(val_true, val_preds)
            val_acc = accuracy_score(val_true, val_pred_binary)
            val_f1 = f1_score(val_true, val_pred_binary, zero_division=0)
            val_recall = recall_score(val_true, val_pred_binary, zero_division=0)
            
            # Store history
            history['epoch'].append(epoch + 1)
            history['train_loss'].append(avg_train_loss)
            history['val_auc'].append(val_auc)
            history['val_accuracy'].append(val_acc)
            history['val_f1'].append(val_f1)
            history['val_recall'].append(val_recall)
            
            # Log progress
            if (epoch + 1) % max(1, epochs // 5) == 0 or epoch == 0:
                logger.info(f"Epoch {epoch+1:3d}/{epochs} | Loss: {avg_train_loss:.4f} | "
                           f"AUC: {val_auc:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f}")
            
            # Save best model
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_auc': best_val_auc,
                    'config': {'endpoint': endpoint}
                }, best_model_path)
        
        # Test set evaluation
        logger.info(f"Evaluating on test set...")
        model.eval()
        test_preds = []
        test_true = []
        
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].cpu().numpy()
                
                logits = model(input_ids, attention_mask)
                probs = torch.sigmoid(logits).cpu().numpy()
                
                test_preds.extend(probs.flatten())
                test_true.extend(labels)
        
        test_preds = np.array(test_preds)
        test_true = np.array(test_true)
        test_pred_binary = (test_preds > 0.5).astype(int)
        
        test_auc = roc_auc_score(test_true, test_preds)
        test_acc = accuracy_score(test_true, test_pred_binary)
        test_f1 = f1_score(test_true, test_pred_binary, zero_division=0)
        test_recall = recall_score(test_true, test_pred_binary, zero_division=0)
        test_precision = precision_score(test_true, test_pred_binary, zero_division=0)
        test_mcc = matthews_corrcoef(test_true, test_pred_binary)
        
        logger.info(f"\n{'='*80}")
        logger.info(f"[COMPLETE] FINAL METRICS for {endpoint}")
        logger.info(f"{'='*80}")
        logger.info(f"Test AUC: {test_auc:.4f}")
        logger.info(f"Test Accuracy: {test_acc:.4f}")
        logger.info(f"Test F1-Score: {test_f1:.4f}")
        logger.info(f"Test Recall: {test_recall:.4f}")
        logger.info(f"Test Precision: {test_precision:.4f}")
        logger.info(f"Test MCC: {test_mcc:.4f}")
        logger.info(f"Best Model: {best_model_path}")
        
        return {
            'endpoint': endpoint,
            'best_val_auc': best_val_auc,
            'test_auc': test_auc,
            'test_accuracy': test_acc,
            'test_f1': test_f1,
            'test_recall': test_recall,
            'test_precision': test_precision,
            'test_mcc': test_mcc,
            'history': history
        }
    
    def finetune_on_dataset(self, dataset_name, epochs=30, batch_size=16):
        """Comprehensive fine-tuning on a single dataset"""
        
        print_header(f'ChemBERTa Fine-Tuning on {dataset_name}')
        
        # Load data
        train_df, val_df, test_df, class_weights = self.load_and_prepare_data(dataset_name)
        
        if train_df is None:
            logger.error(f"Failed to load {dataset_name}")
            return []
        
        # Fine-tune for each endpoint
        all_results = []
        
        for idx, endpoint in enumerate(self.endpoints, 1):
            logger.info(f"\n[{idx}/{len(self.endpoints)}] Processing endpoint: {endpoint}")
            
            try:
                # Prepare data for this endpoint
                train_ep, val_ep, test_ep = self.prepare_endpoint_data(
                    train_df, val_df, test_df, endpoint
                )
                
                # Fine-tune
                results = self.train_endpoint_model(
                    train_ep, val_ep, test_ep, endpoint,
                    epochs=epochs, batch_size=batch_size
                )
                
                all_results.append(results)
                
            except Exception as e:
                logger.error(f"Error training {endpoint}: {e}")
                import traceback
                traceback.print_exc()
        
        # Save summary
        summary_df = pd.DataFrame([
            {
                'endpoint': r['endpoint'],
                'best_val_auc': r['best_val_auc'],
                'test_auc': r['test_auc'],
                'test_accuracy': r['test_accuracy'],
                'test_f1': r['test_f1'],
                'test_recall': r['test_recall'],
                'test_precision': r['test_precision'],
                'test_mcc': r['test_mcc']
            }
            for r in all_results
        ])
        
        summary_file = self.results_dir / f"chemberta_metrics_{dataset_name.lower()}_summary.csv"
        summary_df.to_csv(summary_file, index=False)
        logger.info(f"\n[SUCCESS] Summary saved to: {summary_file}")
        
        return all_results
    
    def finetune_both_datasets(self, epochs=30, batch_size=16):
        """Fine-tune on both TOX21 and 250K datasets"""
        
        print_header('ChemBERTa Fine-Tuning on TOX21 and 250K Datasets')
        
        logger.info(f"Configuration:")
        logger.info(f"  Epochs: {epochs}")
        logger.info(f"  Batch Size: {batch_size}")
        logger.info(f"  Device: {self.device}")
        logger.info(f"  Endpoints: {len(self.endpoints)}")
        
        # Fine-tune on TOX21
        logger.info("\n" + "="*100)
        logger.info("PHASE 1: Fine-tuning on TOX21 Dataset")
        logger.info("="*100)
        
        try:
            tox21_results = self.finetune_on_dataset("TOX21", epochs=epochs, batch_size=batch_size)
            logger.info(f"\n[COMPLETE] TOX21 fine-tuning completed: {len(tox21_results)} endpoints")
        except Exception as e:
            logger.error(f"TOX21 fine-tuning error: {e}")
            tox21_results = []
        
        # Fine-tune on 250K
        logger.info("\n" + "="*100)
        logger.info("PHASE 2: Fine-tuning on 250K ZINC Dataset")
        logger.info("="*100)
        
        try:
            zinc250k_results = self.finetune_on_dataset("250K", epochs=epochs, batch_size=batch_size)
            logger.info(f"\n[COMPLETE] 250K fine-tuning completed: {len(zinc250k_results)} endpoints")
        except Exception as e:
            logger.error(f"250K fine-tuning error: {e}")
            zinc250k_results = []
        
        # Summary
        print_header('ChemBERTa Fine-Tuning Complete')
        
        logger.info(f"[OK] TOX21 Results: {len(tox21_results)}/12 endpoints")
        if tox21_results:
            tox21_auc = np.mean([r['test_auc'] for r in tox21_results])
            logger.info(f"   Average Test AUC: {tox21_auc:.4f}")
        
        logger.info(f"\n[OK] 250K Results: {len(zinc250k_results)}/12 endpoints")
        if zinc250k_results:
            zinc250k_auc = np.mean([r['test_auc'] for r in zinc250k_results])
            logger.info(f"   Average Test AUC: {zinc250k_auc:.4f}")
        
        logger.info(f"\n[SUCCESS] Models saved to: {self.models_dir}")
        logger.info(f"[SUCCESS] Results saved to: {self.results_dir}")
        
        return tox21_results, zinc250k_results


def main():
    """Main execution"""
    
    start_time = datetime.now()
    logger.info(f"Started: {start_time}")
    
    try:
        # Initialize fine-tuner
        finetuner = ChemBERTaFinetuner()
        
        # Fine-tune on both datasets
        tox21_results, zinc250k_results = finetuner.finetune_both_datasets(
            epochs=30,
            batch_size=16
        )
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds() / 60
        
        logger.info(f"\n{'='*100}")
        logger.info(f"✅ PIPELINE COMPLETE")
        logger.info(f"{'='*100}")
        logger.info(f"Duration: {duration:.2f} minutes")
        logger.info(f"Ended: {end_time}")
        
    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
