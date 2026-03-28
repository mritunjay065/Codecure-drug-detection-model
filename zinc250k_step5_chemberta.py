"""
Step 5: ZINC250K ChemBERTa Fine-tuning (Simplified)
Fine-tune pre-trained ChemBERTa on ZINC250K molecular properties
Simpler approach without complex Trainer configuration
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import torch
import logging
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data"
ZINC_DIR = DATA_DIR / "zinc250k"
PROCESSED_DIR = ZINC_DIR / "processed"
MODELS_DIR = REPO_DIR / "models" / "zinc250k_chemberta"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "DeepChem/ChemBERTa-77M-MLM"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MoleculePropertyDataset(Dataset):
    """Simple dataset for molecule properties"""
    
    def __init__(self, smiles_list, properties, tokenizer, property_name, max_length=256):
        self.smiles = smiles_list
        self.properties = properties
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Normalize properties to 0-1 range
        self.min_val = properties.min()
        self.max_val = properties.max()
        self.normalized = (properties - self.min_val) / (self.max_val - self.min_val + 1e-8)
    
    def __len__(self):
        return len(self.smiles)
    
    def __getitem__(self, idx):
        smiles = str(self.smiles[idx]).strip()
        prop_value = self.normalized[idx]
        
        # Convert to class (0-4)
        label = min(int(prop_value * 5), 4)
        
        try:
            encoded = self.tokenizer(
                smiles,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            return {
                'input_ids': encoded['input_ids'].squeeze(0),
                'attention_mask': encoded['attention_mask'].squeeze(0),
                'labels': torch.tensor(label, dtype=torch.long)
            }
        except:
            # Return zeros on tokenization error
            return {
                'input_ids': torch.zeros(self.max_length, dtype=torch.long),
                'attention_mask': torch.zeros(self.max_length, dtype=torch.long),
                'labels': torch.tensor(2, dtype=torch.long)  # Middle class
            }

def train_epoch(model, train_loader, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    progress_bar = tqdm(train_loader, desc="Training")
    for batch_idx, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad()
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        progress_bar.set_postfix({'loss': loss.item()})
        
        if batch_idx % 100 == 0 and batch_idx > 0:
            logger.info(f"  Batch {batch_idx}: Loss = {loss.item():.4f}")
    
    return total_loss / len(train_loader)

def evaluate(model, eval_loader, device):
    """Evaluate model"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(eval_loader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            total_loss += loss.item()
            
            # Classification accuracy
            logits = outputs.logits
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    avg_loss = total_loss / len(eval_loader)
    accuracy = correct / total
    
    return avg_loss, accuracy

def fine_tune_property(property_name):
    """Fine-tune ChemBERTa for a specific property"""
    logger.info(f"\n{'='*80}")
    logger.info(f"Fine-tuning ChemBERTa for {property_name}")
    logger.info(f"{'='*80}\n")
    
    # Load data
    logger.info(f"Loading data for {property_name}...")
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    
    # Load tokenizer and model
    logger.info(f"Loading pre-trained ChemBERTa...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=5,  # 5 property classes
        trust_remote_code=True
    )
    model.to(DEVICE)
    
    # Create datasets
    logger.info("Creating datasets...")
    train_dataset = MoleculePropertyDataset(
        train_df['smiles'].values,
        train_df[property_name].values,
        tokenizer,
        property_name
    )
    
    val_dataset = MoleculePropertyDataset(
        val_df['smiles'].values,
        val_df[property_name].values,
        tokenizer,
        property_name
    )
    
    # Create dataloaders
    batch_size = 16  # 16 for 8GB VRAM (GPU-optimized)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Val samples: {len(val_dataset)}")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Training setup
    optimizer = AdamW(model.parameters(), lr=2e-5)
    num_epochs = 1  # 1 epoch for large dataset
    
    logger.info(f"\nStarting training for {num_epochs} epoch(s)...")
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        logger.info(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, DEVICE)
        logger.info(f"✓ Train Loss: {train_loss:.4f}")
        
        # Validate (every 5000 samples during training to save time)
        if epoch == num_epochs - 1:  # Full validation at end
            val_loss, val_acc = evaluate(model, val_loader, DEVICE)
            logger.info(f"✓ Val Loss: {val_loss:.4f}, Val Accuracy: {val_acc:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                model_path = MODELS_DIR / f"{property_name}_best.pt"
                torch.save(model.state_dict(), str(model_path))
                logger.info(f"✓ Best model saved: {model_path}")
    
    # Save final model
    model_dir = MODELS_DIR / f"{property_name}_model"
    model_dir.mkdir(exist_ok=True)
    model.save_pretrained(str(model_dir))
    logger.info(f"✓ Final model saved: {model_dir}")
    
    return model, tokenizer

def test_predictions(model, tokenizer, test_df, property_name):
    """Generate test predictions"""
    logger.info(f"\nGenerating test predictions for {property_name}...")
    
    model.eval()
    predictions = []
    
    with torch.no_grad():
        for smiles in test_df['smiles'].values[:50]:  # First 50 for testing
            try:
                encoded = tokenizer(
                    str(smiles).strip(),
                    max_length=256,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt'
                )
                
                input_ids = encoded['input_ids'].to(DEVICE)
                attention_mask = encoded['attention_mask'].to(DEVICE)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                pred_class = torch.argmax(logits, dim=1).item()
                predictions.append(pred_class)
            except:
                predictions.append(2)  # Default to middle class
    
    logger.info(f"Sample predictions (first 10): {predictions[:10]}")
    return predictions

def main():
    """Main fine-tuning pipeline"""
    logger.info("\n" + "="*80)
    logger.info("ZINC250K CHEMBERTA FINE-TUNING (SIMPLIFIED)")
    logger.info("="*80)
    logger.info(f"Device: {DEVICE}\n")
    
    # Load test data for evaluation
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    
    results = {}
    
    for prop in ['logP', 'qed', 'SAS']:
        try:
            logger.info(f"\n{'='*80}")
            logger.info(f"Processing {prop}...")
            logger.info(f"{'='*80}")
            
            model, tokenizer = fine_tune_property(prop)
            preds = test_predictions(model, tokenizer, test_df, prop)
            results[prop] = {
                'status': 'success',
                'n_predictions': len(preds)
            }
        except Exception as e:
            logger.error(f"Error training {prop}: {e}")
            import traceback
            traceback.print_exc()
            results[prop] = {
                'status': 'failed',
                'error': str(e)
            }
    
    # Summary
    logger.info("\n" + "="*80)
    logger.info("CHEMBERTA FINE-TUNING SUMMARY")
    logger.info("="*80 + "\n")
    
    for prop, result in results.items():
        status = result['status']
        logger.info(f"{prop}: {status}")
        if status == 'success':
            logger.info(f"  Predictions generated: {result['n_predictions']}")
        else:
            logger.info(f"  Error: {result.get('error', 'Unknown')}")
    
    logger.info("\n" + "="*80)
    logger.info("✓ ZINC250K CHEMBERTA FINE-TUNING COMPLETE")
    logger.info("="*80)

if __name__ == "__main__":
    main()
