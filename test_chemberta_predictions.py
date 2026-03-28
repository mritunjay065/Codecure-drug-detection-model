"""
Test script for ChemBERTa model predictions on NR-AR endpoint
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add src to path
REPO_DIR = Path(__file__).resolve().parent
SRC_DIR = REPO_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

try:
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer, BertModel, BertTokenizer
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger.error("PyTorch or Transformers not installed")
    sys.exit(1)


class ChemBERTaClassifier(nn.Module):
    """Fine-tuned ChemBERTa for toxicity classification"""
    
    def __init__(self, pretrained_model: str = "DeepChem/ChemBERTa-77M-MLM",
                 num_labels: int = 1, dropout_rate: float = 0.3):
        super().__init__()
        
        try:
            from transformers import AutoModel
            self.bert = AutoModel.from_pretrained(pretrained_model)
        except:
            logger.warning(f"Could not load {pretrained_model}, using BERT fallback")
            self.bert = BertModel.from_pretrained("bert-base-uncased")
        
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        return logits


def predict_chemberta(smiles_list: list, endpoint: str = "NR-AR"):
    """
    Generate ChemBERTa predictions for a list of SMILES strings
    
    Args:
        smiles_list: List of SMILES strings
        endpoint: Endpoint name (default: NR-AR)
    
    Returns:
        DataFrame with SMILES, endpoint, probability, and risk level
    """
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Load tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
        logger.info("✓ Loaded ChemBERTa tokenizer")
    except:
        logger.warning("Falls back to BERT tokenizer")
        tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    
    # Load model
    model_path = REPO_DIR / "models" / "chemberta" / f"{endpoint}_best.pt"
    
    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        logger.info(f"Available endpoints: Check models/chemberta/ directory")
        return None
    
    logger.info(f"Loading ChemBERTa model from: {model_path}")
    model = ChemBERTaClassifier()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    logger.info("✓ Model loaded successfully")
    
    predictions = []
    probabilities = []
    risk_levels = []
    
    logger.info(f"\n{'='*70}")
    logger.info(f"ChemBERTa Predictions for Endpoint: {endpoint}")
    logger.info(f"{'='*70}\n")
    
    with torch.no_grad():
        for idx, smiles in enumerate(smiles_list, 1):
            try:
                # Tokenize
                encoding = tokenizer(
                    smiles,
                    max_length=128,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt'
                )
                
                input_ids = encoding['input_ids'].to(device)
                attention_mask = encoding['attention_mask'].to(device)
                
                # Predict
                logits = model(input_ids, attention_mask)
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
    logger.info("ChemBERTa Model Testing")
    logger.info("="*70 + "\n")
    
    # Test NR-AR endpoint
    df_results = predict_chemberta(test_smiles, endpoint="NR-AR")
    
    if df_results is not None:
        # Save results
        output_file = REPO_DIR / "chemberta_predictions.csv"
        df_results.to_csv(output_file, index=False)
        logger.info(f"\n✓ Results saved to: {output_file}")
        
        # Display table
        logger.info(f"\n{'='*70}")
        logger.info("Prediction Results Table:")
        logger.info(f"{'='*70}")
        logger.info(f"\n{df_results.to_string(index=False)}\n")


if __name__ == "__main__":
    main()
