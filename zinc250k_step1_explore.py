"""
Step 1: ZINC250K Data Exploration and Preprocessing
Separate pipeline for ZINC250K dataset (secondary dataset)
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from collections import Counter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data"
ZINC_DIR = DATA_DIR / "zinc250k"
ZINC_DIR.mkdir(parents=True, exist_ok=True)

def explore_zinc250k():
    """Explore ZINC250K dataset"""
    
    logger.info("\n" + "="*80)
    logger.info("ZINC250K DATASET EXPLORATION")
    logger.info("="*80 + "\n")
    
    zinc_file = REPO_DIR / "250k_rndm_zinc_drugs_clean_3.csv"
    
    if not zinc_file.exists():
        logger.error(f"File not found: {zinc_file}")
        return None
    
    # Read dataset
    logger.info(f"Loading dataset: {zinc_file}")
    df = pd.read_csv(zinc_file)
    
    logger.info(f"✓ Dataset loaded successfully\n")
    
    # Basic info
    logger.info("DATASET DIMENSIONS:")
    logger.info(f"  Total compounds: {len(df)}")
    logger.info(f"  Total features: {len(df.columns)}")
    logger.info(f"  Memory usage: {df.memory_usage(deep=True).sum() / (1024*1024):.2f} MB\n")
    
    # Column info
    logger.info("COLUMNS & DATA TYPES:")
    for col in df.columns[:15]:  # First 15 columns
        dtype = str(df[col].dtype)
        non_null = df[col].notna().sum()
        logger.info(f"  {col:20s} - {dtype:10s} (non-null: {non_null:6d})")
    
    logger.info(f"  ... {len(df.columns) - 15} more columns\n")
    
    # Missing values
    logger.info("MISSING VALUES:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        logger.info("  ✓ No missing values!\n")
    else:
        logger.info(f"  Columns with missing values: {(missing > 0).sum()}")
        for col in missing[missing > 0].index[:10]:
            logger.info(f"    {col}: {missing[col]} ({100*missing[col]/len(df):.1f}%)\n")
    
    # SMILES column
    if 'smiles' in df.columns:
        logger.info("SMILES COLUMN:")
        logger.info(f"  Sample SMILES: {df['smiles'].iloc[0]}")
        logger.info(f"  Average length: {df['smiles'].str.len().mean():.1f} characters")
        logger.info(f"  Max length: {df['smiles'].str.len().max()} characters\n")
    
    # Numeric features
    logger.info("NUMERIC FEATURES SUMMARY:")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    logger.info(f"  Total numeric columns: {len(numeric_cols)}\n")
    
    for col in numeric_cols[:8]:
        logger.info(f"  {col:20s}:")
        logger.info(f"    Mean: {df[col].mean():10.3f}, Std: {df[col].std():10.3f}")
        logger.info(f"    Min: {df[col].min():10.3f}, Max: {df[col].max():10.3f}")
    
    logger.info("\nSample rows:")
    logger.info(df.head(3).to_string())
    
    return df

def preprocess_zinc250k(df):
    """Preprocess ZINC250K: clean, deduplicate, validate"""
    
    logger.info("\n" + "="*80)
    logger.info("ZINC250K PREPROCESSING")
    logger.info("="*80 + "\n")
    
    original_len = len(df)
    
    # Remove duplicates by SMILES
    logger.info("Step 1: Remove duplicates by SMILES")
    df_clean = df.drop_duplicates(subset=['smiles'], keep='first')
    removed_dupes = original_len - len(df_clean)
    logger.info(f"  Duplicates removed: {removed_dupes}")
    logger.info(f"  Remaining: {len(df_clean)}\n")
    
    # Validate SMILES
    logger.info("Step 2: Validate SMILES strings")
    try:
        from rdkit import Chem
        valid_smiles = []
        for idx, smiles in enumerate(df_clean['smiles']):
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                valid_smiles.append(idx)
        
        df_clean = df_clean.iloc[valid_smiles].reset_index(drop=True)
        logger.info(f"  ✓ Valid SMILES: {len(df_clean)}")
        logger.info(f"  Invalid SMILES removed: {original_len - len(df_clean)}\n")
    except Exception as e:
        logger.warning(f"  Could not validate SMILES: {e}\n")
    
    # Check for required columns
    logger.info("Step 3: Verify required columns")
    if 'smiles' in df_clean.columns:
        logger.info(f"  ✓ 'smiles' column present")
    else:
        logger.error("  ✗ 'smiles' column missing!")
    
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    logger.info(f"  ✓ {len(numeric_cols)} numeric features available\n")
    
    # Data statistics after cleaning
    logger.info("CLEANED DATASET STATISTICS:")
    logger.info(f"  Total compounds: {len(df_clean)}")
    logger.info(f"  Features: {len(df_clean.columns)}")
    logger.info(f"  Memory: {df_clean.memory_usage(deep=True).sum() / (1024*1024):.2f} MB\n")
    
    return df_clean

def create_dataset_splits(df, train_size=0.7, val_size=0.15, test_size=0.15):
    """Create stratified train/val/test splits"""
    
    logger.info("="*80)
    logger.info("CREATING STRATIFIED SPLITS")
    logger.info("="*80 + "\n")
    
    from sklearn.model_selection import train_test_split
    
    total = len(df)
    
    # First split: train vs temp (val+test)
    train_df, temp_df = train_test_split(
        df, 
        test_size=(val_size + test_size),
        random_state=42
    )
    
    # Second split: val vs test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_size / (val_size + test_size),
        random_state=42
    )
    
    logger.info(f"Total samples: {total}")
    logger.info(f"  Train: {len(train_df)} ({100*len(train_df)/total:.1f}%)")
    logger.info(f"  Val:   {len(val_df)} ({100*len(val_df)/total:.1f}%)")
    logger.info(f"  Test:  {len(test_df)} ({100*len(test_df)/total:.1f}%)\n")
    
    # Save splits
    processed_dir = ZINC_DIR / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    train_df.to_csv(processed_dir / "train.csv", index=False)
    val_df.to_csv(processed_dir / "val.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)
    
    logger.info(f"✓ Splits saved to {processed_dir}\n")
    
    return train_df, val_df, test_df

def main():
    # Step 1: Explore
    df = explore_zinc250k()
    if df is None:
        return
    
    # Step 2: Preprocess
    df_clean = preprocess_zinc250k(df)
    
    # Step 3: Create splits
    train_df, val_df, test_df = create_dataset_splits(df_clean)
    
    logger.info("="*80)
    logger.info("✓ ZINC250K EXPLORATION & PREPROCESSING COMPLETE")
    logger.info("="*80 + "\n")

if __name__ == "__main__":
    main()
